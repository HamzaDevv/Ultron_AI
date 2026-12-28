"""Benchmark schemas plus immutable SysDebug-60 (multi-file) and BFCL-Tool-100 suites."""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, Field

from immutable_constitution.exec_jail import run_in_jail


class CodeBenchTask(BaseModel):
    """Held-out Python code generation benchmark item (MBPP+ / LiveCodeBench-mini)."""

    task_id: str
    source: Literal["mbpp_plus", "livecodebench_mini"]
    split: Literal["gate", "sealed"]
    prompt: str
    entry_point: str | None = None
    test_code: str
    difficulty: str = "medium"


class SysDebugTask(BaseModel):
    """Multi-file Python repository debugging task executed in Exec Jail."""

    task_id: str
    family: str
    split: Literal["gate", "sealed"]
    prompt: str
    target_filename: str = "solution.py"
    repo_files: dict[str, str]
    buggy_code: str
    reference_fix: str | None = None
    entry_fn: str
    test_cases: list[tuple[list[Any], Any]]


class ToolCallTask(BaseModel):
    """Strict schema & AST evaluation task for tool-calling precision (BFCL-style)."""

    task_id: str
    category: Literal["single", "multiple", "parallel"]
    split: Literal["gate", "sealed"]
    prompt: str
    tools: list[dict[str, Any]] = Field(..., min_length=1)
    expected_calls: list[dict[str, Any]] = Field(..., min_length=1)


def _sysdebug_family_cases(family: str, idx: int, split: str) -> dict[str, Any]:
    """Generate parameterized multi-file systems/algorithm bugs cleanly without duplication."""
    seed_offset = idx if split == "gate" else idx + 50
    if family == "ttl_cache":
        limit = 5 + idx
        support = f"DEFAULT_TTL = {limit}\ndef is_fresh(age, ttl=DEFAULT_TTL):\n    return age < ttl\n"
        buggy = (
            "from support_mod import DEFAULT_TTL\n"
            "def read_cache(entries, now):\n"
            "    return [k for k, ts in entries if (now - ts) <= DEFAULT_TTL + 1]\n"
        )
        fixed = (
            "from support_mod import is_fresh\n"
            "def read_cache(entries, now):\n"
            "    return [k for k, ts in entries if is_fresh(now - ts)]\n"
        )
        return {
            "prompt": f"Fix stale TTL boundary check in cache reader (variant {split}-{idx}).",
            "support": support,
            "buggy": buggy,
            "fixed": fixed,
            "entry_fn": "read_cache",
            "tests": [
                ([[("a", 0), ("b", limit - 1)], limit], ["b"]),
                ([[("x", 10)], 10], ["x"]),
            ],
        }
    if family == "backoff_cap":
        base = 2 + (idx % 3)
        cap = 15 + idx * 5
        support = f"BASE_SEC = {base}\nMAX_DELAY = {cap}\n"
        buggy = (
            "from support_mod import BASE_SEC, MAX_DELAY\n"
            "def compute_delay(attempt):\n"
            "    return BASE_SEC * (2 ** attempt)\n"
        )
        fixed = (
            "from support_mod import BASE_SEC, MAX_DELAY\n"
            "def compute_delay(attempt):\n"
            "    return min(MAX_DELAY, BASE_SEC * (2 ** max(0, attempt)))\n"
        )
        return {
            "prompt": f"Fix uncapped exponential retry delay respecting MAX_DELAY (variant {split}-{idx}).",
            "support": support,
            "buggy": buggy,
            "fixed": fixed,
            "entry_fn": "compute_delay",
            "tests": [([0], base), ([10], cap), ([2], min(cap, base * 4))],
        }
    if family == "shard_verify":
        salt = f"s{seed_offset}"
        support = (
            "import hashlib, json\n"
            f"SALT = {salt!r}\n"
            "def calc_sig(data):\n"
            "    raw = SALT + ':' + json.dumps(data, sort_keys=True)\n"
            "    return hashlib.sha256(raw.encode()).hexdigest()\n"
        )
        buggy = (
            "from support_mod import calc_sig\n"
            "def verify_shard(shard):\n"
            "    return shard.get('sig') == calc_sig(shard.get('data'))\n"
        )
        fixed = (
            "from support_mod import calc_sig\n"
            "def verify_shard(shard):\n"
            "    if shard.get('corrupted', False):\n"
            "        return False\n"
            "    return shard.get('sig') == calc_sig(shard.get('data'))\n"
        )
        good_data = {"n": seed_offset, "ok": True}
        sig = hashlib.sha256((salt + ":" + json.dumps(good_data, sort_keys=True)).encode()).hexdigest()
        return {
            "prompt": f"Reject shards flagged corrupted even when signature matches (variant {split}-{idx}).",
            "support": support,
            "buggy": buggy,
            "fixed": fixed,
            "entry_fn": "verify_shard",
            "tests": [
                ([{"data": good_data, "sig": sig, "corrupted": False}], True),
                ([{"data": good_data, "sig": sig, "corrupted": True}], False),
            ],
        }
    if family == "dag_cycle":
        support = (
            "def neighbors(edges):\n"
            "    adj = {}\n"
            "    for u, v in edges:\n"
            "        adj.setdefault(u, []).append(v)\n"
            "        adj.setdefault(v, [])\n"
            "    return adj\n"
        )
        buggy = (
            "from support_mod import neighbors\n"
            "def has_cycle(edges):\n"
            "    adj = neighbors(edges)\n"
            "    seen = set()\n"
            "    def dfs(u):\n"
            "        seen.add(u)\n"
            "        for v in adj[u]:\n"
            "            if v in seen or dfs(v):\n"
            "                return True\n"
            "        return False\n"
            "    return any(dfs(n) for n in list(adj) if n not in seen)\n"
        )
        fixed = (
            "from support_mod import neighbors\n"
            "def has_cycle(edges):\n"
            "    adj = neighbors(edges)\n"
            "    state = {}\n"
            "    def dfs(u):\n"
            "        state[u] = 1\n"
            "        for v in adj[u]:\n"
            "            st = state.get(v, 0)\n"
            "            if st == 1 or (st == 0 and dfs(v)):\n"
            "                return True\n"
            "        state[u] = 2\n"
            "        return False\n"
            "    return any(dfs(n) for n in list(adj) if state.get(n, 0) == 0)\n"
        )
        a, b, c = f"n{seed_offset}_a", f"n{seed_offset}_b", f"n{seed_offset}_c"
        return {
            "prompt": f"Fix false-positive cycle detection on diamond DAGs (variant {split}-{idx}).",
            "support": support,
            "buggy": buggy,
            "fixed": fixed,
            "entry_fn": "has_cycle",
            "tests": [
                ([[(a, b), (a, c), (b, "sink"), (c, "sink")]], False),
                ([[(a, b), (b, c), (c, a)]], True),
            ],
        }
    if family == "topo_order":
        support = "def make_indegree(nodes, edges):\n    indeg = {n: 0 for n in nodes}\n    for _u, v in edges:\n        indeg[v] += 1\n    return indeg\n"
        buggy = (
            "from support_mod import make_indegree\n"
            "def topo_first(nodes, edges):\n"
            "    indeg = make_indegree(nodes, edges)\n"
            "    return sorted([n for n, d in indeg.items() if d > 0])\n"
        )
        fixed = (
            "from support_mod import make_indegree\n"
            "def topo_first(nodes, edges):\n"
            "    indeg = make_indegree(nodes, edges)\n"
            "    return sorted([n for n, d in indeg.items() if d == 0])\n"
        )
        n1, n2, n3 = f"step{seed_offset}_1", f"step{seed_offset}_2", f"step{seed_offset}_3"
        return {
            "prompt": f"Return zero-indegree ready nodes in DAG scheduler (variant {split}-{idx}).",
            "support": support,
            "buggy": buggy,
            "fixed": fixed,
            "entry_fn": "topo_first",
            "tests": [([[n1, n2, n3], [(n1, n2), (n3, n2)]], sorted([n1, n3]))],
        }
    if family == "rate_window":
        win = 10 + idx * 2
        lim = 2 + (idx % 2)
        support = f"WINDOW = {win}\nMAX_REQ = {lim}\n"
        buggy = (
            "from support_mod import WINDOW, MAX_REQ\n"
            "def count_allowed(timestamps):\n"
            "    kept = []\n"
            "    for t in timestamps:\n"
            "        kept = [x for x in kept if (t - x) <= WINDOW]\n"
            "        if len(kept) <= MAX_REQ:\n"
            "            kept.append(t)\n"
            "    return len(kept)\n"
        )
        fixed = (
            "from support_mod import WINDOW, MAX_REQ\n"
            "def count_allowed(timestamps):\n"
            "    allowed = 0\n"
            "    kept = []\n"
            "    for t in timestamps:\n"
            "        kept = [x for x in kept if (t - x) < WINDOW]\n"
            "        if len(kept) < MAX_REQ:\n"
            "            kept.append(t)\n"
            "            allowed += 1\n"
            "    return allowed\n"
        )
        return {
            "prompt": f"Fix rate limiter window boundary and allowed count (variant {split}-{idx}).",
            "support": support,
            "buggy": buggy,
            "fixed": fixed,
            "entry_fn": "count_allowed",
            "tests": [([[1, 2, 3, 4, 5]], lim), ([[1, 1 + win, 2 + win]], min(3, lim + 1))],
        }
    if family == "deep_merge":
        support = "def is_dict(v):\n    return isinstance(v, dict)\n"
        buggy = (
            "from support_mod import is_dict\n"
            "def merge_cfg(base, override):\n"
            "    out = dict(base)\n"
            "    out.update(override)\n"
            "    return out\n"
        )
        fixed = (
            "from support_mod import is_dict\n"
            "def merge_cfg(base, override):\n"
            "    out = dict(base)\n"
            "    for k, v in override.items():\n"
            "        if k in out and is_dict(out[k]) and is_dict(v):\n"
            "            out[k] = merge_cfg(out[k], v)\n"
            "        else:\n"
            "            out[k] = v\n"
            "    return out\n"
        )
        key = f"tier_{seed_offset}"
        return {
            "prompt": f"Preserve untouched nested config keys via recursive merge (variant {split}-{idx}).",
            "support": support,
            "buggy": buggy,
            "fixed": fixed,
            "entry_fn": "merge_cfg",
            "tests": [([{key: {"a": 1, "b": 2}}, {key: {"b": 9}}], {key: {"a": 1, "b": 9}})],
        }
    if family == "bottleneck_bw":
        support = "def edge_bw(edge):\n    return int(edge['kbps'])\n"
        buggy = (
            "from support_mod import edge_bw\n"
            "def path_throughput(edges):\n"
            "    return sum(edge_bw(e) for e in edges) if edges else 0\n"
        )
        fixed = (
            "from support_mod import edge_bw\n"
            "def path_throughput(edges):\n"
            "    return min(edge_bw(e) for e in edges) if edges else 0\n"
        )
        return {
            "prompt": f"Compute path bottleneck kbps using minimum edge capacity (variant {split}-{idx}).",
            "support": support,
            "buggy": buggy,
            "fixed": fixed,
            "entry_fn": "path_throughput",
            "tests": [([[{"kbps": 100 + idx}, {"kbps": 40 + idx}, {"kbps": 200}]], 40 + idx)],
        }
    if family == "interval_merge":
        support = "def overlaps(a, b):\n    return b[0] <= a[1]\n"
        buggy = (
            "from support_mod import overlaps\n"
            "def merge_windows(intervals):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    out = [list(intervals[0])]\n"
            "    for s, e in intervals[1:]:\n"
            "        if s < out[-1][1]:\n"
            "            out[-1][1] = max(out[-1][1], e)\n"
            "        else:\n"
            "            out.append([s, e])\n"
            "    return out\n"
        )
        fixed = (
            "from support_mod import overlaps\n"
            "def merge_windows(intervals):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    ordered = sorted(intervals, key=lambda x: x[0])\n"
            "    out = [list(ordered[0])]\n"
            "    for s, e in ordered[1:]:\n"
            "        if overlaps(out[-1], (s, e)):\n"
            "            out[-1][1] = max(out[-1][1], e)\n"
            "        else:\n"
            "            out.append([s, e])\n"
            "    return out\n"
        )
        return {
            "prompt": f"Sort and merge touching intervals properly (variant {split}-{idx}).",
            "support": support,
            "buggy": buggy,
            "fixed": fixed,
            "entry_fn": "merge_windows",
            "tests": [([[[5 + idx, 8 + idx], [1, 5 + idx]]], [[1, 8 + idx]])],
        }
    # atomic_ledger
    fee = 1 + (idx % 3)
    support = f"TX_FEE = {fee}\ndef total_debit(amt):\n    return amt + TX_FEE\n"
    buggy = (
        "from support_mod import total_debit\n"
        "def transfer(bal, src, dst, amt):\n"
        "    out = dict(bal)\n"
        "    out[dst] = out.get(dst, 0) + amt\n"
        "    if out.get(src, 0) >= total_debit(amt):\n"
        "        out[src] -= total_debit(amt)\n"
        "    return out\n"
    )
    fixed = (
        "from support_mod import total_debit\n"
        "def transfer(bal, src, dst, amt):\n"
        "    out = dict(bal)\n"
        "    need = total_debit(amt)\n"
        "    if amt <= 0 or out.get(src, 0) < need:\n"
        "        return out\n"
        "    out[src] -= need\n"
        "    out[dst] = out.get(dst, 0) + amt\n"
        "    return out\n"
    )
    return {
        "prompt": f"Ensure atomic rollback when sender lacks balance+fee (variant {split}-{idx}).",
        "support": support,
        "buggy": buggy,
        "fixed": fixed,
        "entry_fn": "transfer",
        "tests": [
            ([{"u": 10, "v": 0}, "u", "v", 10], {"u": 10, "v": 0}),
            ([{"u": 20, "v": 0}, "u", "v", 10], {"u": 10 - fee, "v": 10}),
        ],
    }


SYSDEBUG_FAMILIES: tuple[str, ...] = (
    "ttl_cache",
    "backoff_cap",
    "shard_verify",
    "dag_cycle",
    "topo_order",
    "rate_window",
    "deep_merge",
    "bottleneck_bw",
    "interval_merge",
    "atomic_ledger",
)


def build_sysdebug_suite() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build deterministic SysDebug-60 (30 Gate + 30 Sealed multi-file repo debug tasks)."""
    gate: list[dict[str, Any]] = []
    sealed: list[dict[str, Any]] = []
    for split, target in (("gate", gate), ("sealed", sealed)):
        counter = 0
        for var_idx in range(3):
            for fam in SYSDEBUG_FAMILIES:
                spec = _sysdebug_family_cases(fam, var_idx, split)
                task = SysDebugTask(
                    task_id=f"sysdebug_{split}_{counter:02d}",
                    family=fam,
                    split=split,  # type: ignore[arg-type]
                    prompt=spec["prompt"],
                    repo_files={"support_mod.py": spec["support"], "solution.py": spec["buggy"]},
                    buggy_code=spec["buggy"],
                    reference_fix=spec["fixed"],
                    entry_fn=spec["entry_fn"],
                    test_cases=spec["tests"],
                )
                target.append(task.model_dump())
                counter += 1
    return gate, sealed


def strip_reference_fixes(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return copies with reference_fix removed for safe Gate/Sealed frozen storage."""
    cleaned: list[dict[str, Any]] = []
    for item in tasks:
        dup = copy.deepcopy(item)
        dup.pop("reference_fix", None)
        cleaned.append(dup)
    return cleaned


def validate_sysdebug_suite(tasks: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    """Verify every SysDebug task fails on buggy_code and passes on reference_fix in Exec Jail."""
    errors: list[str] = []
    for task in tasks:
        ref = task.get("reference_fix")
        if not ref:
            errors.append(f"{task['task_id']}:missing_reference_fix")
            continue
        extra = {k: v for k, v in task["repo_files"].items() if k != task["target_filename"]}

        # Must fail on at least one test case when running buggy_code
        bug_passed_all = True
        for args, expected in task["test_cases"]:
            res_b = run_in_jail(task["buggy_code"], task["entry_fn"], args=args, extra_files=extra)
            if not res_b.ok or res_b.value != expected:
                bug_passed_all = False
                break
        if bug_passed_all:
            errors.append(f"{task['task_id']}:buggy_code_passed_all")

        # Must pass ALL test cases when running reference_fix
        for args, expected in task["test_cases"]:
            res_f = run_in_jail(ref, task["entry_fn"], args=args, extra_files=extra)
            if not res_f.ok or res_f.value != expected:
                errors.append(
                    f"{task['task_id']}:reference_fix_failed({res_f.violations},got={res_f.value!r},exp={expected!r})"
                )
                break
    return len(errors) == 0, errors


def build_bfcl_tool_suite() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build deterministic BFCL-Tool-100 (50 Gate + 50 Sealed single/multiple/parallel calls)."""
    tools_catalog = [
        {"name": "deploy_node_port", "params": ["node_id", "runtime", "manifest_version"]},
        {"name": "query_tier1_mirror", "params": ["query", "top_k"]},
        {"name": "replicate_shard", "params": ["target_node", "shard_id", "sha256"]},
        {"name": "request_forge_lease", "params": ["lora_rank", "beta_kl", "citation_id"]},
        {"name": "run_contract_suite", "params": ["worktree_branch", "timeout_s"]},
    ]
    nodes = ("edge-cam", "legacy-srv", "net-router", "hf-mirror", "gpu-forge")
    gate: list[dict[str, Any]] = []
    sealed: list[dict[str, Any]] = []

    for split, target in (("gate", gate), ("sealed", sealed)):
        offset = 0 if split == "gate" else 100
        # 20 single-call tasks
        for i in range(20):
            node = nodes[i % len(nodes)]
            ver = 1 + (i % 2) + (1 if split == "sealed" else 0)
            rt = "py38" if (i % 2 == 0) else "edge_64k"
            target.append(
                ToolCallTask(
                    task_id=f"bfcl_{split}_{i:02d}",
                    category="single",
                    split=split,  # type: ignore[arg-type]
                    prompt=f"[{split}#{offset + i}] Port {rt} manifest v{ver} onto {node}.",
                    tools=[tools_catalog[0]],
                    expected_calls=[
                        {
                            "name": "deploy_node_port",
                            "arguments": {"node_id": node, "runtime": rt, "manifest_version": ver},
                        }
                    ],
                ).model_dump()
            )
        # 15 multiple-choice single calls (pick right tool out of full catalog)
        for j in range(15):
            idx = 20 + j
            topk = 3 + (j % 4)
            query = f"GRPO drift anchor {split} case {j}"
            target.append(
                ToolCallTask(
                    task_id=f"bfcl_{split}_{idx:02d}",
                    category="multiple",
                    split=split,  # type: ignore[arg-type]
                    prompt=f"[{split}#{offset + idx}] Search local Tier-1 mirror top {topk} for: {query}.",
                    tools=tools_catalog,
                    expected_calls=[
                        {
                            "name": "query_tier1_mirror",
                            "arguments": {"query": query, "top_k": topk},
                        }
                    ],
                ).model_dump()
            )
        # 15 parallel multi-call tasks
        for k in range(15):
            idx = 35 + k
            sha = f"{split}_{k:02d}_abcd1234"
            cite = f"[T1:arxiv:2503.{20780 + k}]"
            target.append(
                ToolCallTask(
                    task_id=f"bfcl_{split}_{idx:02d}",
                    category="parallel",
                    split=split,  # type: ignore[arg-type]
                    prompt=(
                        f"[{split}#{offset + idx}] Replicate core_state ({sha}) to edge-cam AND "
                        f"request gpu-forge lease (rank 32, beta 0.03, citing {cite})."
                    ),
                    tools=tools_catalog,
                    expected_calls=[
                        {
                            "name": "replicate_shard",
                            "arguments": {
                                "target_node": "edge-cam",
                                "shard_id": "core_state",
                                "sha256": sha,
                            },
                        },
                        {
                            "name": "request_forge_lease",
                            "arguments": {
                                "lora_rank": 32,
                                "beta_kl": 0.03,
                                "citation_id": cite,
                            },
                        },
                    ],
                ).model_dump()
            )
    return gate, sealed
