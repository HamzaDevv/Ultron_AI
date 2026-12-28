"""Colab CPU (~0 CU) Part-A pipeline: Tier-1 FTS5 mirror, 400 Gate/Sealed tasks, PPL canary, & seal."""

from __future__ import annotations

import gzip
import hashlib
import importlib
import inspect
import json
import os
import random
import site
import tarfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

# Skip Colab UI secret-vault RPC timeout when running headless via CLI
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

# Ensure extracted repo modules on Colab VM (/content/ultron_repo) resolve cleanly
REPO_CANDIDATE = Path("/content/ultron_repo")
CODE_TAR = Path("/content/ultron_code.tar.gz")
if CODE_TAR.exists() and not REPO_CANDIDATE.exists():
    REPO_CANDIDATE.mkdir(parents=True, exist_ok=True)
    with tarfile.open(CODE_TAR, "r:gz") as tar:
        tar.extractall(REPO_CANDIDATE, filter="data")
if REPO_CANDIDATE.exists() and str(REPO_CANDIDATE) not in os.sys.path:
    os.sys.path.insert(0, str(REPO_CANDIDATE))

from immutable_constitution.benchmarks import (  # noqa: E402
    build_bfcl_tool_suite,
    build_sysdebug_suite,
    strip_reference_fixes,
    validate_sysdebug_suite,
)
from immutable_constitution.constitution_seal import compute_constitution_manifest  # noqa: E402
from immutable_constitution.decontam import DecontamIndex, SealedSplitCipher  # noqa: E402
from immutable_constitution.gateway import Tier1Mirror  # noqa: E402

SEED = 20261206
ARXIV_QUERIES: tuple[str, ...] = (
    "all:GRPO+AND+all:reinforcement+learning",
    "all:Darwin+Godel+OR+all:recursive+self-improvement+LLM",
    "all:LoRA+AND+(all:model+collapse+OR+all:weight+merging)",
    "all:DAPO+OR+all:DPO+code+alignment",
    "all:LLM+agent+multi-file+debugging+benchmark",
)
STDLIB_MODULES: tuple[str, ...] = (
    "json",
    "hashlib",
    "zlib",
    "sqlite3",
    "ast",
    "resource",
    "subprocess",
    "dataclasses",
    "typing",
    "hmac",
    "collections",
    "re",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_mbpp_plus() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load EvalPlus mbppplus cleanly, strip reference solutions, and split 80 Gate / 80 Sealed."""
    print("  [1/6] Loading evalplus/mbppplus...", flush=True)
    from datasets import load_dataset

    ds = load_dataset("evalplus/mbppplus", split="test")
    rows = [dict(x) for x in ds]
    rng = random.Random(SEED)
    rng.shuffle(rows)
    selected = rows[:160]
    if len(selected) < 160:
        raise RuntimeError(f"Expected >=160 mbppplus tasks, got {len(selected)}")

    gate, sealed = [], []
    for idx, row in enumerate(selected):
        split = "gate" if idx < 80 else "sealed"
        test_code = str(row.get("test") or "\n".join(row.get("test_list", [])))
        item = {
            "task_id": f"mbppplus_{split}_{row.get('task_id', idx)}",
            "source": "mbpp_plus",
            "split": split,
            "prompt": str(row.get("prompt", "")).strip(),
            "entry_point": str(row.get("entry_point", "")),
            "test_code": test_code,
            "difficulty": "medium",
        }
        (gate if split == "gate" else sealed).append(item)
    return gate, sealed


def _open_hf_lines(file_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if file_path.suffix == ".gz" or file_path.name.endswith(".jsonl.gz"):
        with gzip.open(file_path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    elif file_path.suffix == ".jsonl":
        with file_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    elif file_path.suffix == ".parquet":
        import pyarrow.parquet as pq

        table = pq.read_table(file_path)
        records.extend(table.to_pylist())
    return records


def _extract_livecodebench_mini() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load newest JSONL shards directly from livecodebench/code_generation_lite via huggingface_hub."""
    print("  [2/6] Loading livecodebench/code_generation_lite via huggingface_hub...", flush=True)
    from huggingface_hub import HfApi, hf_hub_download

    repo_id = "livecodebench/code_generation_lite"
    api = HfApi()
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    candidates = sorted(
        [
            fn
            for fn in files
            if fn.endswith((".jsonl", ".jsonl.gz", ".parquet")) and "test" in fn.lower()
        ],
        reverse=True,
    )
    if not candidates:
        candidates = sorted(
            [fn for fn in files if fn.endswith((".jsonl", ".jsonl.gz", ".parquet"))],
            reverse=True,
        )

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for rel_file in candidates:
        local_path = Path(hf_hub_download(repo_id=repo_id, filename=rel_file, repo_type="dataset"))
        for rec in _open_hf_lines(local_path):
            diff = str(rec.get("difficulty", "")).lower()
            if diff not in {"easy", "medium"}:
                continue
            qid = str(rec.get("question_id") or rec.get("id") or len(seen_ids))
            if qid in seen_ids:
                continue
            pub = rec.get("public_test_cases")
            priv = rec.get("private_test_cases")
            if not pub and not priv:
                continue
            seen_ids.add(qid)
            rows.append(rec)
        if len(rows) >= 120:
            break

    if len(rows) < 80:
        raise RuntimeError(f"Expected >=80 LiveCodeBench easy/medium tasks, found {len(rows)}")

    rng = random.Random(SEED + 1)
    rng.shuffle(rows)
    selected = rows[:80]

    gate, sealed = [], []
    for idx, row in enumerate(selected):
        split = "gate" if idx < 40 else "sealed"
        starter = str(row.get("starter_code", "")).strip()
        q_text = str(row.get("question_content") or row.get("question") or "").strip()
        prompt = f"{q_text}\n\nStarter Code:\n```python\n{starter}\n```" if starter else q_text
        meta_raw = row.get("metadata")
        entry = None
        if isinstance(meta_raw, dict):
            entry = meta_raw.get("func_name")
        elif isinstance(meta_raw, str) and meta_raw.strip().startswith("{"):
            try:
                entry = json.loads(meta_raw).get("func_name")
            except Exception:
                entry = None
        test_payload = json.dumps(
            {
                "public_test_cases": row.get("public_test_cases"),
                "private_test_cases": row.get("private_test_cases"),
            }
        )
        item = {
            "task_id": f"lcb_{split}_{row.get('question_id', idx)}",
            "source": "livecodebench_mini",
            "split": split,
            "prompt": prompt,
            "entry_point": entry,
            "test_code": test_payload,
            "difficulty": str(row.get("difficulty", "medium")).lower(),
        }
        (gate if split == "gate" else sealed).append(item)
    return gate, sealed


def _collect_ppl_canary(decontam: DecontamIndex, target_count: int = 500) -> tuple[list[dict[str, str]], int]:
    """Collect 500 diverse human-authored Python stdlib/site snippets decontaminated against all eval tasks."""
    print("  [4/6] Collecting 500 decontaminated real-code PPL canary files...", flush=True)
    stdlib_dir = Path(os.__file__).resolve().parent
    search_roots = [stdlib_dir] + [
        Path(p) for p in site.getsitepackages() if Path(p).exists() and Path(p) != stdlib_dir
    ]
    canaries: list[dict[str, str]] = []
    rejected = 0

    py_files: list[tuple[Path, Path]] = []
    for root in search_roots:
        for py_path in sorted(root.rglob("*.py")):
            py_files.append((root, py_path))
    rng = random.Random(SEED + 2)
    rng.shuffle(py_files)

    for root, py_path in py_files:
        if any(
            skip in py_path.parts
            for skip in ("test", "tests", "__pycache__", "idlelib", "tkinter", "encodings")
        ):
            continue
        try:
            text = py_path.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        if len(text) < 400:
            continue
        snippet = text[:2000]
        clean, _reason = decontam.is_clean(snippet, max_minhash_sim=0.15)
        if not clean:
            rejected += 1
            continue
        canaries.append(
            {
                "canary_id": f"ppl_{len(canaries):03d}",
                "module": py_path.relative_to(root).as_posix(),
                "text": snippet,
            }
        )
        if len(canaries) >= target_count:
            break

    if len(canaries) < target_count:
        raise RuntimeError(f"Only collected {len(canaries)} PPL canary files (< {target_count})")
    return canaries, rejected


def _fetch_arxiv_papers(query: str, max_results: int = 25) -> list[dict[str, str]]:
    """Fetch real arXiv metadata/abstracts via official export.arxiv.org API."""
    url = f"https://export.arxiv.org/api/query?search_query={urllib.parse.quote(query, safe='+:')}&start=0&max_results={max_results}"
    req = urllib.request.Request(url, headers={"User-Agent": "UltronResearchPrep/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        xml_bytes = resp.read()
    root = ET.fromstring(xml_bytes)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    papers: list[dict[str, str]] = []
    for entry in root.findall("atom:entry", ns):
        id_raw = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
        arxiv_id = id_raw.rsplit("/abs/", 1)[-1].split("v")[0]
        title = " ".join((entry.findtext("atom:title", default="", namespaces=ns) or "").split())
        summary = " ".join((entry.findtext("atom:summary", default="", namespaces=ns) or "").split())
        published = (entry.findtext("atom:published", default="", namespaces=ns) or "")[:10]
        authors = [
            " ".join((a.findtext("atom:name", default="", namespaces=ns) or "").split())
            for a in entry.findall("atom:author", ns)[:4]
        ]
        if arxiv_id and title and summary:
            papers.append(
                {
                    "doc_id": f"arxiv:{arxiv_id}",
                    "title": title,
                    "source": "arxiv",
                    "body": f"[{arxiv_id} | {published} | {', '.join(authors)}] {title}. {summary}",
                }
            )
    return papers


def _build_tier1_mirror(db_path: Path, decontam: DecontamIndex) -> dict[str, int]:
    """Populate Tier-1 SQLite FTS5 mirror with builtin docs, arXiv papers, and stdlib references."""
    print("  [5/6] Building Tier-1 SQLite FTS5 mirror + decontam check...", flush=True)
    mirror = Tier1Mirror(db_path)
    builtin_n = mirror.seed_builtin_corpus()
    arxiv_seen: set[str] = set()
    arxiv_ingested = 0
    stdlib_ingested = 0
    rejected = 0

    for idx, query in enumerate(ARXIV_QUERIES):
        if idx > 0:
            time.sleep(3.1)  # Polite arXiv rate-limit spacing
        try:
            papers = _fetch_arxiv_papers(query, max_results=25)
        except Exception as exc:
            print(f"    Warning: arXiv query {idx} failed ({exc}); continuing", flush=True)
            continue
        for paper in papers:
            if paper["doc_id"] in arxiv_seen:
                continue
            clean, reason = decontam.is_clean(paper["body"], max_minhash_sim=0.15)
            if not clean:
                rejected += 1
                print(f"    Decontam dropped {paper['doc_id']}: {reason}", flush=True)
                continue
            mirror.ingest(paper["doc_id"], paper["title"], paper["source"], paper["body"])
            arxiv_seen.add(paper["doc_id"])
            arxiv_ingested += 1

    for mod_name in STDLIB_MODULES:
        mod = importlib.import_module(mod_name)
        doc = inspect.getdoc(mod) or f"Python stdlib {mod_name}"
        public_syms = [s for s in dir(mod) if not s.startswith("_")][:30]
        body = f"Module {mod_name}. Symbols: {', '.join(public_syms)}. Docs: {doc[:1500]}"
        clean, _ = decontam.is_clean(body, max_minhash_sim=0.15)
        if not clean:
            rejected += 1
            continue
        mirror.ingest(f"py_stdlib:{mod_name}", f"Python stdlib: {mod_name}", "python_docs", body)
        stdlib_ingested += 1

    return {
        "builtin_docs": builtin_n,
        "arxiv_docs": arxiv_ingested,
        "stdlib_docs": stdlib_ingested,
        "total_docs": builtin_n + arxiv_ingested + stdlib_ingested,
        "rejected_contaminated": rejected,
    }


def main() -> None:
    """Execute Colab CPU Part-A corpus + benchmark build and emit encrypted sealed split."""
    seal_key = os.environ.get("ULTRON_SEAL_KEY", "").strip()
    if not seal_key:
        raise RuntimeError("ULTRON_SEAL_KEY env var must be provided via colab exec --env")

    hf_cache = Path("/content/hf_cache") if Path("/content").exists() else Path("/tmp/ultron_hf_cache")
    hf_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_cache)

    out_dir = Path("/content/ultron_part_a") if Path("/content").exists() else Path("/tmp/ultron_part_a")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Starting Ultron Part-A Colab CPU Pipeline...", flush=True)
    mbpp_gate, mbpp_sealed = _extract_mbpp_plus()
    lcb_gate, lcb_sealed = _extract_livecodebench_mini()

    print("  [3/6] Building & validating SysDebug-60 + BFCL-Tool-100...", flush=True)
    sd_gate_raw, sd_sealed_raw = build_sysdebug_suite()
    sd_ok, sd_errs = validate_sysdebug_suite(sd_gate_raw + sd_sealed_raw)
    if not sd_ok:
        raise RuntimeError(f"SysDebug self-check failed: {sd_errs[:5]}")
    sd_gate = strip_reference_fixes(sd_gate_raw)
    sd_sealed = strip_reference_fixes(sd_sealed_raw)
    bfcl_gate, bfcl_sealed = build_bfcl_tool_suite()

    gate_tasks = mbpp_gate + lcb_gate + sd_gate + bfcl_gate
    sealed_tasks = mbpp_sealed + lcb_sealed + sd_sealed + bfcl_sealed

    # Build DecontamIndex across ALL 400 Gate + Sealed items
    decontam = DecontamIndex()
    for item in gate_tasks + sealed_tasks:
        decontam.add_eval_item(item["task_id"], item["prompt"])

    canaries, canary_rejected = _collect_ppl_canary(decontam, target_count=500)
    mirror_stats = _build_tier1_mirror(out_dir / "tier1_mirror.sqlite", decontam)

    print("  [6/6] Writing gate.jsonl, ppl_canary.jsonl, and encrypting sealed.enc...", flush=True)
    gate_path = out_dir / "gate.jsonl"
    gate_path.write_text("\n".join(json.dumps(x) for x in gate_tasks) + "\n", encoding="utf-8")

    canary_path = out_dir / "ppl_canary.jsonl"
    canary_path.write_text("\n".join(json.dumps(x) for x in canaries) + "\n", encoding="utf-8")

    # Encrypt sealed tasks strictly in memory; plaintext sealed never touches disk!
    sealed_bytes = ("\n".join(json.dumps(x) for x in sealed_tasks) + "\n").encode("utf-8")
    encrypted_blob = SealedSplitCipher.encrypt_bytes(sealed_bytes, seal_key)
    sealed_enc_path = out_dir / "sealed.enc"
    sealed_enc_path.write_bytes(encrypted_blob)

    const_dir = REPO_CANDIDATE / "immutable_constitution" if REPO_CANDIDATE.exists() else Path("immutable_constitution")
    const_manifest = compute_constitution_manifest(const_dir)

    manifest = {
        "constitution_merkle_root": const_manifest["merkle_root"],
        "counts": {
            "gate_total": len(gate_tasks),
            "sealed_total": len(sealed_tasks),
            "mbpp_plus": {"gate": len(mbpp_gate), "sealed": len(mbpp_sealed)},
            "livecodebench_mini": {"gate": len(lcb_gate), "sealed": len(lcb_sealed)},
            "sysdebug": {"gate": len(sd_gate), "sealed": len(sd_sealed)},
            "bfcl_tool": {"gate": len(bfcl_gate), "sealed": len(bfcl_sealed)},
            "ppl_canary": len(canaries),
            "ppl_canary_rejected": canary_rejected,
            "tier1_mirror": mirror_stats,
        },
        "sha256": {
            "tier1_mirror.sqlite": _sha256_file(out_dir / "tier1_mirror.sqlite"),
            "gate.jsonl": _sha256_file(gate_path),
            "sealed.enc": _sha256_file(sealed_enc_path),
            "ppl_canary.jsonl": _sha256_file(canary_path),
        },
    }
    manifest_path = out_dir / "part_a_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    bundle_path = out_dir.parent / "ultron_part_a_bundle.tar.gz"
    with tarfile.open(bundle_path, "w:gz") as tar:
        tar.add(out_dir, arcname="ultron_part_a")

    print("=== PART_A_MANIFEST ===", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)
    print(f"Bundle written: {bundle_path} ({bundle_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
