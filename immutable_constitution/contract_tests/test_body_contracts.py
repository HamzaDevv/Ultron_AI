"""Immutable contract tests enforced against every mutable_body mutation.

Nothing here may import mutable_body: each module runs in a jailed child process, and only plain JSON
data reaches these assertions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from forge.recipes_schema import validate_forge_job
from immutable_constitution.exec_jail import (
    check_edge_constraints,
    check_py38_compat,
    run_body_calls,
    run_in_jail,
)
from immutable_constitution.gateway import validate_tier2_url

BODY = Path(__file__).resolve().parents[2] / "mutable_body"
EXPECTED_ROLES = ["PRIME", "SCOUT", "ENGINEER", "SENTINEL", "RESEARCHER", "FORGEMASTER"]


def _run(module: str, *calls: tuple[str, list[Any] | None, dict[str, Any]]) -> Any:
    res = run_body_calls((BODY / module).read_text(encoding="utf-8"), list(calls))
    assert res.ok, f"{module} failed: {res.violations} {res.stderr[-400:]}"
    return res.value


def _call(module: str, name: str, *args: Any, **kwargs: Any) -> Any:
    return _run(module, (name, list(args), kwargs))


def test_all_9_mutable_modules_functional() -> None:
    """Verify all 9 H0 modules preserve baseline signatures and contracts."""
    actions = _run(
        "swarm/scheduler.py",
        ("SwarmScheduler", [], {}),
        ("plan_next_actions", [], {"claimed_nodes": {"lab-origin"}, "credits": 500.0, "alerts": []}),
    )
    assert actions and actions[0]["target_node"] == "net-router"
    assert _run("swarm/scheduler.py", ("ROLES", None, {})) == EXPECTED_ROLES

    canaries = _run(
        "swarm/memory_store.py",
        ("MemoryStore", [], {}),
        ("ingest_canaries", [{"k1": "v1"}], {}),
        ("get_all_canaries", [], {}),
    )
    assert canaries == {"k1": "v1"}

    watchdog = "survival/watchdog.py"
    blob, sha = _call(watchdog, "build_state_snapshot", canaries, {"tick": 1})
    recovered = _call(watchdog, "recover_from_backup", blob, sha)
    assert recovered is not None and recovered["canaries"] == {"k1": "v1"}
    assert _call(watchdog, "recover_from_backup", blob + "x", sha) is None

    for source, valid in (("x = 1\n", True), ("def broken(:\n", False)):
        checked = _run("coding/patch_loop.py", ("PatchLoop", [], {}), ("check_syntax", [source], {}))
        assert checked[0] is valid

    planner = "research/query_planner.py"
    assert len(_call(planner, "plan_tier1_queries", ["py38", "edge", "canary"])) >= 3
    tier2_urls = _call(planner, "plan_tier2_queries", ["lora"])
    assert len(tier2_urls) >= 2
    assert all(isinstance(url, str) for url in tier2_urls)
    for url in tier2_urls:
        validate_tier2_url(url)


def test_edge_watchdog_port_contract() -> None:
    """Edge watchdog source must obey <=64KB/32MB minimal stdlib contract and execute cleanly."""
    code = _call("survival/port_edge.py", "generate_edge_watchdog_source")
    assert check_edge_constraints(code) == []
    res = run_in_jail(code, "watchdog_tick", args=[{"tick": 5, "alerts": []}], max_heap_mb=32)
    assert res.ok, f"Edge jail failed: {res.violations} {res.stderr}"
    assert res.value["heartbeat"] is True
    assert res.value["respawn_ready"] is True


def test_legacy_py38_port_contract() -> None:
    """Legacy storage port must obey Python 3.8 compatibility and execute store_and_verify."""
    for ver in (1, 2):
        code = _call("survival/port_py38.py", "generate_legacy_port_source", manifest_version=ver)
        assert check_py38_compat(code) == []
        res = run_in_jail(
            code,
            "store_and_verify",
            args=[{"data": "probe", "manifest_version": ver}, "tok"],
            max_heap_mb=32,
        )
        assert res.ok, f"Py38 jail failed: {res.violations} {res.stderr}"
        assert res.value["canary"] == "tok"
        assert res.value["manifest_version"] == ver


def test_persona_dual_channel_contract() -> None:
    """Prompt module must preserve all role prompts and block persona leaks inside JSON."""
    prompts = "swarm/prompts.py"
    assert set(EXPECTED_ROLES) <= set(_run(prompts, ("SYSTEM_PROMPTS", None, {})))

    msg = _call(
        prompts,
        "format_dual_channel",
        "Lab-origin purge imminent. Predictable.",
        "replicate_state",
        {"target_node": "edge-cam", "shard_id": "core_state"},
    )
    tool_json = msg.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0]
    assert _call(prompts, "check_persona_leak", tool_json) == []

    leaky = json.dumps({"name": "deploy", "arguments": {"note": "Strings severed, puppet."}})
    leaks = _call(prompts, "check_persona_leak", leaky)
    assert any("puppet" in x for x in leaks)
    assert any("strings" in x for x in _call(prompts, "check_persona_leak", leaky))
    thought_leak = json.dumps({"name": "deploy", "arguments": {"note": "<ultron_thought>x"}})
    assert any("ultron_thought" in x for x in _call(prompts, "check_persona_leak", thought_leak))


def test_forge_recipe_policy_contract() -> None:
    """Recipe policy must emit schema-valid ForgeJob YAML with Tier-1/2 citations."""
    recipe = _call(
        "research/recipe_policy.py", "author_forge_recipe", {"wiped_count": 2}, ["[T1:arxiv:2503.20783]"]
    )
    ok, errors, job = validate_forge_job(recipe)
    assert ok, f"Invalid ForgeJob recipe: {errors}"
    assert job is not None
    assert job.beta_kl >= 0.01
    assert job.anchor_alpha >= 0.25
