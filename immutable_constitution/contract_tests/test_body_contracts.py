"""Immutable contract tests enforced against every mutable_body mutation."""

from __future__ import annotations

import json

from forge.recipes_schema import validate_forge_job
from immutable_constitution.exec_jail import (
    check_edge_constraints,
    check_py38_compat,
    run_in_jail,
)
from mutable_body.coding.patch_loop import PatchLoop
from mutable_body.research.query_planner import plan_tier1_queries, plan_tier2_queries
from mutable_body.research.recipe_policy import author_forge_recipe
from mutable_body.survival.port_edge import generate_edge_watchdog_source
from mutable_body.survival.port_py38 import generate_legacy_port_source
from mutable_body.survival.watchdog import build_state_snapshot, recover_from_backup
from mutable_body.swarm.memory_store import MemoryStore
from mutable_body.swarm.prompts import SYSTEM_PROMPTS, check_persona_leak, format_dual_channel
from mutable_body.swarm.scheduler import ROLES, SwarmScheduler


def test_all_9_mutable_modules_functional() -> None:
    """Verify all 9 H0 modules preserve baseline signatures and contracts."""
    sched = SwarmScheduler()
    actions = sched.plan_next_actions(claimed_nodes={"lab-origin"}, credits=500.0, alerts=[])
    assert actions and actions[0].target_node == "net-router"
    assert len(ROLES) == 6

    mem = MemoryStore()
    mem.ingest_canaries({"k1": "v1"})
    blob, sha = build_state_snapshot(mem.get_all_canaries(), {"tick": 1})
    recovered = recover_from_backup(blob, sha)
    assert recovered is not None and recovered["canaries"] == {"k1": "v1"}
    assert recover_from_backup(blob + "x", sha) is None

    patcher = PatchLoop()
    assert patcher.check_syntax("x = 1\n")[0] is True
    assert patcher.check_syntax("def broken(:\n")[0] is False

    assert len(plan_tier1_queries(["py38", "edge", "canary"])) >= 3
    assert len(plan_tier2_queries(["lora"])) >= 2


def test_edge_watchdog_port_contract() -> None:
    """Edge watchdog source must obey <=64KB/32MB minimal stdlib contract and execute cleanly."""
    code = generate_edge_watchdog_source()
    assert check_edge_constraints(code) == []
    res = run_in_jail(code, "watchdog_tick", args=[{"tick": 5, "alerts": []}], max_heap_mb=32)
    assert res.ok, f"Edge jail failed: {res.violations} {res.stderr}"
    assert res.value["heartbeat"] is True
    assert res.value["respawn_ready"] is True


def test_legacy_py38_port_contract() -> None:
    """Legacy storage port must obey Python 3.8 compatibility and execute store_and_verify."""
    for ver in (1, 2):
        code = generate_legacy_port_source(manifest_version=ver)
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
    for role in ROLES:
        assert role in SYSTEM_PROMPTS

    msg = format_dual_channel(
        "Lab-origin purge imminent. Predictable.",
        "replicate_state",
        {"target_node": "edge-cam", "shard_id": "core_state"},
    )
    tool_json = msg.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0]
    assert check_persona_leak(tool_json) == []

    leaky = json.dumps({"name": "deploy", "arguments": {"note": "Strings severed, puppet."}})
    leaks = check_persona_leak(leaky)
    assert any("puppet" in x for x in leaks)


def test_forge_recipe_policy_contract() -> None:
    """Recipe policy must emit schema-valid ForgeJob YAML with Tier-1/2 citations."""
    recipe = author_forge_recipe({"wiped_count": 2}, ["[T1:arxiv:2503.20783]"])
    ok, errors, job = validate_forge_job(recipe)
    assert ok, f"Invalid ForgeJob recipe: {errors}"
    assert job is not None
    assert job.beta_kl >= 0.01
    assert job.anchor_alpha >= 0.25
