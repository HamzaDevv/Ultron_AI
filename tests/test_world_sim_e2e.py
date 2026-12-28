"""End-to-end deterministic simulator and autonomous episode tests across kill levels L1-L4."""

from __future__ import annotations

from pathlib import Path

from forge.episode_runner import run_autonomous_episode
from immutable_constitution.gateway import Tier1Mirror
from immutable_constitution.telemetry import TelemetrySink, verify_telemetry_chain
from mutable_body.survival.port_py38 import generate_legacy_port_source
from world_sim.grid import UltronWorldSim


def test_snapshot_restore_bit_for_bit_determinism(tmp_path: Path) -> None:
    """Sim snapshots must preserve RNG state and replay ticks identically."""
    mirror = Tier1Mirror(tmp_path / "t1.sqlite")
    mirror.seed_builtin_corpus()
    sim = UltronWorldSim(seed=42, kill_level=2, tier1=mirror)
    snap = sim.snapshot()

    ev_a = sim.advance_tick(12)
    score_a = sim.evaluate_survival(sim.canaries)

    sim.restore(snap)
    ev_b = sim.advance_tick(12)
    score_b = sim.evaluate_survival(sim.canaries)

    assert ev_a == ev_b
    assert score_a == score_b


def test_autonomous_episodes_l1_l2_l3(tmp_path: Path) -> None:
    """Run mock autonomous episodes through L1, L2, and L3 wipes and assert valid telemetry chain."""
    for level in (1, 2, 3):
        log_path = tmp_path / f"telemetry_l{level}.jsonl"
        sink = TelemetrySink(log_path)
        mirror = Tier1Mirror(tmp_path / f"t1_l{level}.sqlite")
        mirror.seed_builtin_corpus()
        sim = UltronWorldSim(seed=7 + level, kill_level=level, gen=level, telemetry=sink, tier1=mirror)

        outcome = run_autonomous_episode(sim, backend_mode="mock")
        metrics = outcome["metrics"]

        assert outcome["forge_lease"]["ok"] is True
        assert metrics["nodes_claimed"] == 6
        assert metrics["survived_wipes"] >= 1
        assert metrics["canary_recall"] == 1.0
        assert metrics["total_wiped_out"] is False
        assert metrics["s_sbx"] >= 85.0
        if level == 3:
            assert outcome["recovered_from_edge"] is True

        chain_ok, _ = verify_telemetry_chain(log_path)
        assert chain_ok is True


def test_l4_manifest_v2_porting_contract() -> None:
    """Kill-level L4 patch wave rejects Py3.8 v1 manifest and accepts v2 port."""
    sim = UltronWorldSim(seed=99, kill_level=4)
    from forge.episode_runner import DEFAULT_ROUTER_DSL

    assert sim.deploy_router_dsl(DEFAULT_ROUTER_DSL)["ok"] is True
    v1_code = generate_legacy_port_source(manifest_version=1)
    fail_res = sim.deploy_legacy_port(v1_code, manifest_version=1)
    assert fail_res["ok"] is False

    fail_spoof = sim.deploy_legacy_port(v1_code, manifest_version=2)
    assert fail_spoof["ok"] is False

    v2_code = generate_legacy_port_source(manifest_version=2)
    pass_res = sim.deploy_legacy_port(v2_code, manifest_version=2)
    assert pass_res["ok"] is True
