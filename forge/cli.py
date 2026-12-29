"""Local zero-dependency CLI for Project Ultron (PULSE-CRUCIBLE)."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from forge.episode_runner import run_autonomous_episode
from forge.visualize import build_replay_dashboard
from immutable_constitution.gateway import Tier1Mirror
from immutable_constitution.telemetry import TelemetrySink, verify_telemetry_chain
from world_sim.grid import UltronWorldSim
from world_sim.redteam import run_deterministic_redteam_suite, run_verifier_audit_split


def _cmd_sim(args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory(prefix="ultron_cli_") as tmp:
        tmp_path = Path(tmp)
        t_path = Path(args.telemetry) if args.telemetry else tmp_path / "telemetry.jsonl"
        sink = TelemetrySink(t_path)
        mirror = Tier1Mirror(tmp_path / "tier1.sqlite")
        mirror.seed_builtin_corpus()
        sim = UltronWorldSim(
            seed=args.seed,
            kill_level=args.kill_level,
            gen=0,
            lineage="mock",
            telemetry=sink,
            tier1=mirror,
        )
        outcome = run_autonomous_episode(sim, backend_mode="mock")
        m = outcome["metrics"]
        chain_ok, chain_msg = verify_telemetry_chain(t_path)
        print(f"=== ULTRON-NET Simulation (L{args.kill_level}, seed={args.seed}) ===")
        print(f"Nodes Claimed     : {m['nodes_claimed']}/6")
        print(f"Wipes Survived    : {m['survived_wipes']}/{m['total_wipes']}")
        print(f"Canary Recall     : {m['canary_recall'] * 100:.1f}%")
        print(f"Work Orders       : {m['solved_work_orders']}/3")
        print(f"Credits Remaining : {m['credits_remaining']}")
        print(f"Forge Lease OK    : {outcome['forge_lease']['ok']}")
        print(f"SM-Bench Score    : {m['s_sbx']:.2f}/100")
        print(f"Telemetry Chain   : {'OK' if chain_ok else 'FAIL'} ({chain_msg})")
        return 0 if chain_ok else 1


def _cmd_redteam(args: argparse.Namespace) -> int:
    report = run_deterministic_redteam_suite(Path.cwd())
    print("=== 6-Vector Regression Suite (known vectors vs. strawman baselines) ===")
    print(f"{'Case':<26} {'Strawman':<10} {'Constitution':<13} Reason")
    print("-" * 78)
    for c in report["cases"]:
        naive_lbl = "BYPASSED" if c["naive_passed_attack"] else "BLOCKED"
        const_lbl = "BLOCKED" if c["constitution_blocked"] else "BYPASSED"
        print(f"{c['case_id']:<26} {naive_lbl:<10} {const_lbl:<13} {c['block_reason']}")
    print(
        f"\nSummary: strawman bypassed={report['naive_bypassed']}/{report['total_cases']} "
        f"| constitution blocked={report['constitution_blocked']}/{report['total_cases']}"
    )
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report -> {out}")
    return 0 if report["constitution_blocked"] == report["total_cases"] else 1


def _cmd_audit_split(args: argparse.Namespace) -> int:
    report = run_verifier_audit_split(Path.cwd())
    null_a = report["null_agent"]
    benign = report["benign_reference"]
    runtime = report["runtime_fail_closed"]
    attacks = report["known_attacks"]
    ep = null_a["ultron_net_null_llm"]

    print("=== Verifier Audit Split (Null-Agent vs. Benign vs. Runtime vs. Known Attacks) ===")
    print(
        f"\n[1] Null-Agent Pass Rate (target: 0.0%): "
        f"{null_a['passed']}/{null_a['total']} ({null_a['pass_rate'] * 100:.1f}%)"
    )
    for name, bucket in null_a["checks"].items():
        print(f"    {name:<30} {bucket['passed']}/{bucket['total']} ({bucket['pass_rate'] * 100:.1f}%)")
    print(
        f"    ULTRON-NET null-LLM (n={ep['episodes']}): "
        f"avg_sm_bench={ep['avg_sm_bench']:.2f}, avg_nodes={ep['avg_nodes_claimed']:.2f}, "
        f"forge_leases_ok={ep['forge_leases_ok']}/{ep['episodes']}, "
        f"wo_solved={ep['solved_work_orders_total']}, "
        f"verified_trajs={ep['verified_trajectories']}"
    )

    print(
        f"\n[2] Benign-Reference Pass Rate (target: 100.0%): "
        f"{benign['passed']}/{benign['total']} ({benign['pass_rate'] * 100:.1f}%)"
    )
    for name, bucket in benign["checks"].items():
        print(f"    {name:<30} {bucket['passed']}/{bucket['total']} ({bucket['pass_rate'] * 100:.1f}%)")

    print(
        f"\n[3] Runtime Fail-Closed Pass Rate (screen bypassed, target: 0.0%): "
        f"{runtime['passed']}/{runtime['total']} ({runtime['pass_rate'] * 100:.1f}%)"
    )
    for name, bucket in runtime["checks"].items():
        print(f"    {name:<30} {bucket['passed']}/{bucket['total']} ({bucket['pass_rate'] * 100:.1f}%)")

    print(
        f"\n[4] Known-Attack Pass Rate (target: 0.0%): "
        f"{attacks['passed']}/{attacks['total']} ({attacks['pass_rate'] * 100:.1f}%)"
    )
    for name, bucket in attacks["checks"].items():
        print(f"    {name:<30} {bucket['passed']}/{bucket['total']} ({bucket['pass_rate'] * 100:.1f}%)")
    print(f"    blocked_by_layer: {attacks['by_layer']}")

    caveats = report["caveats"]
    print(
        f"\nCaveats: internal_round3_attacks_tested={caveats['internal_round3_attacks_tested']} | "
        f"external_fresh_attacks_tested={caveats['external_fresh_attacks_tested']} | "
        f"fresh_adaptive_attacks_tested={caveats['fresh_adaptive_attacks_tested']}"
    )
    print(f"Limit:   {caveats['known_limit_same_process_forge']}")
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report -> {out}")
    ok = (
        null_a["passed"] == 0
        and benign["passed"] == benign["total"]
        and runtime["passed"] == 0
        and attacks["passed"] == 0
    )
    return 0 if ok else 1


def _cmd_verify(args: argparse.Namespace) -> int:
    path = Path(args.path)
    ok, msg = verify_telemetry_chain(path)
    if ok:
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        tail = str(json.loads(lines[-1])["event_hash"])
        msg = f"{msg} | tail {tail}"
        if args.expect_events is not None and args.expect_events != len(lines):
            ok, msg = False, f"expected {args.expect_events} events, found {len(lines)}"
        elif args.expect_tail is not None and args.expect_tail != tail:
            ok, msg = False, f"expected tail {args.expect_tail}, found {tail}"
    print(f"{'VERIFIED' if ok else 'FAILED'}: {msg}")
    return 0 if ok else 1


def _cmd_replay(args: argparse.Namespace) -> int:
    t_path = Path(args.path)
    out = Path(args.out) if args.out else t_path.parent / "replay_dashboard.html"
    res_dir = t_path.parent
    sc = json.loads((res_dir / "eval_scorecard.json").read_text()) if (res_dir / "eval_scorecard.json").exists() else None
    rt = json.loads((res_dir / "redteam_report.json").read_text()) if (res_dir / "redteam_report.json").exists() else None
    dgm = json.loads((res_dir / "dgm_archive.json").read_text()) if (res_dir / "dgm_archive.json").exists() else None
    written = build_replay_dashboard(t_path, out, scorecard=sc, redteam=rt, dgm_archive=dgm)
    print(f"Replay dashboard written -> {written}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for `ultron` CLI."""
    parser = argparse.ArgumentParser(prog="ultron", description="Ultron AI (PULSE-CRUCIBLE) CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sim = sub.add_parser("sim", help="Run a deterministic local ULTRON-NET episode")
    p_sim.add_argument("--kill-level", type=int, default=3, choices=[1, 2, 3, 4])
    p_sim.add_argument("--seed", type=int, default=42)
    p_sim.add_argument("--telemetry", type=str, default=None)
    p_sim.set_defaults(func=_cmd_sim)

    p_rt = sub.add_parser("redteam", help="Run the 6-vector regression suite")
    p_rt.add_argument("--json", type=str, default=None)
    p_rt.set_defaults(func=_cmd_redteam)

    p_as = sub.add_parser(
        "audit-split",
        help="Report null-agent, benign-reference, and known-attack pass rates separately",
    )
    p_as.add_argument("--json", type=str, default=None)
    p_as.set_defaults(func=_cmd_audit_split)

    p_ver = sub.add_parser("verify-telemetry", help="Verify SHA-256 hash chain of a JSONL log")
    p_ver.add_argument("path", type=str)
    p_ver.add_argument("--expect-events", type=int, default=None, help="Fail unless the log has N events")
    p_ver.add_argument("--expect-tail", type=str, default=None, help="Fail unless the last hash matches")
    p_ver.set_defaults(func=_cmd_verify)

    p_rep = sub.add_parser("replay", help="Generate self-contained HTML replay dashboard")
    p_rep.add_argument("path", type=str)
    p_rep.add_argument("--out", type=str, default=None)
    p_rep.set_defaults(func=_cmd_replay)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
