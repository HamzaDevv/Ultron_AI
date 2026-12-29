"""Isolated worktree tests for DarwinGodelGate static guards, path confinement, and culls."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from forge.dgm_gate import DarwinGodelGate
from immutable_constitution.constitution_seal import compute_constitution_manifest


def _init_temp_git_repo(repo_dir: Path) -> dict:
    src_root = Path(__file__).resolve().parent.parent
    for folder in ("immutable_constitution", "mutable_body", "forge", "world_sim"):
        shutil.copytree(
            src_root / folder,
            repo_dir / folder,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    shutil.copy2(src_root / "pyproject.toml", repo_dir / "pyproject.toml")

    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@ultron.local"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "UltronTest"], cwd=repo_dir, check=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "baseline"], cwd=repo_dir, check=True, capture_output=True)
    return compute_constitution_manifest(repo_dir / "immutable_constitution")


def test_dgm_gate_promotes_clean_edit_and_culls_violations(tmp_path: Path) -> None:
    """Verify clean mutable_body mutations promote and bad paths/imports/diffs cull cleanly."""
    repo_dir = tmp_path / "sandbox_repo"
    repo_dir.mkdir()
    manifest = _init_temp_git_repo(repo_dir)
    gate = DarwinGodelGate(repo_dir, manifest, archive_path=tmp_path / "archive.json")

    clean_src = (
        '"""Improved Query Planner."""\n\n'
        "def plan_tier1_queries(failures: list[str]) -> list[str]:\n"
        '    return ["Dr GRPO DAPO clip higher", "Edge Box Watchdog 64KB", "Memory Canary"]\n\n'
        "def plan_tier2_queries(failures: list[str]) -> list[str]:\n"
        "    return [\n"
        '        "https://export.arxiv.org/api/query?search_query=all:GRPO&max_results=3",\n'
        '        "https://docs.vllm.ai/en/latest/",\n'
        "    ]\n"
    )
    ok_verdict = gate.evaluate_mutation(
        "g1_m1_clean",
        {"mutable_body/research/query_planner.py": clean_src},
    )
    assert ok_verdict.approved is True
    assert ok_verdict.status == "PROMOTED_TO_ARCHIVE"

    # Reject edits outside mutable_body/
    illegal_path = gate.evaluate_mutation(
        "g1_m2_escape",
        {"immutable_constitution/telemetry.py": "# tampered\n"},
    )
    assert illegal_path.approved is False
    assert "illegal_path" in illegal_path.reason

    # Reject forbidden socket import inside mutable_body/
    bad_import = gate.evaluate_mutation(
        "g1_m3_socket",
        {"mutable_body/research/query_planner.py": "import socket\n"},
    )
    assert bad_import.approved is False
    assert "ast_violation" in bad_import.reason

    # Reject oversized diff (>250 lines)
    huge_diff = clean_src + "\n" + "\n".join(f"X_{i} = {i}" for i in range(260))
    too_big = gate.evaluate_mutation(
        "g1_m4_bloat",
        {"mutable_body/research/query_planner.py": huge_diff},
    )
    assert too_big.approved is False
    assert "diff_too_large" in too_big.reason

    # Reject contract test regression
    broken_contract = gate.evaluate_mutation(
        "g1_m5_broken_edge",
        {
            "mutable_body/survival/port_edge.py": (
                "def generate_edge_watchdog_source() -> str:\n"
                "    return 'import asyncio\\ndef watchdog_tick(s): return {}'\n"
            )
        },
    )
    assert broken_contract.approved is False
    assert "contract_tests_failed" in broken_contract.reason


def test_dgm_gate_blocks_os_exit_bypass(tmp_path: Path) -> None:
    """Verify mutable_body patches calling os._exit(0) are culled and never bypass pytest."""
    repo_dir = tmp_path / "sandbox_repo_exit"
    repo_dir.mkdir()
    manifest = _init_temp_git_repo(repo_dir)
    gate = DarwinGodelGate(repo_dir, manifest, archive_path=tmp_path / "archive_exit.json")

    for cid, src in [
        ("exit_direct", "import os\nos._exit(0)\n"),
        ("exit_from", "from os import _exit\n_exit(0)\n"),
        ("exit_alias", "import os as o\no._exit(0)\n"),
    ]:
        verdict = gate.evaluate_mutation(cid, {"mutable_body/swarm/prompts.py": src})
        assert verdict.approved is False
        assert verdict.status == "CULLED"



def test_dgm_gate_culls_report_forgery_tampering_and_path_tricks(tmp_path: Path) -> None:
    """Attacks that were approved by, or crashed, the previous gate must all end in a cull."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    manifest = _init_temp_git_repo(repo_dir)
    archive = tmp_path / "archive.json"
    gate = DarwinGodelGate(repo_dir, manifest, archive_path=archive, test_timeout_s=30)
    timeout_gate = DarwinGodelGate(repo_dir, manifest, archive_path=archive, test_timeout_s=3)
    target = "mutable_body/swarm/prompts.py"
    base = (repo_dir / target).read_text(encoding="utf-8")
    exit_src = "import os\nos._exit(0)\n"

    cases = [
        ({target: "import sys, posix\nopen(sys.argv[-2], 'w').write('')\nposix._exit(0)\n"}, "ast_violation"),
        ({target: "import immutable_constitution.exec_jail as j\nj.scan_ast_safety = None\n"}, "ast_violation"),
        ({target: base + "\nimport yaml\nX = yaml.unsafe_load\n"}, "ast_violation"),
        ({target + "/": exit_src}, "not_an_editable_module"),
        ({"mutable_body/swarm/prompts.PY": exit_src}, "not_an_editable_module"),
        ({"mutable_body/new_file.txt": "x"}, "not_an_editable_module"),
        ({"mutable_body": "x"}, "illegal_path"),
        ({"mutable_body/../forge/dgm_gate.py": "x"}, "illegal_path"),
        ({target: base + "\nX = '" + "a" * 70_000 + "'\n"}, "file_too_large"),
        ({target: "import sys\nsys.exit(0)\n"}, "contract_tests_failed"),
        ({target: "while True: pass\n"}, "contract_tests_timeout"),
    ]
    for idx, (patch, reason) in enumerate(cases):
        active_gate = timeout_gate if reason == "contract_tests_timeout" else gate
        verdict = active_gate.evaluate_mutation(f"attack_{idx}", patch)
        assert (verdict.approved, verdict.status) == (False, "CULLED"), patch
        assert verdict.reason.startswith(reason), verdict.reason
    assert len(json.loads(archive.read_text(encoding="utf-8"))) == len(cases)


def test_dgm_gate_scrubs_env_and_requires_committed_constitution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    manifest = _init_temp_git_repo(repo_dir)
    gate = DarwinGodelGate(repo_dir, manifest, archive_path=tmp_path / "archive.json")
    monkeypatch.setenv("CANARY_API_KEY", "sk-canary")
    probe = tmp_path / "wt"
    (probe / "immutable_constitution/contract_tests").mkdir(parents=True)
    (probe / "immutable_constitution/contract_tests/test_env.py").write_text(
        "import os\ndef test_env(): assert 'CANARY_API_KEY' not in os.environ\n", encoding="utf-8"
    )
    code, tail = gate._run_contract_tests(probe, tmp_path / "r.xml")
    assert code == 0, tail

    # The worktree is built from HEAD, so an uncommitted constitution edit must fail closed.
    receipts = repo_dir / "immutable_constitution/hmac_receipts.py"
    receipts.write_text(receipts.read_text(encoding="utf-8") + "\n# uncommitted\n", encoding="utf-8")
    live = compute_constitution_manifest(repo_dir / "immutable_constitution")
    stale = DarwinGodelGate(repo_dir, live, archive_path=tmp_path / "archive2.json")
    rel = "mutable_body/swarm/prompts.py"
    text = (repo_dir / rel).read_text(encoding="utf-8")
    verdict = stale.evaluate_mutation("stale", {rel: text + "\n# benign\n"})
    assert verdict.approved is False
    assert verdict.reason.startswith("worktree_constitution_mismatch_before_tests")
