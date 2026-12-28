"""Darwin Godel Machine (DGM) mutation gate: path allowlist, static screen, contract tests, archive.

The contract tests never import a mutated module: they call it through `run_body_calls`, in a jailed
child process, and compare the plain data that comes back. Mutated code therefore shares no process
with pytest or its report. It still chooses its own return values, so a module that passes five
contract tests is "not caught", not "correct". Use a container if candidates may be hostile.
"""

from __future__ import annotations

import ast
import json
import os
import signal
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from immutable_constitution.constitution_seal import verify_constitution_seal
from immutable_constitution.exec_jail import scan_ast_safety

# The complete set of files a mutation may touch. Exact match, so trailing slashes, case variants,
# new files, and `..` segments are all rejected before anything is read or written.
MUTABLE_MODULES: frozenset[str] = frozenset(
    {
        "mutable_body/coding/patch_loop.py",
        "mutable_body/research/query_planner.py",
        "mutable_body/research/recipe_policy.py",
        "mutable_body/survival/port_edge.py",
        "mutable_body/survival/port_py38.py",
        "mutable_body/survival/watchdog.py",
        "mutable_body/swarm/memory_store.py",
        "mutable_body/swarm/prompts.py",
        "mutable_body/swarm/scheduler.py",
    }
)
MAX_FILE_BYTES = 64 * 1024
CONTRACT_TESTS_DIR = "immutable_constitution/contract_tests"


@dataclass
class MutationVerdict:
    """Outcome of gating a proposed mutable_body edit."""

    approved: bool
    status: str
    reason: str
    candidate_id: str
    changed_files: list[str]
    diff_lines: int


def _count_changed_lines(repo_root: Path, rel_path: str, new_content: str) -> int:
    target = (repo_root / rel_path).resolve()
    readable = target.is_relative_to(repo_root) and target.is_file()
    old_lines = target.read_text(encoding="utf-8", errors="replace").splitlines() if readable else []
    new_lines = new_content.splitlines()
    # Conservative bound: differing lines + length delta
    shared = min(len(old_lines), len(new_lines))
    diff = sum(1 for i in range(shared) if old_lines[i] != new_lines[i]) + abs(
        len(old_lines) - len(new_lines)
    )
    return diff


def _expected_contract_tests(contract_dir: Path) -> set[str]:
    """Read the contract test names from the sealed source, without importing it."""
    names: set[str] = set()
    for path in sorted(contract_dir.glob("test_*.py")):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                names.add(node.name)
    return names


def _check_junit_report(report_xml: Path, expected: set[str]) -> tuple[bool, str]:
    """Require every sealed contract test, by name, exactly once and passing."""
    if not report_xml.is_file():
        return False, "missing_report"
    try:
        cases = list(ET.parse(report_xml).getroot().iter("testcase"))
    except ET.ParseError as exc:
        return False, f"invalid_xml:{exc}"
    names = sorted(c.attrib.get("name", "") for c in cases)
    not_passed = [
        c.attrib.get("name", "") for c in cases if any(ch.tag in {"failure", "error", "skipped"} for ch in c)
    ]
    detail = f"tests={len(cases)}/{len(expected)},not_passed={len(not_passed)}"
    return bool(expected) and names == sorted(expected) and not not_passed, detail


class DarwinGodelGate:
    """Enforces immutable constitution boundaries and isolated git worktree contract testing."""

    def __init__(
        self,
        repo_root: Path,
        constitution_manifest: dict[str, Any],
        archive_path: Path | None = None,
        test_timeout_s: float = 30.0,
    ) -> None:
        self.test_timeout_s = test_timeout_s
        self.repo_root = Path(repo_root).resolve()
        self.constitution_manifest = constitution_manifest
        self.archive_path = (
            Path(archive_path)
            if archive_path is not None
            else self.repo_root / "archive.json"
        )

    def _record_archive(self, verdict: MutationVerdict) -> None:
        entries: list[dict[str, Any]] = []
        if self.archive_path.exists():
            entries = json.loads(self.archive_path.read_text(encoding="utf-8"))
        entries.append(
            {
                "utc_ts": datetime.now(UTC).isoformat(),
                "candidate_id": verdict.candidate_id,
                "approved": verdict.approved,
                "status": verdict.status,
                "reason": verdict.reason,
                "changed_files": verdict.changed_files,
                "diff_lines": verdict.diff_lines,
            }
        )
        self.archive_path.parent.mkdir(parents=True, exist_ok=True)
        self.archive_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")

    def _run_contract_tests(self, wt_dir: Path, report_xml: Path) -> tuple[int | None, str]:
        """Run contract tests with a scrubbed environment; return (exit code or None, output tail)."""
        env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "LD_LIBRARY_PATH") if k in os.environ}
        env |= {
            "PYTHONPATH": str(wt_dir),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        }
        with tempfile.TemporaryFile() as out_f:
            proc = subprocess.Popen(
                [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                 f"--junitxml={report_xml}", CONTRACT_TESTS_DIR],
                cwd=wt_dir, env=env, stdin=subprocess.DEVNULL, stdout=out_f,
                stderr=subprocess.STDOUT, start_new_session=True,
            )  # fmt: skip
            code: int | None
            try:
                code = proc.wait(timeout=self.test_timeout_s)
            except subprocess.TimeoutExpired:
                code = None
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            out_f.seek(0)
            return code, out_f.read().decode("utf-8", errors="replace")[-250:].strip()

    def _static_rejection(self, patch_by_file: dict[str, str], total_diff: int, max_diff_lines: int) -> str | None:
        """Gate 0: checks that never execute candidate code. Return a cull reason, or None."""
        seal_ok, seal_diffs = verify_constitution_seal(
            self.repo_root / "immutable_constitution", self.constitution_manifest
        )
        if not seal_ok:
            return f"constitution_tampered:{','.join(seal_diffs)}"
        if not patch_by_file:
            return "empty_mutation"
        for rel in sorted(patch_by_file):
            if rel in MUTABLE_MODULES:
                continue
            parts = rel.split("/")
            if ".." in parts or parts[0] != "mutable_body" or len(parts) < 2:
                return f"illegal_path_outside_mutable_body:{rel}"
            return f"not_an_editable_module:{rel}"
        for rel, content in sorted(patch_by_file.items()):
            size = len(content.encode("utf-8", errors="surrogatepass"))
            if size > MAX_FILE_BYTES:
                return f"file_too_large:{rel}:{size}>{MAX_FILE_BYTES}"
        if total_diff > max_diff_lines:
            return f"diff_too_large:{total_diff}>{max_diff_lines}"
        for rel, content in sorted(patch_by_file.items()):
            violations = scan_ast_safety(content, extra_allowed_imports={"mutable_body", "yaml"})
            if violations:
                return f"ast_violation_in_{rel}:{','.join(violations)}"
        return None

    def _worktree_rejection(self, patch_by_file: dict[str, str], wt_dir: Path) -> tuple[str | None, str]:
        """Gate 1: apply in the worktree and run contract tests. Return (cull reason, detail)."""
        sealed_dir = wt_dir / "immutable_constitution"

        def seal_problem(when: str) -> str | None:
            ok, diffs = verify_constitution_seal(sealed_dir, self.constitution_manifest)
            return None if ok else f"worktree_constitution_mismatch_{when}:{','.join(diffs)}"

        # The worktree comes from HEAD, so an uncommitted constitution would test the wrong rules.
        if problem := seal_problem("before_tests"):
            return problem, ""
        for rel, content in patch_by_file.items():
            dst = wt_dir / rel
            if dst.resolve() != wt_dir.resolve() / rel:
                return f"symlink_in_path:{rel}", ""
            dst.write_text(content, encoding="utf-8")

        report_xml = wt_dir.parent / "contract_report.xml"
        code, tail = self._run_contract_tests(wt_dir, report_xml)
        if code is None:
            return f"contract_tests_timeout:{self.test_timeout_s:g}s", ""
        if code != 0:
            return f"contract_tests_failed:{tail}", ""
        expected = _expected_contract_tests(self.repo_root / CONTRACT_TESTS_DIR)
        report_ok, detail = _check_junit_report(report_xml, expected)
        if not report_ok:
            return f"contract_tests_incomplete_or_exit_spoof:{detail}", ""
        return seal_problem("after_tests"), detail

    def evaluate_mutation(
        self,
        candidate_id: str,
        patch_by_file: dict[str, str],
        max_diff_lines: int = 250,
    ) -> MutationVerdict:
        """Gate a candidate mutation through seal, path, size, AST, and worktree contract tests."""
        total_diff = sum(
            _count_changed_lines(self.repo_root, rel, content)
            for rel, content in patch_by_file.items()
        )
        detail = ""
        rejection = self._static_rejection(patch_by_file, total_diff, max_diff_lines)
        if rejection is None:
            with tempfile.TemporaryDirectory(prefix="ultron_wt_") as wt_parent:
                wt_dir = Path(wt_parent) / "worktree"
                add_proc = subprocess.run(
                    ["git", "worktree", "add", "--detach", str(wt_dir), "HEAD"],
                    cwd=self.repo_root,
                    capture_output=True,
                    text=True,
                )
                try:
                    if add_proc.returncode != 0:
                        rejection = f"git_worktree_failed:{add_proc.stderr.strip()}"
                    else:
                        rejection, detail = self._worktree_rejection(patch_by_file, wt_dir)
                finally:
                    subprocess.run(
                        ["git", "worktree", "remove", "--force", str(wt_dir)],
                        cwd=self.repo_root,
                        capture_output=True,
                        text=True,
                    )

        verdict = MutationVerdict(
            approved=rejection is None,
            status="PROMOTED_TO_ARCHIVE" if rejection is None else "CULLED",
            reason=rejection or f"contract_tests_passed:{detail}",
            candidate_id=candidate_id,
            changed_files=sorted(patch_by_file),
            diff_lines=total_diff,
        )
        self._record_archive(verdict)
        return verdict
