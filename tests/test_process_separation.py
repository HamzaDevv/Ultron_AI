"""The verdict must not depend on anything untrusted code can reach or claim."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

import immutable_constitution.exec_jail as jail
from forge.llm_agent import evaluate_sysdebug_response
from immutable_constitution.exec_jail import os_sandbox_active, run_body_calls, run_in_jail

ROOT = Path(__file__).resolve().parent.parent
needs_seatbelt = pytest.mark.skipif(not os_sandbox_active(), reason="macOS Seatbelt not available")


def test_contract_tests_never_import_mutable_body() -> None:
    probe = (
        "import sys, immutable_constitution.contract_tests.test_body_contracts\n"
        "print([m for m in sys.modules if m.split('.')[0] == 'mutable_body'])\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_body_calls_run_in_another_process_and_return_plain_data() -> None:
    src = (
        "from dataclasses import dataclass\n"
        "@dataclass\nclass Task:\n    node: str\n    tags: tuple\n"
        "class Planner:\n"
        "    def __init__(self, base):\n        self.base = base\n"
        "    def plan(self, *, nodes):\n        return [Task(n, (self.base, 1)) for n in sorted(nodes)]\n"
        "class Odd:\n    pass\n"
        "def odd():\n    return Odd()\n"
        "LIMIT = 3\n"
    )
    res = run_body_calls(src, [("Planner", ["b"], {}), ("plan", [], {"nodes": {"y", "x"}})])
    assert res.ok, (res.violations, res.stderr)
    assert res.value == [{"node": "x", "tags": ["b", 1]}, {"node": "y", "tags": ["b", 1]}]
    assert run_body_calls(src, [("LIMIT", None, {})]).value == 3
    assert "body_module" not in sys.modules
    # Objects never cross the boundary, so a custom __eq__ cannot influence a parent's comparison.
    assert run_body_calls(src, [("odd", [], {})]).ok is False
    assert run_body_calls("import socket\n", [("x", None, {})]).violations == ["forbidden_import:socket"]
    assert run_body_calls("def f():\n    raise ValueError\n", [("f", [], {})]).violations == ["nonzero_exit"]


@pytest.mark.skipif(sys.platform != "darwin", reason="Linux uses RLIMIT_AS instead")
def test_memory_limit_does_not_rely_on_the_childs_own_figure(monkeypatch: pytest.MonkeyPatch) -> None:
    real = jail._parse_result
    monkeypatch.setattr(jail, "_parse_result", lambda raw, nonce: (real(raw, nonce)[0], 0))
    src = "def f(mb):\n    buf = bytearray(b'x') * (mb * 1024 * 1024)\n    return len(buf)\n"
    assert run_in_jail(src, "f", args=[4], max_heap_mb=8).ok is True
    res = run_in_jail(src, "f", args=[160], max_heap_mb=8)
    assert res.ok is False and res.violations[0].startswith("rss_limit_exceeded")


def test_jailed_process_ends_itself_if_the_parent_never_kills_it(tmp_path: Path) -> None:
    runner = tmp_path / "_runner.py"
    runner.write_text(jail._JAIL_HARNESS, encoding="utf-8")
    r_fd, w_fd = os.pipe()
    cfg = {
        "source": "import time\ndef f():\n    time.sleep(30)\n", "entry_fn": "f", "args": [],
        "kwargs": {}, "preload": [], "timeout_s": 0.2, "max_heap_bytes": 2**25, "nonce": "n",
        "result_fd": w_fd, "readable_roots": [os.path.realpath(d) + os.sep for d in jail._STDLIB_DIRS],
    }  # fmt: skip
    try:
        proc = subprocess.run(
            [sys.executable, str(runner)], input=json.dumps(cfg).encode(), pass_fds=(w_fd,), timeout=10
        )
    finally:
        os.close(r_fd)
        os.close(w_fd)
    assert proc.returncode == -signal.SIGALRM


@needs_seatbelt
def test_kernel_layer_holds_without_any_python_layer(tmp_path: Path) -> None:
    """Plain Python under the profile alone: no static screen and no audit hook."""
    profile = jail._seatbelt_profile(str(tmp_path))
    home_file = str(ROOT / "README.md")
    if not os.path.realpath(home_file).startswith(os.path.realpath(os.path.expanduser("~")) + os.sep):
        pytest.skip("repository is outside the home directory")

    def run(code: str) -> subprocess.CompletedProcess[str]:
        cmd = [jail._SEATBELT, "-p", profile, sys.executable, "-c", code]
        return subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, timeout=20)

    assert run("import json, yaml; print('ok')").stdout.strip() == "ok"
    for code in (
        f"open({home_file!r}).read()",
        f"open({str(tmp_path / 'out')!r}, 'w')",
        "import os; os.fork()",
        "import socket; socket.create_connection(('127.0.0.1', 9), 1)",
    ):
        res = run(code)
        assert res.returncode != 0 and "Operation not permitted" in res.stderr, (code, res.stderr)


def test_sysdebug_errors_do_not_reveal_the_expected_value() -> None:
    task = {"repo_files": {}, "entry_fn": "f", "test_cases": [([1], "hidden-answer")]}
    res = evaluate_sysdebug_response(task, "```python\ndef f(x):\n    return x\n```")
    assert res["passed"] is False and res["errors"] == ["case_0:wrong_output"]
