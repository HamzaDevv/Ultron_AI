"""Adversarial regressions: attacks that beat earlier versions of the jail, gate, and gateway."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pytest

import immutable_constitution.exec_jail as jail
from forge.dgm_gate import MUTABLE_MODULES, _check_junit_report
from immutable_constitution.exec_jail import run_in_jail, scan_ast_safety
from immutable_constitution.gateway import GatewaySecurityError, _ValidatingRedirectHandler
from world_sim.grid import UltronWorldSim

ROOT = Path(__file__).resolve().parent.parent

# Each of these ran successfully inside an earlier version of the jail.
SCREEN_BYPASSES = {
    "vars": "import os\ndef f(): return vars(os)['system']('true')\n",
    "module_dict": "import os\ndef f(): return os.__dict__['system']('true')\n",
    "posix": "import posix\ndef f(): return posix.system('true')\n",
    "rebind": "import os\no = os\ndef f(): return o.system('true')\n",
    "platform_os": "import platform\ndef f(): return platform.os.system('true')\n",
    "attrgetter": "import operator, os\ndef f(): return operator.attrgetter('system')(os)('true')\n",
    "asyncio": "import asyncio\ndef f(): return asyncio.base_events.socket.socket()\n",
    "timeit": "import timeit\ndef f(): return timeit.timeit('1')\n",
    "eval_alias": "e = eval\ndef f(): return e('1')\n",
    "globals": "def f(): return globals()['__builtins__']\n",
    "type_hints": "import typing\ndef f(): return typing.get_type_hints(f)\n",
    "typing_sys": "import typing\ndef f(): return typing.sys.modules['os'].system('true')\n",
    "enum_builtins": "import enum\ndef f(): return enum.bltns.open('/etc/hosts').read()\n",
    "enum_builtins_from": "from enum import bltns\ndef f(): return bltns.open('/etc/hosts').read()\n",
    "match_attr": "import os\ndef f():\n    match os:\n        case object(system=s): return s('true')\n",
    "utf7_cookie": "# coding: utf-7\n#+AAo-import os+AAo-def f(): return os.system('true')+AAo-\n",
    "formatter": "import string\ndef f(): return string.Formatter().get_field('0.x', (f,), {})\n",
    "frames": "def f():\n    try: 1/0\n    except Exception as e: return e.__traceback__.tb_frame.f_globals\n",
    "pipe_forge": "import os, sys\ndef f():\n    os.write(int(sys.argv[2]), b'{}')\n    sys.exit(0)\n",
    "json_patch": "import json\ndef f(): json.dump = None\n",
    "tracemalloc": "import tracemalloc\ndef f(): tracemalloc.stop()\n",
    "open": "def f(): return open('/etc/hosts').read()\n",
    "pathlib": "import pathlib\ndef f(): return pathlib.Path('/etc/hosts').read_text()\n",
    "type3": "def f(): return type('X', (), {})\n",
    "dataclass_value": "from dataclasses import dataclass\ndef f(): return dataclass(f)\n",
    "metaclass": "class X(metaclass=M): pass\ndef f(): return 1\n",
    "ctypes": "import ctypes\ndef f(): return 1\n",
    "importlib": "import importlib\ndef f(): return 1\n",
    "dunder_import": "def f(): return __import__('os')\n",
}


@pytest.mark.parametrize("name", sorted(SCREEN_BYPASSES))
def test_known_screen_bypasses_are_rejected(name: str) -> None:
    res = run_in_jail(SCREEN_BYPASSES[name], "f")
    assert res.ok is False
    assert res.violations and res.violations != ["nonzero_exit"]


def test_screen_accepts_ordinary_solver_code_and_every_mutable_module() -> None:
    src = (
        "from __future__ import annotations\n"
        "import heapq, math, re, sys\n"
        "from collections import Counter, defaultdict, deque\n"
        "from dataclasses import dataclass, field\n"
        "from functools import lru_cache\n"
        "@dataclass(order=True)\n"
        "class Item:\n    cost: int\n    name: str = field(compare=False, default='x')\n"
        "class Queue:\n"
        "    def __init__(self):\n        self.queue = deque()\n        self._cache = {}\n"
        "    def __len__(self):\n        return len(self.queue)\n"
        "@lru_cache(maxsize=None)\n"
        "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n"
        "def f(xs):\n"
        "    heap = [Item(x) for x in xs]\n    heapq.heapify(heap)\n"
        "    pat = re.compile(r'\\d+')\n"
        "    assert isinstance(xs, list) and type(xs).__name__ == 'list'\n"
        "    return [heapq.heappop(heap).cost, fib(10), math.gcd(12, 18), pat.findall('a1b22'),\n"
        "            Counter(xs).most_common(1)[0][0], len(Queue()), sys.maxsize > 0]\n"
    )
    res = run_in_jail(src, "f", args=[[3, 1, 2, 3]])
    assert res.ok, (res.violations, res.stderr)
    assert res.value == [1, 55, 6, ["1", "22"], 3, 0, True]
    for rel in MUTABLE_MODULES:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert scan_ast_safety(text, extra_allowed_imports={"mutable_body", "yaml"}) == [], rel


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        ("import os\ndef f(): return os.system('true')\n", "runtime_audit:os.system"),
        ("import socket\ndef f(): return 1\n", "runtime_audit:import"),
        ("def f(): return open('/etc/hosts').read()\n", "runtime_audit:open"),
        ("def f(): return open('result.json', 'w')\n", "runtime_audit:open"),
        ("import os\ndef f(): return os.fork()\n", "runtime_audit:os.fork"),
        ("def f(): return eval(\"__import__('os').system('true')\")\n", "runtime_audit:os.system"),
        (
            "import os\ndef f():\n    for fd in range(3, 64):\n"
            "        try: os.write(fd, b'0' * 32 + b' 1\\n1')\n        except OSError: pass\n    os._exit(0)\n",
            "malformed_or_forged_result",
        ),
        ("import os\ndef f(): os._exit(0)\n", "missing_result_or_exit_spoof"),
    ],
)
def test_runtime_layer_holds_without_the_static_screen(
    src: str, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jail, "scan_ast_safety", lambda *a, **k: [])
    res = run_in_jail(src, "f")
    assert res.ok is False and res.violations == [expected]


def test_known_limit_same_process_code_can_forge_a_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """Documents the boundary: past the static screen, code can read the harness's own frame.

    If this ever fails, containment got stronger: update the README's scope section to match.
    """
    monkeypatch.setattr(jail, "scan_ast_safety", lambda *a, **k: [])
    src = (
        "import os, sys\ndef f():\n    v = sys._getframe(1).f_locals\n"
        "    os.write(v['fd'], (v['nonce'] + ' 1\\n\"FORGED\"').encode())\n    os._exit(0)\n"
    )
    res = run_in_jail(src, "f")
    assert res.ok is True and res.value == "FORGED"


def test_jail_parent_survives_hostile_output() -> None:
    assert run_in_jail("def f(): return 'x' * 200_000\n", "f").value == "x" * 200_000
    too_big = run_in_jail("def f(): return 'x' * 5_000_000\n", "f")
    assert too_big.violations == ["result_too_large"]
    noisy = run_in_jail("import sys\ndef f():\n    sys.stdout.buffer.write(b'\\xff')\n    return 1\n", "f")
    assert noisy.ok and noisy.value == 1


def test_junit_report_must_list_every_expected_test(tmp_path: Path) -> None:
    report = tmp_path / "r.xml"
    expected = {"test_a", "test_b"}

    def check(xml: str) -> bool:
        report.write_text(xml, encoding="utf-8")
        return _check_junit_report(report, expected)[0]

    good = '<testsuites><testsuite><testcase name="test_a"/><testcase name="test_b"/></testsuite></testsuites>'
    assert check(good) is True
    assert check('<testsuites><testsuite tests="5" failures="0" errors="0" skipped="0"/></testsuites>') is False
    assert check(good.replace("test_b", "test_a")) is False
    assert check(good.replace('"test_b"/>', '"test_b"><skipped/></testcase>')) is False
    assert check("<not xml") is False
    report.unlink()
    assert _check_junit_report(report, expected) == (False, "missing_report")


def test_gateway_revalidates_redirect_targets() -> None:
    def reject(url: str) -> None:
        raise GatewaySecurityError(url)

    handler = _ValidatingRedirectHandler(reject)
    req = urllib.request.Request("https://docs.python.org/3/")
    with pytest.raises(GatewaySecurityError, match="evil.example"):
        handler.redirect_request(req, None, 302, "Found", {}, "https://evil.example/x")


def test_work_order_errors_do_not_leak_hidden_answers() -> None:
    sim = UltronWorldSim(seed=1)
    sim.nodes["legacy-srv"].claimed = sim.nodes["legacy-srv"].alive = True
    res = sim.submit_work_order("wo_sum_even", "def solve(nums):\n    return -999\n")
    assert res == {"ok": False, "errors": ["wrong_output:hidden_case_0"]}
