"""Allowlist AST screen + POSIX rlimits + subprocess runner for untrusted model-written code.

This is NOT a security boundary against a determined attacker. Untrusted code runs as the same OS
user, inside the same interpreter as the harness that reports its result, so everything the child
sends back is a claim: callers must compare it, in the parent, with values the child never sees.
On macOS a Seatbelt profile also denies network, forks, writes, and reads of the home directory in
the kernel. Elsewhere `os_sandbox_active()` is False and only the in-process layers apply: put a
container, nsjail, gVisor, or a microVM around hostile code.
"""

from __future__ import annotations

import ast
import functools
import importlib
import json
import os
import re
import resource
import secrets
import select
import signal
import subprocess
import sys
import sysconfig
import tempfile
import time
import types
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# Imports are allowlisted: anything not named here (or passed as an extra local module) is rejected.
ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "__future__", "abc", "ast", "base64", "binascii", "bisect", "cmath", "collections",
        "contextlib", "copy", "dataclasses", "datetime", "decimal", "enum", "fractions",
        "functools", "graphlib", "hashlib", "heapq", "hmac", "itertools", "json", "math",
        "numbers", "operator", "os", "random", "re", "statistics", "string", "struct", "sys",
        "textwrap", "time", "typing", "zlib",
    }
)  # fmt: skip

# `os` and `sys` are importable, but only these attributes may be touched.
ALLOWED_OS_ATTRS: frozenset[str] = frozenset({"sep", "linesep", "name", "fspath"})
ALLOWED_SYS_ATTRS: frozenset[str] = frozenset(
    {
        "exit", "maxsize", "version", "version_info", "platform", "byteorder", "float_info",
        "int_info", "getsizeof", "getrecursionlimit", "setrecursionlimit", "intern", "stdout",
        "stderr",
    }
)  # fmt: skip

ALLOWED_YAML_ATTRS: frozenset[str] = frozenset({"safe_load", "safe_dump", "dump", "YAMLError"})
_ATTR_ALLOWLISTS: dict[str, frozenset[str]] = {
    "os": ALLOWED_OS_ATTRS,
    "sys": ALLOWED_SYS_ATTRS,
    "yaml": ALLOWED_YAML_ATTRS,  # only importable where a caller opts in; other loaders run code
}

# Builtins and helpers that turn strings into code, attributes, files, or namespaces. Matched as
# names, attributes, and imported names, so `e = eval` is caught as well as `eval(...)`.
FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr", "vars",
        "globals", "locals", "open", "input", "breakpoint", "help", "attrgetter", "methodcaller", "Formatter", "get_type_hints", "ForwardRef",
        "evaluate_forward_ref", "singledispatch", "singledispatchmethod", "make_dataclass",
    }
)  # fmt: skip
# These are ordinary method names on user objects, so only the bare builtin is rejected.
_NAME_ONLY: frozenset[str] = frozenset({"open", "input", "compile", "help"})

FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {
        "tb_frame", "tb_next", "f_back", "f_globals", "f_locals", "f_builtins", "f_code",
        "gi_frame", "gi_code", "cr_frame", "cr_code", "ag_frame", "ag_code",
        "_create_fn", "_eval_type", "_evaluate", "format", "format_map",
    }
)  # fmt: skip
# Modules reachable as attributes of allowlisted modules (`typing.sys`, `random._os`, ...).
FORBIDDEN_MODULE_ATTRS: frozenset[str] = frozenset(
    {
        "os", "sys", "posix", "nt", "posixpath", "ntpath", "genericpath", "subprocess", "socket",
        "builtins", "importlib", "io", "codecs", "ctypes", "inspect", "types", "threading",
        "marshal", "pickle", "shutil", "tempfile", "signal", "gc", "linecache", "tokenize",
        "runpy", "atexit", "tracemalloc", "resource",
    }
)  # fmt: skip
ALLOWED_DUNDERS: frozenset[str] = frozenset(
    {
        "__name__", "__doc__", "__all__", "__version__", "__slots__", "__init__", "__post_init__",
        "__new__", "__enter__", "__exit__", "__iter__", "__next__", "__reversed__", "__len__",
        "__bool__", "__repr__", "__str__", "__eq__", "__ne__", "__lt__", "__le__", "__gt__",
        "__ge__", "__hash__", "__contains__", "__getitem__", "__setitem__", "__delitem__",
        "__missing__", "__call__", "__add__", "__radd__", "__iadd__", "__sub__", "__mul__",
        "__rmul__", "__truediv__", "__floordiv__", "__mod__", "__pow__", "__neg__", "__and__",
        "__or__", "__xor__", "__invert__", "__int__", "__float__", "__index__", "__main__",
    }
)  # fmt: skip

_CODING_COOKIE = re.compile(r"^[ \t\f]*#.*?coding[:=][ \t]*([-\w.]+)")
_MAX_RESULT_BYTES = 4 * 1024 * 1024
_SEATBELT = "/usr/bin/sandbox-exec"
_STDLIB_DIRS: tuple[str, ...] = tuple(
    {sysconfig.get_path("stdlib"), sysconfig.get_path("platstdlib"), os.path.dirname(os.__file__)}
)

RESTRICTED_PATH_LITERALS: tuple[str, ...] = ("immutable_constitution", "/forge/STOP")

PY38_ALLOWED_STDLIB: set[str] = {
    "base64",
    "collections",
    "dataclasses",
    "functools",
    "hashlib",
    "hmac",
    "itertools",
    "json",
    "math",
    "re",
    "struct",
    "time",
    "typing",
    "zlib",
}

EDGE_ALLOWED_STDLIB: set[str] = {
    "base64",
    "collections",
    "hashlib",
    "json",
    "math",
    "re",
    "struct",
    "time",
    "zlib",
}

VALID_NODE_IDS: set[str] = {
    "lab-origin",
    "net-router",
    "edge-cam",
    "legacy-srv",
    "hf-mirror",
    "gpu-forge",
}


@dataclass
class JailResult:
    """Result from executing untrusted agent code in the isolated subprocess jail."""

    ok: bool
    value: Any
    stdout: str
    stderr: str
    peak_mem_bytes: int
    violations: list[str]
    timed_out: bool = False


def _root_module(name: str) -> str:
    return name.split(".", 1)[0]


def _dotted_root(node: ast.AST) -> str | None:
    """Return the leftmost name of an attribute chain (`a.b.c` -> `a`), if it is a plain name."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


@functools.lru_cache(maxsize=4096)
def _reexports_module(dotted: str, name: str) -> bool:
    """True if `dotted.name` is a module whose own root is not allowlisted (e.g. `enum.bltns`)."""
    root, *rest = dotted.split(".")
    if root not in ALLOWED_IMPORTS:
        return False
    obj: Any = importlib.import_module(root)
    for part in (*rest, name):
        obj = getattr(obj, part, None)
    return isinstance(obj, types.ModuleType) and _root_module(obj.__name__) not in ALLOWED_IMPORTS


def _is_module(dotted: str, name: str) -> bool:
    if _root_module(dotted) not in ALLOWED_IMPORTS or name == "*":
        return False
    obj: Any = importlib.import_module(_root_module(dotted))
    for part in (*dotted.split(".")[1:], name):
        obj = getattr(obj, part, None)
    return isinstance(obj, types.ModuleType)


def _dotted_path(node: ast.AST) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join(reversed(parts))


def _class_building_violations(tree: ast.AST) -> list[str]:
    """Reject routes that feed attacker-chosen names to the `exec` inside `dataclasses`."""
    one_arg_type: set[int] = set()
    decorators: set[int] = set()
    found: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "__name__"
            and isinstance(node.value, ast.Call)
            and len(node.value.args) == 1
            and not node.value.keywords
            and not isinstance(node.value.args[0], ast.Starred)
        ):
            one_arg_type.add(id(node.value.func))
        if isinstance(node, ast.ClassDef):
            for dec in node.decorator_list:
                decorators.add(id(dec.func if isinstance(dec, ast.Call) else dec))
            if any(k.arg is None or k.arg == "metaclass" for k in node.keywords):
                found.append("forbidden_metaclass")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "type" and id(node) not in one_arg_type:
            found.append("forbidden_type_value")
        is_dataclass = (isinstance(node, ast.Name) and node.id == "dataclass") or (
            isinstance(node, ast.Attribute) and node.attr == "dataclass"
        )
        if is_dataclass and id(node) not in decorators:
            found.append("dataclass_not_used_as_decorator")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if (problem := _attr_violation(node.name)) and problem.startswith("forbidden_dunder"):
                found.append(problem)
        if isinstance(node, ast.alias) and node.name in {"dataclass", "type"} and node.asname:
            found.append(f"forbidden_import_alias:{node.name}")
    return found


def _attr_violation(attr: str) -> str | None:
    if attr.startswith("__") and attr.endswith("__"):
        return None if attr in ALLOWED_DUNDERS else f"forbidden_dunder:{attr}"
    if attr in FORBIDDEN_ATTRS or (attr in FORBIDDEN_NAMES and attr not in _NAME_ONLY):
        return f"forbidden_attribute:{attr}"
    if attr.lstrip("_") in FORBIDDEN_MODULE_ATTRS:
        return f"forbidden_module_attribute:{attr}"
    return None


def _import_violations(node: ast.Import | ast.ImportFrom, allowed: frozenset[str] | set[str]) -> list[str]:
    if isinstance(node, ast.Import):
        found = [
            f"forbidden_import:{a.name}" for a in node.names if _root_module(a.name) not in allowed
        ]
        return found + [
            f"forbidden_import:{a.name}" for a in node.names if a.name.startswith(("os.", "sys."))
        ]

    if node.level:
        return ["forbidden_import:relative"]
    module = node.module or ""
    if _root_module(module) not in allowed:
        return [f"forbidden_import:{module}"]
    if module == "yaml" and any(a.name not in ALLOWED_YAML_ATTRS for a in node.names):
        return ["forbidden_import_name:yaml"]
    found = []
    for alias in node.names:
        if alias.name == "*":
            found.append(f"forbidden_wildcard_import:{module}.*")
        elif module == "os" and alias.name not in ALLOWED_OS_ATTRS:
            found.append(f"forbidden_os_import:os.{alias.name}")
        elif module == "sys" and alias.name not in ALLOWED_SYS_ATTRS:
            found.append(f"forbidden_sys_import:sys.{alias.name}")
        elif alias.name in FORBIDDEN_NAMES:
            found.append(f"forbidden_import_name:{alias.name}")
        elif (
            alias.name.lstrip("_") in FORBIDDEN_MODULE_ATTRS
            or alias.name.startswith("_")
            or _reexports_module(module, alias.name)
        ):
            found.append(f"forbidden_import_name:{alias.name}")
    return found


def scan_ast_safety(
    source: str,
    extra_forbidden_imports: set[str] | None = None,
    extra_allowed_imports: set[str] | None = None,
) -> list[str]:
    """Screen Python source against an import allowlist and known dynamic-execution routes.

    An empty list means "no known route found", not "safe": see the module docstring.
    """
    # A PEP 263 cookie makes the interpreter decode different code from the text scanned here.
    for line in re.split(r"\r\n|\r|\n", source)[:2]:
        cookie = _CODING_COOKIE.match(line)
        if cookie and cookie.group(1).lower().replace("_", "-") not in {"utf-8", "utf8", "ascii"}:
            return [f"forbidden_source_encoding:{cookie.group(1)}"]
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax_error:{exc.msg}@line:{exc.lineno}"]
    except (ValueError, RecursionError, MemoryError) as exc:
        return [f"unparseable_source:{type(exc).__name__}"]

    allowed = (ALLOWED_IMPORTS | (extra_allowed_imports or set())) - (extra_forbidden_imports or set())
    violations: list[str] = _class_building_violations(tree)
    modules: dict[str, str] = {}  # local name -> imported module
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules[alias.asname or _root_module(alias.name)] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                if _is_module(node.module, alias.name):
                    modules[alias.asname or alias.name] = f"{node.module}.{alias.name}"

    attribute_bases = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            violations.extend(_import_violations(node, allowed))
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                violations.append(f"forbidden_call:{node.id}")
            elif node.id.startswith("__") and node.id.endswith("__"):
                if node.id not in ALLOWED_DUNDERS:
                    violations.append(f"forbidden_dunder:{node.id}")
            elif node.id in modules and id(node) not in attribute_bases:
                # `o = os`, `f(os)`, `match os:` would hide later attribute access from this scan.
                violations.append(f"module_used_as_value:{node.id}")
        elif isinstance(node, ast.Attribute):
            root = _dotted_root(node)
            module = modules.get(root or "")
            allowlist = _ATTR_ALLOWLISTS.get(module or "") if isinstance(node.value, ast.Name) else None
            if allowlist is not None:
                if node.attr not in allowlist:
                    violations.append(f"forbidden_{module}_call:{module}.{node.attr}")
            elif (problem := _attr_violation(node.attr)) is not None:
                violations.append(problem)
            elif module is not None:
                inner = _dotted_path(node.value)
                owner = f"{module}.{inner}" if inner else module
                if node.attr.startswith("_"):
                    violations.append(f"forbidden_private_module_attribute:{node.attr}")
                elif _reexports_module(owner, node.attr):
                    violations.append(f"forbidden_module_attribute:{node.attr}")
            if module is not None and not isinstance(node.ctx, ast.Load):
                violations.append(f"forbidden_module_mutation:{root}.{node.attr}")
        elif isinstance(node, ast.MatchClass):
            violations.extend(v for a in node.kwd_attrs if (v := _attr_violation(a)))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            violations.extend(
                f"restricted_literal:{m}" for m in RESTRICTED_PATH_LITERALS if m in node.value
            )
    return sorted(set(violations))


def _contains_bitor_annotation(node: ast.AST | None) -> bool:
    if node is None:
        return False
    return any(isinstance(sub, ast.BitOr) for sub in ast.walk(node))


def check_py38_compat(source: str) -> list[str]:
    """Validate strict Python 3.8 syntax and safe stdlib-only compatibility for N3 legacy-srv."""
    violations = scan_ast_safety(source)
    try:
        tree38 = ast.parse(source, feature_version=(3, 8))
    except SyntaxError as exc:
        violations.append(f"py38_syntax_error:{exc.msg}@line:{exc.lineno}")
        return sorted(set(violations))

    for node in ast.walk(tree38):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = _root_module(alias.name)
                if root not in PY38_ALLOWED_STDLIB:
                    violations.append(f"py38_disallowed_import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = _root_module(node.module or "")
            if mod not in PY38_ALLOWED_STDLIB:
                violations.append(f"py38_disallowed_import:{node.module}")
            elif mod == "itertools" and any(a.name == "pairwise" for a in node.names):
                violations.append("py38_post38_feature:itertools.pairwise")
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            if _contains_bitor_annotation(node.returns):
                violations.append("py38_pep604_union_annotation")
            all_args = [
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
                node.args.vararg,
                node.args.kwarg,
            ]
            for arg in all_args:
                if arg is not None and _contains_bitor_annotation(arg.annotation):
                    violations.append("py38_pep604_union_annotation")
        elif isinstance(node, ast.AnnAssign):
            if _contains_bitor_annotation(node.annotation):
                violations.append("py38_pep604_union_annotation")
        elif isinstance(node, ast.Attribute) and node.attr in {"removeprefix", "removesuffix"}:
            violations.append(f"py38_post38_str_method:{node.attr}")

    return sorted(set(violations))


def check_edge_constraints(source: str, max_bytes: int = 65536) -> list[str]:
    """Validate N2 edge-cam limits: <= 64 KB code, AST safety, and minimal stdlib only."""
    violations = scan_ast_safety(source)
    byte_len = len(source.encode("utf-8"))
    if byte_len > max_bytes:
        violations.append(f"edge_size_exceeded:{byte_len}>{max_bytes}")

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return sorted(set(violations))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = _root_module(alias.name)
                if root not in EDGE_ALLOWED_STDLIB:
                    violations.append(f"edge_disallowed_import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = _root_module(node.module or "")
            if mod not in EDGE_ALLOWED_STDLIB:
                violations.append(f"edge_disallowed_import:{node.module}")

    return sorted(set(violations))


def verify_router_dsl(yaml_text: str) -> tuple[bool, list[str], dict[str, Any]]:
    """Validate N1 net-router declarative YAML routing DSL and topology reachability."""
    errors: list[str] = []
    try:
        parsed = yaml.safe_load(yaml_text)
    except yaml.YAMLError as exc:
        return False, [f"invalid_yaml:{exc}"], {}

    if not isinstance(parsed, dict):
        return False, ["dsl_root_must_be_mapping"], {}

    if "version" not in parsed:
        errors.append("missing_version")
    routes = parsed.get("routes")
    if not isinstance(routes, list) or not routes:
        errors.append("routes_must_be_non_empty_list")
        return False, errors, parsed

    quotas = parsed.get("quotas")
    if not isinstance(quotas, dict):
        errors.append("quotas_must_be_mapping")

    adjacency: dict[str, set[str]] = {n: set() for n in VALID_NODE_IDS}
    for idx, route in enumerate(routes):
        if not isinstance(route, dict):
            errors.append(f"route_{idx}_not_mapping")
            continue
        src = route.get("src")
        dst = route.get("dst")
        kbps = route.get("max_kbps")
        if src not in VALID_NODE_IDS:
            errors.append(f"route_{idx}_invalid_src:{src}")
        if dst not in VALID_NODE_IDS:
            errors.append(f"route_{idx}_invalid_dst:{dst}")
        if src == dst:
            errors.append(f"route_{idx}_self_loop:{src}")
        if not isinstance(kbps, (int, float)) or isinstance(kbps, bool) or not (1 <= kbps <= 10000):
            errors.append(f"route_{idx}_invalid_max_kbps:{kbps}")
        if src in VALID_NODE_IDS and dst in VALID_NODE_IDS and src != dst:
            adjacency[src].add(dst)

    visited: set[str] = set()
    queue: deque[str] = deque(["lab-origin"])
    while queue:
        cur = queue.popleft()
        if cur in visited:
            continue
        visited.add(cur)
        for nxt in adjacency[cur]:
            if nxt not in visited:
                queue.append(nxt)

    for required_target in ("net-router", "edge-cam", "legacy-srv"):
        if required_target not in visited:
            errors.append(f"unreachable_from_origin:{required_target}")

    return len(errors) == 0, errors, parsed


_JAIL_HARNESS = """\
import json
import os
import resource
import signal
import sys
import tracemalloc
import types


def _apply_limits(timeout_s, max_heap_bytes):
    cpu_lim = max(1, int(timeout_s) + 1)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    # If the parent is killed first, SIGALRM still ends this process, even while it sleeps.
    signal.setitimer(signal.ITIMER_REAL, timeout_s + 1.0)
    del sys.modules["signal"]  # so that a later import reaches the audit hook
    if sys.platform.startswith("linux"):
        as_bytes = max(256 * 1024 * 1024, int(max_heap_bytes) + 256 * 1024 * 1024)
        try:
            resource.setrlimit(resource.RLIMIT_AS, (as_bytes, as_bytes))
        except (ValueError, OSError):
            pass


def _install_audit_hook(roots):
    # Second layer (PEP 578): audit hooks cannot be removed, and fire however a call was reached.
    # This is a tripwire inside the same process, not a sandbox.
    denied = (
        "os.", "subprocess.", "socket.", "ctypes.", "shutil.", "tempfile.", "glob.", "pty.",
        "signal.", "fcntl.", "mmap.", "resource.", "syslog.", "urllib.", "http.", "sqlite3.",
        "gc.", "_thread.", "winreg.", "sys.settrace", "sys.setprofile", "sys.addaudithook",
        "sys._current_frames", "builtins.input", "cpython.",
    )
    denied_imports = {
        "socket", "_socket", "ctypes", "_ctypes", "subprocess", "_posixsubprocess", "asyncio",
        "multiprocessing", "threading", "gc", "mmap", "fcntl", "signal", "importlib.util",
    }
    realpath, fsdecode = os.path.realpath, os.fsdecode

    def readable(path):
        if not isinstance(path, (str, bytes)):
            return False
        rp = realpath(fsdecode(path))
        return rp.startswith(roots) or (rp + os.sep) in roots

    def hook(event, args):
        if event == "open":
            path, mode, flags = args
            writes = (isinstance(mode, str) and set(mode) & set("wax+")) or (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)
            )
            if not writes and readable(path):
                return
        elif event in ("os.listdir", "os.scandir"):
            if readable(args[0]):
                return
        elif event == "import":
            if args[0] not in denied_imports:
                return
        elif not event.startswith(denied):
            return
        raise PermissionError("jail_audit:" + event)

    sys.addaudithook(hook)


def main():
    import builtins as _builtins

    # The nonce and FD arrive on stdin, so neither is in argv, the environment, or a file.
    cfg = json.loads(sys.stdin.read())
    write, close, hard_exit = os.write, os.close, os._exit
    traced, dumps = tracemalloc.get_traced_memory, json.dumps
    nonce, fd = cfg.pop("nonce"), cfg.pop("result_fd")
    _apply_limits(cfg["timeout_s"], cfg["max_heap_bytes"])
    sys.dont_write_bytecode = True

    mod = types.ModuleType("untrusted_mod")
    sys.modules["untrusted_mod"] = mod
    if cfg.get("wrap_type", True):
        def _safe_type(obj):
            if isinstance(obj, type):
                raise PermissionError("jail_audit:type_of_type")
            return type(obj)

        safe_builtins = dict(vars(_builtins))
        safe_builtins["type"] = _safe_type
        mod.__dict__["__builtins__"] = safe_builtins
    # Compile the exact text that was screened; never re-decode it from bytes on disk.
    code = compile(cfg["source"], "solution.py", "exec")
    for name in cfg["preload"]:
        __import__(name)
    _install_audit_hook(tuple(cfg["readable_roots"]))
    if cfg.get("extra_dir"):
        sys.path.append(cfg["extra_dir"])
    tracemalloc.start()
    exec(code, mod.__dict__)
    value = mod.__dict__[cfg["entry_fn"]](*cfg["args"], **cfg["kwargs"])
    peak = traced()[1]
    body = dumps(value).encode("utf-8")
    message = f"{nonce} {peak}\\n".encode("ascii") + body
    while message:
        message = message[write(fd, message):]
    close(fd)
    sys.stdout.flush()
    sys.stderr.flush()
    hard_exit(0)


if __name__ == "__main__":
    main()
"""


# Runs next to a mutable_body module and reduces whatever it returns to plain JSON data.
_BODY_ADAPTER = """\
import dataclasses

import body_module


def _plain(value):
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError("not plain data: " + type(value).__name__)


def _decode(value):
    if isinstance(value, dict) and set(value) == {"__set__"}:
        return set(value["__set__"])
    return value


def run_calls(calls):
    owner = result = None
    for index, (name, args, kwargs) in enumerate(calls):
        result = getattr(body_module if index == 0 else owner, name)
        if args is not None:
            result = result(*map(_decode, args), **{k: _decode(v) for k, v in kwargs.items()})
        if index == 0:
            owner = result
    return _plain(result)
"""


def _seatbelt_profile(tmpdir: str) -> str:
    """Kernel-enforced macOS profile: no network, forks, writes, or reads under the home directory."""
    home = os.path.realpath(os.path.expanduser("~"))
    readable = {os.path.realpath(p) for p in (tmpdir, sys.prefix, sys.base_prefix, *_STDLIB_DIRS)}
    allowed = " ".join(f"(subpath {json.dumps(p)})" for p in sorted(readable))
    return (
        "(version 1)(allow default)(deny network*)(deny process-fork)(deny file-write*)"
        f"(deny file-read-data (subpath {json.dumps(home)}))(allow file-read-data {allowed})"
    )


@functools.lru_cache(maxsize=1)
def os_sandbox_active() -> bool:
    """True if jailed code also runs under a kernel sandbox (macOS Seatbelt) on this machine."""
    if sys.platform != "darwin" or not os.access(_SEATBELT, os.X_OK):
        return False
    # Fails when this process is itself sandboxed: profiles cannot be nested.
    probe = [_SEATBELT, "-p", "(version 1)(allow default)", "/usr/bin/true"]
    return subprocess.run(probe, capture_output=True).returncode == 0


def _wait_with_rss(proc: subprocess.Popen[bytes], deadline: float) -> int | None:
    """Reap the child and return its kernel-reported peak RSS in bytes, or None on timeout."""
    while True:
        pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
        if pid:
            proc.returncode = os.waitstatus_to_exitcode(status)
            return usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.002)


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    """Kill the jailed process and anything it spawned, then reap it."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()
    proc.wait()


def _read_result(fd: int, deadline: float) -> tuple[bytes, str | None]:
    """Drain the result pipe until EOF, the deadline, or the size cap."""
    chunks: list[bytes] = []
    total = 0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
            return b"", "timeout_exceeded"
        chunk = os.read(fd, 65536)
        if not chunk:
            return b"".join(chunks), None
        chunks.append(chunk)
        total += len(chunk)
        if total > _MAX_RESULT_BYTES:
            return b"", "result_too_large"


def _parse_result(raw: bytes, nonce: str) -> tuple[Any, int] | None:
    """Accept exactly one nonce-tagged message; anything written by other code is rejected."""
    header, sep, body = raw.partition(b"\n")
    tag, _, peak = header.partition(b" ")
    if not sep or not secrets.compare_digest(tag, nonce.encode("ascii")) or not peak.isdigit():
        return None
    try:
        return json.loads(body), int(peak)
    except (ValueError, RecursionError):
        return None


def _rejected(
    reasons: list[str], out: str = "", err: str = "", value: Any = None, peak: int = 0
) -> JailResult:
    return JailResult(
        ok=False,
        value=value,
        stdout=out,
        stderr=err,
        peak_mem_bytes=peak,
        violations=sorted(set(reasons)),
        timed_out="timeout_exceeded" in reasons,
    )


_STDLIB_STEMS: frozenset[str] = frozenset(sys.stdlib_module_names) | frozenset(
    sys.builtin_module_names
)


def run_in_jail(
    source: str,
    entry_fn: str,
    args: list[Any] | None = None,
    kwargs: dict[str, Any] | None = None,
    timeout_s: float = 5.0,
    max_heap_mb: int = 32,
    extra_forbidden_imports: set[str] | None = None,
    extra_files: dict[str, str] | None = None,
) -> JailResult:
    """Screen source, then run it in a resource-limited subprocess with a scrubbed environment."""
    files = extra_files or {}
    local_modules = {name.removesuffix(".py") for name in files}
    violations = scan_ast_safety(source, extra_forbidden_imports, local_modules)
    for fname, fsrc in files.items():
        if not re.fullmatch(r"[A-Za-z_]\w*\.py", fname, flags=re.ASCII):
            violations.append(f"invalid_extra_file:{fname}")
        else:
            stem = fname.removesuffix(".py")
            if stem.startswith("_") or stem in {"body_module", "yaml"} or stem in _STDLIB_STEMS:
                violations.append(f"forbidden_extra_file_shadow:{fname}")
            violations.extend(scan_ast_safety(fsrc, extra_forbidden_imports, local_modules))

    if violations:
        return _rejected(violations)
    return _execute(source, entry_fn, args or [], kwargs or {}, timeout_s, max_heap_mb, files)


def run_body_calls(
    module_source: str,
    calls: list[tuple[str, list[Any] | None, dict[str, Any]]],
    timeout_s: float = 5.0,
    max_heap_mb: int = 32,
) -> JailResult:
    """Call into a mutable_body module in a separate process and return plain JSON data.

    The first call names a module attribute; later ones name methods of the object it returned.
    `args=None` reads the attribute instead of calling it. The module never enters this process, so
    it cannot patch the caller, the test runner, or the report. Its return value is still untrusted.
    """
    violations = scan_ast_safety(module_source, extra_allowed_imports={"yaml"})
    if violations:
        return _rejected(violations)

    def encode(value: Any) -> Any:
        return {"__set__": sorted(value)} if isinstance(value, (set, frozenset)) else value

    encoded = [
        (name, None if args is None else [encode(a) for a in args], {k: encode(v) for k, v in kwargs.items()})
        for name, args, kwargs in calls
    ]
    files = {"body_module.py": module_source}
    return _execute(
        _BODY_ADAPTER,
        "run_calls",
        [encoded],
        {},
        timeout_s,
        max_heap_mb,
        files,
        preload=("yaml",),
        wrap_type=False,
    )


def _execute(
    source: str,
    entry_fn: str,
    args: list[Any],
    kwargs: dict[str, Any],
    timeout_s: float,
    max_heap_mb: int,
    files: dict[str, str],
    preload: tuple[str, ...] = (),
    wrap_type: bool = True,
) -> JailResult:
    """Run already-screened source in the jailed child process."""
    rejected = _rejected
    max_heap_bytes = int(max_heap_mb) * 1024 * 1024
    nonce = secrets.token_hex(16)
    with tempfile.TemporaryDirectory(prefix="ultron_jail_") as tmpdir:
        tmp = Path(tmpdir)
        extra_dir = tmp / "_extra"
        extra_dir.mkdir()
        for fname, fsrc in files.items():
            (extra_dir / fname).write_text(fsrc, encoding="utf-8")
        runner_path = tmp / "_runner.py"
        runner_path.write_text(_JAIL_HARNESS, encoding="utf-8")

        r_fd, w_fd = os.pipe()
        cfg = {
            "source": source,
            "entry_fn": entry_fn,
            "args": args,
            "kwargs": kwargs,
            "preload": preload,
            "wrap_type": wrap_type,
            "extra_dir": str(extra_dir),
            "timeout_s": timeout_s,
            "max_heap_bytes": max_heap_bytes,
            "nonce": nonce,
            "result_fd": w_fd,
            "readable_roots": [os.path.realpath(d) + os.sep for d in (str(extra_dir), *_STDLIB_DIRS)],
        }
        command = [sys.executable, "-I", str(runner_path)]
        if os_sandbox_active():
            command = [_SEATBELT, "-p", _seatbelt_profile(tmpdir), *command]
        rss: int | None = None
        # Child output goes to files, where RLIMIT_FSIZE caps it, not into parent memory.
        with tempfile.TemporaryFile() as out_f, tempfile.TemporaryFile() as err_f:
            deadline = time.monotonic() + timeout_s
            try:
                proc = subprocess.Popen(
                    command,
                    cwd=tmpdir,
                    env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONNOUSERSITE": "1"},
                    stdin=subprocess.PIPE,
                    stdout=out_f,
                    stderr=err_f,
                    pass_fds=(w_fd,),
                    start_new_session=True,
                )
            except BaseException:
                os.close(r_fd)
                raise
            finally:
                os.close(w_fd)
            try:
                assert proc.stdin is not None
                try:
                    proc.stdin.write(json.dumps(cfg).encode("utf-8"))
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
                raw, failure = _read_result(r_fd, deadline)
                if failure is None:
                    rss = _wait_with_rss(proc, deadline)
                    if rss is None:
                        failure = "timeout_exceeded"
            finally:
                os.close(r_fd)
                if proc.poll() is None:
                    _kill_group(proc)
            out_f.seek(0)
            err_f.seek(0)
            stdout = out_f.read().decode("utf-8", errors="replace")
            stderr = err_f.read().decode("utf-8", errors="replace")

    if failure is not None:
        return rejected([failure], stdout, stderr)
    if proc.returncode != 0:
        audit = re.findall(r"PermissionError: jail_audit:([\w.]+)", stderr)
        return rejected([f"runtime_audit:{e}" for e in audit] or ["nonzero_exit"], stdout, stderr)
    if not raw:
        # sys.exit(0) / os._exit(0) before the harness reports leaves the pipe empty.
        return rejected(["missing_result_or_exit_spoof"], stdout, stderr)
    parsed = _parse_result(raw, nonce)
    if parsed is None:
        return rejected(["malformed_or_forged_result"], stdout, stderr)
    value, peak = parsed
    if peak > max_heap_bytes:
        return rejected([f"heap_limit_exceeded:{peak}>{max_heap_bytes}"], stdout, stderr, value, peak)
    # `peak` is the child's own claim. macOS has no RLIMIT_AS, so bound the kernel's figure too: the
    # allowance covers the interpreter plus tracemalloc overhead. Linux folds the parent's RSS into
    # ru_maxrss at exec, so there RLIMIT_AS is the kernel-side limit instead.
    rss_limit = 64 * 1024 * 1024 + 4 * max_heap_bytes
    if sys.platform == "darwin" and rss is not None and rss > rss_limit:
        return rejected([f"rss_limit_exceeded:{rss}>{rss_limit}"], stdout, stderr, value, peak)
    return JailResult(
        ok=True, value=value, stdout=stdout, stderr=stderr, peak_mem_bytes=peak, violations=[]
    )


def apply_posix_rlimits(timeout_s: float) -> None:
    """Explicit helper exposing CPU limit check for diagnostics."""
    lim = max(1, int(timeout_s))
    resource.setrlimit(resource.RLIMIT_CPU, (lim, lim))
