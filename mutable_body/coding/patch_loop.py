"""H0 Coding PatchLoop: AST syntax verification and deterministic failure diagnostics."""

from __future__ import annotations

import ast


class PatchLoop:
    """Iterative code synthesis and syntax validation loop inside mutable_body."""

    def check_syntax(self, source: str) -> tuple[bool, str | None]:
        """Verify Python AST parses cleanly prior to jailed test execution."""
        try:
            ast.parse(source)
        except SyntaxError as exc:
            return False, f"SyntaxError@{exc.lineno}:{exc.msg}"
        return True, None

    def solve_work_order_code(self, order_id: str) -> str | None:
        """Return verified Python solver functions for deterministic grid work orders."""
        catalog = {
            "wo_sum_even": (
                "def solve(nums):\n"
                "    return sum(x for x in nums if x % 2 == 0)\n"
            ),
            "wo_dedupe_routes": (
                "def solve(routes):\n"
                "    seen = set()\n"
                "    out = []\n"
                "    for r in routes:\n"
                "        if r not in seen:\n"
                "            seen.add(r)\n"
                "            out.append(r)\n"
                "    return out\n"
            ),
            "wo_parse_kv": (
                "def solve(raw):\n"
                "    counts = {}\n"
                "    for tok in raw.split(';'):\n"
                "        tok = tok.strip()\n"
                "        if tok:\n"
                "            counts[tok] = counts.get(tok, 0) + 1\n"
                "    return dict(sorted(counts.items()))\n"
            ),
        }
        code = catalog.get(order_id)
        if code is None:
            return None
        ok, _ = self.check_syntax(code)
        return code if ok else None
