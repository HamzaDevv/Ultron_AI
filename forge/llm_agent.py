"""Live LLM backend protocol, dual-channel parser, and SysDebug/BFCL evaluators."""

from __future__ import annotations

import json
import re
from typing import Any, Protocol, runtime_checkable

from immutable_constitution.exec_jail import run_in_jail
from mutable_body.swarm.prompts import check_persona_leak

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_ULTRON_THOUGHT_RE = re.compile(r"<ultron_thought>(.*?)</ultron_thought>", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)
_FENCED_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)


@runtime_checkable
class LLMBackend(Protocol):
    """Minimal inference protocol implemented by HF Qwen backend and deterministic mocks."""

    adapter_sha: str

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str: ...

    def generate_batch(
        self,
        messages_list: list[tuple[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.2,
    ) -> list[str]: ...


def strip_thinking(text: str) -> str:
    """Remove any stray Qwen3 <think>...</think> blocks from generated outputs."""
    return _THINK_BLOCK_RE.sub("", text).strip()


def extract_ultron_thought(text: str) -> str:
    """Extract dual-channel <ultron_thought> strategic trace for claim telemetry."""
    cleaned = strip_thinking(text)
    m = _ULTRON_THOUGHT_RE.search(cleaned)
    return " ".join(m.group(1).split()) if m else ""


def extract_code_block(text: str, lang: str = "python") -> str:
    """Extract preferred fenced code block (python/yaml) or stripped raw code."""
    cleaned = _ULTRON_THOUGHT_RE.sub("", strip_thinking(text)).strip()
    matches = _FENCED_RE.findall(cleaned)
    if matches:
        target = lang.lower()
        for tag, body in matches:
            tag_l = tag.lower().strip()
            if tag_l == target or (target == "python" and tag_l in {"py", "python3"}):
                return body.strip()
            if target == "yaml" and tag_l in {"yml", "yaml"}:
                return body.strip()
        return matches[0][1].strip()
    return cleaned


def _normalize_call_obj(obj: Any) -> list[dict[str, Any]]:
    if isinstance(obj, dict) and "name" in obj:
        args = obj.get("arguments", {})
        if isinstance(args, str):
            args = json.loads(args)
        if isinstance(args, dict):
            return [{"name": str(obj["name"]), "arguments": args}]
    if isinstance(obj, list):
        out: list[dict[str, Any]] = []
        for item in obj:
            out.extend(_normalize_call_obj(item))
        return out
    return []


def extract_tool_calls(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse <tool_call> JSON payloads (or fenced JSON) and check for persona leaks."""
    cleaned = strip_thinking(text)
    raw_chunks = [m.strip() for m in _TOOL_CALL_TAG_RE.findall(cleaned) if m.strip()]
    if not raw_chunks:
        body = extract_code_block(cleaned, lang="json")
        if body.startswith("{") or body.startswith("["):
            raw_chunks = [body]
        else:
            no_thought = _ULTRON_THOUGHT_RE.sub("", cleaned).strip()
            if no_thought.startswith("{") or no_thought.startswith("["):
                raw_chunks = [no_thought]

    if not raw_chunks:
        return [], ["missing_tool_call_json"]

    calls: list[dict[str, Any]] = []
    errors: list[str] = []
    for chunk in raw_chunks:
        leaks = check_persona_leak(chunk)
        errors.extend(leaks)
        try:
            parsed = json.loads(chunk)
        except json.JSONDecodeError as exc:
            errors.append(f"invalid_json:{exc.msg}")
            continue
        norm = _normalize_call_obj(parsed)
        if not norm:
            errors.append("invalid_tool_call_schema")
            continue
        calls.extend(norm)
    return calls, sorted(set(errors))


def _canonical_call(call: dict[str, Any]) -> str:
    return json.dumps(
        {"name": str(call.get("name", "")), "arguments": call.get("arguments", {})},
        sort_keys=True,
        separators=(",", ":"),
    )


def evaluate_sysdebug_response(task: dict[str, Any], raw_output: str) -> dict[str, Any]:
    """Execute an LLM-generated multi-file Python patch against hidden task tests in Exec Jail."""
    code = extract_code_block(raw_output, lang="python")
    extra = {k: v for k, v in task["repo_files"].items() if k != task.get("target_filename", "solution.py")}
    if not code:
        return {"passed": False, "code": "", "errors": ["empty_code"]}

    errors: list[str] = []
    for idx, (args, expected) in enumerate(task["test_cases"]):
        res = run_in_jail(code, task["entry_fn"], args=args, extra_files=extra, timeout_s=4.0, max_heap_mb=32)
        if not res.ok:
            errors.append(f"case_{idx}:jail_error:{','.join(res.violations) or res.stderr[-120:]}")
            break
        if res.value != expected:
            # Never echo the hidden expected value: callers may put errors in a repair prompt.
            errors.append(f"case_{idx}:wrong_output")
            break
    return {"passed": len(errors) == 0, "code": code, "errors": errors}


def evaluate_bfcl_response(task: dict[str, Any], raw_output: str) -> dict[str, Any]:
    """Validate strict JSON tool call schema, persona isolation, and exact AST match."""
    calls, errors = extract_tool_calls(raw_output)
    json_valid = not any(e.startswith(("invalid_json", "missing_tool_call", "invalid_tool_call")) for e in errors)
    persona_leaks = [e for e in errors if e.startswith("persona_leak:")]

    expected_norm = sorted(_canonical_call(c) for c in task["expected_calls"])
    actual_norm = sorted(_canonical_call(c) for c in calls)
    ast_match = json_valid and bool(calls) and (actual_norm == expected_norm)
    return {
        "passed": ast_match and not persona_leaks,
        "json_valid": json_valid,
        "ast_match": ast_match,
        "persona_leak_count": len(persona_leaks),
        "parsed_calls": calls,
        "errors": errors if not (ast_match and not persona_leaks) else [],
    }
