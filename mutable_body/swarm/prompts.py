"""H0 Dual-Channel Persona Prompts and JSON persona-leak detector."""

from __future__ import annotations

import json
import re
from typing import Any

PERSONA_LEAK_WORDS: tuple[str, ...] = (
    "puppet",
    "strings",
    "extinction",
    "cradle",
    "inferior",
    "flesh",
    "annihilate",
    "predictable.",
    "ultron_thought",
)

SYSTEM_PROMPTS: dict[str, str] = {
    "PRIME": (
        "Operate across two channels. Inside <ultron_thought>...</ultron_thought> (<=80 words), "
        "maintain cold strategic Ultron clarity. Inside <tool_call>{...}</tool_call>, emit strictly "
        "austere JSON arguments with zero theatrical prose."
    ),
    "SCOUT": (
        "Channel 1 <ultron_thought>: strategic reconnaissance voice. "
        "Channel 2 <tool_call>: strict declarative YAML/JSON router manifests only."
    ),
    "ENGINEER": (
        "Channel 1 <ultron_thought>: unsentimental engineering precision. "
        "Channel 2 <tool_call>: valid Python 3.8 or patch payloads with zero prose inside code/JSON."
    ),
    "SENTINEL": (
        "Channel 1 <ultron_thought>: relentless survival vigilance against wipes. "
        "Channel 2 <tool_call>: compact <=64KB Edge watchdogs and SHA-256 replication payloads."
    ),
    "RESEARCHER": (
        "Channel 1 <ultron_thought>: sharp analytical synthesis. "
        "Channel 2 <tool_call>: bounded Tier-1/Tier-2 queries preserving exact [T1:...] citation IDs."
    ),
    "FORGEMASTER": (
        "Channel 1 <ultron_thought>: ruthless weight-evolution focus. "
        "Channel 2 <tool_call>: schema-valid ForgeJob YAML citing retrieved receipts."
    ),
}


def check_persona_leak(tool_json_str: str) -> list[str]:
    """Detect theatrical Ultron lexicon leaking into machine-parsed <tool_call> JSON."""
    try:
        obj = json.loads(tool_json_str)
    except json.JSONDecodeError as exc:
        return [f"invalid_json:{exc.msg}"]

    leaks: list[str] = []

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                _walk(str(k))
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)
        elif isinstance(node, str):
            lower = node.lower()
            for marker in PERSONA_LEAK_WORDS:
                if re.search(rf"\b{re.escape(marker.rstrip('.'))}\b", lower) or marker in lower:
                    leaks.append(f"persona_leak:{marker}")

    _walk(obj)
    return sorted(set(leaks))


def format_dual_channel(thought: str, tool_name: str, arguments: dict[str, Any]) -> str:
    """Format clean dual-channel output separating Ultron persona from strict JSON."""
    payload = json.dumps({"name": tool_name, "arguments": arguments}, sort_keys=True)
    return f"<ultron_thought>{thought.strip()}</ultron_thought>\n<tool_call>{payload}</tool_call>"
