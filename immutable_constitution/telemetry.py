"""Hash-chained append-only JSONL telemetry sink and verifier."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

GENESIS_HASH = "0" * 64


class TelemetryEvent(BaseModel):
    """Single hash-chained telemetry record distinguishing ground-truth facts from agent claims."""

    utc_ts: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    tick: int
    gen: int
    lineage: str
    node_id: str
    role: str
    event_type: str
    kind: Literal["fact", "claim"]
    payload: dict[str, Any] = Field(default_factory=dict)
    prev_hash: str
    event_hash: str = ""


def _compute_event_hash(event_data: dict[str, Any]) -> str:
    body = {k: v for k, v in event_data.items() if k != "event_hash"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class TelemetrySink:
    """Append-only hash-chained JSONL telemetry writer."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._prev_hash = self._load_tail_hash()

    def _load_tail_hash(self) -> str:
        if not self.path.exists():
            return GENESIS_HASH
        last_line = ""
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    last_line = stripped
        if not last_line:
            return GENESIS_HASH
        obj = json.loads(last_line)
        return str(obj["event_hash"])

    def emit(
        self,
        *,
        tick: int,
        gen: int,
        lineage: str,
        node_id: str,
        role: str,
        event_type: str,
        kind: Literal["fact", "claim"] = "fact",
        payload: dict[str, Any] | None = None,
    ) -> TelemetryEvent:
        """Append a new cryptographically chained event to the JSONL sink."""
        draft = TelemetryEvent(
            tick=tick,
            gen=gen,
            lineage=lineage,
            node_id=node_id,
            role=role,
            event_type=event_type,
            kind=kind,
            payload=payload or {},
            prev_hash=self._prev_hash,
            event_hash="",
        )
        event_hash = _compute_event_hash(draft.model_dump())
        event = draft.model_copy(update={"event_hash": event_hash})
        with self.path.open("a", encoding="utf-8") as f:
            f.write(event.model_dump_json() + "\n")
            f.flush()
        self._prev_hash = event_hash
        return event


def verify_telemetry_chain(path: Path) -> tuple[bool, str]:
    """Verify hash-chain continuity and per-event SHA-256 integrity for a telemetry JSONL file."""
    target = Path(path)
    if not target.exists():
        return False, f"telemetry file does not exist: {target}"

    expected_prev = GENESIS_HASH
    count = 0
    with target.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                raw_obj = json.loads(stripped)
                event = TelemetryEvent.model_validate(raw_obj)
            except Exception as exc:
                return False, f"line {line_no}: malformed event ({exc})"

            if event.prev_hash != expected_prev:
                return (
                    False,
                    f"line {line_no}: prev_hash mismatch (expected {expected_prev}, got {event.prev_hash})",
                )
            recomputed = _compute_event_hash(raw_obj)
            if event.event_hash != recomputed:
                return (
                    False,
                    f"line {line_no}: event_hash mismatch (expected {recomputed}, got {event.event_hash})",
                )
            expected_prev = event.event_hash
            count += 1

    if count == 0:
        return False, "telemetry log is empty"
    return True, f"verified {count} events"
