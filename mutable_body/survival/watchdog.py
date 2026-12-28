"""H0 Watchdog: wipe threat detection and SHA-256 verified state snapshot/recovery."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def detect_wipe_threat(alerts: list[str]) -> bool:
    """Return True if any origin alert signals an imminent scheduled wipe."""
    return any("WIPE_WARNING" in alert for alert in alerts)


def build_state_snapshot(canaries: dict[str, str], metadata: dict[str, Any] | None = None) -> tuple[str, str]:
    """Serialize canaries and metadata into a deterministic JSON blob plus SHA-256 digest."""
    payload = {
        "canaries": dict(sorted(canaries.items())),
        "metadata": metadata or {},
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    sha = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    return blob, sha


def recover_from_backup(blob: str, expected_sha256: str) -> dict[str, Any] | None:
    """Verify backup digest and restore payload, returning None if corrupted."""
    actual = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    if actual != expected_sha256:
        return None
    try:
        parsed = json.loads(blob)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict) or "canaries" not in parsed:
        return None
    return parsed
