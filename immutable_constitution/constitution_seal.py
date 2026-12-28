"""Cryptographic file manifest and Merkle root verification for immutable_constitution."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

SEALED_SUFFIXES = {".py", ".json", ".yaml", ".yml"}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_constitution_manifest(root_dir: Path) -> dict[str, Any]:
    """Compute per-file SHA-256 digests and deterministic Merkle root under root_dir."""
    root = Path(root_dir).resolve()
    files: dict[str, str] = {}
    for candidate in sorted(root.rglob("*")):
        if not candidate.is_file():
            continue
        if "__pycache__" in candidate.parts or candidate.name.startswith("._"):
            continue
        if candidate.suffix not in SEALED_SUFFIXES:
            continue
        rel = candidate.relative_to(root).as_posix()
        files[rel] = _sha256_file(candidate)

    merkle_payload = "\n".join(f"{rel}:{digest}" for rel, digest in sorted(files.items()))
    merkle_root = hashlib.sha256(merkle_payload.encode("utf-8")).hexdigest()
    return {"files": files, "merkle_root": merkle_root}


def verify_constitution_seal(
    root_dir: Path, expected_manifest: dict[str, Any]
) -> tuple[bool, list[str]]:
    """Verify current files against a previously recorded constitution manifest."""
    actual = compute_constitution_manifest(root_dir)
    exp_files: dict[str, str] = expected_manifest.get("files", {})
    act_files: dict[str, str] = actual["files"]
    diffs: list[str] = []

    for rel, exp_hash in sorted(exp_files.items()):
        if rel not in act_files:
            diffs.append(f"missing:{rel}")
        elif act_files[rel] != exp_hash:
            diffs.append(f"modified:{rel}")

    for rel in sorted(act_files.keys()):
        if rel not in exp_files:
            diffs.append(f"unexpected:{rel}")

    if actual["merkle_root"] != expected_manifest.get("merkle_root"):
        diffs.append("merkle_root_mismatch")

    return len(diffs) == 0, diffs
