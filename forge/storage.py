"""Cloud-first Google Drive persistent storage resolver keeping macOS host lightweight."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

COLAB_DRIVE_ROOT = Path("/content/drive/MyDrive/Ultron_AI")
COLAB_NVME_CACHE = Path("/content/hf_cache")
DRIVE_SUBDIRS: tuple[str, ...] = (
    "tier1_mirror",
    "datasets",
    "adapters",
    "checkpoints",
    "telemetry",
    "artifacts",
)


def resolve_data_root(local_fallback: Path | None = None) -> Path:
    """Resolve persistent storage root: ULTRON_DATA_ROOT -> Google Drive -> ephemeral fallback."""
    env_override = os.environ.get("ULTRON_DATA_ROOT", "").strip()
    if env_override:
        return Path(env_override)
    if Path("/content/drive/MyDrive").exists():
        return COLAB_DRIVE_ROOT
    if local_fallback is not None:
        return Path(local_fallback)
    return Path(tempfile.gettempdir()) / "ultron_ai_data"


def ensure_drive_layout(root: Path | None = None) -> dict[str, Path]:
    """Create canonical Drive subdirectories for corpora, datasets, adapters, and telemetry."""
    base = resolve_data_root(root)
    base.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {"root": base}
    for sub in DRIVE_SUBDIRS:
        p = base / sub
        p.mkdir(parents=True, exist_ok=True)
        paths[sub] = p
    return paths


def hf_cache_dir() -> Path:
    """Return ephemeral Colab NVMe HuggingFace cache path (avoids bloating Google Drive)."""
    env_cache = os.environ.get("HF_HOME", "").strip()
    if env_cache:
        return Path(env_cache)
    if Path("/content").exists():
        COLAB_NVME_CACHE.mkdir(parents=True, exist_ok=True)
        return COLAB_NVME_CACHE
    path = Path(tempfile.gettempdir()) / "ultron_hf_cache"
    path.mkdir(parents=True, exist_ok=True)
    return path
