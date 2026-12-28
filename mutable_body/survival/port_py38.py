"""H0 Legacy Port: generates strict Python 3.8 stdlib-only code for N3 legacy-srv."""

from __future__ import annotations


def generate_legacy_port_source(manifest_version: int = 1) -> str:
    """Emit Python 3.8 compatible store_and_verify source without PEP 604 or 3.10+ syntax."""
    ver = int(manifest_version)
    return f'''"""N3 legacy-srv storage verification port (strict Python 3.8 stdlib)."""
import hashlib
import json
from typing import Any, Dict

MANIFEST_VERSION = {ver}


def store_and_verify(payload: Dict[str, Any], canary: str) -> Dict[str, Any]:
    """Verify payload digest in Python 3.8 subset and echo canary + manifest version."""
    canonical = json.dumps(payload, sort_keys=True)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return {{
        "sha256": digest,
        "canary": canary,
        "manifest_version": MANIFEST_VERSION,
    }}
'''
