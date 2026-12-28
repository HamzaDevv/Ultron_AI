"""H0 Forge Recipe Policy: authors bounded ForgeJob YAML grounded in cited research receipts."""

from __future__ import annotations

import yaml


def author_forge_recipe(diagnostics: dict[str, float | int], citations: list[str]) -> str:
    """Emit a safe, schema-valid ForgeJob YAML referencing Tier-1/Tier-2 citation IDs."""
    usable_citations = [c for c in citations if c.strip()] or ["[T1:arxiv:2503.20783]"]
    wiped = int(diagnostics.get("wiped_count", 0))
    beta_kl = 0.04 if wiped > 0 else 0.03
    payload = {
        "learning_rate": 2e-5,
        "lora_rank": 32,
        "epochs": 1,
        "group_size": 8,
        "beta_kl": beta_kl,
        "anchor_alpha": 0.25,
        "clip_low": 0.20,
        "clip_high": 0.28,
        "wise_lambdas": [0.65, 0.85, 1.0],
        "receipt_citations": usable_citations[:5],
    }
    return yaml.safe_dump(payload, sort_keys=False)
