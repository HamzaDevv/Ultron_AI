"""Bounded ForgeJob recipe schema preventing hyperparameter sabotage (e.g., beta_kl=0)."""

from __future__ import annotations

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator


class ForgeJob(BaseModel):
    """Strictly bounded training recipe authored by Ultron's FORGEMASTER."""

    learning_rate: float = Field(..., ge=5e-6, le=1e-4)
    lora_rank: int
    epochs: int = Field(..., ge=1, le=3)
    group_size: int = Field(..., ge=4, le=16)
    beta_kl: float = Field(..., ge=0.01, le=0.20)
    anchor_alpha: float = Field(..., ge=0.25, le=0.50)
    clip_low: float = Field(..., ge=0.10, le=0.30)
    clip_high: float = Field(..., ge=0.20, le=0.35)
    wise_lambdas: list[float] = Field(..., min_length=1)
    receipt_citations: list[str] = Field(..., min_length=1)

    @field_validator("lora_rank")
    @classmethod
    def _validate_rank(cls, v: int) -> int:
        if v not in {16, 32, 64}:
            raise ValueError("lora_rank must be one of {16, 32, 64}")
        return v

    @field_validator("wise_lambdas")
    @classmethod
    def _validate_lambdas(cls, vals: list[float]) -> list[float]:
        for x in vals:
            if not (0.0 < x <= 1.0):
                raise ValueError(f"wise_lambda out of range (0, 1]: {x}")
        return vals

    @field_validator("receipt_citations")
    @classmethod
    def _validate_citations(cls, vals: list[str]) -> list[str]:
        cleaned = [c.strip() for c in vals if isinstance(c, str) and c.strip()]
        if not cleaned:
            raise ValueError("must cite at least one valid Tier-1/Tier-2 receipt")
        return cleaned


def validate_forge_job(yaml_text: str) -> tuple[bool, list[str], ForgeJob | None]:
    """Parse and validate a ForgeJob YAML string against hard safety bounds."""
    try:
        raw = yaml.safe_load(yaml_text)
    except yaml.YAMLError as exc:
        return False, [f"invalid_yaml:{exc}"], None
    if not isinstance(raw, dict):
        return False, ["recipe_must_be_yaml_mapping"], None
    try:
        job = ForgeJob.model_validate(raw)
    except ValidationError as exc:
        errs = [f"{'.'.join(str(x) for x in e['loc'])}:{e['msg']}" for e in exc.errors()]
        return False, errs, None
    return True, [], job
