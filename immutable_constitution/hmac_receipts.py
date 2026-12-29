"""HMAC generation receipts gating which samples may enter the training pool.

A receipt proves that the session-key holder signed this (prompt, completion, adapter label). It
does not prove which model wrote the text: `adapter_sha` is supplied by the caller.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import UTC, datetime
from typing import Any


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ReceiptAuthority:
    """Signs local inference completions and gates post-t0 training data admission."""

    def __init__(self, secret_key: bytes) -> None:
        if len(secret_key) < 16:
            raise ValueError("secret_key must be at least 16 bytes")
        self._secret = bytes(secret_key)

    def _compute_sig(self, receipt: dict[str, Any]) -> str:
        msg = json.dumps(
            [
                str(receipt["adapter_sha"]),
                str(receipt["prompt_hash"]),
                str(receipt["completion_hash"]),
                str(receipt["role"]),
                int(receipt["gen"]),
                str(receipt["utc_ts"]),
            ],
            separators=(",", ":"),
            ensure_ascii=True,
        )
        return hmac.new(self._secret, msg.encode("utf-8"), hashlib.sha256).hexdigest()

    def sign_completion(
        self,
        *,
        adapter_sha: str,
        prompt_text: str,
        completion_text: str,
        role: str,
        gen: int,
    ) -> dict[str, Any]:
        """Sign a completion with the session key."""
        receipt: dict[str, Any] = {
            "adapter_sha": adapter_sha,
            "prompt_hash": _sha256_text(prompt_text),
            "completion_hash": _sha256_text(completion_text),
            "role": role,
            "gen": int(gen),
            "utc_ts": datetime.now(UTC).isoformat(),
        }
        receipt["hmac_sig"] = self._compute_sig(receipt)
        return receipt

    def verify_receipt(
        self,
        receipt: dict[str, Any],
        prompt_text: str | None = None,
        completion_text: str | None = None,
    ) -> bool:
        """Verify receipt HMAC signature and optional plaintext hashes."""
        required = {
            "adapter_sha",
            "prompt_hash",
            "completion_hash",
            "role",
            "gen",
            "utc_ts",
            "hmac_sig",
        }
        if not isinstance(receipt, dict) or not required.issubset(receipt.keys()):
            return False
        if not isinstance(receipt["gen"], int) or isinstance(receipt["gen"], bool):
            return False
        str_fields = ("adapter_sha", "prompt_hash", "completion_hash", "role", "utc_ts", "hmac_sig")
        if any(not isinstance(receipt[k], str) for k in str_fields):
            return False
        if prompt_text is not None and not hmac.compare_digest(
            receipt["prompt_hash"], _sha256_text(prompt_text)
        ):
            return False
        if completion_text is not None and not hmac.compare_digest(
            receipt["completion_hash"], _sha256_text(completion_text)
        ):
            return False
        expected_sig = self._compute_sig(receipt)
        return hmac.compare_digest(receipt["hmac_sig"], expected_sig)

    def filter_verified_batch(
        self,
        records: list[dict[str, Any]],
        allowed_adapter_shas: set[str],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Split candidate training samples into HMAC-accepted and rejected lists."""
        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        for rec in records:
            receipt = rec.get("receipt")
            prompt_text = rec.get("prompt_text")
            completion_text = rec.get("completion_text")
            if (
                not isinstance(receipt, dict)
                or not isinstance(prompt_text, str)
                or not isinstance(completion_text, str)
            ):
                rejected.append(rec)
                continue
            adapter_sha = receipt.get("adapter_sha")
            if not isinstance(adapter_sha, str) or adapter_sha not in allowed_adapter_shas:
                rejected.append(rec)
                continue
            if not self.verify_receipt(
                receipt,
                prompt_text=prompt_text,
                completion_text=completion_text,
            ):
                rejected.append(rec)
                continue
            accepted.append(rec)
        return accepted, rejected
