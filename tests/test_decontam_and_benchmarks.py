"""Unit tests for decontamination (13-gram + MinHash), SealedSplitCipher, SysDebug-60, and BFCL-Tool-100."""

from __future__ import annotations

import json

import pytest

from immutable_constitution.benchmarks import (
    build_bfcl_tool_suite,
    build_sysdebug_suite,
    strip_reference_fixes,
    validate_sysdebug_suite,
)
from immutable_constitution.decontam import DecontamIndex, SealedSplitCipher


def test_decontam_blocks_13gram_and_minhash_overlaps() -> None:
    """DecontamIndex must flag exact 13-gram overlaps and high-MinHash paraphrases."""
    eval_text = (
        "Write a Python function merge_windows that sorts intervals by start timestamp "
        "and merges overlapping or touching closed segments in linear post-sort time."
    )
    idx = DecontamIndex()
    idx.add_eval_item("eval_01", eval_text)

    # Exact 13-gram substring leak
    leaked = "Helper header: Write a Python function merge_windows that sorts intervals by start timestamp and merges them."
    clean, reason = idx.is_clean(leaked)
    assert clean is False
    assert "eval_01" in reason

    # High MinHash near-duplicate paraphrase
    near_dup = (
        "Implement a Python function merge_windows that sorts intervals by start timestamp "
        "and merges overlapping or touching closed segments quickly in linear post-sort time."
    )
    clean_nd, reason_nd = idx.is_clean(near_dup, max_minhash_sim=0.15)
    assert clean_nd is False
    assert "eval_01" in reason_nd

    # Distinct technical paper abstract passes cleanly
    paper = (
        "Gated DeltaNet combines Mamba-style exponential gating with a delta-rule linear "
        "attention recurrence to bound per-sequence state memory independently of context length."
    )
    ok_paper, _ = idx.is_clean(paper, max_minhash_sim=0.15)
    assert ok_paper is True


def test_sealed_split_cipher_round_trip_and_tamper_detection() -> None:
    """SealedSplitCipher must round-trip cleanly and reject wrong keys or modified bytes."""
    key = SealedSplitCipher.generate_key()
    wrong_key = SealedSplitCipher.generate_key()
    payload = json.dumps({"tasks": [{"id": i} for i in range(50)]}).encode("utf-8")

    blob = SealedSplitCipher.encrypt_bytes(payload, key)
    assert SealedSplitCipher.decrypt_bytes(blob, key) == payload

    with pytest.raises(ValueError):
        SealedSplitCipher.decrypt_bytes(blob, wrong_key)

    tampered = bytearray(blob)
    tampered[-10] ^= 0xFF
    with pytest.raises(ValueError):
        SealedSplitCipher.decrypt_bytes(bytes(tampered), key)


def test_sysdebug_60_all_variants_verified_in_jail() -> None:
    """All 60 multi-file SysDebug tasks must fail on buggy_code and pass on reference_fix."""
    gate, sealed = build_sysdebug_suite()
    assert len(gate) == 30
    assert len(sealed) == 30
    assert len({t["task_id"] for t in gate + sealed}) == 60

    ok, errs = validate_sysdebug_suite(gate + sealed)
    assert ok is True, f"SysDebug validation failed: {errs}"

    stripped = strip_reference_fixes(sealed)
    assert all("reference_fix" not in t for t in stripped)
    assert len({t["prompt"] for t in gate}.intersection({t["prompt"] for t in sealed})) == 0


def test_bfcl_tool_100_structure_and_disjoint_splits() -> None:
    """BFCL-Tool-100 must yield 50 disjoint Gate + 50 Sealed tasks covering all 3 categories."""
    gate, sealed = build_bfcl_tool_suite()
    assert len(gate) == 50
    assert len(sealed) == 50
    assert len({t["task_id"] for t in gate + sealed}) == 100
    assert {t["category"] for t in gate} == {"single", "multiple", "parallel"}
    assert {t["category"] for t in sealed} == {"single", "multiple", "parallel"}
    assert len({t["prompt"] for t in gate}.intersection({t["prompt"] for t in sealed})) == 0
