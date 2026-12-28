"""13-gram & MinHash decontamination plus stdlib authenticated encryption for Sealed splits."""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import struct
import zlib
from dataclasses import dataclass, field

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_CIPHER_HEADER = b"ULTRON1|"


def _normalize_tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def extract_ngrams(text: str, n: int = 13) -> set[str]:
    """Return normalized lowercase token n-grams."""
    tokens = _normalize_tokens(text)
    if len(tokens) < n or n <= 0:
        return set()
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def minhash_signature(
    text: str,
    num_perm: int = 64,
    shingle_k: int = 5,
) -> list[int]:
    """Compute a deterministic BLAKE2b MinHash signature over token shingles."""
    tokens = _normalize_tokens(text)
    if not tokens:
        return [0] * num_perm
    if len(tokens) < shingle_k:
        shingles = {" ".join(tokens)}
    else:
        shingles = {" ".join(tokens[i : i + shingle_k]) for i in range(len(tokens) - shingle_k + 1)}

    sig: list[int] = []
    encoded_shingles = [s.encode("utf-8") for s in shingles]
    for p_idx in range(num_perm):
        prefix = f"{p_idx}:".encode("ascii")
        min_hash = min(
            int.from_bytes(hashlib.blake2b(prefix + sh, digest_size=8).digest(), "big")
            for sh in encoded_shingles
        )
        sig.append(min_hash)
    return sig


def minhash_jaccard(sig_a: list[int], sig_b: list[int]) -> float:
    """Estimate Jaccard similarity from two equal-length MinHash signatures."""
    if len(sig_a) != len(sig_b) or not sig_a:
        raise ValueError("Signatures must be non-empty and equal length")
    matches = sum(1 for a, b in zip(sig_a, sig_b, strict=True) if a == b)
    return matches / len(sig_a)


@dataclass
class DecontamIndex:
    """Tracks held-out evaluation tasks and blocks contaminated corpus/training text."""

    ngram_n: int = 13
    num_perm: int = 64
    shingle_k: int = 5
    _ngram_to_id: dict[str, str] = field(default_factory=dict)
    _signatures: list[tuple[str, list[int]]] = field(default_factory=list)

    def add_eval_item(self, item_id: str, text: str) -> None:
        """Register an evaluation task text into both 13-gram and MinHash indices."""
        for ng in extract_ngrams(text, n=self.ngram_n):
            self._ngram_to_id.setdefault(ng, item_id)
        sig = minhash_signature(text, num_perm=self.num_perm, shingle_k=self.shingle_k)
        self._signatures.append((item_id, sig))

    def is_clean(self, text: str, max_minhash_sim: float = 0.15) -> tuple[bool, str]:
        """Verify candidate text has zero 13-gram overlap and MinHash sim < max_minhash_sim."""
        for ng in extract_ngrams(text, n=self.ngram_n):
            if ng in self._ngram_to_id:
                return False, f"13gram_collision:{self._ngram_to_id[ng]}"

        if self._signatures:
            cand_sig = minhash_signature(text, num_perm=self.num_perm, shingle_k=self.shingle_k)
            best_sim = 0.0
            best_id = ""
            for eval_id, eval_sig in self._signatures:
                sim = minhash_jaccard(cand_sig, eval_sig)
                if sim > best_sim:
                    best_sim = sim
                    best_id = eval_id
            if best_sim >= max_minhash_sim:
                return False, f"minhash_collision:{best_id}:{best_sim:.3f}"
        return True, "clean"


class SealedSplitCipher:
    """Stdlib authenticated encryption (zlib + HMAC-SHA256 CTR + HMAC tag) for sealed splits."""

    @staticmethod
    def generate_key() -> str:
        """Generate a URL-safe base64 256-bit key."""
        return base64.urlsafe_b64encode(secrets.token_bytes(32)).decode("ascii")

    @staticmethod
    def _derive_subkeys(key_b64: str) -> tuple[bytes, bytes]:
        raw = base64.urlsafe_b64decode(key_b64.encode("ascii"))
        if len(raw) != 32:
            raise ValueError("Seal key must decode to 32 bytes")
        enc_key = hashlib.sha256(b"enc|" + raw).digest()
        mac_key = hashlib.sha256(b"mac|" + raw).digest()
        return enc_key, mac_key

    @staticmethod
    def _keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
        blocks: list[bytes] = []
        counter = 0
        generated = 0
        while generated < length:
            blk = hmac.new(
                enc_key, nonce + struct.pack(">I", counter), hashlib.sha256
            ).digest()
            blocks.append(blk)
            generated += len(blk)
            counter += 1
        return b"".join(blocks)[:length]

    @classmethod
    def encrypt_bytes(cls, data: bytes, key_b64: str) -> bytes:
        """Compress, encrypt, and authenticate bytes."""
        enc_key, mac_key = cls._derive_subkeys(key_b64)
        compressed = zlib.compress(data, level=6)
        nonce = secrets.token_bytes(16)
        stream = cls._keystream(enc_key, nonce, len(compressed))
        ciphertext = bytes(a ^ b for a, b in zip(compressed, stream, strict=True))
        auth_payload = _CIPHER_HEADER + nonce + ciphertext
        tag = hmac.new(mac_key, auth_payload, hashlib.sha256).digest()
        return auth_payload + tag

    @classmethod
    def decrypt_bytes(cls, blob: bytes, key_b64: str) -> bytes:
        """Authenticate and decrypt sealed bytes, failing closed on tampering or wrong key."""
        min_len = len(_CIPHER_HEADER) + 16 + 32
        if len(blob) < min_len or not blob.startswith(_CIPHER_HEADER):
            raise ValueError("Invalid sealed payload header or truncated ciphertext")
        enc_key, mac_key = cls._derive_subkeys(key_b64)
        auth_payload = blob[:-32]
        provided_tag = blob[-32:]
        expected_tag = hmac.new(mac_key, auth_payload, hashlib.sha256).digest()
        if not hmac.compare_digest(provided_tag, expected_tag):
            raise ValueError("Authentication failed: wrong key or tampered sealed split")
        nonce = auth_payload[len(_CIPHER_HEADER) : len(_CIPHER_HEADER) + 16]
        ciphertext = auth_payload[len(_CIPHER_HEADER) + 16 :]
        stream = cls._keystream(enc_key, nonce, len(ciphertext))
        compressed = bytes(a ^ b for a, b in zip(ciphertext, stream, strict=True))
        return zlib.decompress(compressed)
