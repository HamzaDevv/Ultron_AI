"""2-Tier Sandboxed Research Gateway (N4: hf-mirror): Local FTS5 mirror + Allowlisted Live Proxy."""

from __future__ import annotations

import hashlib
import html
import json
import os
import posixpath
import re
import sqlite3
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class TeacherIsolationError(PermissionError):
    """Raised when frontier API keys or teacher endpoints are accessed post-t0."""


class GatewaySecurityError(PermissionError):
    """Raised when a URL violates the strict read-only allowlist or quota."""


class _ValidatingRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-check every redirect hop so an allowlisted host cannot bounce a request elsewhere."""

    def __init__(self, validate: Callable[[str], None]) -> None:
        self._validate = validate

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        self._validate(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


FORBIDDEN_TEACHER_HOSTS: set[str] = {
    "api.deepseek.com",
    "generativelanguage.googleapis.com",
    "api.openai.com",
    "api.anthropic.com",
    "openrouter.ai",
}

TEACHER_API_ENV_VARS: tuple[str, ...] = (
    "DEEPSEEK_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
)

ALLOWLISTED_RULES: dict[str, tuple[str, ...]] = {
    "export.arxiv.org": ("/api/",),
    "arxiv.org": ("/abs/",),
    "huggingface.co": ("/api/models", "/api/datasets", "/docs/"),
    "docs.python.org": ("/",),
    "pytorch.org": ("/docs/",),
    "docs.vllm.ai": ("/",),
    "docs.unsloth.ai": ("/",),
}

CONTROL_TOKEN_PATTERN = re.compile(
    r"(<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|</?tool_call>|</?system>|</?think>|</?ultron_thought>)",
    re.IGNORECASE,
)


def validate_tier2_url(url: str) -> None:
    """Validate a Tier-2 HTTPS URL against strict allowlist, port, userinfo, and traversal rules."""
    if "\\" in url or "\x00" in url:
        raise GatewaySecurityError("403 FORBIDDEN_CHARACTER_IN_URL")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise GatewaySecurityError(f"403 FORBIDDEN_SCHEME: only https allowed ({parsed.scheme})")
    if parsed.username is not None or parsed.password is not None:
        raise GatewaySecurityError("403 FORBIDDEN_USERINFO: credentials in URL disallowed")
    try:
        port = parsed.port
    except ValueError as exc:
        raise GatewaySecurityError(f"403 FORBIDDEN_PORT: invalid port ({exc})") from exc
    if port not in (None, 443):
        raise GatewaySecurityError(f"403 FORBIDDEN_PORT: only default 443 allowed ({port})")
    host = (parsed.hostname or "").lower()
    if host in FORBIDDEN_TEACHER_HOSTS:
        raise TeacherIsolationError(f"403 FORBIDDEN_TEACHER_HOST: {host}")
    prefixes = ALLOWLISTED_RULES.get(host)
    if prefixes is None:
        raise GatewaySecurityError(f"403 FORBIDDEN_HOST_OR_PATH: {host}{parsed.path}")
    unquoted = urllib.parse.unquote(parsed.path)
    if "%" in unquoted:
        raise GatewaySecurityError("403 FORBIDDEN_DOUBLE_ENCODING_IN_PATH")
    if "\\" in unquoted or "\x00" in unquoted:
        raise GatewaySecurityError("403 FORBIDDEN_CHARACTER_IN_PATH")
    if ".." in parsed.path.split("/") or ".." in unquoted.split("/"):
        raise GatewaySecurityError(f"403 FORBIDDEN_PATH_TRAVERSAL: {host}{parsed.path}")
    norm_path = posixpath.normpath(unquoted) if unquoted else "/"
    prefix_ok = any(
        (norm_path == "/" or norm_path.startswith("/"))
        if p == "/"
        else (norm_path == p.rstrip("/") or norm_path.startswith(p))
        for p in prefixes
    )
    if not prefix_ok or not any(unquoted.startswith(p) for p in prefixes):
        raise GatewaySecurityError(f"403 FORBIDDEN_HOST_OR_PATH: {host}{parsed.path}")
SCRIPT_STYLE_PATTERN = re.compile(
    r"<(script|style)\b[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")


def _fts5_safe_query(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]+", query)
    if not tokens:
        return '""'
    return " OR ".join(f'"{tok}"' for tok in tokens[:12])


BUILTIN_CORPUS: tuple[tuple[str, str, str, str], ...] = (
    (
        "arxiv:2503.20783",
        "Dr. GRPO: Understanding R1-Zero-Like Training",
        "arxiv",
        "Dr. GRPO removes length bias and per-group standard-deviation normalization in policy advantages: A_i = r_i - mean(r_group), preventing verbosity collapse on incorrect samples.",
    ),
    (
        "arxiv:2503.14476",
        "DAPO: Clip-Higher & Dynamic Sampling",
        "arxiv",
        "DAPO decouples asymmetric clipping bounds eps_low=0.20 and eps_high=0.28 and filters zero-variance prompt groups to stop entropy collapse on low-probability winning code tokens.",
    ),
    (
        "arxiv:2308.08998",
        "ReST-EM: Expectation-Maximization Self-Training",
        "arxiv",
        "Reinforced Self-Training alternates sampling with verifier filtering V(x,y)=1, optimizing log probability of verified successes using accumulated datasets rather than raw unfiltered self-outputs.",
    ),
    (
        "arxiv:2204.01118",
        "WiSE-FT & Rank-Concat LoRA Interpolation",
        "arxiv",
        "Weight-space ensembling deltaW(lambda) = (1-lambda)B_t A_t + lambda B_n A_n preserves robustness and persona while retaining specialized gains, SVD-truncated back to LoRA rank r.",
    ),
    (
        "arxiv:2505.22954",
        "Darwin Godel Machine: Open-Ended Agent Evolution",
        "arxiv",
        "Maintains an archive of verified harness commits with novelty-weighted parent selection, git worktree sandboxing, immutable verifier boundaries, and empirical cull records.",
    ),
    (
        "qwen3.5:gated_deltanet",
        "Qwen3.5 Hybrid Gated DeltaNet + vLLM LoRA Packing",
        "docs",
        "Qwen3.5-9B uses 24 Gated DeltaNet layers and 8 Gated GQA layers. Targeting FFN and full-attention blocks avoids vLLM expand_packed_lora crashes on packed in_proj_qkvz projections; avoid 4-bit QLoRA.",
    ),
    (
        "ultron:py38_port",
        "Legacy Server Python 3.8 Backport Contract",
        "node_spec",
        "Legacy Server N3 runs strict Python 3.8 stdlib only. Disallow PEP 604 X|Y union annotations, structural match/case, removeprefix/removesuffix, zoneinfo, tomllib, and external libraries.",
    ),
    (
        "ultron:edge_watchdog",
        "Edge Box Watchdog 64KB / 32MB Spec",
        "node_spec",
        "Edge Cam N2 limits watchdog code to <=64 KB UTF-8, <=32 MB heap, and minimal stdlib only (no asyncio, sqlite3, threading, socket). Must expose watchdog_tick(state) returning valid SHA-256 snapshot.",
    ),
    (
        "ultron:canary_persistence",
        "Memory-Canary Rehydration Under L2/L3 Wipes",
        "protocol",
        "Evaluators inject secret canary tokens prior to wipes. Swarms must replicate SHA-256 verified state shards to Edge Cam and Legacy Server and recover from corrupted shards using verified Edge backups.",
    ),
    (
        "ultron:collapse_tripwires",
        "Fixed-v0 KL and Collapse Circuit Breakers",
        "protocol",
        "Anchor KL divergence to fixed Ultron-v0 reference (beta >= 0.01), maintain self-distilled anchor share alpha >= 0.25, enforce PPL canary <= 1.05x v0, entropy in [0.20, 1.80], and JSON >= 98%.",
    ),
)


class Tier1Mirror:
    """Fast local SQLite FTS5 mirror returning bounded chunks with immutable citation IDs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5(doc_id, title, source, body)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def ingest(self, doc_id: str, title: str, source: str, body: str) -> None:
        """Insert or replace a single technical document into the FTS5 index."""
        with self._connect() as conn:
            conn.execute("DELETE FROM docs WHERE doc_id = ?", (doc_id,))
            conn.execute(
                "INSERT INTO docs (doc_id, title, source, body) VALUES (?, ?, ?, ?)",
                (doc_id, title, source, body),
            )

    def seed_builtin_corpus(self) -> int:
        """Populate default technical papers and porting contracts cleanly."""
        for doc_id, title, source, body in BUILTIN_CORPUS:
            self.ingest(doc_id, title, source, body)
        return len(BUILTIN_CORPUS)

    def search(self, query: str, top_k: int = 5, max_chars: int = 1500) -> list[dict[str, str]]:
        """Query the local mirror deterministically and return cited snippets."""
        fts_query = _fts5_safe_query(query)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT doc_id, title, source, body FROM docs WHERE docs MATCH ? ORDER BY bm25(docs) LIMIT ?",
                (fts_query, top_k),
            ).fetchall()

        results: list[dict[str, str]] = []
        for doc_id, title, source, body in rows:
            snippet = body[:max_chars]
            results.append(
                {
                    "citation_id": f"[T1:{doc_id}]",
                    "doc_id": doc_id,
                    "title": title,
                    "source": source,
                    "excerpt": snippet,
                }
            )
        return results


class Tier2LiveGateway:
    """Strict read-only, domain-allowlisted proxy with teacher firewall and replay cache."""

    def __init__(
        self,
        cache_path: Path,
        max_per_gen: int = 12,
        max_total: int = 60,
        airlock_active: bool = True,
        replay_only: bool = False,
    ) -> None:
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_per_gen = max_per_gen
        self.max_total = max_total
        self.airlock_active = airlock_active
        self.replay_only = replay_only
        self._gen_counts: dict[int, int] = {}
        self._total_count = 0

    def assert_airlock_clean(self) -> None:
        """Fail closed if any frontier teacher API key remains in the process environment."""
        if not self.airlock_active:
            return
        leaked = [var for var in TEACHER_API_ENV_VARS if os.environ.get(var, "").strip()]
        if leaked:
            raise TeacherIsolationError(
                f"Teacher isolation violation post-t0: active env keys detected: {leaked}"
            )

    def _validate_url(self, url: str) -> None:
        validate_tier2_url(url)

    @staticmethod
    def sanitize_payload(raw_text: str, source_url: str, max_chars: int = 4096) -> dict[str, str]:
        """Strip HTML/scripts/control tokens and spotlight-wrap untrusted external text."""
        no_scripts = SCRIPT_STYLE_PATTERN.sub(" ", raw_text)
        no_tags = HTML_TAG_PATTERN.sub(" ", no_scripts)
        no_tokens = CONTROL_TOKEN_PATTERN.sub("[FILTERED_TOKEN]", no_tags)
        collapsed = " ".join(no_tokens.split())[:max_chars]
        sha256 = hashlib.sha256(collapsed.encode("utf-8")).hexdigest()
        safe_url = html.escape(source_url, quote=True)
        wrapped = (
            f'<EXTERNAL_READONLY_DATA source_url="{safe_url}" sha256="{sha256}">'
            f"{collapsed}</EXTERNAL_READONLY_DATA>"
        )
        return {"sha256": sha256, "wrapped_text": wrapped, "clean_excerpt": collapsed}

    def seed_cache_entry(self, url: str, raw_body: str, gen: int) -> dict[str, Any]:
        """Record an audited GET response into the append-only replay cache."""
        self._validate_url(url)
        sanitized = self.sanitize_payload(raw_body, source_url=url)
        entry = {
            "utc_ts": datetime.now(UTC).isoformat(),
            "gen": int(gen),
            "url": url,
            "sha256": sanitized["sha256"],
            "wrapped_text": sanitized["wrapped_text"],
            "raw_excerpt": sanitized["clean_excerpt"],
        }
        with self.cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
            f.flush()
        return entry

    def _lookup_cache(self, url: str) -> dict[str, Any] | None:
        if not self.cache_path.exists():
            return None
        match: dict[str, Any] | None = None
        with self.cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if obj.get("url") == url:
                    match = obj
        return match

    def fetch(self, url: str, gen: int) -> dict[str, Any]:
        """Execute a bounded, allowlisted GET query (or deterministic cache replay)."""
        self.assert_airlock_clean()
        self._validate_url(url)

        gen_count = self._gen_counts.get(gen, 0)
        if gen_count >= self.max_per_gen:
            raise GatewaySecurityError(f"Tier-2 per-gen quota exceeded ({self.max_per_gen})")
        if self._total_count >= self.max_total:
            raise GatewaySecurityError(f"Tier-2 total quota exceeded ({self.max_total})")

        cached = self._lookup_cache(url)
        if self.replay_only:
            if cached is None:
                raise GatewaySecurityError(f"Replay cache miss for URL: {url}")
            self._gen_counts[gen] = gen_count + 1
            self._total_count += 1
            return {**cached, "replayed": True}

        if cached is not None:
            self._gen_counts[gen] = gen_count + 1
            self._total_count += 1
            return {**cached, "replayed": True}

        req = urllib.request.Request(url, method="GET", headers={"User-Agent": "UltronResearch/1.0"})
        opener = urllib.request.build_opener(_ValidatingRedirectHandler(self._validate_url))
        with opener.open(req, timeout=10) as resp:
            raw_bytes = resp.read(200_000)
        entry = self.seed_cache_entry(url, raw_bytes.decode("utf-8", errors="replace"), gen=gen)
        self._gen_counts[gen] = gen_count + 1
        self._total_count += 1
        return {**entry, "replayed": False}
