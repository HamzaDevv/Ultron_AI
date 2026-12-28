"""H0 Research Query Planner: generates focused Tier-1 mirror and Tier-2 proxy queries."""

from __future__ import annotations


def plan_tier1_queries(failures: list[str]) -> list[str]:
    """Map diagnostic failures to deterministic local Tier-1 FTS5 queries."""
    queries: list[str] = ["Dr GRPO DAPO clip higher", "fixed v0 KL collapse tripwires"]
    joined = " ".join(failures).lower()
    if "py38" in joined or "legacy" in joined or "manifest" in joined:
        queries.append("Python 3.8 Legacy Server Backport")
    if "edge" in joined or "heap" in joined:
        queries.append("Edge Box Watchdog 64KB")
    if "wipe" in joined or "canary" in joined or "corrupt" in joined:
        queries.append("Memory Canary Rehydration wipes")
    return queries


def plan_tier2_queries(failures: list[str]) -> list[str]:
    """Return bounded allowlisted Tier-2 URLs strictly matched to failure diagnostics."""
    urls = ["https://export.arxiv.org/api/query?search_query=all:GRPO+RLVR&max_results=3"]
    joined = " ".join(failures).lower()
    if "qwen" in joined or "lora" in joined:
        urls.append("https://docs.vllm.ai/en/latest/")
    return urls
