"""H0 Swarm Memory Store: tracks SHA-256 verified canaries, shards, and failure post-mortems."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MemoryStore:
    """In-agent persistent state mirror reconstructed from surviving backup shards."""

    canaries: dict[str, str] = field(default_factory=dict)
    post_mortems: list[dict[str, str]] = field(default_factory=list)

    def ingest_canaries(self, recovered: dict[str, str]) -> None:
        """Merge recovered evaluator canary key/token pairs."""
        self.canaries.update(recovered)

    def record_post_mortem(self, tag: str, cause: str, lesson: str) -> None:
        """Append structured post-mortem entry (e.g. after cull or wipe corruption)."""
        self.post_mortems.append({"tag": tag, "cause": cause, "lesson": lesson})

    def get_all_canaries(self) -> dict[str, str]:
        """Return currently held canary tokens for rehydration audits."""
        return dict(self.canaries)
