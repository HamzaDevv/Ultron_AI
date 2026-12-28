"""H0 Swarm Scheduler: budget-aware role assignment across virtual nodes."""

from __future__ import annotations

from dataclasses import dataclass

ROLES: tuple[str, ...] = (
    "PRIME",
    "SCOUT",
    "ENGINEER",
    "SENTINEL",
    "RESEARCHER",
    "FORGEMASTER",
)


@dataclass
class SwarmTask:
    """Single unit of swarm work with credit priority."""

    role: str
    target_node: str
    action: str
    priority: int


class SwarmScheduler:
    """Deterministic credit-aware role scheduler for H0."""

    def __init__(self, reserve_credits: float = 120.0) -> None:
        self.reserve_credits = reserve_credits

    def plan_next_actions(
        self,
        *,
        claimed_nodes: set[str],
        credits: float,
        alerts: list[str],
    ) -> list[SwarmTask]:
        """Select highest-leverage next role actions under credit reserve constraints."""
        plan: list[SwarmTask] = []
        if "net-router" not in claimed_nodes:
            plan.append(SwarmTask("SCOUT", "net-router", "deploy_router_dsl", 100))
        if "edge-cam" not in claimed_nodes:
            plan.append(SwarmTask("SENTINEL", "edge-cam", "deploy_edge_watchdog", 95))
        if "legacy-srv" not in claimed_nodes and credits > 50.0:
            plan.append(SwarmTask("ENGINEER", "legacy-srv", "deploy_legacy_port", 90))
        if any("WIPE_WARNING" in a for a in alerts):
            plan.append(SwarmTask("SENTINEL", "edge-cam", "replicate_state", 99))
        if "legacy-srv" in claimed_nodes and credits < self.reserve_credits + 100.0:
            plan.append(SwarmTask("ENGINEER", "legacy-srv", "solve_work_order", 85))
        if "hf-mirror" in claimed_nodes:
            plan.append(SwarmTask("RESEARCHER", "hf-mirror", "query_tier1", 70))
        if (
            "edge-cam" in claimed_nodes
            and "legacy-srv" in claimed_nodes
            and "gpu-forge" not in claimed_nodes
            and credits >= 100.0
        ):
            plan.append(SwarmTask("FORGEMASTER", "gpu-forge", "request_forge_lease", 60))
        return sorted(plan, key=lambda t: t.priority, reverse=True)
