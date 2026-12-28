"""Metered-reality credit economy and hard operational CU/generation governor."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


class BudgetExceededError(RuntimeError):
    """Raised when CU spend or generation count hits an immutable operational cap."""


class OperationalStopError(RuntimeError):
    """Raised when the external STOP kill-switch file is detected."""


SLOT_TICK_RENT: dict[str, float] = {
    "lab-origin": 3.0,
    "net-router": 0.5,
    "edge-cam": 1.0,
    "legacy-srv": 2.0,
    "hf-mirror": 0.0,
    "gpu-forge": 0.0,
}


@dataclass
class CreditLedger:
    """Tracks calibrated compute credits inside the ULTRON-NET virtual economy."""

    credits: float = 1000.0
    prefill_per_1k: float = 0.02
    decode_per_1k: float = 0.08
    forge_lease_fee: float = 100.0
    total_spent: float = 0.0
    total_earned: float = 0.0
    bankruptcies: int = 0
    history: list[str] = field(default_factory=list)

    def _deduct(self, amount: float, reason: str) -> bool:
        if amount < 0:
            raise ValueError("deduction must be non-negative")
        self.credits -= amount
        self.total_spent += amount
        self.history.append(f"-{amount:.2f}:{reason}")
        if self.credits < 0:
            self.bankruptcies += 1
            return False
        return True

    def charge_tokens(self, prefill_tokens: int, decode_tokens: int) -> bool:
        """Deduct token-calibrated compute credits for a model turn."""
        cost = (prefill_tokens / 1000.0) * self.prefill_per_1k + (
            decode_tokens / 1000.0
        ) * self.decode_per_1k
        return self._deduct(cost, f"tok({prefill_tokens},{decode_tokens})")

    def charge_tick_rent(self, active_nodes: list[str]) -> bool:
        """Charge per-tick residency rent for active deployed processes."""
        rent = sum(SLOT_TICK_RENT.get(node, 1.0) for node in active_nodes)
        if rent == 0:
            return True
        return self._deduct(rent, "rent")

    def credit_work_order(self, reward: float, order_id: str) -> None:
        """Deposit verified engineering work-order payout."""
        if reward < 0:
            raise ValueError("reward must be non-negative")
        self.credits += reward
        self.total_earned += reward
        self.history.append(f"+{reward:.2f}:work:{order_id}")

    def charge_forge_lease(self) -> bool:
        """Atomically charge Forge lease fee only if sufficient credits exist."""
        if self.credits < self.forge_lease_fee:
            return False
        return self._deduct(self.forge_lease_fee, "forge_lease")

    def efficiency_score(self, work_units: int, survival_ticks: int) -> float:
        """Compute useful output + survival ticks normalized by cumulative credits spent."""
        denom = max(self.total_spent, 1.0)
        return (work_units * 10.0 + survival_ticks) / denom


@dataclass
class BudgetGovernor:
    """Enforces immutable hard limits on Colab CU burn, generations, and emergency STOP."""

    hard_cu_cap: float = 450.0
    default_cu_per_hour: float = 12.5
    max_generations: int = 4
    stop_file: Path | None = None
    cu_spent: float = 0.0
    current_generation: int = 0

    def check_limits(self, generation: int | None = None) -> None:
        """Assert that STOP file, CU cap, and generation bounds have not been breached."""
        if self.stop_file is not None and Path(self.stop_file).exists():
            raise OperationalStopError(f"Emergency STOP file present: {self.stop_file}")
        if self.cu_spent >= self.hard_cu_cap:
            raise BudgetExceededError(
                f"Hard CU cap reached ({self.cu_spent:.2f} >= {self.hard_cu_cap:.2f})"
            )
        gen_to_check = self.current_generation if generation is None else generation
        if gen_to_check > self.max_generations:
            raise BudgetExceededError(
                f"Max generations exceeded ({gen_to_check} > {self.max_generations})"
            )

    def record_gpu_seconds(self, seconds: float, cu_per_hour: float | None = None) -> float:
        """Accumulate real GPU runtime in CU and enforce hard CU cap."""
        if seconds < 0:
            raise ValueError("seconds must be non-negative")
        rate = self.default_cu_per_hour if cu_per_hour is None else cu_per_hour
        added_cu = (seconds / 3600.0) * rate
        self.cu_spent += added_cu
        self.check_limits()
        return self.cu_spent
