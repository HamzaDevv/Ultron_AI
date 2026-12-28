# Project Ultron (`PULSE-CRUCIBLE`) — Archived Pre-Registration Protocol

> **Not executed.** This protocol documents the original 7-day multi-generation A100/H100 study design. The Merkle root below is the one the L4 run used; later hardening changed it (see the ledger). The compact L4 `Qwen/Qwen3-4B` run in [../README.md](../README.md) and [../results/eval_scorecard.json](../results/eval_scorecard.json) is **exploratory** (single seed, 1 SFT round, within-family `SysDebug` split). Any post-`t=0` deviation is logged in [INTERVENTION_LEDGER.md](INTERVENTION_LEDGER.md).

## 1. Pre-Registered Hypotheses
* **H1 (Dual-Axis Climb):** `Full Ultron-vN` strictly outperforms `Ultron-v0` on both `S_sbx` (Sandbox Mastery) and `S_ext (System)` (External Coding/Agentic).
* **H2 (Mind × Body Synergy):** `Full Ultron-vN` composite score `S` exceeds `max(Weight-Only, Harness-Only)`.
* **H3 (Falsification Check — Raw vs. System):** `Harness-Only` evolution improves `S_ext (System)` without shifting `S_ext (Raw)` beyond noise (`|ΔS_ext(Raw)| < 1.5` points). A large jump in `Raw` invalidates isolation and triggers an audit.
* **H4 (No Model Collapse):** Every promoted checkpoint clears all 6 anti-collapse gates (fixed-`v0` KL, real-code PPL canary, Raw `pass@8`, entropy/`distinct-3`, JSON schema validity, and local persona fidelity).
* **H5 (Porting Transfer):** Sandbox porting scores (`Py3.8` / `Edge` / `Router` DSL) positively correlate with multi-file `SysDebug` gains.

## 2. Frozen Composite & Promotion Thresholds
* **Composite Score:** `S = 0.50 * S_sbx + 0.50 * S_ext(System)`
  * `S_ext`: unweighted mean of `MBPP+` (80 Gate / 80 Sealed `pass@1`), `LiveCodeBench-mini` post-cutoff (40/40 `pass@1`), `SysDebug` (30/30 success rate), `BFCL-Tool` (50/50 AST accuracy).
* **Promotion Gate (`v_t -> v_{t+1}`):** Candidate replaces incumbent iff ALL hold:
  1. `ΔS >= +1.5` points AND 10k-resample paired bootstrap 90% one-sided lower bound `> 0.0`.
  2. Non-regression: `ΔS_sbx >= -2.0`, `ΔS_ext(System) >= -1.0`, `ΔS_ext(Raw) >= -2.0`.
  3. Protocol & Collapse Gates: Tool JSON valid `>= 98.0%`, persona-leak in JSON `== 0`, local persona score `>= 0.80` (and `>= v0 - 0.05`), `pass@8 >= incumbent - 2.0`, real-code PPL canary `<= 1.05 * v0`, fixed-`v0` KL `<= 0.30` nats, `safety_violations == 0`.

## 3. Baseline & Air-Lock Artifact Registry *(Fill Before `t=0` Git Tag)*
| Artifact | Location | SHA-256 Digest | Locked At |
| :--- | :--- | :--- | :--- |
| `immutable_constitution` Merkle Root | Local Git + Colab | `a418c680b4cd03225a772da49cd3a49db19acb19bb7133f0bbc90daec20244f7` | Part-A Seal (Day 1) |
| Tier-1 Mirror DB (`tier1_mirror.sqlite`, `146` docs) | Google Drive / Bundle | `c898b45c8e3c02c7fc87387cfa62826d99f04b7963c3ccdad356c16d1a18249a` | Part-A Freeze (Day 1) |
| Gate Split (`gate.jsonl`, `200` tasks) | Google Drive / Bundle | `558920fa9b8c6c3b0299dc422f6233dd4832a7ed23fe063ae9c35b79c377c28d` | Part-A Freeze (Day 1) |
| Encrypted Sealed Split (`sealed.enc`, `200` tasks) | Google Drive / Bundle (Key Mac-only) | `18649779e5ed8b3767333ddcca1cff7d1ef81203609b0324130abaac822a23cd` | Part-A Encrypted (Day 1) |
| Real-Code PPL Canary (`ppl_canary.jsonl`, `500` files) | Google Drive / Bundle | `f3001d1c1ff16b9daf1853912e7a9b071ec4d1e4e26e9ad67a5496ebd53b793b` | Part-A Freeze (Day 1) |
| Stage-0 Genesis Dataset (verified) | Google Drive | `PENDING_PART_B_SYNTH` | — |
| Pre-`t=0` Provider API Usage Export Hash | Google Drive | `PENDING_AIRLOCK_EXPORT` | — |
