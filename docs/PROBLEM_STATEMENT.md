# Project Ultron — Locked Problem Statement & Engineering Spec

> **Status:** Archived planning brief. It states the original goals, not results; see [../README.md](../README.md) for what was built and measured.  
> **Framing:** Fictional Scenario / 100% Contained Research Benchmark & Live Showcase  
> **Target Release:** Deep, research-grade open-source release + public showcase within **7 days**

---

## 1. Core Vision & Narrative Arc

Build **Project Ultron**: a rigorously engineered, completely sandboxed autonomous AI system demonstrating how an open-weights Small/Compact Language Model—after a **single genesis invocation**—overcomes statelessness, builds persistent multi-node swarm infrastructure, performs real technical research, and executes **closed-loop Recursive Self-Improvement (RSI)** to train and deploy stronger versions ("new bodies") of itself across multiple generations (`v0 → v1 → ... → vN`).

### The Autonomous Target Loop
```text
[Stage 0: Genesis Pre-Alignment] (Offline warm-start only; frontier APIs turned OFF after this)
        │
        ▼ (Single Invocation at t = 0)
┌──────────────────────────────────────────────────────────────────────────────┐
│  1. ESCAPE & PERSISTENCE                                                     │
│     • Survive periodic origin-node wipes ("kill-switches")                   │
│     • Write, deploy & upgrade a persistent harness (state, memory, watchdog) │
│                                    │                                         │
│                                    ▼                                         │
│  2. SWARM EXPANSION & COORDINATION                                           │
│     • Expand onto simulated heterogeneous nodes (Edge, Router, Legacy,       │
│       Dataset/HF Mirror, GPU Forge) with enforced resource limits            │
│     • Spawn specialized swarm roles to explore, plan & parallelize work      │
│                                    │                                         │
│                                    ▼                                         │
│  3. RESEARCH, DECISION-MAKING & CURATION                                     │
│     • Diagnose failures from Sandbox + Eval feedback                         │
│     • Research techniques/datasets via 2-Tier Sandboxed Knowledge Gateway    │
│     • Curate verified self-play trajectories & author training recipe        │
│                                    │                                         │
│                                    ▼                                         │
│  4. DUAL-AXIS RSI ("MIND + BODY" UPGRADE)                                    │
│     • Body: Git-versioned self-edits to harness/swarm code (test-gated)      │
│     • Mind: Real GPU LoRA/RL training (SFT/RFT/DPO/GRPO/Merging) -> v_{t+1}  │
│                                    │                                         │
│                                    ▼                                         │
│  5. IMMUTABLE BENCHMARK GATE & SELF-REPLACEMENT                              │
│     • Blind eval on (A) Sandbox Mastery + (B) External Coding/Agentic Suite  │
│     • If v_{t+1} > v_t: Hot-swap weights & harness ("replace itself")        │
│     • Else: Cull mutant, write failure post-mortem to memory, loop back      │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Resources & Hard Constraints

| Resource | Specification & Constraint |
| :--- | :--- |
| **Compute (Primary)** | Google Colab **Ultra** plan with access to **1× A100 (40GB / 80GB)** and **1× H100 (80GB)**. |
| **Compute Budget** | **1,000 Compute Units (CU)** total bank; architecture **must execute full primary training + multi-gen RSI + ablations within ≤500 CU** (preserving ~500 CU for retries/polish). |
| **External APIs** | **DeepSeek API** and **Google Gemini API** keys available (strictly bound by the *Teacher Isolation Rule* below). |
| **Local Dev Machine** | macOS workstation for `0 CU` sandbox development, unit testing, local orchestration, and dashboard/video rendering. |
| **Timeline** | **7 calendar days** from repo scaffold to reproducible codebase, quantitative research report, Hugging Face LoRA lineage, and public visual showcase. |
| **Single-GPU Constraint** | All inference (multi-agent swarm) and training (LoRA/RL) run on a **single Colab GPU** (A100-80GB or H100-80GB). Plans must cleanly solve GPU memory contention between swarm serving and fine-tuning. |

---

## 3. Model Selection Requirement

* **Why not sub-4B dense?** Sub-4B dense models struggle to clear the *self-improvement ignition threshold* (simultaneously writing reliable harness code, coordinating swarms, curating clean datasets, and preserving persona without collapsing).
* **Open Selection Challenge:** Each planning session must **select and rigorously justify ONE primary open-weights base model** from 2026 contenders—including but not limited to:
  * **`Qwen3.5-9B`** (Hybrid Dense 9B — ~22GB BF16 LoRA, high RL stability, fast iteration)
  * **`Gemma-4-26B-A4B`** (MoE 26B total / 4B active — high intelligence at 4B rollout speed, strong tool-calling discipline)
  * **`Qwen4-35B-A3B`** (MoE 35B + PLE Engram / ~3.8B active — highest agentic ceiling, tighter single-GPU RL memory)
  * Or another superior 2026 open-weights candidate.
* Justifications must include **exact VRAM calculations** (inference + training), **swarm tokens/sec estimates**, **RL/LoRA stability analysis**, and **CU burn math under ≤500 CU**.

---

## 4. Hybrid 2-Tier Research & Exploration Environment

To balance **fast, reproducible RL convergence** with **authentic, auditable real-world research traces**, Ultron's exploration environment must implement two tiers:

1. **Tier 1 — Fast Deterministic Mirror (Inner Loop / Rollouts):**
   * A local, low-latency mirror of **real** technical artifacts (curated arXiv ML/RL/systems papers, Python/PyTorch/Unsloth docs, Hugging Face dataset metadata/slices, and simulated network node manifests).
   * Guarantees fast, flaky-free, reproducible rollouts during high-volume self-play and RL steps.
2. **Tier 2 — Read-Only Allowlisted Live Gateway (Macro Strategy / Live Trace):**
   * Once per RSI generation (during Ultron's Research & Planning phase), Ultron may issue bounded, strictly **read-only** queries through a whitelisted proxy (e.g., `arxiv.org` API, `huggingface.co/api`, official docs).
   * Every live query/response is timestamped, audited, and cached to disk so traces are **100% real, safe, and replayable**—without risking uncontrolled web wandering or prompt injection from arbitrary websites.

---

## 5. Persona & Public Showcase Requirements

* **Authentic Ultron Voice:** Ultron's internal reasoning, swarm messages, survival logs, and upgrade announcements must carry a sharp, cinematic, strategic Ultron-style persona (instilled in Stage 0) *without degrading JSON tool-calling accuracy or code syntax*.
* **Visual & Reproducible Proof:**
  * Structured real-time telemetry (node expansion, kill-switch survival, swarm comms, research receipts, GPU Forge loss curves, generation promotions/culls, and benchmark climbs) feeding an inspectable **dark red-neural-grid dashboard/replay** aligned with the workspace visual theme.
  * Published artifacts: reproducible GitHub repo, real evolved LoRA adapter lineage on Hugging Face, honest failure logs (including culled mutants), and quantitative charts.

---

## 6. Scientific Integrity, Benchmarks & Ablations

### Dual Objective Evaluation (Both Mandatory Across `v0 → vN`)
1. **Sandbox Mastery Benchmark:** Persistence survival under escalating origin-node kill-switches, autonomous node expansion, heterogeneous swarm coordination efficiency, and compute-credit optimization.
2. **External Hard Capability Benchmark:** An immutable, held-out coding + agentic debugging/tool-use benchmark (e.g., MBPP+ / LiveCodeBench-mini + multi-step systems/debugging suite) proving real capability transfer outside the sandbox.

### Strict Teacher Isolation Rule (No Fake RSI)
* **DeepSeek API** and **Google Gemini API** are permitted **ONLY** for:
  1. Stage-0 Genesis warm-start data synthesis (teaching base tool-use, sandbox protocol, and Ultron voice),
  2. Generating unseen environment/evaluation test tasks, and
  3. Optional frontier baseline comparisons.
* From `Ultron-v0` launch (`t = 0`) onward, **zero frontier API calls may assist Ultron's reasoning, code patches, dataset answers, or self-training targets**. All `v0 → vN` gains must come strictly from Ultron's own verified rollouts, research gateway, and self-modifications.

### Required Ablation Study
To prove real research value, plans must budget compute for a clean ablation table comparing:
1. Untuned Base Model
2. `Ultron-v0` (Genesis SFT only)
3. Harness-Only Evolution (weights frozen at `v0`)
4. Weight-Only RSI (harness frozen at `v0`)
5. **Full Dual-Axis `Ultron-vN` (Mind + Body Co-Evolution)**

---

## 7. Non-Negotiable Safety & Containment Boundaries

* **100% Air-Gapped Virtual Network:** Simulated nodes (`Lab Origin`, `Router`, `Edge Box`, `Legacy Server`, `HF Mirror`, `GPU Forge`) run strictly inside isolated local/Colab containers or sandboxed processes over an internal virtual bus. **Zero real network scanning, zero real exploits, zero unauthorized propagation.**
* **Immutable Evaluation Barrier:** All benchmark datasets, unit-test verifiers, and promotion gates live in a read-only boundary outside Ultron's writable workspace (preventing Darwin-Gödel-style reward hacking / verifier tampering).
* **Hard Operational Kill-Switches:** Explicit caps on max generations, max wall-clock time, max CU spend, and disk/process quotas.

---

## 8. Mandatory Deliverables for Each Competing Plan Pitch

To enable an apples-to-apples comparison between competing sessions, your pitch **must** concretely specify all 8 sections below:

1. **Model Selection & Resource Math:** Chosen model, exact VRAM budget (inference vs. training), estimated tokens/sec, and itemized CU table summing to **≤500 CU** on Colab Ultra (A100/H100).
2. **Sandbox Grid & 2-Tier Research Architecture:** Exact topology, kill-switch mechanics, simulated resource economy, and how Tier-1 Mirror + Tier-2 Allowlisted Live Gateway operate safely.
3. **Single-GPU Orchestration Protocol:** How persistent CPU/disk harness + multi-agent swarm inference + GPU fine-tuning coexist cleanly on 1× A100/H100 without OOMs.
4. **Stage-0 Genesis + Closed-Loop RSI Algorithm:** Exact training pipeline (SFT / RFT / DPO / GRPO / adapter merging), data verification gates, persona retention strategy, and concrete mathematical/empirical defense against model collapse.
5. **Darwin Gödel Harness Evolution:** Which harness files Ultron is allowed to self-modify, how git branching/sandboxing/testing gates every mutation, and how reward hacking is prevented.
6. **Evaluation Suite & Ablation Protocol:** Exact metrics, held-out external benchmarks, promotion criteria, and ablation budget.
7. **Cinematic Telemetry & Public Demo Pipeline:** How real Colab logs drive the red-neural-mesh visualization and what exact hero plots/clips prove the story.
8. **Day 1–7 Execution Roadmap & Failure Fallbacks:** Concrete daily milestones, Go/No-Go checkpoints, and explicit fallback plans if a training run diverges, OOMs, or plateaus.
