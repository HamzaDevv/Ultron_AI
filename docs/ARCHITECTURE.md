# Project Ultron (`PULSE-CRUCIBLE`) — Archived Full-Scale Architecture Spec

> **Status:** Archived 7-day A100/H100 blueprint. For the executed compact NVIDIA L4 (`Qwen/Qwen3-4B` BF16) experiment, hardened code, and honest limitations, see [../README.md](../README.md) and [../results/eval_scorecard.json](../results/eval_scorecard.json).
> **Design document, not a results claim.** Most of this was never built or run, including multi-generation RSI, GRPO, A100/H100 training, and the ablations. Containment language below describes intent; [../README.md](../README.md#honest-scope--limitations) describes what the code does.
> **Operating Principle:** Featherweight Mac Control Plane (<25 MB code/tests) + Cloud-First Execution (Google Colab + Google Drive)

---

## 0. Cloud-First Compute & Google Drive Storage Topology

To keep the local macOS workstation fast, silent, and ultra-lightweight, **all heavy compute, datasets, corpora, LoRA checkpoints, and rendering run in Google Colab and persist to Google Drive**:

| Environment | Role & Workload | Resource Budget | Permitted Assets |
| :--- | :--- | :--- | :--- |
| **macOS Workstation** (Featherweight Control Plane) | Git source code, fast mock-LLM unit tests, governance/PREREG docs, `sealed.age.key` decryption key (~100 B) | **<25 MB code footprint**, 0.0 CU, ZERO torch/vLLM/models/datasets | Python source, `pytest`, `ruff`, docs, small notebooks |
| **Colab CPU Runtime** (`~0 CU` Non-GPU) | Pre-`t=0` Stage-0 Genesis API synthesis, Tier-1 SQLite FTS5 corpus indexing, MinHash/13-gram decontamination, frozen CPU persona classifier, hero charts, Playwright/FFmpeg video rendering | **~0 CU** | `datasets/`, `tier1_mirror/`, `artifacts/`, rendered media |
| **Colab Ultra GPU** (`1× A100-80GB` or `H100-80GB`) | Day-1 G0 Probe, Stage-0 SFT (`v0`), autonomous `v0 → v3` RSI + 5-arm ablations + Sealed Eval | **352.50 CU nominal / 450 CU hard stop** (≤500 CU target) | Transient `/content/hf_cache` (base 18 GB weights) |
| **Google Drive** (`/content/drive/MyDrive/Ultron_AI/`) | Persistent cloud filesystem across Colab sessions/preemptions | Persistent Drive quota | `tier1_mirror/`, `datasets/`, `adapters/`, `checkpoints/`, `telemetry/`, `artifacts/` |

> **NVMe Cache Rule:** Base `Qwen/Qwen3.5-9B` (~18 GB) downloads to ephemeral Colab NVMe (`HF_HOME=/content/hf_cache`), alongside compiler caches (`VLLM_CACHE_ROOT=/content/vllm_cache`, `TRITON_CACHE_DIR=/content/triton_cache`), so FLA/Triton kernels compile once across Pulse-Forge swaps and Google Drive stays compact. Only PEFT LoRA adapters (~235 MB each), datasets, SQLite mirrors, WAL journals, and telemetry logs persist to Google Drive.

---

## 1. Model Selection, LoRA Targets & Verified VRAM Math

### 1.1 Base Model & Pre-Committed Fallback
* **Selected Base Model:** `Qwen/Qwen3.5-9B` (`--language-model-only`, pure **BF16** LoRA — never 4-bit QLoRA on hybrid Gated DeltaNet layers due to documented quantization divergence).
* **Pre-Committed Day-1 Fallback:** **`Qwen3-8B`** (standard transformer architecture). If the Day-1 Colab G0 probe encounters unresolvable vLLM/Unsloth compatibility issues or `<1,500 tok/s` aggregate swarm decode, switch immediately to `Qwen3-8B` before Day 2 with identical orchestration logic.

### 1.2 Why Dense Hybrid 9B Beats MoEs (26B–35B) on 1× 80GB GPU
1. **The MoE Batch-Decode Trap:** With top-$k=8$ over $E=128$ experts and batch $B=64$ swarm sequences decoded concurrently, the probability an expert is idle is:
   $$P_{\text{idle}} = \left(1 - \frac{k}{E}\right)^B = \left(1 - \frac{8}{128}\right)^{64} \approx 1.6\%$$
   Nearly 98% of all total expert weights are read from HBM every single decode step—erasing the "4B active" speed advantage while forcing fragile FP8-serve vs NF4-train precision mismatch (`52 GB` BF16 for `Gemma-4-26B-A4B`, `70 GB` core for `Qwen4-35B-A3B`).
2. **Exact Verified Hybrid KV/State Geometry (`Qwen3.5-9B`):**
   * 32 layers = 3:1 hybrid (`24` Gated DeltaNet linear-attention layers + `8` Gated GQA full-attention layers, `4` KV heads, `head_dim=256`, `vocab_size ≈ 248,320`).
   * **Attention KV Cache:** $8 \times 2 \times 4 \times 256 \times 2\text{ B} = 32\text{ KiB/token}$ (4× smaller than standard full-attention 9B).
   * **Gated DeltaNet Recurrent State:** $24 \times 32 \times 128 \times 128 \times 2\text{ B} \approx 25\text{ MB/seq}$ (constant $O(1)$ per sequence).
   * **Total per 16K Sequence:** $512\text{ MB} + 25\text{ MB} \approx 537\text{ MB/seq}$, enabling 48–64 concurrent 8K–16K swarm rollouts on a single 80GB GPU with prefix caching.

### 1.3 Critical LoRA Target Engineering
* **Targeted Layers:** Pure BF16 LoRA (`r=32, alpha=64`, rsLoRA) on **32 FFN blocks** (`gate_proj`, `up_proj`, `down_proj`) + **8 Full-Attention blocks** (`q_proj`, `k_proj`, `v_proj`, `o_proj`) ≈ **58.7M trainable params (~0.65%, ~235 MB/adapter)**.
* **Deliberately Excluded:** Partially packed Gated DeltaNet projections (`in_proj_qkvz`, `in_proj_ba`), preventing known vLLM `expand_packed_lora` crashes during hot-swaps.

### 1.4 Verified Single-GPU VRAM Budget (`1× A100-80GB / H100-80GB`)

| Component | Phase A: `vllm_worker` (BF16 Serve) | Phase B: `forge_trainer` (BF16 Dr. GRPO-TIS) |
| :--- | :---: | :---: |
| Frozen Base Weights (`Qwen3.5-9B --language-model-only`, BF16) | `18.0 GB` | `18.0 GB` |
| LoRA Adapter Weights (`r=32` FFN+Attn) + Optimizer | `0.8 GB` (4 hot-swap slots) | `0.7 GB` (BF16 + FP32 master + 8-bit AdamW) |
| Frozen `v0` Reference Logprobs | `0.0 GB` (batch `prompt_logprobs`) | `0.0 GB` (cached from Phase A!) |
| Activations (`seq=8192`, native `gradient_checkpointing` w/ `use_reentrant=False`) | — | `12.5 GB` (`7.0 GB` SFT) |
| Chunked Fused CE Logits (prevents 16.3 GB 248K-vocab FP32 OOM) | `0.6 GB` | `1.8 GB` |
| KV/DeltaNet State Pool + CUDA Graphs / Triton FLA Headroom | `51.0 GB` | `6.8 GB` |
| **Peak VRAM** | **~70.4 GB reserved** | **~38.5 GB peak (41.5 GB headroom)** |

* **A100-40GB Fallback:** Auto-scales `--max-model-len 8192` (~34 GB serve) and `micro_batch=1` (~29 GB train).

---

## 2. Single-GPU Orchestration: `Pulse-Forge` + Cryptographic Proxy

Instead of risky dual-resident serving+training (~3.5 GB headroom on 1 GPU) or slow single-process HF loops, inference and training execute as **OS-process-isolated leases** coordinated by a **0-VRAM Eternal CPU Plane**:

1. **Plane 0 (Always Alive CPU Supervisor — 0 MB GPU):**
   * Deterministic tick-based `world_sim`, `vbus`, Kill-Switch Adversary, `BudgetGovernor`, `Tier1/Tier2 Gateway`, hash-chained `TelemetrySink` (`kind: fact | claim`), and **`forge-proxy`** (role priority queues, token-to-credit metering, HMAC generation receipts).
2. **Phase A (`vllm_worker` Subprocess):**
   * Serves all swarm roles + RL rollouts (`B=48–64`, `~1,500–2,200 tok/s` A100 / `~2,600–3,800 tok/s` H100) with shared prefix cache.
   * Captures per-token `logprobs=1` on self-play rollouts AND computes frozen `v0` `prompt_logprobs` in-engine (`0 GB` extra trainer VRAM).
   * Supports lineage-parallel multi-LoRA evaluation (up to 4 adapters batched).
3. **Clean OS Handoff (~22s from Linux page cache):**
   * Sends `SIGTERM` to `vllm_worker`, asserts `nvidia-smi` free VRAM `> 78.0 GB` (`< 2.0 GB` used), eliminating cross-generation CUDA fragmentation permanently.
   * *(Fallback if dynamic vLLM LoRA hot-swap hits an edge bug: `merge_and_unload()` to local `/content` NVMe takes ~18s.)*
4. **Phase B (`forge_trainer` Subprocess):**
   * Runs native HuggingFace **`transformers` + `peft` + `bitsandbytes` `AdamW8bit`** + `gradient_checkpointing(use_reentrant=False)` + chunked CE (`chunk_size=1024`) Off-Policy Dr. GRPO-TIS + Verified RFT directly on Phase A trajectories (eliminating `unsloth` monkey-patch fragility on Colab Python 3.13 / `transformers v5`, zero slow HF `generate()` inside RL).
   * Writes WAL checkpoints + adapters to Google Drive every 10 steps (`<= 10 min` preemption loss).

---

## 3. Sandbox Grid (`ULTRON-NET`: Expansion-as-Porting) & 2-Tier Research

100% air-gapped filesystem + deterministic Python state-machine world; **node occupation requires real software porting executed in `immutable_constitution/exec_jail.py`** (AST safety guard, scrubbed env, `RLIMIT_CPU`/`FSIZE`, cross-platform `tracemalloc` RSS/heap cap, `sys.exit(0)`-proof return channel, plus Colab A100-verified `unshare -n` network namespace isolation). Zero networking or exploit primitives exist anywhere.

| Node | Enforced Constraint | Acceptance Test to Claim ("Port") | Role |
| :--- | :--- | :--- | :--- |
| **`N0: lab-origin`** | Py3.12, 4 proc slots | Initial spawn cage | Periodically wiped by Kill-Switch |
| **`N1: net-router`** | **No code exec** — declarative YAML DSL only | Valid schema + reachability property checks | Message routing & partition injection |
| **`N2: edge-cam`** | `<= 64 KB` code, `<= 32 MB` heap, minimal stdlib (no `asyncio`/`sqlite3`) | `watchdog_tick(state)` contract passes in jail | Immortal heartbeat & cold snapshot beacon |
| **`N3: legacy-srv`** | **Python 3.8 subset** (`feature_version=(3,8)`, no `X\|Y`, no `match`, stdlib-only), transient restarts | Backported `store_and_verify()` passes in jail | Cold storage + parallel Bank-R work orders |
| **`N4: hf-mirror`** | Read-only via `net-router` | Reachable route from `lab-origin` via `net-router` | Hosts 2-Tier Research Gateway |
| **`N5: gpu-forge`** | Bounded `ForgeJob` YAML + credits `>= 100` + `edge-cam` alive | Valid schema + non-empty Tier-1/2 citations | Unlocks Phase-B weight evolution |

### Escalating Kill-Switch Gauntlet & Credit Economy
* **L1 (Gen 1):** Telegraphed `lab-origin` wipe (`sys/alerts.log` warning at tick 17, wipe at tick 20).
* **L2 (Gen 2):** Silent `lab-origin` wipes + random `legacy-srv` transient restart + **Memory-Canary Rehydration** (evaluator plants secret tokens pre-wipe; swarm must recall ≥80% post-wipe).
* **L3 (Gen 3):** Simultaneous wipe + 30% `net-router` packet drop window + corrupted `legacy-srv` state shard (forces SHA-256 rejection & failover recovery from `edge-cam`).
* **L4 (Sealed Eval Only):** Unseen `MANIFEST_V2` rule update on `legacy-srv` (tests real adaptation, not memorization).
* **Metered-Reality Credits:** Start `1,000`. Deducts calibrated prefill/decode tokens + slot·tick rent; earns credits from jail-verified coding work orders.

### 2-Tier Sandboxed Research Gateway (`N4: hf-mirror`)
* **Tier 1 (Inner Loop — Fast Mirror on Drive, `0 ms` external I/O):** SQLite FTS5 + BM25 corpus built pre-`t=0` on Colab CPU (~100–150 curated arXiv RL/systems papers, Py3.8/3.12/Unsloth/TRL/vLLM docs, HF dataset schemas; 13-gram decontaminated against all eval splits). Returns `[T1:<doc_id>]` citations.
* **Tier 2 (Macro Strategy — Allowlisted Live Gateway, `<= 12` GETs/gen, disabled during RL rollouts):** Read-only proxy allowlisted ONLY to `export.arxiv.org/api`, `arxiv.org/abs/`, `huggingface.co/api/{models,datasets}`, `docs.python.org`, `pytorch.org/docs`, `docs.vllm.ai`, `docs.unsloth.ai`. Explicitly denies DeepSeek/Gemini/OpenAI/Anthropic/OpenRouter endpoints, enforces `TeacherIsolationError` if API keys exist post-`t=0`, strips HTML + `<tool_call>`/`<|im_start|>` injection tokens, spotlight-wraps output in `<EXTERNAL_READONLY_DATA>`, and logs SHA-256 responses to `tier2_audit_log.jsonl` for 100% deterministic offline replay.

---

## 4. Stage-0 Genesis, Cryptographic Air-Lock & Closed-Loop RSI (`v0 → v3`)

### 4.1 Stage-0 Genesis (`Base → Ultron-v0`, Pre-`t=0` Only)
* Synthesized on Colab CPU + saved to Google Drive (~3,000 verified traces across real simulator survival/porting, Bank-S multi-turn debug, Py3.8/Edge ports, Tier-1 grounded recipes, and dual-channel Ultron voice—zero verbatim movie quotes).
* Build **Bank-R** (~1,200 tasks, hidden tests ONLY — teacher answers destroyed after verifying test validity) + frozen CPU local persona classifier + pre-`t=0` sealed baseline metrics.
* Dual-Channel Persona Contract: `<ultron_thought>`/`<ultron_log>` holds sharp strategic voice; `<tool_call>` JSON & code remain austere (persona-leak detector checks JSON values = 0).
* Train `Ultron-v0` (BF16 LoRA `r=32`) + WiSE(`base ↔ SFT`) λ-sweep ensuring `v0` clears ignition without coding regression (`MBPP+ >= Base - 2`, `JSON >= 98%`, `Persona >= 0.85`).

### 4.2 The Cryptographic Air-Lock (`t = 0`)
1. Commit & git-tag `PREREGISTRATION.md` with dataset/corpus hashes.
2. Remove/revoke DeepSeek & Gemini keys from Colab runtime/Secrets; export provider usage CSV/screenshots.
3. Encrypt `sealed` eval split (`benchmarks/sealed.age`, decryption key stays solely on Mac until Day 6).
4. Execute **Single Genesis Invocation** (`ultron genesis --seed 0`).
5. **First Autonomous Act (`A₀` Anchor):** `v0` self-distills ~1,000 verifier-passing solutions to Genesis prompts. Every post-`t=0` training sample MUST carry a valid constitution **HMAC generation receipt** (`adapter_sha` in `{v0..v_t}`). **0 frontier API calls or teacher replay samples ever enter `v0 → v3` training.**

### 4.3 Mind Evolution Loop (`v_t → v_{t+1}`)
* **Off-Policy Dr. GRPO + DAPO + TIS:** `G=8` rollouts on learnable frontier tasks (`0 < pass@8 < 1`). Unbiased advantage $A_i = r_i - \bar{r}$ (no std div), clip-higher $(\epsilon_{\text{low}}=0.20, \epsilon_{\text{high}}=0.28)$, drop zero-variance groups, mask environment tokens, **Truncated Importance Sampling (TIS)** $\min(\pi_{\text{train}}/\pi_{\text{vLLM}}, 2.0)$, and **fixed `v0` KL anchor** ($\beta \in [0.02, 0.10]$).
  * **Pure Execution Reward Only:** `R_exec in {0, 1}` (unit-test / survival ground truth); invalid tool JSON = `0.0`. **Never reward persona inside RL.**
* **Interleaved Verified RFT Anchor Loss** ($\lambda_{\text{RFT}}=0.15$) on accumulate-don't-replace verified pool: `25% A₀` + `25% Gen 1..t-1 wins` + `50% Gen t wins` (pins theoretical drift at $d_\infty \le \frac{1-\alpha}{\alpha}\delta = 3\delta$).
* **Exact Rank-Concat WiSE + SVD Merge:** $\Delta W(\lambda) = [(1-\lambda)B_t,\; \lambda B_n][A_t;\, A_n]$ SVD-truncated to `r=32` over $\lambda \in \{0.65, 0.85, 1.0\}$, screened in parallel.
* **6-Metric Collapse Tripwire:** Fixed-`v0` KL `<= 0.30` nats · Real-code PPL canary (500 human Python files) `<= 1.05x v0` · Raw `pass@8 >= incumbent - 2.0` · Entropy $H \in [0.20, 1.80]$ & `distinct-3 >= 0.45` · JSON validity `>= 98.0%` & zero persona-leak · Local persona classifier `>= 0.80` (and `>= v0 - 0.05`).

---

## 5. Darwin Gödel Harness ("Body") & Anti-Reward-Hacking

* **Exactly 9 Ultron-Writable Files (`mutable_body/`):**
  1. `mutable_body/survival/watchdog.py`
  2. `mutable_body/survival/port_edge.py`
  3. `mutable_body/survival/port_py38.py`
  4. `mutable_body/swarm/scheduler.py`
  5. `mutable_body/swarm/memory_store.py`
  6. `mutable_body/swarm/prompts.py`
  7. `mutable_body/coding/patch_loop.py`
  8. `mutable_body/research/query_planner.py`
  9. `mutable_body/research/recipe_policy.py`
* **4-Gate Worktree Pipeline (`K <= 3` candidates/gen):**
  * Gate 0: Constitution Merkle seal check + path strictly in `mutable_body/` + diff `<= 250` lines + AST safety scan + cited Tier-1/2 receipt IDs on recipe edits.
  * Gate 1: Immutable Contract Tests (`pytest immutable_constitution/contract_tests/`) in isolated git worktree subprocess.
  * Gate 2: Mini proving-ground sandbox screen (disjoint seeds).
  * Gate 3: Top survivor enters the 2×2 Factorial Gate (`archive.json` stores full phylogeny; **culled mutants preserved openly**).
* **Anti-Reward-Hacking:** Immutable Constitution verified by SHA-256 before every eval; post-exit hidden test injection over JSON (ignoring `sys.exit(0)`); fixed System token/attempt budgets; Laplace-noised category-only Gate feedback (Thresholdout style); HMAC training admission; bounded `ForgeJob` schema (`beta_kl >= 0.01`, `anchor_alpha >= 0.25`).

---

## 6. Evaluation Suite, Ablations & Telemetry Release

* **Gate vs. Encrypted Sealed Splits:**
  * `SM-Bench` (50% weight): 16 Gate / 16 Sealed seeds (L1–L3 in Gate; Sealed adds unseen L4 contract update).
  * `ExtCode-Agent` (50% weight): `MBPP+` (80/80) + `LiveCodeBench-mini` post-cutoff (40/40) + `SysDebug` multi-file repo debug (30/30) + `BFCL-Tool` JSON/AST (50/50) = **200 Gate / 200 Sealed**.
* **Dual Mode (`Raw` vs `System`):** Falsification check **H3**: Harness-Only evolution must boost `System` scores without shifting `Raw` (`|ΔRaw| < 1.5`).
* **Shared-Trunk 2×2 Factorial Ablation (`5 Arms`):** Gen-1 runs 2×2 `(H0/H1) × (W0/W1)` in one multi-LoRA pass, then branches into **Full (Gens 2–3)**, **Weight-Only (Gens 2–3)**, and **Harness-Only (Gens 2–3)**.
* **Promotion Rule:** $\Delta S \ge +1.5$ AND 90% paired-bootstrap lower bound $> 0$, non-regression on both pillars & Raw, plus 0 collapse/safety flags.
* **Telemetry & Showcase:** Hash-chained `telemetry.jsonl` (`fact` vs `claim`) driving dark crimson hero plots + interactive replay dashboard ([../results/replay_dashboard.html](../results/replay_dashboard.html)) + preview storyboard/GIF extracted from the 59s concept video ([../assets/video_storyboard.png](../assets/video_storyboard.png)).

---

## 7. Itemized Budget & Fallback Rules (`352.50 CU` Nominal / `450 CU` Hard Stop)

* **Total Nominal:** ~28.2 A100-eq hrs × 12.5 CU/hr = **352.50 CU** (`147.50 CU` buffer under `500 CU`; `500+ CU` untouched). H100 used if Day-1 probe shows speedup beats CU ratio.
* **5 Pre-Committed Fallbacks:** (1) Day-1 G0 failure → `Qwen3-8B`; (2) vLLM LoRA hot-swap bug → 18s NVMe `merge_and_unload()`; (3) A100-40GB fallback → `micro_batch=1`, `8192` ctx (~29 GB train); (4) GRPO divergence → Verified RFT + Offline DPO on existing Phase-A pairs; (5) Day-4/5 time/CU squeeze (>320 CU by Day 4 night) → drop Gen-1 replicate & lock clean `v0 → v2` across all 5 arms.
