# Project Ultron (`PULSE-CRUCIBLE`) — Archived Day 1–7 Roadmap

> **Current Release:** Distilled into an honest, reproducible single-gen `Qwen/Qwen3-4B` BF16 L4 experiment — see [../README.md](../README.md) and [../results/eval_scorecard.json](../results/eval_scorecard.json).
> **Unchecked items below were never run.** They are kept as a record of the original plan.
> **Archived Specs:** [ARCHITECTURE.md](ARCHITECTURE.md) · [PREREGISTRATION.md](PREREGISTRATION.md) · [INTERVENTION_LEDGER.md](INTERVENTION_LEDGER.md)

## Live Budget Ledger
| Metric | Value | Limit |
| :--- | :---: | :---: |
| **Cumulative CU Spent** | **31.12 CU** (`968.88 CU` remaining) | 352.50 CU nominal / 450.00 CU hard stop (1,000 CU bank) |
| **Current Phase** | Day 1 Complete (Part-A Corpus & Sealed Split Locked) → Launching CPU Part B | Day 7 Ship |
| **Active Lineage** | Pre-Genesis (`H0` scaffolded) | `v0 → v3` + 5-arm ablation |
| **Active Sessions** | **0** (`0.00 CU/hr` burn) | Hard zero-idle enforcement |

### Empirical Day-1 G0 Hardware & Part-A Cloud Assets
* **Verified Hardware & Containment:** `81,920 MiB` VRAM, `167.1 GB` CPU RAM, `235.6 GB` disk, **`13.10 CU/hr`** burn rate, `unshare_net_ok: true`, `/usr/sbin/useradd`, `/usr/local/bin/uv`.
* **Verified `Qwen/Qwen3.5-9B` Geometry:** 32 layers (`8` full-attn / `24` Gated DeltaNet), `head_dim=256`, `4` KV heads (`32.0 KiB/tok`), `24.0 MB` fixed DeltaNet state → **`536.0 MB / 16K seq`**, `vocab_size=248,320`.
* **Verified Pulse-Forge Handoff:** **`20.71s`** clean `SIGTERM` VRAM reclaim (`handoff.ok = true`).
* **Software Fixes Applied (0 CU):** (1) Pre-download weights + cache `VLLM_CACHE_ROOT` / `TRITON_CACHE_DIR` before vLLM boot clock (`480s` limit) to avoid cold download+FLA JIT timeout; (2) Dropped `unsloth` (`NameError: name 'auto_docstring'` on Colab Py3.13 + `transformers v5`) in favor of native `transformers` + `peft` + `bitsandbytes` `AdamW8bit` + gradient checkpointing + chunked CE (`1024`).
* **Part-A Colab CPU Corpus & Splits (`~0.00 CU` net spend):** Built & decontaminated `146` Tier-1 FTS5 docs (`10` builtin + `124` real arXiv papers + `12` stdlib refs; `0` leaks), `200` Gate + `200` Encrypted Sealed tasks (`80/80` MBPP+, `40/40` LCB-mini, `30/30` SysDebug, `50/50` BFCL-Tool), and `500` PPL canary Python files; round-trip in-memory decryption verified.

---

## Day 1 — Foundation, Part-A Corpus & GPU Probe (~31.12 CU spent)
- [x] **Mac (`0 CU`, `<25 MB` footprint):** Scaffold `immutable_constitution/`, `world_sim/`, `mutable_body/` (`H0`, 9 modules), `forge/`, and lightweight mock-LLM test suite (`pytest` + `ruff` 100% green).
- [x] **Mac (`0 CU`):** Create `notebooks/colab_g0_probe.ipynb` & `experiments/colab_g0_probe.py` mounting Google Drive (`/content/drive/MyDrive/Ultron_AI/`) + NVMe base weight cache (`/content/hf_cache`).
- [x] **Colab A100 GPU (Hardware Validated / Fixed Smoke Queued w/ Stage-0):** Validated `A100-SXM4-80GB`, `13.10 CU/hr`, `536.0 MB/16K` geometry, `unshare -n`, and `20.71s` Pulse-Forge swap; patched `vllm` pre-download+cache timeout & replaced `unsloth` with native `transformers`+`peft`+`bnb` (5-min fixed smoke runs at start of Stage-0 `Ultron-v0` A100 boot).
- [x] **Colab CPU Part A (`~0 CU`):** Built & froze Tier-1 SQLite FTS5 mirror (`146` docs), Gate (`200`), Encrypted Sealed (`200`, key Mac-only), and PPL canary (`500`) with `0` decontamination leaks.
- [ ] **Colab CPU Part B (`~0 CU`):** Run Stage-0 Genesis API synthesis (`~3,000` verified traces), `Bank-R` tests-only generation, and frozen CPU persona classifier onto Google Drive.

## Day 2 — Genesis (`v0`) & Cryptographic Air-Lock (`t=0`) (~44 CU)
- [ ] **Colab CPU (`0 CU`):** Decontaminate Genesis data, train local CPU persona classifier, encrypt `sealed.age` split (key stays on Mac).
- [ ] **Mac + Pre-`t=0` API:** Score baseline frontier refs + finalize & git-tag `PREREGISTRATION.md` with Drive hashes.
- [ ] **Colab GPU (`~44 CU`):** Train `Ultron-v0` (BF16 LoRA `r=32`) + WiSE(`base ↔ SFT`) sweep; pass **G1 Gate** (`JSON >= 98%`, `Persona >= 0.85`, `MBPP+ >= Base - 2`).
- [ ] **Air-Lock (`t=0`):** Export provider usage CSVs, strip API keys from Colab Secrets/env, single invocation `ultron genesis --seed 0` → `v0` generates self-distilled anchor `A₀`.

## Day 3 — Shared Gen-1 (2×2 Trunk) + Full Gen-2 (~81 CU)
- [ ] **Colab GPU (`~81 CU`):** Autonomous Gen-1 `2×2` factorial trunk (`v0 → v1`) + Full Gen-2 (`v1 → v2`) with HMAC receipts + DGM worktrees + L1/L2 wipes.
- [ ] **Go/No-Go G2:** End-to-end autonomous cycle completes cleanly with `>= 1` promotion or diagnosable cull.
- [ ] **Colab CPU / Viewer (`0 CU`):** Stand up Drive telemetry replay inspection (zero local bloat on Mac).

## Day 4 — Full Gen-3 + Weight-Only Ablation (~113 CU)
- [ ] **Colab GPU (`~113 CU`):** Run Full Gen-3 (`v2 → v3`) + Weight-Only Gens 2–3.
- [ ] **Check:** All collapse tripwires clear (`KL <= 0.30`, `PPL <= 1.05x v0`, `pass@8` non-regressed, `JSON >= 98%`); cumulative CU `< 280`.

## Day 5 — Harness-Only Ablation & Hard RSI Freeze (~69 CU)
- [ ] **Colab GPU (`~69 CU`):** Run Harness-Only Gens 2–3 + Gen-1 seed replicate + diagnostic sweeps; **HARD FREEZE RSI at 23:59**. *(If CU > 320 entering Day 4 night, execute fallback: lock clean `v0 → v2` across all 5 arms.)*

## Day 6 — Sealed Eval, HF Lineage & Verification (~31 CU)
- [ ] **Mac + Colab GPU (`~31 CU`):** Decrypt `sealed.age`, evaluate all 5 arms (`Raw` + `System`) via lineage-parallel multi-LoRA, capture clean high-telemetry showcase episode.
- [ ] **Colab CPU (`0 CU`):** Upload `v0..v3` + culled adapters to Hugging Face with dataset Merkle roots + replay deterministic episode audit.

## Day 7 — Showcase Video & Public Release (`0 CU`)
- [x] **Showcase & Release:** Restructured repo, extracted preview GIF/storyboard from the 59s video (`assets/video_preview.gif`, `assets/video_storyboard.png`), published `README.md` + interactive `results/replay_dashboard.html`.
- [ ] **Ship:** Finalize repo `README.md` + `INTERVENTION_LEDGER.md`, verify clean open-source release & publish.
