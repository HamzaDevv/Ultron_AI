"""CLI-native Day-1 Colab G0 Probe for Qwen3.5-9B + Pulse-Forge single-GPU validation."""

from __future__ import annotations

import concurrent.futures
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MODEL_ID = "Qwen/Qwen3.5-9B"
FALLBACK_MODEL_ID = "Qwen/Qwen3-8B"
BASE_TMP = Path("/content") if Path("/content").exists() else Path("/tmp")
REPORT_PATH = BASE_TMP / "g0_probe_report.json"


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True)


def step1_host_inventory() -> tuple[dict[str, Any], int]:
    """Configure ephemeral NVMe HF/vLLM/Triton caches and inspect GPU/container primitives."""
    print("[1/6] Probing host & GPU inventory...", flush=True)
    hf_cache = BASE_TMP / ("hf_cache" if Path("/content").exists() else "ultron_hf_cache")
    vllm_cache = BASE_TMP / ("vllm_cache" if Path("/content").exists() else "ultron_vllm_cache")
    triton_cache = BASE_TMP / ("triton_cache" if Path("/content").exists() else "ultron_triton_cache")
    for p in (hf_cache, vllm_cache, triton_cache):
        p.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(hf_cache)
    os.environ["VLLM_CACHE_ROOT"] = str(vllm_cache)
    os.environ["TRITON_CACHE_DIR"] = str(triton_cache)

    smi = _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"])
    vram_out = _run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"])
    total_vram_mb = int(vram_out.stdout.strip().splitlines()[0].strip()) if vram_out.stdout.strip() else 0

    ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3)
    disk = shutil.disk_usage(BASE_TMP)
    unshare_probe = _run(["unshare", "-n", "true"])
    useradd_probe = _run(["which", "useradd"])
    uv_probe = _run(["which", "uv"])

    info = {
        "python_version": sys.version.split()[0],
        "hf_cache": str(hf_cache),
        "vllm_cache": str(vllm_cache),
        "triton_cache": str(triton_cache),
        "gpu_line": smi.stdout.strip(),
        "total_vram_mb": total_vram_mb,
        "cpu_ram_gb": round(ram_gb, 1),
        "free_disk_gb": round(disk.free / (1024**3), 1),
        "rlimit_as_supported": hasattr(resource, "RLIMIT_AS"),
        "unshare_net_ok": unshare_probe.returncode == 0,
        "useradd_bin": useradd_probe.stdout.strip() or None,
        "uv_bin": uv_probe.stdout.strip() or None,
    }
    print("Host inventory:", json.dumps(info, indent=2), flush=True)
    return info, total_vram_mb


def step2_model_geometry_and_prefetch() -> dict[str, Any]:
    """Inspect Qwen/Qwen3.5-9B geometry and pre-download safetensors to NVMe before boot clock."""
    print("[2/6] Checking Qwen/Qwen3.5-9B geometry & pre-downloading weights...", flush=True)
    from huggingface_hub import hf_hub_download, snapshot_download

    cfg_path = hf_hub_download(repo_id=MODEL_ID, filename="config.json")
    raw_cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    text_cfg = raw_cfg.get("text_config", raw_cfg)

    t_dl = time.time()
    snapshot_download(repo_id=MODEL_ID, ignore_patterns=["*.pt", "*.bin"])
    dl_seconds = round(time.time() - t_dl, 2)

    num_layers = int(text_cfg.get("num_hidden_layers", 32))
    layer_types = text_cfg.get("layer_types", ["full_attention"] * num_layers)
    n_full = sum(1 for x in layer_types if x == "full_attention")
    n_lin = sum(1 for x in layer_types if x != "full_attention")

    head_dim = int(text_cfg.get("head_dim", 256))
    num_kv_heads = int(text_cfg.get("num_key_value_heads", 4))
    lin_v_heads = int(text_cfg.get("linear_num_value_heads", 32))
    lin_k_dim = int(text_cfg.get("linear_key_head_dim", 128))
    lin_v_dim = int(text_cfg.get("linear_value_head_dim", 128))
    vocab_size = int(text_cfg.get("vocab_size", 248320))

    kv_bytes_per_tok = n_full * 2 * num_kv_heads * head_dim * 2
    delta_state_bytes = n_lin * lin_v_heads * lin_k_dim * lin_v_dim * 2
    mb_per_16k_seq = (kv_bytes_per_tok * 16384 + delta_state_bytes) / (1024**2)

    geometry = {
        "model_id": MODEL_ID,
        "architectures": raw_cfg.get("architectures", []),
        "prefetch_seconds": dl_seconds,
        "num_hidden_layers": num_layers,
        "full_attention_layers": n_full,
        "linear_attention_layers": n_lin,
        "head_dim": head_dim,
        "num_key_value_heads": num_kv_heads,
        "linear_num_value_heads": lin_v_heads,
        "linear_key_head_dim": lin_k_dim,
        "linear_value_head_dim": lin_v_dim,
        "vocab_size": vocab_size,
        "kv_kib_per_tok": round(kv_bytes_per_tok / 1024.0, 2),
        "deltanet_state_mb_per_seq": round(delta_state_bytes / (1024**2), 2),
        "total_mb_per_16k_seq": round(mb_per_16k_seq, 2),
    }
    print("Model geometry:", json.dumps(geometry, indent=2), flush=True)
    return geometry


def _build_dummy_lora(lora_dir: Path) -> None:
    prep_script = f'''
import json
import re
from pathlib import Path
import torch
import transformers
from safetensors.torch import save_file

out_dir = Path({str(lora_dir)!r})
out_dir.mkdir(parents=True, exist_ok=True)
cfg = transformers.AutoConfig.from_pretrained({MODEL_ID!r}, trust_remote_code=True)
target_leafs = {{"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}}
r = 32

with torch.device("meta"):
    try:
        m = transformers.AutoModelForImageTextToText.from_config(cfg, trust_remote_code=True)
    except Exception:
        tcfg = getattr(cfg, "text_config", cfg)
        m = transformers.AutoModelForCausalLM.from_config(tcfg, trust_remote_code=True)

tensors = {{}}
for full_name, mod in m.named_modules():
    if "visual" in full_name or "vision" in full_name:
        continue
    leaf = full_name.rsplit(".", 1)[-1]
    if leaf in target_leafs and hasattr(mod, "in_features") and hasattr(mod, "out_features"):
        match = re.search("(layers[.][0-9]+[.].+)$", full_name)
        if not match:
            continue
        peft_name = f"base_model.model.model.{{match.group(1)}}"
        tensors[f"{{peft_name}}.lora_A.weight"] = torch.zeros((r, int(mod.in_features)), dtype=torch.bfloat16)
        tensors[f"{{peft_name}}.lora_B.weight"] = torch.zeros((int(mod.out_features), r), dtype=torch.bfloat16)

save_file(tensors, str(out_dir / "adapter_model.safetensors"))
adapter_cfg = {{
    "peft_type": "LORA",
    "task_type": "CAUSAL_LM",
    "base_model_name_or_path": {MODEL_ID!r},
    "r": r,
    "lora_alpha": 64,
    "lora_dropout": 0.0,
    "use_rslora": True,
    "target_modules": sorted(target_leafs),
    "bias": "none",
}}
(out_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2), encoding="utf-8")
print("Dummy FFN+FullAttn BF16 LoRA tensors:", len(tensors))
'''
    proc = subprocess.run([sys.executable, "-c", prep_script], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Dummy LoRA creation failed:\n{proc.stderr}")
    print(proc.stdout.strip(), flush=True)


def _post_completion(model_name: str, prompt: str, max_tokens: int = 128) -> dict[str, Any]:
    payload = json.dumps(
        {
            "model": model_name,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.6,
            "logprobs": 1,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def step3_and_4_phase_a_and_handoff(total_vram_mb: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run vLLM isolated serving + FFN/Attn LoRA + batched decode + SIGTERM VRAM reclaim check."""
    print("[3/6] Phase A: Launching vllm_worker with pre-fetched weights & FLA cache...", flush=True)
    lora_dir = BASE_TMP / ("g0_dummy_lora" if Path("/content").exists() else "ultron_g0_dummy_lora")
    _build_dummy_lora(lora_dir)

    max_model_len = 16384 if total_vram_mb > 50000 else 8192
    vllm_cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        MODEL_ID,
        "--language-model-only",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        "0.88",
        "--enable-lora",
        "--max-loras",
        "4",
        "--max-lora-rank",
        "32",
        "--lora-modules",
        f"ultron-probe={lora_dir}",
        "--port",
        "8000",
    ]
    log_path = Path("/tmp/vllm_g0_probe.log")
    metrics: dict[str, Any] = {
        "vllm_ready": False,
        "boot_seconds": 0.0,
        "lora_hot_swap_ok": False,
        "lora_error": None,
        "single_tok_s": 0.0,
        "batch_tok_s": {},
        "logprobs_captured": False,
        "max_model_len": max_model_len,
    }
    handoff: dict[str, Any] = {"swap_seconds": 0.0, "free_vram_mb": 0, "ok": False}

    with log_path.open("w", encoding="utf-8") as vllm_log:
        proc = subprocess.Popen(
            vllm_cmd, stdout=vllm_log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            t_start = time.time()
            # 480s allows one-time Flash Linear Attention (FLA) Triton JIT compilation
            while time.time() - t_start < 480:
                if proc.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
                        if r.status == 200:
                            metrics["vllm_ready"] = True
                            break
                except Exception:
                    time.sleep(2)
            metrics["boot_seconds"] = round(time.time() - t_start, 2)

            if metrics["vllm_ready"]:
                print(
                    f"vLLM booted in {metrics['boot_seconds']}s; running LoRA & batch bench...",
                    flush=True,
                )
                try:
                    t0 = time.time()
                    one = _post_completion(
                        "ultron-probe",
                        "<ultron_thought>Testing N2 watchdog slot.</ultron_thought> def tick():",
                        128,
                    )
                    dt = time.time() - t0
                    toks = one.get("usage", {}).get("completion_tokens", 128)
                    metrics["lora_hot_swap_ok"] = True
                    metrics["single_tok_s"] = round(toks / max(dt, 1e-3), 1)
                    metrics["logprobs_captured"] = bool(one["choices"][0].get("logprobs"))
                    active_model = "ultron-probe"
                except Exception as exc:
                    metrics["lora_error"] = str(exc)
                    print("LoRA completion error, retrying base model:", exc, flush=True)
                    t0 = time.time()
                    one = _post_completion(MODEL_ID, "def tick():", 128)
                    dt = time.time() - t0
                    toks = one.get("usage", {}).get("completion_tokens", 128)
                    metrics["single_tok_s"] = round(toks / max(dt, 1e-3), 1)
                    metrics["logprobs_captured"] = bool(one["choices"][0].get("logprobs"))
                    active_model = MODEL_ID

                for batch_n in (16, 32, 64):
                    prompts = [
                        f"Write a short Python function #{i} returning sum of even numbers."
                        for i in range(batch_n)
                    ]
                    t0 = time.time()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=batch_n) as pool:
                        resps = list(
                            pool.map(lambda p: _post_completion(active_model, p, 128), prompts)
                        )
                    dt = time.time() - t0
                    tot_toks = sum(r.get("usage", {}).get("completion_tokens", 128) for r in resps)
                    metrics["batch_tok_s"][str(batch_n)] = round(tot_toks / max(dt, 1e-3), 1)
                    print(
                        f"  Batch B={batch_n}: {metrics['batch_tok_s'][str(batch_n)]} tok/s",
                        flush=True,
                    )
            else:
                tail = log_path.read_text(encoding="utf-8")[-2500:]
                metrics["boot_error_tail"] = tail
                metrics["note"] = "If FLA CUDA graph capture stalled, retry with --enforce-eager."
                print("vLLM failed to start; log tail:\n", tail, flush=True)
        finally:
            print("[4/6] Pulse-Forge: Terminating vllm_worker and timing VRAM reclaim...", flush=True)
            swap_t0 = time.time()
            if proc.poll() is None:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                try:
                    proc.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    proc.wait(timeout=10)

            free_mb = 0
            while time.time() - swap_t0 < 45:
                vout = _run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"])
                if vout.stdout.strip():
                    free_mb = int(vout.stdout.strip().splitlines()[0].strip())
                    if total_vram_mb > 0 and free_mb >= int(total_vram_mb * 0.92):
                        break
                time.sleep(0.5)
            swap_sec = round(time.time() - swap_t0, 2)
            handoff = {
                "swap_seconds": swap_sec,
                "free_vram_mb": free_mb,
                "ok": (
                    total_vram_mb > 0
                    and free_mb >= int(total_vram_mb * 0.92)
                    and swap_sec < 35.0
                ),
            }
            print("Pulse-Forge handoff:", json.dumps(handoff), flush=True)

    return metrics, handoff


def step5_phase_b_forge_stress(total_vram_mb: int) -> dict[str, Any]:
    """Run native HF transformers + peft + bitsandbytes BF16 Dr. GRPO-TIS stress test."""
    print(
        "[5/6] Phase B: Running native transformers + PEFT + bnb BF16 Dr. GRPO-TIS stress test...",
        flush=True,
    )
    merge_dir = BASE_TMP / "merged_probe_test"
    trainer_code = f'''
import json
import shutil
import time
from pathlib import Path
import torch
import torch.nn.functional as F
import transformers
from peft import LoraConfig, TaskType, get_peft_model

results = {{
    "ok": False,
    "backend": "transformers+peft",
    "optimizer": "AdamW8bit",
    "trainable_params": 0,
    "peak_vram_gb_by_seq": {{}},
    "train_tok_s": 0.0,
    "merge_seconds": 0.0,
}}

cfg = transformers.AutoConfig.from_pretrained({MODEL_ID!r}, trust_remote_code=True)
try:
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        {MODEL_ID!r}, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
except Exception:
    tcfg = getattr(cfg, "text_config", cfg)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        {MODEL_ID!r}, config=tcfg, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )

model.config.use_cache = False
for _p in model.parameters():
    _p.requires_grad = False

lora_cfg = LoraConfig(
    r=32,
    lora_alpha=64,
    lora_dropout=0.0,
    use_rslora=True,
    target_modules=".*\\\\.layers\\\\.[0-9]+\\\\.(self_attn\\\\.(q|k|v|o)_proj|mlp\\\\.(gate|up|down)_proj)$",
    task_type=TaskType.CAUSAL_LM,
)
model = get_peft_model(model, lora_cfg)
model.enable_input_require_grads()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={{"use_reentrant": False}})

trainable = [p for p in model.parameters() if p.requires_grad]
results["trainable_params"] = sum(p.numel() for p in trainable)

try:
    import bitsandbytes as bnb
    optimizer = bnb.optim.AdamW8bit(trainable, lr=2e-5)
except Exception:
    optimizer = torch.optim.AdamW(trainable, lr=2e-5)
    results["optimizer"] = "AdamW_fp32_fallback"

def chunked_token_logps(logits_slice, target_ids, chunk_size=1024):
    out = []
    seq_t = target_ids.shape[1]
    for start in range(0, seq_t, chunk_size):
        end = min(start + chunk_size, seq_t)
        sub_logits = logits_slice[:, start:end, :].float()
        sub_targets = target_ids[:, start:end]
        lp = F.log_softmax(sub_logits, dim=-1).gather(-1, sub_targets.unsqueeze(-1)).squeeze(-1)
        out.append(lp)
    return torch.cat(out, dim=1)

seq_tests = [4096, 8192] if {total_vram_mb} > 50000 else [4096]
for seq_len in seq_tests:
    torch.cuda.reset_peak_memory_stats()
    input_ids = torch.randint(10, 1000, (1, seq_len), device="cuda")
    old_lp = torch.zeros((1, seq_len - 1), device="cuda")
    v0_lp = torch.zeros((1, seq_len - 1), device="cuda")
    t0 = time.time()
    for _step in range(2):
        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids=input_ids, use_cache=False).logits[:, :-1, :]
        new_lp = chunked_token_logps(logits, input_ids[:, 1:])
        ratio = torch.exp(torch.clamp(new_lp - old_lp, -5.0, 5.0))
        adv = torch.tensor(0.5, device="cuda")
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 0.80, 1.28) * adv
        kl_approx = (new_lp - v0_lp).pow(2).mean()
        loss = -torch.min(surr1, surr2).mean() + 0.03 * kl_approx
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    results["peak_vram_gb_by_seq"][str(seq_len)] = round(peak_gb, 2)
    results["train_tok_s"] = round((2 * seq_len) / max(dt, 1e-3), 1)

merge_dir = Path({str(merge_dir)!r})
shutil.rmtree(merge_dir, ignore_errors=True)
t_merge = time.time()
merged = model.merge_and_unload()
merged.save_pretrained(merge_dir)
results["merge_seconds"] = round(time.time() - t_merge, 2)
shutil.rmtree(merge_dir, ignore_errors=True)
results["ok"] = True
print("FORGE_JSON:" + json.dumps(results))
'''
    probe_py = Path("/tmp/probe_forge_trainer.py")
    probe_py.write_text(trainer_code, encoding="utf-8")
    proc = subprocess.run([sys.executable, str(probe_py)], capture_output=True, text=True)
    phase_b: dict[str, Any] = {
        "ok": False,
        "returncode": proc.returncode,
        "stderr_tail": proc.stderr[-2500:],
    }
    for line in proc.stdout.splitlines():
        if line.startswith("FORGE_JSON:"):
            phase_b = json.loads(line.split("FORGE_JSON:", 1)[1])
            break
    print("Phase B metrics:", json.dumps(phase_b, indent=2), flush=True)
    return phase_b


def main() -> None:
    """Execute full Day-1 G0 Probe and save structured verdict JSON."""
    host_info, total_vram_mb = step1_host_inventory()
    geometry = step2_model_geometry_and_prefetch()
    phase_a, handoff = step3_and_4_phase_a_and_handoff(total_vram_mb)
    phase_b = step5_phase_b_forge_stress(total_vram_mb)

    print("[6/6] Computing G0 Go / No-Go Verdict...", flush=True)
    max_batch_tok_s = max(phase_a.get("batch_tok_s", {"0": 0}).values() or [0])
    train_peak_gb = max((phase_b.get("peak_vram_gb_by_seq") or {"0": 999.0}).values())
    vram_limit_gb = 45.0 if total_vram_mb > 50000 else 34.0

    if phase_a["vllm_ready"] and phase_b.get("ok") and train_peak_gb < vram_limit_gb and handoff["ok"]:
        if phase_a["lora_hot_swap_ok"] and max_batch_tok_s >= 1200:
            verdict = "GO_QWEN35_9B"
        else:
            verdict = "GO_QWEN35_9B_MERGE_FALLBACK"
    else:
        verdict = "FALLBACK_QWEN3_8B"

    report = {
        "utc_ts": datetime.now(UTC).isoformat(),
        "verdict": verdict,
        "host_primitives": host_info,
        "geometry": geometry,
        "phase_a_serve": phase_a,
        "handoff": handoff,
        "phase_b_forge": phase_b,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"G0 Probe complete -> {REPORT_PATH} | VERDICT={verdict}", flush=True)


if __name__ == "__main__":
    main()
