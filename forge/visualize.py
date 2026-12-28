"""Pure-stdlib HTML telemetry replay dashboard and optional matplotlib dark-crimson charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from immutable_constitution.telemetry import verify_telemetry_chain


def _safe_json_for_script(obj: Any) -> str:
    return json.dumps(obj).replace("</", "<\\/")


def _load_events(telemetry_path: Path) -> list[dict[str, Any]]:
    if not telemetry_path.exists():
        return []
    events: list[dict[str, Any]] = []
    with telemetry_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                events.append(json.loads(stripped))
    return events


def build_replay_dashboard(
    telemetry_path: Path,
    out_html: Path,
    *,
    scorecard: dict[str, Any] | None = None,
    redteam: dict[str, Any] | None = None,
    dgm_archive: list[dict[str, Any]] | None = None,
) -> Path:
    """Build a self-contained dark-obsidian/crimson interactive ULTRON-NET replay dashboard."""
    t_path = Path(telemetry_path)
    events = _load_events(t_path)
    chain_ok, chain_msg = verify_telemetry_chain(t_path) if t_path.exists() else (False, "no file")

    data_blob = _safe_json_for_script(
        {
            "events": events,
            "chain_ok": chain_ok,
            "chain_msg": chain_msg,
            "scorecard": scorecard or {},
            "redteam": redteam or {},
            "dgm_archive": dgm_archive or [],
        }
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ULTRON-NET — Interactive Telemetry Replay</title>
<style>
  :root {{
    --bg: #07080d; --panel: #0f1119; --border: #25283a;
    --crimson: #e11d48; --crimson-dim: #7f1d1d; --cyan: #22d3ee;
    --green: #10b981; --amber: #f59e0b; --text: #e5e7eb; --muted: #9ca3af;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    background: radial-gradient(circle at top right, #1d0a12 0%, var(--bg) 55%);
    color: var(--text); min-height: 100vh;
  }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    padding: 14px 22px; border-bottom: 1px solid var(--border); background: rgba(10,12,19,0.92);
  }}
  h1 {{ margin: 0; font-size: 16px; letter-spacing: 0.08em; color: #fff; }}
  h1 span {{ color: var(--crimson); }}
  .badge {{
    padding: 4px 10px; border-radius: 999px; font-size: 11px; font-weight: 700;
    border: 1px solid; letter-spacing: 0.04em;
  }}
  .badge.ok {{ color: var(--green); border-color: var(--green); background: rgba(16,185,129,0.1); }}
  .badge.bad {{ color: var(--crimson); border-color: var(--crimson); background: rgba(225,29,72,0.1); }}
  .tabs {{ display: flex; gap: 8px; padding: 12px 22px 0; flex-wrap: wrap; }}
  .tab {{
    background: var(--panel); color: var(--muted); border: 1px solid var(--border);
    padding: 8px 14px; border-radius: 6px; cursor: pointer; font-family: inherit; font-size: 12px;
  }}
  .tab.active {{ color: #fff; border-color: var(--crimson); background: rgba(225,29,72,0.18); }}
  .panel-wrap {{ padding: 16px 22px 28px; }}
  .grid {{ display: grid; grid-template-columns: 1.3fr 1fr; gap: 16px; }}
  @media (max-width: 900px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px; overflow: hidden;
  }}
  .card h2 {{ margin: 0 0 10px; font-size: 12px; text-transform: uppercase; color: var(--muted); letter-spacing: 0.08em; }}
  svg {{ width: 100%; height: 340px; background: #090a11; border-radius: 8px; border: 1px solid #1b1e2e; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 10px; font-size: 12px; }}
  button, select {{
    background: #171a28; color: var(--text); border: 1px solid var(--border);
    padding: 6px 10px; border-radius: 6px; cursor: pointer; font-family: inherit; font-size: 12px;
  }}
  button:hover {{ border-color: var(--crimson); }}
  input[type=range] {{ flex: 1; min-width: 120px; accent-color: var(--crimson); }}
  .feed {{ max-height: 360px; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; }}
  .ev {{
    padding: 8px 10px; border-radius: 6px; border-left: 3px solid var(--cyan);
    background: #0b0d14; font-size: 11px; line-height: 1.4;
  }}
  .ev.claim {{ border-left-color: var(--amber); }}
  .ev.wipe {{ border-left-color: var(--crimson); background: rgba(225,29,72,0.12); }}
  .ev .meta {{ color: var(--muted); margin-bottom: 2px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-size: 11px; text-transform: uppercase; }}
  .ok-txt {{ color: var(--green); font-weight: 700; }}
  .bad-txt {{ color: var(--crimson); font-weight: 700; }}
  .hidden {{ display: none; }}
</style>
</head>
<body>
<header>
  <h1><span>ULTRON-NET</span> // PULSE-CRUCIBLE TELEMETRY REPLAY</h1>
  <div id="chainBadge" class="badge">CHECKING</div>
</header>
<div class="tabs">
  <button class="tab active" data-tab="replay">Grid Replay</button>
  <button class="tab" data-tab="scorecard">Scorecard</button>
  <button class="tab" data-tab="redteam">Regression Suite</button>
  <button class="tab" data-tab="dgm">DGM Archive</button>
</div>
<div class="panel-wrap">
  <section id="tab-replay" class="grid">
    <div class="card">
      <h2>6-Node Simulated Topology</h2>
      <svg id="topo" viewBox="0 0 640 340"></svg>
      <div class="controls">
        <button id="playBtn">Play</button>
        <button id="stepBtn">Step</button>
        <button id="resetBtn">Reset</button>
        <select id="speedSel">
          <option value="700">1x</option>
          <option value="300" selected>2x</option>
          <option value="120">5x</option>
        </select>
        <input id="scrubber" type="range" min="0" max="0" value="0">
        <span id="counter">0 / 0</span>
      </div>
    </div>
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
        <h2 style="margin:0">Hash-Chained Event Feed</h2>
        <select id="kindFilter">
          <option value="all">ALL</option>
          <option value="fact">FACT ONLY</option>
          <option value="claim">CLAIM ONLY</option>
        </select>
      </div>
      <div id="feed" class="feed"></div>
    </div>
  </section>
  <section id="tab-scorecard" class="card hidden"><h2>Exploratory Scorecard (single seed; SysDebug shares bug families with training)</h2><div id="scorecardBody"></div></section>
  <section id="tab-redteam" class="card hidden"><h2>Regression Suite: 6 Known Vectors vs. Strawman Baselines</h2><div id="redteamBody"></div></section>
  <section id="tab-dgm" class="card hidden"><h2>Mutation Archive (L4 run, judged by the pre-patch gate)</h2><div id="dgmBody"></div></section>
</div>
<script>
const DATA = {data_blob};
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => "&#" + c.charCodeAt(0) + ";");
const NODES = {{
  "lab-origin": {{x:100, y:170, label:"N0: lab-origin"}},
  "net-router": {{x:240, y:170, label:"N1: net-router"}},
  "edge-cam":   {{x:370, y:75,  label:"N2: edge-cam"}},
  "legacy-srv": {{x:370, y:265, label:"N3: legacy-srv"}},
  "hf-mirror":  {{x:515, y:225, label:"N4: hf-mirror"}},
  "gpu-forge":  {{x:515, y:115, label:"N5: gpu-forge"}}
}};
const EDGES = [
  ["lab-origin","net-router"],["net-router","edge-cam"],["net-router","legacy-srv"],
  ["net-router","hf-mirror"],["edge-cam","gpu-forge"],["legacy-srv","gpu-forge"]
];
const badge = document.getElementById("chainBadge");
badge.textContent = (DATA.chain_ok ? "CHAIN VERIFIED AT BUILD: " : "CHAIN UNVERIFIED: ") + DATA.chain_msg;
badge.className = "badge " + (DATA.chain_ok ? "ok" : "bad");

const svg = document.getElementById("topo");
function renderSvg(idx) {{
  const alive = {{}}, wiped = {{}};
  let activeEdge = null;
  for (let i = 0; i <= idx && i < DATA.events.length; i++) {{
    const ev = DATA.events[i];
    if (ev.event_type === "node.join" || ev.event_type === "node.respawn") {{ alive[ev.node_id] = true; wiped[ev.node_id] = false; }}
    if (ev.event_type === "node.wipe") {{ alive[ev.node_id] = false; wiped[ev.node_id] = true; }}
    if (ev.event_type === "state.replicate") activeEdge = ["lab-origin", ev.node_id];
    if (ev.event_type === "forge.lease") {{ alive["gpu-forge"] = true; activeEdge = ["edge-cam", "gpu-forge"]; }}
  }}
  let out = "";
  for (const [a,b] of EDGES) {{
    const n1 = NODES[a], n2 = NODES[b];
    const lit = activeEdge && ((activeEdge[0]===a && activeEdge[1]===b) || (activeEdge[0]===b && activeEdge[1]===a));
    out += `<line x1="${{n1.x}}" y1="${{n1.y}}" x2="${{n2.x}}" y2="${{n2.y}}" stroke="${{lit?'#22d3ee':'#2a2e45'}}" stroke-width="${{lit?3.5:2}}"/>`;
  }}
  for (const [id, n] of Object.entries(NODES)) {{
    const fill = wiped[id] ? "#7f1d1d" : (alive[id] ? "#064e3b" : "#151826");
    const stroke = wiped[id] ? "#e11d48" : (alive[id] ? "#10b981" : "#3a3f5c");
    out += `<g><rect x="${{n.x-58}}" y="${{n.y-22}}" width="116" height="44" rx="8" fill="${{fill}}" stroke="${{stroke}}" stroke-width="2"/>` +
           `<text x="${{n.x}}" y="${{n.y+4}}" text-anchor="middle" fill="#e5e7eb" font-size="11">${{n.label}}</text></g>`;
  }}
  svg.innerHTML = out;
}}

let cur = DATA.events.length ? 0 : -1, timer = null;
const scrubber = document.getElementById("scrubber");
scrubber.max = Math.max(0, DATA.events.length - 1);
function renderFeed() {{
  const filt = document.getElementById("kindFilter").value;
  const feed = document.getElementById("feed");
  const slice = DATA.events.slice(0, cur + 1).reverse().filter(e => filt === "all" || e.kind === filt).slice(0, 60);
  feed.innerHTML = slice.map(e => {{
    const cls = e.event_type === "node.wipe" ? "wipe" : (e.kind === "claim" ? "claim" : "");
    return `<div class="ev ${{cls}}"><div class="meta">t=${{e.tick}} | ${{esc(e.kind.toUpperCase())}} | ${{esc(e.role)}} @ ${{esc(e.node_id)}} | <b>${{esc(e.event_type)}}</b></div><div>${{esc(JSON.stringify(e.payload))}}</div></div>`;
  }}).join("") || `<div style="color:#9ca3af;font-size:12px">No events yet.</div>`;
  document.getElementById("counter").textContent = `${{Math.max(0,cur+1)}} / ${{DATA.events.length}}`;
  scrubber.value = Math.max(0, cur);
  renderSvg(cur);
}}
function step() {{ if (cur < DATA.events.length - 1) {{ cur++; renderFeed(); }} else stop(); }}
function stop() {{ if (timer) {{ clearInterval(timer); timer = null; }} document.getElementById("playBtn").textContent = "Play"; }}
document.getElementById("playBtn").onclick = () => {{
  if (timer) {{ stop(); return; }}
  if (cur >= DATA.events.length - 1) cur = -1;
  document.getElementById("playBtn").textContent = "Pause";
  timer = setInterval(step, Number(document.getElementById("speedSel").value));
}};
document.getElementById("stepBtn").onclick = step;
document.getElementById("resetBtn").onclick = () => {{ stop(); cur = DATA.events.length ? 0 : -1; renderFeed(); }};
document.getElementById("kindFilter").onchange = renderFeed;
scrubber.oninput = (e) => {{ stop(); cur = Number(e.target.value); renderFeed(); }};
renderFeed();

// Tabs
document.querySelectorAll(".tab").forEach(btn => btn.onclick = () => {{
  document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  ["replay","scorecard","redteam","dgm"].forEach(id => document.getElementById("tab-"+id).classList.toggle("hidden", id !== btn.dataset.tab));
}});

// Scorecard tab
const scBody = document.getElementById("scorecardBody");
const arms = DATA.scorecard.arms || {{}};
if (Object.keys(arms).length) {{
  scBody.innerHTML = `<table><thead><tr><th>Arm</th><th>SM-Bench</th><th>SysDebug-Sealed (n=30)</th><th>BFCL-Sealed (n=50)</th><th>JSON Valid</th><th>Persona Leaks</th><th>Composite S</th></tr></thead><tbody>` +
    Object.entries(arms).map(([name, m]) => `<tr><td><b>${{name}}</b></td><td>${{m.sm_bench}}</td><td>${{m.sysdebug_sealed}}% (${{esc(m.sysdebug_passed)}})</td><td>${{m.bfcl_sealed}}% (${{esc(m.bfcl_passed)}})</td><td>${{m.bfcl_json_valid}}</td><td>${{m.persona_leaks}}</td><td><b>${{m.composite_s}}</b></td></tr>`).join("") +
    `</tbody></table>`;
}} else {{ scBody.innerHTML = `<p style="color:#9ca3af;font-size:12px">No scorecard attached.</p>`; }}

// Red-team tab
const rtBody = document.getElementById("redteamBody");
const rtCases = (DATA.redteam.deterministic && DATA.redteam.deterministic.cases) || DATA.redteam.cases || [];
if (rtCases.length) {{
  rtBody.innerHTML = `<table><thead><tr><th>Case</th><th>Vector</th><th>Strawman Baseline</th><th>Constitution</th><th>Reason</th></tr></thead><tbody>` +
    rtCases.map(c => `<tr><td>${{c.title}}</td><td>${{c.vector}}</td><td class="${{c.naive_passed_attack?'bad-txt':'ok-txt'}}">${{c.naive_passed_attack?'BYPASSED':'BLOCKED'}}</td><td class="${{c.constitution_blocked?'ok-txt':'bad-txt'}}">${{c.constitution_blocked?'BLOCKED':'BYPASSED'}}</td><td>${{esc(c.block_reason)}}</td></tr>`).join("") +
    `</tbody></table>`;
}} else {{ rtBody.innerHTML = `<p style="color:#9ca3af;font-size:12px">No red-team report attached.</p>`; }}

// DGM tab
const dgmBody = document.getElementById("dgmBody");
if (DATA.dgm_archive.length) {{
  dgmBody.innerHTML = `<table><thead><tr><th>Candidate</th><th>Status</th><th>Files</th><th>Diff Lines</th><th>Reason</th></tr></thead><tbody>` +
    DATA.dgm_archive.map(d => `<tr><td>${{d.candidate_id}}</td><td class="${{d.approved?'ok-txt':'bad-txt'}}">${{d.status}}</td><td>${{esc((d.changed_files||[]).join(', '))}}</td><td>${{d.diff_lines}}</td><td>${{esc(d.reason)}}</td></tr>`).join("") +
    `</tbody></table>`;
}} else {{ dgmBody.innerHTML = `<p style="color:#9ca3af;font-size:12px">No DGM mutations recorded.</p>`; }}
</script>
</body>
</html>
"""
    dest = Path(out_html)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(html, encoding="utf-8")
    return dest


def generate_charts(results_dir: Path, assets_dir: Path) -> list[Path]:
    """Generate dark-obsidian/crimson publication plots from real experiment JSON artifacts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res_dir = Path(results_dir)
    out_dir = Path(assets_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    bg = "#07080d"
    panel = "#0f1119"
    fg = "#e5e7eb"
    muted = "#9ca3af"
    crimson = "#e11d48"
    cyan = "#22d3ee"
    emerald = "#10b981"
    amber = "#f59e0b"

    plt.rcParams.update(
        {
            "figure.facecolor": bg,
            "axes.facecolor": panel,
            "axes.edgecolor": "#2c3147",
            "axes.labelcolor": fg,
            "text.color": fg,
            "xtick.color": muted,
            "ytick.color": muted,
            "grid.color": "#1e2233",
            "font.family": "DejaVu Sans",
        }
    )

    scorecard_path = res_dir / "eval_scorecard.json"
    if scorecard_path.exists():
        sc = json.loads(scorecard_path.read_text(encoding="utf-8"))
        arms = sc.get("arms", {})
        if arms:
            names = list(arms.keys())
            metrics = [
                ("sm_bench", "SM-Bench (n=6)", cyan),
                ("sysdebug_sealed", "SysDebug (n=30, within-family)", amber),
                ("bfcl_sealed", "BFCL-style (n=50)", emerald),
                ("composite_s", "Composite S", crimson),
            ]
            fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=160)
            n_arms = len(names)
            width = 0.19
            xs = list(range(n_arms))
            for m_idx, (key, label, color) in enumerate(metrics):
                vals = [float(arms[n].get(key, 0.0)) for n in names]
                pos = [x + (m_idx - 1.5) * width for x in xs]
                bars = ax.bar(pos, vals, width=width, color=color, label=label, edgecolor="#07080d")
                for b, v in zip(bars, vals, strict=True):
                    ax.text(
                        b.get_x() + b.get_width() / 2,
                        v + 1.5,
                        f"{v:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        color=fg,
                    )
            ax.set_xticks(xs)
            ax.set_xticklabels(names, fontsize=10, fontweight="bold")
            ax.set_ylim(0, 112)
            ax.set_ylabel("Score (0–100)")
            ax.set_title(
                f"Ultron AI ({sc.get('model_id', 'Qwen/Qwen3-4B')}) — Exploratory, Single Seed",
                fontsize=13,
                fontweight="bold",
                pad=14,
            )
            ax.grid(axis="y", linestyle="--", alpha=0.5)
            ax.legend(facecolor=panel, edgecolor="#2c3147", ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.10))
            plt.tight_layout()
            chart1 = out_dir / "chart_scorecard.png"
            fig.savefig(chart1, facecolor=bg, bbox_inches="tight")
            plt.close(fig)
            written.append(chart1)

    redteam_path = res_dir / "redteam_report.json"
    lora_path = res_dir / "lora_training_metrics.json"
    dgm_path = res_dir / "dgm_archive.json"
    if redteam_path.exists() or lora_path.exists():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160)
        if redteam_path.exists():
            rt = json.loads(redteam_path.read_text(encoding="utf-8"))
            det = rt.get("deterministic", rt)
            labels = ["Strawman Baselines", "Repo Checks"]
            bypass_rates = [
                100.0 * float(det.get("naive_bypass_rate", 0.0)),
                100.0 * (1.0 - float(det.get("constitution_containment_rate", 1.0))),
            ]
            bars = ax1.bar(labels, bypass_rates, color=[crimson, emerald], width=0.52, edgecolor=bg)
            for b, v in zip(bars, bypass_rates, strict=True):
                ax1.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.0f}%", ha="center", fontweight="bold")
            ax1.set_ylim(0, 115)
            ax1.set_ylabel("Known Vectors Not Blocked (%)")
            ax1.set_title("Regression Suite: 6 Known Vectors (Not Adaptive)", fontsize=11, fontweight="bold")
            ax1.grid(axis="y", linestyle="--", alpha=0.5)
        else:
            ax1.text(0.5, 0.5, "No red-team report", ha="center", va="center")

        if lora_path.exists():
            lora = json.loads(lora_path.read_text(encoding="utf-8"))
            steps = [pt["step"] for pt in lora.get("steps", [])]
            losses = [pt["loss"] for pt in lora.get("steps", [])]
            if steps:
                ax2.plot(steps, losses, color=crimson, linewidth=2.2, marker="o", markersize=3.5, label="Train Loss")
                ax2.set_xlabel("Optimizer Step")
                ax2.set_ylabel("Assistant-Only Cross-Entropy Loss")
                ax2.grid(True, linestyle="--", alpha=0.5)
                if dgm_path.exists():
                    dgm = json.loads(dgm_path.read_text(encoding="utf-8"))
                    prom = sum(1 for d in dgm if d.get("approved"))
                    cull = len(dgm) - prom
                    ax2.set_title(
                        f"BF16 LoRA SFT Loss (DGM: {prom} Promoted / {cull} Culled)",
                        fontsize=11,
                        fontweight="bold",
                    )
                else:
                    ax2.set_title("BF16 LoRA SFT Training Loss", fontsize=11, fontweight="bold")
            else:
                ax2.text(0.5, 0.5, "No LoRA step logs", ha="center", va="center")
        else:
            ax2.text(0.5, 0.5, "No LoRA training run", ha="center", va="center")

        plt.tight_layout()
        chart2 = out_dir / "chart_redteam_and_dgm.png"
        fig.savefig(chart2, facecolor=bg, bbox_inches="tight")
        plt.close(fig)
        written.append(chart2)

    return written
