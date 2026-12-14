#!/usr/bin/env python3
"""Interactive Human-in-the-Loop HTML Review Board with Hardware Profiler & Live Dynamic Gantt Chart.

Generates a self-contained, zero-CDN HTML page (`review_board.html`) where the user can:
- Inspect detected host hardware (CPU threads, RAM, GPUs) and CPU/GPU parallel scheduling strategy
- View a LIVE INTERACTIVE GANTT CHART across CPU & GPU lanes that dynamically recalculates
  whenever the user approves/rejects directions, reorders priorities, or switches parallel mode
- Inspect literature survey, prior empirical audits, and candidate direction cards
- Leave inline comments / Q&A answers and save/export `review_feedback.json`
"""
from __future__ import annotations

import html
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


def _load_json(path: Path, default: Any) -> Any:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def _collect_live_status(workspace: Path) -> dict[str, Any]:
    """Collect real-time running paradigm summaries, history, escalations, and model health."""
    history = _load_json(workspace / "paradigm_history.json", [])
    model_health = _load_json(workspace / "model_health.json", {})
    escalations_by_paradigm: dict[str, dict[str, Any]] = {}
    live_runs: list[dict[str, Any]] = []
    runs_dir = workspace / "runs"
    if runs_dir.is_dir():
        for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
            pid = run_dir.name
            esc_path = run_dir / "escalations.json"
            if esc_path.is_file():
                esc_data = _load_json(esc_path, {})
                if esc_data.get("escalations") or esc_data.get("quarantined_targets"):
                    escalations_by_paradigm[pid] = esc_data
            live_path = run_dir / "live_summary.json"
            if live_path.is_file():
                summary = _load_json(live_path, {})
                if summary:
                    live_runs.append({"paradigm_id": pid, **summary})
            elif (run_dir / "state.json").is_file():
                st = _load_json(run_dir / "state.json", {})
                if st:
                    live_runs.append({
                        "paradigm_id": pid,
                        "phase": st.get("phase", ""),
                        "stop_reason": st.get("stop_reason"),
                        "batch": st.get("batch", 0),
                        "completed_batches": st.get("completed_batches", 0),
                        "used": st.get("used", 0),
                        "best_metrics": st.get("best_metrics") or {},
                        "delta_vs_baseline": {},
                        "active_tasks": [
                            {
                                "task_id": t.get("id", ""),
                                "status": t.get("status", ""),
                                "title": (t.get("hypothesis") or {}).get("title", ""),
                                "change": (t.get("hypothesis") or {}).get("change", ""),
                                "metrics": t.get("metrics") or {},
                            }
                            for t in (st.get("active_tasks") or [])
                        ],
                        "batch_timeline": [],
                        "quarantined_targets": st.get("quarantined_targets") or [],
                        "updated_at": "",
                    })
    for h in history:
        pid = h.get("paradigm_id")
        if pid and pid not in escalations_by_paradigm and (h.get("escalations") or h.get("quarantined_targets")):
            escalations_by_paradigm[pid] = {
                "quarantined_targets": h.get("quarantined_targets", []),
                "unrecoverable_tech_failures": h.get("unrecoverable_tech_failures", 0),
                "escalations": h.get("escalations", []),
            }
    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "live_runs": live_runs,
        "history": history,
        "escalations_by_paradigm": escalations_by_paradigm,
        "model_health": model_health,
    }


def render_review_board(workspace: Path) -> Path:
    """Render `<workspace>/review_board.html` with live research cockpit, literature audit & interactive Gantt chart."""
    proposal = _load_json(workspace / "proposal_draft.json", {})
    feedback = _load_json(workspace / "review_feedback.json", {})
    approval = _load_json(workspace / "approved_plan.json", {})
    hardware = _load_json(workspace / "hardware_profile.json", {})
    live_literature = _load_json(workspace / "live_literature.json", {})
    live_status = _collect_live_status(workspace)
    history = live_status["history"]
    model_health = live_status["model_health"]
    escalations_by_paradigm = live_status["escalations_by_paradigm"]
    live_runs = live_status["live_runs"]
    goal_file = proposal.get("goal_file")
    goal = _load_json(Path(goal_file), {}) if goal_file and Path(goal_file).is_file() else {}
    try:
        from config_loader import load_system_config as _load_sys_cfg
        _SYS_CFG = _load_sys_cfg(workspace)
    except Exception:
        _SYS_CFG = {}
    _MODEL_CHAINS = _SYS_CFG.get("model_chains", {})
    _DSH_ROLES = _SYS_CFG.get("dsh_settings", {}).get("delegated_tier1_roles", [])
    _CODEX_ROLES = _SYS_CFG.get("codex_settings", {}).get("delegated_tier1_roles", _DSH_ROLES)
    _CODEX_ALL_ROLES = _SYS_CFG.get("codex_settings", {}).get("all_tier1_roles", [])
    _AGY_PROTECTED = _SYS_CFG.get("dsh_settings", {}).get("protected_agy_only_roles", [])

    payload = {
        "workspace": str(workspace.resolve()),
        "generated_at": live_status["generated_at"],
        "goal": goal,
        "hardware": hardware,
        "system_config": _SYS_CFG,
        "model_chains": _MODEL_CHAINS,
        "dsh_roles": list(_DSH_ROLES),
        "codex_roles": list(_CODEX_ROLES),
        "codex_all_roles": list(_CODEX_ALL_ROLES),
        "backend_mode_confirmed": bool(_SYS_CFG.get("backend_mode_confirmed", False) or approval.get("backend_mode_confirmed", False)),
        "agy_protected_roles": list(_AGY_PROTECTED),
        "model_health": model_health,
        "live_literature": live_literature,
        "live_runs": live_runs,
        "escalations_by_paradigm": escalations_by_paradigm,
        "proposal": proposal,
        "feedback": feedback,
        "approval": approval,
        "history": history,
    }
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    stage_label = "阶段 A/B · 方案评审与批注中 (Draft)"
    stage_cls = "badge-draft"
    if approval.get("approved"):
        stage_label = "阶段 C · 用户已签字批准 (Approved)"
        stage_cls = "badge-approved"
    elif proposal.get("revision_number", 0) > 0:
        stage_label = f"阶段 B · 第 {proposal.get('revision_number')} 轮修订待确认 (Revised v{proposal.get('revision_number')})"
        stage_cls = "badge-revised"

    title_text = html.escape(goal.get("project_key", workspace.name))

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>科研方案评审板与并行甘特图 · {title_text}</title>
<style>
  :root {{
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-2: #162033;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
    --purple: #a78bfa;
    --cyan: #06b6d4;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 0 0 96px 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
    line-height: 1.6;
  }}
  .container {{ max-width: 1280px; margin: 0 auto; padding: 24px 20px; }}
  header {{
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 22px 26px;
    margin-bottom: 22px;
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
    flex-wrap: wrap;
  }}
  header h1 {{ margin: 0 0 6px 0; font-size: 22px; color: #f8fafc; }}
  header .sub {{ color: var(--muted); font-size: 13px; }}
  .badge {{
    display: inline-block;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid transparent;
  }}
  .badge-draft {{ background: rgba(56,189,248,0.15); color: var(--accent); border-color: rgba(56,189,248,0.4); }}
  .badge-revised {{ background: rgba(245,158,11,0.15); color: var(--amber); border-color: rgba(245,158,11,0.4); }}
  .badge-approved {{ background: rgba(34,197,94,0.15); color: var(--green); border-color: rgba(34,197,94,0.4); }}
  .section {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px 24px;
    margin-bottom: 20px;
  }}
  .section h2 {{
    margin: 0 0 14px 0;
    font-size: 17px;
    color: #f8fafc;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
  }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; }}
  .kpi {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }}
  .kpi .label {{ font-size: 11.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }}
  .kpi .val {{ font-size: 20px; font-weight: 700; color: #f8fafc; margin-top: 2px; }}
  .kpi .hint {{ font-size: 12px; color: var(--accent); margin-top: 2px; }}
  .info-box {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    font-size: 13.5px;
  }}
  .info-box h4 {{ margin: 0 0 6px 0; font-size: 13px; color: var(--accent); text-transform: uppercase; letter-spacing: 0.4px; }}
  ul.compact {{ margin: 4px 0 0 0; padding-left: 18px; font-size: 13px; color: #cbd5e1; }}
  ul.compact li {{ margin-bottom: 4px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); vertical-align: top; }}
  th {{ color: var(--accent); font-weight: 600; background: rgba(15,23,42,0.55); }}
  tr:hover td {{ background: rgba(56,189,248,0.04); }}

  /* Interactive Gantt Chart */
  .gantt-toolbar {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 14px;
  }}
  .mode-switch button {{
    background: #0f172a;
    color: var(--muted);
    border: 1px solid var(--border);
    padding: 6px 12px;
    font-size: 12.5px;
    border-radius: 8px;
    cursor: pointer;
    font-weight: 600;
  }}
  .mode-switch button.active {{
    background: rgba(56,189,248,0.2);
    color: var(--accent);
    border-color: var(--accent);
  }}
  .gantt-wrap {{
    background: #0b1220;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
    overflow-x: auto;
  }}
  .gantt-axis {{
    display: flex;
    margin-left: 165px;
    border-bottom: 1px solid #263449;
    padding-bottom: 6px;
    margin-bottom: 10px;
    font-size: 11px;
    color: var(--muted);
    position: relative;
    min-width: 680px;
  }}
  .gantt-lane {{
    display: flex;
    align-items: center;
    margin-bottom: 10px;
    min-width: 845px;
  }}
  .gantt-lane-label {{
    width: 165px;
    flex-shrink: 0;
    font-size: 12.5px;
    font-weight: 600;
    color: #cbd5e1;
    padding-right: 10px;
  }}
  .gantt-track {{
    flex: 1;
    height: 36px;
    background: rgba(30,41,59,0.55);
    border-radius: 8px;
    position: relative;
    overflow: hidden;
    border: 1px solid #1e293b;
  }}
  .gantt-bar {{
    position: absolute;
    top: 4px;
    height: 26px;
    border-radius: 6px;
    padding: 0 8px;
    font-size: 11.5px;
    font-weight: 600;
    color: #0f172a;
    display: flex;
    align-items: center;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    cursor: pointer;
    box-shadow: 0 2px 6px rgba(0,0,0,0.35);
    transition: transform 0.15s ease, filter 0.15s ease;
  }}
  .gantt-bar:hover {{ transform: translateY(-1px); filter: brightness(1.1); z-index: 5; }}
  .legend {{ display: flex; gap: 14px; flex-wrap: wrap; font-size: 12px; color: var(--muted); margin-top: 10px; }}
  .legend-dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px; vertical-align: middle; }}

  .card {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 16px;
    transition: border-color 0.2s ease;
  }}
  .card.status-approve {{ border-color: rgba(34,197,94,0.7); }}
  .card.status-discuss {{ border-color: rgba(245,158,11,0.7); }}
  .card.status-reject {{ border-color: rgba(239,68,68,0.6); opacity: 0.68; }}
  .card-header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 12px;
  }}
  .card-title {{ font-size: 16px; font-weight: 700; color: #f8fafc; }}
  .card-meta {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .controls {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .btn-group button {{
    background: #0f172a;
    color: var(--muted);
    border: 1px solid var(--border);
    padding: 6px 11px;
    font-size: 12px;
    cursor: pointer;
    border-radius: 7px;
    font-weight: 600;
  }}
  .btn-group button.active-approve {{ background: rgba(34,197,94,0.2); color: var(--green); border-color: var(--green); }}
  .btn-group button.active-discuss {{ background: rgba(245,158,11,0.2); color: var(--amber); border-color: var(--amber); }}
  .btn-group button.active-reject {{ background: rgba(239,68,68,0.2); color: var(--red); border-color: var(--red); }}
  .prio-input {{
    width: 60px;
    background: #0f172a;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 5px 8px;
    font-size: 12px;
    text-align: center;
  }}
  .kv-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 10px; margin: 10px 0; }}
  .kv {{ background: rgba(15,23,42,0.55); border: 1px solid #263449; border-radius: 8px; padding: 10px 12px; font-size: 13px; }}
  .kv .k {{ font-size: 11.5px; color: var(--accent); font-weight: 600; margin-bottom: 4px; }}
  .stage-flow {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }}
  .stage-pill {{
    font-size: 12px;
    padding: 4px 10px;
    border-radius: 8px;
    border: 1px solid #334155;
    background: rgba(15,23,42,0.75);
  }}
  .stage-cpu {{ border-color: rgba(6,182,212,0.6); color: #67e8f9; }}
  .stage-gpu {{ border-color: rgba(34,197,94,0.6); color: #86efac; }}
  .stage-cpugpu {{ border-color: rgba(245,158,11,0.6); color: #fcd34d; }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }}
  .chip {{
    font-size: 11.5px;
    background: rgba(167,139,250,0.14);
    color: #ddd6fe;
    border: 1px solid rgba(167,139,250,0.35);
    padding: 2px 8px;
    border-radius: 999px;
  }}
  .agent-reply {{
    margin-top: 10px;
    padding: 10px 12px;
    background: rgba(56,189,248,0.1);
    border-left: 3px solid var(--accent);
    border-radius: 6px;
    font-size: 13px;
  }}
  textarea {{
    width: 100%;
    min-height: 68px;
    background: #0f172a;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 13px;
    font-family: inherit;
    margin-top: 8px;
    resize: vertical;
  }}
  textarea:focus {{ outline: none; border-color: var(--accent); }}
  .q-item {{
    background: rgba(15,23,42,0.55);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 10px;
  }}
  .q-item .q-title {{ font-weight: 600; font-size: 13.5px; color: #f8fafc; }}
  .action-bar {{
    position: fixed;
    bottom: 0;
    left: 0;
    right: 0;
    background: rgba(15,23,42,0.95);
    backdrop-filter: blur(8px);
    border-top: 1px solid var(--border);
    padding: 12px 20px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
    z-index: 99;
  }}
  .action-bar .summary {{ font-size: 13px; color: var(--muted); }}
  .action-bar .actions {{ display: flex; gap: 10px; flex-wrap: wrap; }}
  .btn {{
    padding: 9px 15px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    border: 1px solid transparent;
  }}
  .btn-primary {{ background: var(--accent); color: #0f172a; }}
  .btn-success {{ background: var(--green); color: #052e16; }}
  .btn-secondary {{ background: #1e293b; color: var(--text); border-color: var(--border); }}
  #toast {{
    position: fixed;
    top: 18px;
    right: 18px;
    background: #1e293b;
    color: #f8fafc;
    border: 1px solid var(--green);
    padding: 10px 16px;
    border-radius: 10px;
    font-size: 13px;
    display: none;
    z-index: 200;
    box-shadow: 0 10px 25px rgba(0,0,0,0.4);
  }}
  .muted {{ color: var(--muted); font-size: 13px; }}
</style>
</head>
<body>
<div id="toast"></div>
<div class="container">
  <header>
    <div>
      <h1>科研战略评审板 & 动态并行甘特图 · <span id="proj-key"></span></h1>
      <div class="sub">
        人类在环双层科研系统（PM/监督员调研对齐 → 交互式甘特图排期 → 签字批准 → Tier-1 美团 V3 并行执行） · 更新时间：<span id="gen-time"></span>
      </div>
    </div>
    <div>
      <span class="badge {stage_cls}">{stage_label}</span>
    </div>
  </header>

  <div class="section">
    <h2>0. 科研进展总览 & 实时实验驾驶舱 <span id="live-poll-badge" class="chip" style="font-size:11px;margin-left:8px;vertical-align:middle;">静态快照</span></h2>
    <div id="progress-hero-wrap" style="margin-bottom:14px;"></div>
    <div id="live-cockpit-wrap"></div>
  </div>

  <div class="section">
    <h2>1. 本机硬件画像、模型容灾路由 & 实时交互式执行甘特图（随勾选/优先级即时重算）</h2>
    <div id="hw-kpis" class="grid-4" style="margin-bottom:14px;"></div>
    <div id="model-routing-box" class="info-box" style="margin-bottom:14px;"></div>
    <div id="hw-strategy" class="info-box" style="margin-bottom:14px;"></div>
    <div class="gantt-toolbar">
      <div class="muted" id="gantt-stats">正在计算排期...</div>
      <div class="mode-switch">
        <button id="btn-mode-parallel" onclick="setParallelMode('parallel_dual_gpu')">⚡ 双卡 + CPU/GPU 流水线并行</button>
        <button id="btn-mode-serial" onclick="setParallelMode('serial_single_gpu')">🐢 单卡严格串行对照</button>
      </div>
    </div>
    <div class="gantt-wrap" id="gantt-wrap"></div>
    <div class="legend" id="gantt-legend"></div>
  </div>

  <div class="section">
    <h2>2. 领域论文调研：其他论文是怎么做的？</h2>
    <div id="lit-table-wrap"></div>
  </div>

  <div class="section">
    <h2>3. 已有本地实证记录（冻结裁判 SHA256 严格审计）</h2>
    <div id="history-wrap"></div>
  </div>

  <div class="section">
    <h2>4. 候选实验大方向（勾选批准/讨论/淘汰、改优先级，上方甘特图实时联动）</h2>
    <div id="diagnosis-box" class="info-box" style="margin-bottom:14px;"></div>
    <div id="cards-wrap"></div>
  </div>

  <div class="section">
    <h2>5. 研究目标、硬约束与关键对齐问答</h2>
    <div id="goal-block" style="margin-bottom:14px;"></div>
    <div id="questions-wrap"></div>
    <div style="margin-top:14px;">
      <label style="font-size:13px;font-weight:600;color:#f8fafc;">全局批注 / 补充新方向或约束条件：</label>
      <textarea id="global-note" placeholder="写下你的额外要求或最终签字意见..."></textarea>
    </div>
  </div>
</div>

<div class="action-bar">
  <div class="summary" id="live-summary">正在加载...</div>
  <div class="actions">
    <button class="btn btn-secondary" onclick="copyMarkdownSummary()">📋 复制批注摘要（粘贴回对话）</button>
    <button class="btn btn-secondary" onclick="downloadFeedback()">⬇️ 导出 review_feedback.json</button>
    <button class="btn btn-primary" onclick="saveFeedback(false)">💾 保存批注到工作区</button>
    <button class="btn btn-success" onclick="saveFeedback(true)">✅ 确认无误，标记可批准执行</button>
  </div>
</div>

<script>
const DATA = {data_json};
const PALETTE = ["#38bdf8", "#4ade80", "#f59e0b", "#c084fc", "#fb7185", "#2dd4bf"];
const state = {{
  decisions: {{}},
  priorities: {{}},
  comments: {{}},
  answers: {{}},
  parallel_mode: (DATA.feedback && DATA.feedback.parallel_mode) || (DATA.system_config && DATA.system_config.scheduling && DATA.system_config.scheduling.parallel_mode) || "parallel_dual_gpu",
  execution_backend_mode: (DATA.feedback && DATA.feedback.execution_backend_mode) || (DATA.approval && DATA.approval.execution_backend_mode) || (DATA.system_config && DATA.system_config.execution_backend_mode) || "hybrid_dsh",
  global_note: (DATA.feedback && DATA.feedback.global_note) || "",
  ready_to_approve: Boolean(DATA.feedback && DATA.feedback.ready_to_approve)
}};

function showToast(msg, ok = true) {{
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.borderColor = ok ? "#22c55e" : "#f59e0b";
  el.style.display = "block";
  setTimeout(() => {{ el.style.display = "none"; }}, 3600);
}}

function esc(s) {{
  return String(s ?? "").replace(/[&<>"']/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[c]));
}}

function initState() {{
  const fbDirs = (DATA.feedback && DATA.feedback.directions) || {{}};
  const paradigms = (DATA.proposal && DATA.proposal.paradigms) || [];
  paradigms.forEach((p, idx) => {{
    const prev = fbDirs[p.id] || {{}};
    state.decisions[p.id] = prev.decision || "approve";
    state.priorities[p.id] = prev.priority || p.priority || (idx + 1);
    state.comments[p.id] = prev.comment || "";
  }});
  const fbAns = (DATA.feedback && DATA.feedback.question_answers) || {{}};
  const qs = (DATA.proposal && DATA.proposal.research_questions_for_user) || [];
  qs.forEach((q, i) => {{
    const key = "q_" + (i + 1);
    state.answers[key] = fbAns[key] || "";
  }});
}}

function defaultStagesFor(p) {{
  if (p.execution_stages && p.execution_stages.length > 0) return p.execution_stages;
  return [
    {{ stage_name: "数据/特征预处理", resource_type: "cpu", estimated_minutes: 6, can_overlap_with_other_paradigms: true, detail: "CPU 多线程预处理与缓存" }},
    {{ stage_name: "主实验训练与 V3 自主搜索", resource_type: "gpu", estimated_minutes: 18, can_overlap_with_other_paradigms: true, detail: "单卡 GPU 自主迭代" }},
    {{ stage_name: "冻结评估协议审计", resource_type: "cpu", estimated_minutes: 1.5, can_overlap_with_other_paradigms: true, detail: "评估协议完整性与实验预算核验" }}
  ];
}}

function computeSchedule(activeParadigms, gpuCount, parallelMode) {{
  const nGpus = Math.max(1, parallelMode === "parallel_dual_gpu" ? gpuCount : 1);
  const lanes = [{{ id: "cpu", label: "CPU 线程池", freeAt: 0, bars: [] }}];
  for (let g = 0; g < nGpus; g++) {{
    lanes.push({{ id: "gpu_" + g, label: "GPU " + g, freeAt: 0, bars: [] }});
  }}

  let serialTotal = 0;
  let globalCursor = 0;
  const paradigmEndById = {{}};
  activeParadigms.forEach((p, pIdx) => {{
    const color = PALETTE[pIdx % PALETTE.length];
    const stages = defaultStagesFor(p);
    let depEarliest = 0;
    (p.depends_on || []).forEach(depId => {{
      if (typeof paradigmEndById[depId] === "number") {{
        depEarliest = Math.max(depEarliest, paradigmEndById[depId]);
      }}
    }});
    let prevEnd = parallelMode === "parallel_dual_gpu" ? depEarliest : Math.max(globalCursor, depEarliest);
    stages.forEach(st => {{
      const dur = Math.max(0.5, Number(st.estimated_minutes) || 5);
      serialTotal += dur;
      let chosenLane;
      let start;
      if (st.resource_type === "cpu") {{
        chosenLane = lanes[0];
        // Allow overlapping CPU stages across paradigms in parallel mode when can_overlap_with_other_paradigms !== false
        const canOverlapCpu = parallelMode === "parallel_dual_gpu" && st.can_overlap_with_other_paradigms !== false;
        start = canOverlapCpu ? prevEnd : Math.max(prevEnd, chosenLane.freeAt);
      }} else {{
        // pick earliest free GPU lane
        chosenLane = lanes.slice(1).reduce((a, b) => (a.freeAt <= b.freeAt ? a : b));
        start = Math.max(prevEnd, chosenLane.freeAt);
      }}
      const end = start + dur;
      chosenLane.freeAt = Math.max(chosenLane.freeAt, end);
      chosenLane.bars.push({{
        paradigmId: p.id,
        paradigmTitle: p.title,
        stageName: st.stage_name,
        resourceType: st.resource_type,
        detail: st.detail || "",
        start,
        end,
        dur,
        color,
        prio: state.priorities[p.id] || p.priority
      }});
      prevEnd = end;
    }});
    paradigmEndById[p.id] = prevEnd;
    globalCursor = prevEnd;
  }});

  const makespan = Math.max(1, ...lanes.map(l => l.freeAt));
  return {{ lanes, makespan, serialTotal }};
}}

function renderHardwareAndGantt() {{
  const hw = DATA.hardware || {{}};
  const gpuCount = hw.gpu_count || (hw.gpus ? hw.gpus.length : 1) || 1;
  const gpuText = (hw.gpus && hw.gpus.length)
    ? hw.gpus.map(g => `GPU${{g.index}}: ${{g.name}} (${{g.vram}})`).join(" / ")
    : "未检测到 GPU（或沙箱模式）";

  const paradigms = (DATA.proposal && DATA.proposal.paradigms) || [];
  const active = paradigms
    .filter(p => (state.decisions[p.id] || "approve") !== "reject")
    .sort((a, b) => (state.priorities[a.id] || a.priority) - (state.priorities[b.id] || b.priority));

  const sched = computeSchedule(active, gpuCount, state.parallel_mode);
  const savedPct = sched.serialTotal > 0 ? Math.max(0, Math.round((1 - sched.makespan / sched.serialTotal) * 100)) : 0;

  document.getElementById("hw-kpis").innerHTML = `
    <div class="kpi"><div class="label">CPU 算力池</div><div class="val">${{hw.cpu_threads || "-"}} 线程</div><div class="hint">${{esc(hw.cpu_model || "已探测")}}</div></div>
    <div class="kpi"><div class="label">系统内存</div><div class="val">${{hw.ram_total_gb || "-"}} GB</div><div class="hint">可用约 ${{hw.ram_available_gb || "-"}} GB</div></div>
    <div class="kpi"><div class="label">GPU 加速卡</div><div class="val">${{gpuCount}} 张</div><div class="hint">${{esc(gpuText)}}</div></div>
    <div class="kpi"><div class="label">当前排期预计耗时</div><div class="val">${{sched.makespan.toFixed(0)}} 分钟</div><div class="hint">串行需 ${{sched.serialTotal.toFixed(0)}} 分钟（并行提速 ${{savedPct}}%）</div></div>
  `;

  document.getElementById("hw-strategy").innerHTML = `
    <h4>硬件资源最优调度策略</h4>
    <div>${{esc((DATA.proposal && DATA.proposal.hardware_scheduling_strategy) || "CPU 线程负责离线预处理与评估协议审计，多张 GPU 通过 CUDA_VISIBLE_DEVICES 独立隔离并并行运行不同实验方向。")}}</div>
  `;

  const chains = DATA.model_chains || {{}};
  const health = DATA.model_health || {{}};
  const buckets = health.buckets || {{}};
  const nowSec = Date.now() / 1000;
  const bucketBadges = Object.entries(buckets).map(([b, info]) => {{
    const rem = Math.max(0, Math.round((info.cooldown_until || 0) - nowSec));
    return rem > 0 ? `<span class="chip" style="border-color:#f59e0b;color:#fcd34d;">${{esc(b)}} 冷却中 (剩 ${{Math.ceil(rem/60)}}m)</span>`
                   : `<span class="chip" style="border-color:#22c55e;color:#86efac;">${{esc(b)}} 正常</span>`;
  }}).join(" ");
  const mode = state.execution_backend_mode || "pure_agy";
  const confirmedBadge = DATA.backend_mode_confirmed
    ? `<span class="chip" style="border-color:#22c55e;color:#86efac;">🔒 已首次确认并锁定（后续轮次默认沿用，除非您主动要求切换）</span>`
    : `<span class="chip" style="border-color:#f59e0b;color:#fcd34d;">⚠️ 课题首次启动需选定执行后端（选定后后续不再重复询问）</span>`;
  let execDetailHtml = `已切为 <strong>纯 agy 模式</strong>（dsh 与 codex 关闭，全链路走 agy 跨桶容灾）`;
  if (mode === "hybrid_dsh") {{
    execDetailHtml = `优先 <code>dsh</code>（失败自动升级 agy）：<code>${{esc((DATA.dsh_roles || []).join(", "))}}</code>`;
  }} else if (mode === "hybrid_codex") {{
    execDetailHtml = `优先 <code>codex CLI</code>（失败自动升级 agy）：<code>${{esc((DATA.codex_roles || []).join(", "))}}</code>`;
  }} else if (mode === "pure_codex") {{
    execDetailHtml = `全部 Tier-1 执行角色优先走 <code>codex CLI</code>（失败自动回退 agy）：<code>${{esc((DATA.codex_all_roles || []).join(", "))}}</code>`;
  }}
  document.getElementById("model-routing-box").innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:8px;">
      <h4 style="margin:0;">执行后端模式选择 & 统一配置（统一读取 <code>system_config.json</code>）</h4>
      <div class="mode-switch">
        <button class="${{mode === 'hybrid_dsh' ? 'active' : ''}}" onclick="setBackendMode('hybrid_dsh')">🟢 混合 dsh (hybrid_dsh)</button>
        <button class="${{mode === 'hybrid_codex' ? 'active' : ''}}" onclick="setBackendMode('hybrid_codex')">🟣 混合 Codex (hybrid_codex)</button>
        <button class="${{mode === 'pure_codex' ? 'active' : ''}}" onclick="setBackendMode('pure_codex')">🟠 纯 Codex (pure_codex)</button>
        <button class="${{mode === 'pure_agy' ? 'active' : ''}}" onclick="setBackendMode('pure_agy')">🔵 纯 agy (pure_agy)</button>
      </div>
    </div>
    <div class="chips" style="margin-bottom:6px;">${{confirmedBadge}}</div>
    <div style="font-size:12.5px;color:#cbd5e1;line-height:1.8;">
      <div><strong>Stage A/B（调研/修订 · agy）</strong>：${{esc((chains.survey || []).join(" → "))}}</div>
      <div><strong>Stage D1（自主建库/修复 · agy）</strong>：${{esc((chains.build || []).join(" → "))}}</div>
      <div><strong>Stage D2 规划与方向控制（planner / analyst / research-query / literature-screen）</strong>：${{mode === 'pure_codex' ? '优先 <code>codex CLI</code>（失败自动回退 agy）' : '100% 锁定 agy：' + esc((chains.tier1 || []).join(" → "))}}</div>
      <div><strong>Stage D2 执行/审核/提炼（T≤5）</strong>：${{execDetailHtml}}</div>
    </div>
    ${{bucketBadges ? `<div class="chips">${{bucketBadges}}</div>` : `<div class="muted" style="margin-top:4px;">当前各额度桶健康正常（无冷却事件）。</div>`}}
  `;

  document.getElementById("btn-mode-parallel").className = state.parallel_mode === "parallel_dual_gpu" ? "active" : "";
  document.getElementById("btn-mode-serial").className = state.parallel_mode === "serial_single_gpu" ? "active" : "";
  document.getElementById("gantt-stats").innerHTML =
    `已纳入排期 <strong>${{active.length}}</strong> 个方向 · 总壁钟时间 <strong>${{sched.makespan.toFixed(1)}} min</strong>（串行基准 ${{sched.serialTotal.toFixed(1)}} min，节省 <strong>${{(sched.serialTotal - sched.makespan).toFixed(1)}} min / ${{savedPct}}%</strong>）`;

  if (active.length === 0) {{
    document.getElementById("gantt-wrap").innerHTML = `<div class="muted">当前所有方向均被淘汰，至少勾选 1 个方向即可生成并行甘特图。</div>`;
    document.getElementById("gantt-legend").innerHTML = "";
    return;
  }}

  const ticks = 6;
  let axisHtml = "";
  for (let i = 0; i <= ticks; i++) {{
    const pct = (i / ticks) * 100;
    const minVal = Math.round((sched.makespan * i) / ticks);
    axisHtml += `<span style="position:absolute;left:${{pct}}%;transform:translateX(-50%);">${{minVal}}m</span>`;
  }}

  const lanesHtml = sched.lanes.map(lane => {{
    const barsHtml = lane.bars.map(b => {{
      const leftPct = (b.start / sched.makespan) * 100;
      const widthPct = Math.max(2.2, (b.dur / sched.makespan) * 100);
      const tip = `[P${{b.prio}}] ${{b.paradigmId}} | ${{b.stageName}} (${{b.resourceType.toUpperCase()}})\\n时间: ${{b.start.toFixed(1)}}m -> ${{b.end.toFixed(1)}}m (${{b.dur.toFixed(1)}}m)\\n说明: ${{b.detail}}`;
      return `<div class="gantt-bar" style="left:${{leftPct}}%;width:${{widthPct}}%;background:${{b.color}};" title="${{esc(tip)}}">P${{b.prio}}·${{esc(b.stageName)}} (${{b.dur.toFixed(0)}}m)</div>`;
    }}).join("");
    return `<div class="gantt-lane">
      <div class="gantt-lane-label">${{esc(lane.label)}}</div>
      <div class="gantt-track">${{barsHtml}}</div>
    </div>`;
  }}).join("");

  document.getElementById("gantt-wrap").innerHTML = `
    <div class="gantt-axis" style="height:18px;">${{axisHtml}}</div>
    ${{lanesHtml}}
  `;

  document.getElementById("gantt-legend").innerHTML = active.map((p, idx) =>
    `<span><span class="legend-dot" style="background:${{PALETTE[idx % PALETTE.length]}};"></span>P${{state.priorities[p.id] || p.priority}} · ${{esc(p.id)}}</span>`
  ).join("");
}}

function renderAll() {{
  document.getElementById("proj-key").textContent = (DATA.goal && DATA.goal.project_key) || DATA.workspace;
  document.getElementById("gen-time").textContent = DATA.generated_at;

  renderHardwareAndGantt();

  // Literature Survey (with Live OpenAlex Verification & Clickable Provenance)
  const lit = (DATA.proposal && DATA.proposal.literature_survey) || [];
  const liveMeta = (DATA.proposal && DATA.proposal.live_literature_meta) || DATA.live_literature || {{}};
  const liveStatus = liveMeta.status || "";
  const verifiedCount = lit.filter(x => x.verified_by_live_search).length;
  let liveBanner = "";
  if (liveStatus === "live_ok") {{
    const qText = (liveMeta.queries || []).join(" | ");
    liveBanner = `<div style="margin-bottom:10px;display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
      <span class="chip" style="border-color:#22c55e;color:#86efac;">🌐 OpenAlex 实网检索已启用</span>
      <span class="chip">命中 ${{liveMeta.unique_hits ?? 0}} 篇 · 拉取 ${{liveMeta.retrieved_count ?? 0}} 篇 · 评审板已核验 ${{verifiedCount}}/${{lit.length}} 篇</span>
      ${{qText ? `<span class="muted" style="font-size:12px;">检索词: ${{esc(qText)}}</span>` : ""}}
    </div>`;
  }} else if (liveStatus) {{
    liveBanner = `<div style="margin-bottom:10px;display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
      <span class="chip" style="border-color:#f59e0b;color:#fcd34d;">📴 实网检索状态: ${{esc(liveStatus)}}（已优雅降级至模型先验与历史实证）</span>
    </div>`;
  }}
  if (lit.length === 0) {{
    document.getElementById("lit-table-wrap").innerHTML = `${{liveBanner}}<div class="muted">暂无论文调研记录。</div>`;
  }} else {{
    const accessLabels = {{
      body_excerpt: "全文正文",
      abstract_page: "官方摘要页",
      metadata_only: "元数据",
      model_prior: "模型先验"
    }};
    const rows = lit.map(item => {{
      const rawUrl = (item.doi_or_url || "").trim();
      const safeUrl = rawUrl.toLowerCase().startsWith("https://") ? rawUrl : "";
      const isVerified = Boolean(item.verified_by_live_search);
      const titleHtml = (isVerified && safeUrl)
        ? `<a href="${{esc(safeUrl)}}" target="_blank" rel="noopener noreferrer" style="color:var(--accent);text-decoration:none;font-weight:700;">${{esc(item.paper_title)}} ↗</a>`
        : `<strong>${{esc(item.paper_title)}}</strong>`;
      const badgeHtml = isVerified
        ? `<span class="chip" style="border-color:#22c55e;color:#86efac;font-size:11px;padding:1px 7px;">✅ 实网已验证 · ${{esc(accessLabels[item.access_level] || item.access_level || "OpenAlex")}}</span>`
        : `<span class="chip" style="border-color:#64748b;color:#cbd5e1;font-size:11px;padding:1px 7px;">🧠 模型先验 / 基准参考</span>`;
      const citeHtml = (isVerified && typeof item.citations === "number" && item.citations >= 0)
        ? `<span class="chip" style="font-size:11px;padding:1px 7px;">引用 ${{item.citations}}</span>`
        : "";
      const relScoreHtml = (typeof item.relevance_score === "number" && item.relevance_score >= 0)
        ? `<span class="chip" style="border-color:#38bdf8;color:#7dd3fc;font-size:11px;padding:1px 7px;">相关度 ${{item.relevance_score}}/10</span>`
        : "";
      const subtopicHtml = item.subtopic
        ? `<span class="chip" style="border-color:#a78bfa;color:#ddd6fe;font-size:11px;padding:1px 7px;">${{esc(item.subtopic)}}</span>`
        : "";
      return `
      <tr>
        <td>
          ${{titleHtml}}
          <div class="muted">${{esc(item.venue_year)}}</div>
          <div style="margin-top:4px;display:flex;flex-wrap:wrap;gap:4px;">${{badgeHtml}}${{relScoreHtml}}${{citeHtml}}${{subtopicHtml}}</div>
        </td>
        <td>${{esc(item.benchmark_setting)}}</td>
        <td>${{esc(item.core_method)}}</td>
        <td>${{esc(item.relevance_and_risk_for_our_project)}}</td>
      </tr>
    `;
    }}).join("");
    const rejectedPapers = (DATA.live_literature && DATA.live_literature.rejected_papers) || [];
    const rejectedDrawer = rejectedPapers.length === 0 ? "" : `
      <details style="margin-top:12px;padding:10px 14px;border-radius:10px;border:1px solid var(--border);background:var(--panel-2);">
        <summary style="cursor:pointer;font-size:13px;color:var(--muted);font-weight:600;">
          🗑️ 已自动淘汰的不相关候选论文（共 ${{rejectedPapers.length}} 篇，相关性 &lt; 7 分，已拦截未进入综述与方向引用）
        </summary>
        <ul class="compact" style="margin-top:8px;">
          ${{rejectedPapers.map(rp => `
            <li style="margin-bottom:4px;">
              <strong>${{esc(rp.title)}}</strong> <span class="muted">(${{esc(rp.year || "-")}}, 相关度 ${{rp.relevance_score ?? 0}}/10)</span>
              ${{rp.reason ? ` — <span style="color:#fca5a5;">${{esc(rp.reason)}}</span>` : ""}}
            </li>
          `).join("")}}
        </ul>
      </details>
    `;
    document.getElementById("lit-table-wrap").innerHTML = `
      ${{liveBanner}}
      <table>
        <thead><tr><th>论文 / 年份 / 相关性审查</th><th>数据集与设定</th><th>核心做法</th><th>对本项目的启发与风险</th></tr></thead>
        <tbody>${{rows}}</tbody>
      </table>
      ${{rejectedDrawer}}
    `;
  }}

  // Progress Hero + Live Cockpit + History
  renderLiveCockpit();

  // History & Technical Escalation Alerts
  const hist = DATA.history || [];
  const escMap = DATA.escalations_by_paradigm || {{}};
  const escEntries = Object.entries(escMap);
  const escCardHtml = escEntries.length === 0 ? "" : `
    <div style="margin-top:14px;padding:14px 16px;border-radius:10px;border:1px solid #f59e0b;background:rgba(245,158,11,0.10);">
      <h4 style="margin:0 0 8px 0;color:#fcd34d;">⚠️ 技术告警与隔离支路（未扣科学预算）</h4>
      ${{escEntries.map(([pid, info]) => {{
        const qTargets = (info.quarantined_targets || []).map(t => `<code>${{esc(t)}}</code>`).join(", ") || "无";
        const items = (info.escalations || []).map(e => `
          <li style="margin-bottom:6px;">
            <strong>[${{esc(e.category || "tech")}}]</strong>
            task=<code>${{esc(e.task_id || "-")}}</code> · target=<code>${{esc(e.machine_target || "-")}}</code>
            (重试=${{e.resource_retries ?? 0}}, AI自愈=${{e.runtime_repairs ?? 0}}${{e.system_wide ? ", 系统级熔断" : ""}})
            <div>${{esc(e.reason || "")}} ${{e.error ? `<span class="muted">(${{esc(e.error)}})</span>` : ""}}</div>
            ${{e.suggested_human_action ? `<div style="color:#fde68a;font-size:12px;">💡 建议人工动作：${{esc(e.suggested_human_action)}}</div>` : ""}}
          </li>
        `).join("");
        return `<div style="margin-bottom:10px;">
          <div><strong>范式：${{esc(pid)}}</strong> · 隔离目标（未科学证伪）：${{qTargets}} · 累计未恢复技术故障：${{info.unrecoverable_tech_failures ?? (info.escalations || []).length}}</div>
          ${{items ? `<ul class="compact" style="margin-top:4px;">${{items}}</ul>` : ""}}
        </div>`;
      }}).join("")}}
    </div>
  `;
  if (hist.length === 0) {{
    document.getElementById("history-wrap").innerHTML = `<div class="muted">尚无已执行的历史范式记录。</div>${{escCardHtml}}`;
  }} else {{
    const rows = hist.map(h => {{
      const m = h.best_metrics || {{}};
      const primaryName = h.primary_metric || Object.keys(m)[0] || "primary";
      const primaryVal = (h.frontier_best_primary != null) ? Number(h.frontier_best_primary) : Number(m[primaryName] || 0);
      const metricSummary = Object.entries(m).slice(0, 6).map(([k, v]) => `${{k}}=${{typeof v === "number" ? Number(v).toFixed(4) : v}}`).join(" · ") || "-";
      return `<tr>
        <td><strong>${{esc(h.paradigm_id)}}</strong></td>
        <td>${{esc(h.verdict)}} <span class="muted">(${{esc(h.stop_reason || h.phase)}})</span>${{h.upstream_incomplete ? ` · <span style="color:#fcd34d;" title="启动时部分上游依赖尚未完成，使用了阶段性中间结果">⚠️上游未完成</span>` : ""}}</td>
        <td><strong>${{esc(primaryName)}}=${{primaryVal.toFixed(5)}}</strong></td>
        <td>${{esc(metricSummary)}}</td>
        <td>nodes=${{h.graph_nodes ?? "-"}} / batches=${{h.completed_batches ?? "-"}}${{(h.quarantined_targets && h.quarantined_targets.length) ? ` · <span style="color:#fcd34d;">⚠️隔离:${{h.quarantined_targets.length}}</span>` : ""}}</td>
      </tr>`;
    }}).join("");
    document.getElementById("history-wrap").innerHTML = `
      <table>
        <thead><tr><th>范式 ID</th><th>状态 / 结论</th><th>主指标最优值</th><th>实测指标摘要</th><th>搜索规模</th></tr></thead>
        <tbody>${{rows}}</tbody>
      </table>
      ${{escCardHtml}}
    `;
  }}

  // Candidate Directions
  document.getElementById("diagnosis-box").innerHTML = `
    <h4>对既往失败与当前瓶颈的诊断</h4>
    <div>${{esc((DATA.proposal && DATA.proposal.diagnosis_of_past_failures) || "暂无诊断")}}</div>
  `;
  const paradigms = (DATA.proposal && DATA.proposal.paradigms) || [];
  document.getElementById("cards-wrap").innerHTML = paradigms.map(p => {{
    const dec = state.decisions[p.id] || "approve";
    const prio = state.priorities[p.id] || p.priority;
    const cmt = state.comments[p.id] || "";
    const axes = (p.tunable_axes || []).map(a => `<span class="chip">${{esc(a)}}</span>`).join("");
    const refs = (p.paper_references || []).map(r => `<li>${{esc(r)}}</li>`).join("");
    const stages = defaultStagesFor(p).map(st => {{
      const cls = st.resource_type === "cpu" ? "stage-cpu" : (st.resource_type === "gpu" ? "stage-gpu" : "stage-cpugpu");
      return `<span class="stage-pill ${{cls}}">${{st.resource_type.toUpperCase()}} · ${{esc(st.stage_name)}} (${{st.estimated_minutes}}m)</span>`;
    }}).join("");
    const replyHtml = p.agent_response_to_feedback
      ? `<div class="agent-reply"><strong>🤖 PM/战略层针对你上一轮批注的回应：</strong>${{esc(p.agent_response_to_feedback)}}</div>`
      : "";
    return `
      <div class="card status-${{dec}}" id="card-${{esc(p.id)}}">
        <div class="card-header">
          <div>
            <div class="card-title">${{esc(p.title)}}</div>
            <div class="card-meta">
              ID: <code>${{esc(p.id)}}</code> · 范式族：${{esc(p.paradigm_family)}} · 预计总耗时：${{esc(p.estimated_runtime || "见甘特图")}}
              ${{p.workflow_tier ? ` · <span class="chip" style="font-size:11px;padding:1px 7px;border-color:${{p.workflow_tier==='fast_verify'?'#22c55e':(p.workflow_tier==='targeted_tune'?'#38bdf8':'#a78bfa')}};">${{p.workflow_tier==='fast_verify'?'⚡ 极速验证 (fast_verify)':(p.workflow_tier==='targeted_tune'?'🎯 定向调优 (targeted_tune)':'🔬 完整探索 (full_explore)')}}</span>` : ""}}
              ${{(p.depends_on && p.depends_on.length) ? ` · <span class="chip" style="font-size:11px;padding:1px 7px;border-color:#f59e0b;color:#fcd34d;">⏳ 依赖: ${{esc(p.depends_on.join(", "))}}</span>` : ""}}
            </div>
            ${{p.workflow_tier_rationale ? `<div class="muted" style="font-size:12px;margin-top:3px;">🧭 Agent 路由判定依据：${{esc(p.workflow_tier_rationale)}}</div>` : ""}}
          </div>
          <div class="controls">
            <label class="muted">优先级</label>
            <input class="prio-input" type="number" min="1" max="99" value="${{prio}}"
              onchange="setPriority('${{esc(p.id)}}', this.value)" />
            <div class="btn-group">
              <button class="${{dec==='approve'?'active-approve':''}}" onclick="setDecision('${{esc(p.id)}}','approve')">✅ 批准</button>
              <button class="${{dec==='discuss'?'active-discuss':''}}" onclick="setDecision('${{esc(p.id)}}','discuss')">💬 需讨论</button>
              <button class="${{dec==='reject'?'active-reject':''}}" onclick="setDecision('${{esc(p.id)}}','reject')">❌ 淘汰</button>
            </div>
          </div>
        </div>
        <div class="stage-flow">${{stages}}</div>
        ${{(p.derived_from_conclusions && p.derived_from_conclusions.length) ? `
          <div style="margin-bottom:10px;padding:8px 12px;border-radius:8px;border:1px solid rgba(56,189,248,0.35);background:rgba(56,189,248,0.08);font-size:13px;">
            <strong style="color:#7dd3fc;">🔗 由前期实验结论推导而来：</strong>
            <ul class="compact" style="margin-top:4px;">${{p.derived_from_conclusions.map(c => `<li>${{esc(c)}}</li>`).join("")}}</ul>
          </div>
        ` : ""}}
        <div class="kv-grid">
          <div class="kv"><div class="k">核心科学假设</div>${{esc(p.core_hypothesis)}}</div>
          <div class="kv"><div class="k">为何未落入已证伪陷阱 & 适配本项目小样本</div>${{esc(p.why_not_refuted)}} ${{p.why_suitable_for_this_dataset ? "<br/>" + esc(p.why_suitable_for_this_dataset) : ""}}</div>
          <div class="kv"><div class="k">输入特征与模型架构</div><strong>特征：</strong>${{esc(p.feature_source)}}<br/><strong>架构：</strong>${{esc(p.model_architecture)}}</div>
          <div class="kv"><div class="k">训练策略与早停证伪标准</div><strong>策略：</strong>${{esc(p.training_strategy)}}<br/><strong>早停：</strong>${{esc(p.falsification_criteria)}}</div>
        </div>
        ${{refs ? `<div class="kv" style="margin-top:8px;"><div class="k">参考论文依据</div><ul class="compact">${{refs}}</ul></div>` : ""}}
        <div class="chips">${{axes}}</div>
        ${{replyHtml}}
        <div style="margin-top:10px;">
          <label class="muted">✍️ 你对这个方向的批注 / 修改要求：</label>
          <textarea placeholder="写下你的意见..." oninput="state.comments['${{esc(p.id)}}']=this.value">${{esc(cmt)}}</textarea>
        </div>
      </div>
    `;
  }}).join("");

  // Goal & Questions (compatible with both generic goal_template.json and legacy goal fields)
  const g = DATA.goal || {{}};
  const goalText = g.research_objective || g.high_level_goal || g.project_title || "未提供 goal.json";
  const rawConstraints = g.hard_constraints || g.strict_scientific_constraints || [];
  const constraints = rawConstraints.map(x => `<li>${{esc(x)}}</li>`).join("");
  document.getElementById("goal-block").innerHTML = `
    <div class="grid-2">
      <div class="info-box"><h4>核心目标</h4><div>${{esc(goalText)}}</div></div>
      <div class="info-box"><h4>严格科研约束</h4><ul class="compact">${{constraints || "<li>无</li>"}}</ul></div>
    </div>
  `;
  const qs = (DATA.proposal && DATA.proposal.research_questions_for_user) || [];
  document.getElementById("questions-wrap").innerHTML = qs.length === 0
    ? `<div class="muted">暂无待澄清问题。</div>`
    : qs.map((q, i) => {{
        const key = "q_" + (i + 1);
        return `<div class="q-item">
          <div class="q-title">Q${{i+1}}. ${{esc(q)}}</div>
          <textarea placeholder="在这里输入你的回答..." oninput="state.answers['${{key}}']=this.value">${{esc(state.answers[key] || "")}}</textarea>
        </div>`;
      }}).join("");

  document.getElementById("global-note").value = state.global_note;
  document.getElementById("global-note").oninput = e => {{ state.global_note = e.target.value; }};
  updateSummary();
}}

function setDecision(id, dec) {{
  state.decisions[id] = dec;
  renderAll();
}}

function setPriority(id, val) {{
  state.priorities[id] = Math.max(1, parseInt(val || "1", 10));
  renderHardwareAndGantt();
  updateSummary();
}}

function setParallelMode(mode) {{
  state.parallel_mode = mode;
  renderHardwareAndGantt();
  updateSummary();
}}

function setBackendMode(mode) {{
  state.execution_backend_mode = mode;
  renderHardwareAndGantt();
  updateSummary();
}}

function updateSummary() {{
  const vals = Object.values(state.decisions);
  const nApp = vals.filter(v => v === "approve").length;
  const nDis = vals.filter(v => v === "discuss").length;
  const nRej = vals.filter(v => v === "reject").length;
  const modeLabel = state.parallel_mode === "parallel_dual_gpu" ? "⚡双卡并行" : "🐢单卡串行";
  const backendLabelMap = {{
    hybrid_dsh: "🟢混合dsh(T=5)",
    hybrid_codex: "🟣混合Codex(T=5)",
    pure_codex: "🟠纯Codex",
    pure_agy: "🔵纯agy"
  }};
  const backendLabel = backendLabelMap[state.execution_backend_mode] || state.execution_backend_mode;
  document.getElementById("live-summary").innerHTML =
    `当前勾选：<strong>✅ 批准 ${{nApp}}</strong> · <strong>💬 讨论 ${{nDis}}</strong> · <strong>❌ 淘汰 ${{nRej}}</strong> · 调度：<strong>${{modeLabel}}</strong> · 后端：<strong>${{backendLabel}}</strong>`;
}}

function buildFeedbackPayload(readyToApprove) {{
  const directions = {{}};
  Object.keys(state.decisions).forEach(id => {{
    directions[id] = {{
      decision: state.decisions[id],
      priority: state.priorities[id],
      comment: (state.comments[id] || "").trim()
    }};
  }});
  return {{
    saved_at: new Date().toISOString(),
    ready_to_approve: Boolean(readyToApprove),
    parallel_mode: state.parallel_mode,
    execution_backend_mode: state.execution_backend_mode,
    directions,
    question_answers: state.answers,
    global_note: (state.global_note || "").trim()
  }};
}}

async function saveFeedback(readyToApprove) {{
  const payload = buildFeedbackPayload(readyToApprove);
  try {{
    const resp = await fetch("/api/save-feedback", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify(payload)
    }});
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    const res = await resp.json();
    showToast(readyToApprove
      ? "✅ 已保存到工作区并标记为可批准！回到对话告诉我开始执行即可。"
      : "💾 批注已保存到 " + res.path);
  }} catch (err) {{
    downloadFeedback(readyToApprove);
    showToast("当前为本地静态打开模式，已自动下载 review_feedback.json（也可点“复制批注摘要”贴回对话）", false);
  }}
}}

function downloadFeedback(readyToApprove = false) {{
  const payload = buildFeedbackPayload(readyToApprove);
  const blob = new Blob([JSON.stringify(payload, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "review_feedback.json";
  a.click();
}}

function copyMarkdownSummary() {{
  const payload = buildFeedbackPayload(false);
  const lines = [
    "### 我的科研方案批注反馈",
    `- **调度模式**：${{payload.parallel_mode}}`,
    `- **后端模式**：${{payload.execution_backend_mode}}`
  ];
  Object.entries(payload.directions).forEach(([id, info]) => {{
    lines.push(`- **${{id}}** [决策: ${{info.decision}}, 优先级: ${{info.priority}}]` + (info.comment ? `：${{info.comment}}` : ""));
  }});
  Object.entries(payload.question_answers).forEach(([k, v]) => {{
    if (v && v.trim()) lines.push(`- **${{k}}**：${{v.trim()}}`);
  }});
  if (payload.global_note) lines.push(`- **全局补充**：${{payload.global_note}}`);
  navigator.clipboard.writeText(lines.join("\\n")).then(() => {{
    showToast("📋 已复制 Markdown 批注摘要，直接粘贴到聊天框即可！");
  }}).catch(() => {{
    prompt("请复制以下批注摘要：", lines.join("\\n"));
  }});
}}

function renderMetricSvgChart(points, metricName) {{
  if (!points || points.length < 2) return "";
  const w = 520, h = 110, pad = 26;
  const vals = points.map(p => p.val);
  const minV = Math.min(...vals), maxV = Math.max(...vals);
  const span = (maxV - minV) || 1e-6;
  const coords = points.map((p, i) => {{
    const x = pad + (i / Math.max(1, points.length - 1)) * (w - pad * 2);
    const y = h - pad - ((p.val - minV) / span) * (h - pad * 2);
    return {{ ...p, x, y }};
  }});
  const poly = coords.map(c => `${{c.x.toFixed(1)}},${{c.y.toFixed(1)}}`).join(" ");
  const dots = coords.map(c => `
    <circle cx="${{c.x.toFixed(1)}}" cy="${{c.y.toFixed(1)}}" r="4" fill="#38bdf8">
      <title>${{esc(c.label)}}: ${{metricName}}=${{c.val.toFixed(5)}}</title>
    </circle>
    <text x="${{c.x.toFixed(1)}}" y="${{(c.y - 8).toFixed(1)}}" text-anchor="middle" fill="#cbd5e1" font-size="10">${{c.val.toFixed(4)}}</text>
  `).join("");
  return `
    <div style="margin-top:10px;padding:10px 12px;border-radius:10px;border:1px solid var(--border);background:var(--panel-2);overflow-x:auto;">
      <div style="font-size:12px;color:var(--muted);margin-bottom:4px;">📈 主指标演进曲线（${{esc(metricName)}}，悬停节点查看改动点）</div>
      <svg viewBox="0 0 ${{w}} ${{h}}" style="width:100%;max-width:${{w}}px;height:auto;display:block;">
        <polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${{poly}}" />
        ${{dots}}
      </svg>
    </div>
  `;
}}

function renderLiveCockpit() {{
  const pb = (DATA.proposal && DATA.proposal.progress_brief) || {{}};
  const hist = DATA.history || [];
  const runs = DATA.live_runs || [];
  const hasBrief = Boolean(pb.what_improved || pb.how_it_improved || pb.why_it_worked || pb.key_dead_ends);

  // Build SVG evolution points from history + active runs
  let chartMetric = (hist[0] && hist[0].primary_metric) || (runs[0] && runs[0].primary_metric) || "score";
  const points = [];
  hist.forEach(h => {{
    if (h.baseline_metrics && typeof h.baseline_metrics[chartMetric] === "number" && points.length === 0) {{
      points.push({{ label: h.paradigm_id + " 基线", val: Number(h.baseline_metrics[chartMetric]) }});
    }}
    if (typeof h.frontier_best_primary === "number") {{
      points.push({{ label: h.paradigm_id + (h.winning_change_summary ? " (" + h.winning_change_summary.slice(0, 40) + ")" : ""), val: Number(h.frontier_best_primary) }});
    }}
  }});
  if (points.length < 2 && runs.length > 0) {{
    const r0 = runs[0];
    if (r0.baseline_metrics && typeof r0.baseline_metrics[chartMetric] === "number") {{
      points.push({{ label: r0.paradigm_id + " 基线", val: Number(r0.baseline_metrics[chartMetric]) }});
    }}
    (r0.batch_timeline || []).forEach(b => {{
      (b.tasks || []).forEach(t => {{
        if (t.status === "succeeded" && t.metrics && typeof t.metrics[chartMetric] === "number") {{
          points.push({{ label: `B${{b.batch}} ${{t.title}}`, val: Number(t.metrics[chartMetric]) }});
        }}
      }});
    }});
  }}
  const chartHtml = renderMetricSvgChart(points, chartMetric);

  const heroWrap = document.getElementById("progress-hero-wrap");
  if (heroWrap) {{
    if (hasBrief) {{
      heroWrap.innerHTML = `
        <div class="grid-3" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;">
          <div class="info-box" style="border-color:rgba(34,197,94,0.45);"><h4 style="color:#86efac;">📈 提升了哪些（What）</h4><div>${{esc(pb.what_improved || "尚无对比基线")}}</div></div>
          <div class="info-box" style="border-color:rgba(56,189,248,0.45);"><h4 style="color:#7dd3fc;">🛠️ 怎么提升的（How）</h4><div>${{esc(pb.how_it_improved || "尚无")}}</div></div>
          <div class="info-box" style="border-color:rgba(167,139,250,0.45);"><h4 style="color:#ddd6fe;">🔬 为什么能提升（Why）</h4><div>${{esc(pb.why_it_worked || "尚无")}}</div></div>
        </div>
        ${{pb.key_dead_ends ? `<div class="info-box" style="margin-top:10px;border-color:rgba(245,158,11,0.45);"><h4 style="color:#fcd34d;">🚧 已证伪路线与避坑结论</h4><div>${{esc(pb.key_dead_ends)}}</div></div>` : ""}}
        ${{chartHtml}}
      `;
    }} else if (chartHtml) {{
      heroWrap.innerHTML = chartHtml;
    }} else {{
      heroWrap.innerHTML = `<div class="muted">首轮调研/执行开始后，此处将自动呈现“提升了哪些 / 怎么提升的 / 为什么有效”与主指标演进曲线。</div>`;
    }}
  }}

  const cockpitWrap = document.getElementById("live-cockpit-wrap");
  if (!cockpitWrap) return;
  if (runs.length === 0) {{
    cockpitWrap.innerHTML = `<div class="muted">当前尚无运行中或已落盘小实验记录的范式。执行开始后此处将实时显示每个 Batch 的小实验状态、改动点、指标 Δ 与推导结论。</div>`;
    return;
  }}
  cockpitWrap.innerHTML = runs.map(r => {{
    const isRunning = !["complete", "stopped", "review"].includes(r.phase || "");
    const pm = r.primary_metric || Object.keys(r.best_metrics || {{}})[0] || "score";
    const bestVal = r.best_metrics && typeof r.best_metrics[pm] === "number" ? Number(r.best_metrics[pm]).toFixed(5) : "-";
    const deltaVal = r.delta_vs_baseline && typeof r.delta_vs_baseline[pm] === "number" ? Number(r.delta_vs_baseline[pm]) : null;
    const deltaChip = deltaVal === null ? "" : `<span class="chip" style="border-color:${{deltaVal >= 0 ? '#22c55e' : '#ef4444'}};color:${{deltaVal >= 0 ? '#86efac' : '#fca5a5'}};">Δ=${{deltaVal >= 0 ? '+' : ''}}${{deltaVal.toFixed(5)}}</span>`;
    const activeHtml = (r.active_tasks && r.active_tasks.length && isRunning) ? `
      <div style="margin-top:8px;">
        <div style="font-size:12px;color:#7dd3fc;font-weight:600;margin-bottom:4px;">⚡ 当前正在执行的小实验（Batch ${{r.batch ?? 0}}）：</div>
        <ul class="compact">
          ${{r.active_tasks.map(t => `<li><code>${{esc(t.task_id)}}</code> <strong>[${{esc(t.status)}}]</strong> ${{esc(t.title)}} — <span class="muted">${{esc(t.change || "")}}</span></li>`).join("")}}
        </ul>
      </div>
    ` : "";
    const batchesHtml = (r.batch_timeline && r.batch_timeline.length) ? `
      <details ${{isRunning ? "open" : ""}} style="margin-top:8px;">
        <summary style="cursor:pointer;font-size:13px;color:var(--accent);font-weight:600;">
          🔎 展开各小实验实测结论与下一步推导链（共 ${{r.batch_timeline.length}} 轮 Batch）
        </summary>
        ${{r.batch_timeline.map(b => `
          <div style="margin-top:8px;padding:8px 10px;border-radius:8px;background:var(--panel);border:1px solid var(--border);">
            <div style="font-weight:700;font-size:13px;">Batch ${{b.batch}} 结论：${{esc(b.summary || "已完成测量")}}</div>
            ${{b.explanation ? `<div class="muted" style="margin-top:2px;">${{esc(b.explanation)}}</div>` : ""}}
            <ul class="compact" style="margin-top:6px;">
              ${{(b.tasks || []).map(t => {{
                const td = t.delta_vs_baseline && typeof t.delta_vs_baseline[pm] === "number" ? Number(t.delta_vs_baseline[pm]) : null;
                const tdHtml = td !== null
                  ? `<strong style="color:${{td >= 0 ? '#86efac' : '#fca5a5'}};">Δ=${{td >= 0 ? '+' : ''}}${{td.toFixed(5)}}</strong>`
                  : `<span style="color:#fcd34d;">${{esc(t.status)}}</span>`;
                return `<li style="margin-bottom:4px;">
                  <code>${{esc(t.task_id)}}</code> (${{tdHtml}}) <strong>${{esc(t.what_changed || t.title)}}</strong>
                  ${{t.why_it_worked_or_failed ? `<div class="muted">原因：${{esc(t.why_it_worked_or_failed)}}</div>` : ""}}
                  ${{t.next_step_implication ? `<div style="color:#7dd3fc;font-size:12px;">➡️ 推导下一步：${{esc(t.next_step_implication)}}</div>` : ""}}
                </li>`;
              }}).join("")}}
            </ul>
            ${{(b.next_directions && b.next_directions.length) ? `<div style="margin-top:4px;font-size:12px;color:#93c5fd;">🧭 本轮推导出下一步方向：${{esc(b.next_directions.join("；"))}}</div>` : ""}}
          </div>
        `).join("")}}
      </details>
    ` : "";
    return `
      <div class="info-box" style="margin-bottom:10px;border-color:${{isRunning ? '#38bdf8' : 'var(--border)'}};">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
          <div>
            <strong>${{isRunning ? "🟢 运行中" : "📦 已落盘"}} · ${{esc(r.paradigm_id)}}</strong>
            <span class="chip" style="margin-left:6px;font-size:11px;">phase=${{esc(r.phase || "-")}}</span>
            <span class="chip" style="font-size:11px;">Batch ${{r.completed_batches ?? 0}}/${{r.max_batches ?? "-"}}</span>
            <span class="chip" style="font-size:11px;">已测 ${{r.used ?? 0}}/${{r.max_experiments ?? "-"}}</span>
          </div>
          <div>
            <strong>${{esc(pm)}}=${{bestVal}}</strong> ${{deltaChip}}
            ${{r.updated_at ? `<span class="muted" style="margin-left:6px;font-size:11px;">更新 ${{esc(r.updated_at)}}</span>` : ""}}
          </div>
        </div>
        ${{activeHtml}}
        ${{batchesHtml}}
      </div>
    `;
  }}).join("");
}}

function startLivePolling() {{
  if (window.location.protocol !== "http:" && window.location.protocol !== "https:") return;
  const badge = document.getElementById("live-poll-badge");
  if (badge) {{
    badge.textContent = "🟢 实时轮询中 (8s)";
    badge.style.borderColor = "#22c55e";
    badge.style.color = "#86efac";
  }}
  setInterval(async () => {{
    try {{
      const resp = await fetch("/api/live-status", {{ cache: "no-store" }});
      if (!resp.ok) return;
      const fresh = await resp.json();
      DATA.live_runs = fresh.live_runs || [];
      DATA.history = fresh.history || DATA.history || [];
      DATA.escalations_by_paradigm = fresh.escalations_by_paradigm || DATA.escalations_by_paradigm || {{}};
      DATA.model_health = fresh.model_health || DATA.model_health || {{}};
      if (fresh.generated_at) {{
        const gt = document.getElementById("gen-time");
        if (gt) gt.textContent = fresh.generated_at;
      }}
      renderLiveCockpit();
    }} catch (err) {{}}
  }}, 8000);
}}

initState();
renderAll();
startLivePolling();
</script>
</body>
</html>
"""
    out_path = workspace / "review_board.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_html = out_path.parent / f".{out_path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp_html.write_text(html_doc, encoding="utf-8")
    tmp_html.replace(out_path)
    return out_path


def serve_review_board(workspace: Path, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Serve `review_board.html` locally with live `/api/save-feedback` persistence."""
    board_path = render_review_board(workspace)

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in {"/", "/index.html", "/review_board.html"}:
                content = board_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return
            if self.path == "/api/state":
                self._send_json(200, {
                    "proposal": _load_json(workspace / "proposal_draft.json", {}),
                    "feedback": _load_json(workspace / "review_feedback.json", {}),
                    "approval": _load_json(workspace / "approved_plan.json", {}),
                })
                return
            if self.path == "/api/live-status":
                self._send_json(200, _collect_live_status(workspace))
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            if self.path == "/api/save-feedback":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                data = json.loads(raw)
                fb_path = workspace / "review_feedback.json"
                tmp = fb_path.parent / f".{fb_path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
                tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                tmp.replace(fb_path)
                render_review_board(workspace)
                self._send_json(200, {"status": "saved", "path": str(fb_path)})
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, fmt: str, *args) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"REVIEW_BOARD_SERVING http://{host}:{port}/ (workspace={workspace})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
