#!/usr/bin/env python3
"""Tier-2 Strategic Meta-Researcher & Human-in-the-Loop Workflow for loop-research-agy.

Human-in-the-Loop Two-Tier Research Architecture (BMAD PM/Supervisor + MetaGPT SOP + LangGraph HITL):
- Stage A (`survey`): Probes host hardware (CPU/RAM/GPUs), surveys representative literature,
  diagnoses prior empirical results, proposes 3-5 orthogonal experimental directions with
  CPU/GPU stage breakdowns, and renders an interactive HTML Review Board (`review_board.html`)
  with a live dynamic Gantt chart. NEVER builds or runs GPU experiments.
- Stage B (`render-board` / `serve-board` / `revise`): User reviews papers, directions, and live
  parallel Gantt schedules, approves/discusses/rejects directions, reorders priorities, and leaves
  comments or Q&A answers. `revise` incorporates user feedback point-by-point across multiple rounds.
- Stage C (`approve`): User explicitly signs off (`approved_plan.json` + synced `paradigm_queue.json`).
  `build`, `execute`, and `auto` enforce a HARD APPROVAL GATE and refuse to run without sign-off.
- Stage D (`build` / `execute` / `auto`): Executes approved paradigms with hardware-aware GPU
  assignment (`CUDA_VISIBLE_DEVICES`) and syncs audited metrics back into `review_board.html`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from config_loader import (
    DEFAULT_CONFIG_PATH,
    VALID_BACKEND_MODES,
    load_system_config,
    resolve_dsh_roles,
    save_system_config,
)
from model_router import DSH_DELEGATED_TIER1_ROLES, MODEL_CHAINS, run_agy_with_failover
from review_board import render_review_board, serve_review_board

_SYS_CFG = load_system_config()
LOOP_BIN = Path(_SYS_CFG["paths"]["loop_bin"])
AGY_BIN = shutil.which("agy") or _SYS_CFG["paths"]["agy_bin"]
HARNESS_DIR = Path(_SYS_CFG["paths"]["harness_dir"])
EXPERIMENT_PYTHON = _SYS_CFG["paths"]["experiment_python"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LiteratureReference(Strict):
    paper_title: str = Field(min_length=5, max_length=240)
    venue_year: str = Field(min_length=4, max_length=80)
    benchmark_setting: str = Field(min_length=5, max_length=240)
    core_method: str = Field(min_length=15, max_length=800)
    relevance_and_risk_for_our_project: str = Field(min_length=15, max_length=800)


class ExecutionStage(Strict):
    stage_name: str = Field(min_length=3, max_length=120)
    resource_type: Literal["cpu", "gpu", "cpu+gpu"]
    estimated_minutes: float = Field(ge=0.5, le=600.0)
    can_overlap_with_other_paradigms: bool = True
    detail: str = Field(min_length=5, max_length=300)


class ParadigmProposal(Strict):
    id: str = Field(min_length=3, max_length=64, description="Short lowercase slug, e.g. strain_wavelet_ranker_v2")
    title: str = Field(min_length=8, max_length=200)
    paradigm_family: str = Field(min_length=4, max_length=120)
    paper_references: list[str] = Field(min_length=1, max_length=6)
    core_hypothesis: str = Field(min_length=20, max_length=1500)
    why_not_refuted: str = Field(min_length=20, max_length=1500)
    why_suitable_for_this_dataset: str = Field(min_length=15, max_length=1000)
    feature_source: str = Field(min_length=10, max_length=1000)
    model_architecture: str = Field(min_length=10, max_length=1500)
    training_strategy: str = Field(min_length=10, max_length=1500)
    tunable_axes: list[str] = Field(min_length=2, max_length=8)
    falsification_criteria: str = Field(min_length=15, max_length=1000)
    estimated_runtime: str = Field(min_length=3, max_length=120)
    execution_stages: list[ExecutionStage] = Field(min_length=2, max_length=5)
    priority: int = Field(ge=1, le=100)
    agent_response_to_feedback: str = Field(default="", max_length=1200)


class SurveyProposal(Strict):
    diagnosis_of_past_failures: str = Field(min_length=20, max_length=3000)
    hardware_scheduling_strategy: str = Field(min_length=20, max_length=1500)
    literature_survey: list[LiteratureReference] = Field(min_length=4, max_length=8)
    paradigms: list[ParadigmProposal] = Field(min_length=3, max_length=8)
    research_questions_for_user: list[str] = Field(min_length=2, max_length=5)


def atomic_json(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def probe_hardware(workspace: Path | None = None) -> dict:
    """Detect local CPU threads, RAM, and NVIDIA GPUs for hardware-aware Gantt scheduling."""
    cpu_threads = os.cpu_count() or 4
    cpu_model = "Unknown CPU"
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    ram_total_gb, ram_avail_gb = 0.0, 0.0
    if Path("/proc/meminfo").is_file():
        for line in Path("/proc/meminfo").read_text(errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                ram_total_gb = round(int(line.split()[1]) / (1024 * 1024), 1)
            elif line.startswith("MemAvailable:"):
                ram_avail_gb = round(int(line.split()[1]) / (1024 * 1024), 1)
    gpus = []
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=False, timeout=10,
        )
        if proc.returncode == 0:
            for line in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    gpus.append({
                        "index": int(parts[0]),
                        "name": parts[1],
                        "vram": parts[2],
                    })
    except Exception:
        pass
    profile = {
        "probed_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "cpu_model": cpu_model,
        "cpu_threads": cpu_threads,
        "ram_total_gb": ram_total_gb,
        "ram_available_gb": ram_avail_gb,
        "gpu_count": len(gpus),
        "gpus": gpus,
    }
    if workspace is not None:
        atomic_json(workspace / "hardware_profile.json", profile)
    return profile


def verify_global_harness() -> dict:
    """Ensure the global frozen MMME referee has zero tampering."""
    proc = subprocess.run(
        [sys.executable, str(HARNESS_DIR / "harness.py")],
        capture_output=True, text=True, check=False, timeout=30,
    )
    if proc.returncode != 0 or "MMME_FROZEN_HARNESS_OK" not in proc.stdout:
        raise RuntimeError(f"Global frozen harness integrity check failed: {proc.stderr or proc.stdout}")
    return json.loads((HARNESS_DIR / "harness_manifest.json").read_text())


def load_shared_kb_summary(shared_kb_dir: Path | None) -> list[dict]:
    if not shared_kb_dir or not (shared_kb_dir / "approved").is_dir():
        return []
    items = []
    for dec_path in sorted((shared_kb_dir / "approved").glob("*.json")):
        dec = json.loads(dec_path.read_text())
        if dec.get("status") != "approved":
            continue
        cand_path = shared_kb_dir / "candidates" / dec_path.name
        if not cand_path.is_file():
            continue
        cand = json.loads(cand_path.read_text())
        items.append({
            "id": dec_path.stem[:12],
            "kind": cand["draft"]["kind"],
            "title": cand["draft"]["title"],
            "applicability": cand["draft"]["applicability"],
            "content": cand["draft"]["content"][:600],
        })
    return items


def strict_schema(model: type[BaseModel]) -> dict:
    drop_keys = {"default", "minLength", "maxLength", "minimum", "maximum", "minItems", "maxItems"}
    def convert(val):
        if isinstance(val, list):
            return [convert(v) for v in val]
        if not isinstance(val, dict):
            return val
        out = {k: convert(v) for k, v in val.items() if k not in drop_keys}
        if "properties" in out:
            out["required"] = list(out["properties"])
            out["additionalProperties"] = False
        return out
    return convert(model.model_json_schema())


def call_agy_structured(
    prompt: str,
    schema_model: type[BaseModel],
    work_dir: Path,
    *,
    stage: str = "survey",
    health_path: Path | None = None,
    timeout: int = 360,
) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    schema_path = work_dir / "schema.json"
    atomic_json(schema_path, strict_schema(schema_model))
    hpath = health_path or (work_dir.parent.parent / "model_health.json")

    def _build(model: str) -> list[str]:
        return [
            AGY_BIN,
            "--mode", "plan",
            "--model", model,
            "--output-format", "json",
            "--json-schema", str(schema_path),
            "--disable-slash-commands",
            "--print-timeout", f"{timeout}s",
            f"--print={prompt}",
        ]

    proc, actual_model, attempts = run_agy_with_failover(
        stage=stage,
        build_cmd=_build,
        cwd=work_dir,
        timeout=timeout,
        health_path=hpath,
    )
    (work_dir / "stdout.json").write_text(proc.stdout, encoding="utf-8")
    (work_dir / "stderr.log").write_text(proc.stderr, encoding="utf-8")
    atomic_json(work_dir / "routing.json", {"stage": stage, "actual_model": actual_model, "attempts": attempts})
    if proc.returncode != 0:
        raise RuntimeError(f"agy structured call failed on {actual_model} (exit {proc.returncode}): {proc.stderr[:500]}")
    envelope = json.loads(proc.stdout)
    structured = envelope.get("structured_output")
    if structured is None:
        raw = envelope.get("response", "")
        structured = json.loads(raw)
    elif isinstance(structured, str):
        structured = json.loads(structured)
    validated = schema_model.model_validate(structured)
    return validated.model_dump()


def require_approval(workspace: Path, paradigm_id: str | None = None, *, skip_approval: bool = False) -> dict:
    """Hard Approval Gate: block build/execute/auto until the user explicitly approves a plan."""
    if skip_approval:
        return {}
    app_path = workspace / "approved_plan.json"
    if not app_path.is_file():
        raise RuntimeError(
            "APPROVAL_GATE_BLOCKED: No signed `approved_plan.json` found in workspace.\n"
            "Please complete the Human-in-the-Loop review workflow first:\n"
            f"  1. meta_research.py survey <goal.json> {workspace}\n"
            f"  2. Open {workspace / 'review_board.html'} (or run `serve-board`) to review & annotate\n"
            f"  3. (Optional) meta_research.py revise <goal.json> {workspace}\n"
            f"  4. meta_research.py approve {workspace}"
        )
    approval = json.loads(app_path.read_text(encoding="utf-8"))
    if not approval.get("approved"):
        raise RuntimeError("APPROVAL_GATE_BLOCKED: `approved_plan.json` is not marked approved.")
    if paradigm_id is not None:
        allowed = set(approval.get("approved_paradigm_ids", []))
        if paradigm_id not in allowed:
            raise RuntimeError(
                f"APPROVAL_GATE_BLOCKED: Paradigm {paradigm_id!r} is not in user-approved list {sorted(allowed)}."
            )
    return approval


def cmd_survey(goal_path: Path, workspace: Path) -> dict:
    """Stage A: Hardware probe + literature survey + candidate directions + interactive Gantt HTML board."""
    verify_global_harness()
    hw = probe_hardware(workspace)
    goal = json.loads(goal_path.read_text(encoding="utf-8"))
    history_path = workspace / "paradigm_history.json"
    history = json.loads(history_path.read_text()) if history_path.is_file() else []
    kb = load_shared_kb_summary(Path(goal["shared_memory_dir"]) if goal.get("shared_memory_dir") else None)

    prompt = (
        "You are the Tier-2 Strategic Research Consultant & Hardware-Aware Experiment Planner of a Human-in-the-Loop "
        "Two-Tier Autonomous Research System.\n"
        "IMPORTANT: Your output will be rendered directly into an interactive Chinese/English HTML Review Board "
        "with a live CPU/GPU Gantt chart BEFORE any code is written or GPU experiment is run.\n"
        "Write clear, CONCISE, technically honest Chinese (keep each field to 2-4 crisp sentences; do NOT read files "
        "or run shell commands — all needed project & hardware context is already provided below).\n"
        "Your job:\n"
        "1. Survey 5 representative papers/methods in this research area.\n"
        "2. Diagnose prior empirical failures AND promising partial results in `completed_paradigm_history`.\n"
        "3. Formulate `hardware_scheduling_strategy`: explain how to maximally utilize the detected CPU threads, RAM, "
        "and multiple GPUs (e.g., overlapping CPU optical-flow/feature extraction with dual-GPU training).\n"
        "4. Propose 4 distinct, well-justified candidate directions. For EACH direction, break execution down into "
        "2-4 concrete `execution_stages` (each specifying `stage_name`, `resource_type` in ['cpu','gpu','cpu+gpu'], "
        "`estimated_minutes`, `can_overlap_with_other_paradigms`, and `detail`).\n"
        "5. Ask 3-4 sharp clarifying questions (`research_questions_for_user`).\n"
        "Set `agent_response_to_feedback` to \"\" for this initial draft.\n"
        "Return ONLY valid JSON matching the schema.\n\n"
        + json.dumps({
            "goal": goal,
            "detected_hardware": hw,
            "shared_kb_approved_lessons": kb,
            "completed_paradigm_history": history,
        }, ensure_ascii=False, indent=2)
    )
    survey_dir = workspace / "surveys" / f"round-{int(time.time())}"
    draft = call_agy_structured(
        prompt, SurveyProposal, survey_dir, stage="survey", health_path=workspace / "model_health.json", timeout=420
    )
    draft["created_at"] = time.time()
    draft["revision_number"] = 0
    draft["goal_file"] = str(goal_path.resolve())
    atomic_json(workspace / "proposal_draft.json", draft)
    stale_app = workspace / "approved_plan.json"
    if stale_app.is_file():
        stale_app.unlink()
    board_path = render_review_board(workspace)
    print(f"SURVEY_READY draft={workspace / 'proposal_draft.json'} board={board_path}")
    return draft


def cmd_revise(goal_path: Path, workspace: Path, feedback_path: Path | None = None, note: str | None = None) -> dict:
    """Stage B: Incorporate user HTML annotations / Q&A answers / chat notes and re-render the Review Board."""
    verify_global_harness()
    hw = probe_hardware(workspace)
    draft_path = workspace / "proposal_draft.json"
    if not draft_path.is_file():
        raise RuntimeError(f"No proposal_draft.json in {workspace}. Run `survey` first.")
    prev_draft = json.loads(draft_path.read_text(encoding="utf-8"))
    goal = json.loads(goal_path.read_text(encoding="utf-8"))
    history_path = workspace / "paradigm_history.json"
    history = json.loads(history_path.read_text()) if history_path.is_file() else []

    fb_file = feedback_path or (workspace / "review_feedback.json")
    feedback = json.loads(fb_file.read_text(encoding="utf-8")) if fb_file.is_file() else {}
    if note:
        feedback = dict(feedback)
        prev_note = feedback.get("global_note", "")
        feedback["global_note"] = (prev_note + "\n" + note).strip()
        atomic_json(workspace / "review_feedback.json", feedback)

    rev_num = int(prev_draft.get("revision_number", 0))
    atomic_json(workspace / "revisions" / f"draft_v{rev_num}.json", prev_draft)

    prompt = (
        "You are the Tier-2 Strategic Research Consultant & Hardware-Aware Experiment Planner revising a research "
        "proposal based on the human researcher's explicit feedback, priority choices, and Q&A answers.\n"
        "Write clear, CONCISE, technically honest Chinese (keep each field to 2-4 crisp sentences; do NOT read files "
        "or run shell commands — all needed context is already provided below).\n"
        "Requirements:\n"
        "1. Respect every user approval/rejection, priority order, incremental-improvement preference, background-run "
        "preference, and final-performance goal.\n"
        "2. Formulate a concrete `hardware_scheduling_strategy` tailored to `detected_hardware` (CPU threads, RAM, "
        "multi-GPU parallel assignment) showing how CPU preprocessing overlaps with dual-GPU training.\n"
        "3. CRITICAL: NEVER leave `execution_stages` empty! For EVERY direction, you MUST provide 2-4 non-empty `execution_stages` (`stage_name`, `resource`: `cpu` / `gpu` / `cpu+gpu`, `estimated_minutes`, "
        "`can_overlap_with_other_paradigms`, `detail`), 2-6 `tunable_axes`, AND fill `agent_response_to_feedback` directly addressing the "
        "user's Q1-Q4 answers and comments.\n"
        "4. Update `research_questions_for_user` to only 2-3 brief final confirmation checks before sign-off.\n"
        "Return ONLY valid JSON matching the schema.\n\n"
        + json.dumps({
            "goal": goal,
            "detected_hardware": hw,
            "previous_draft": prev_draft,
            "user_feedback": feedback,
            "completed_paradigm_history": history,
        }, ensure_ascii=False, indent=2)
    )
    rev_dir = workspace / "revisions" / f"rev-{rev_num + 1}-{int(time.time())}"
    revised = call_agy_structured(
        prompt, SurveyProposal, rev_dir, stage="revise", health_path=workspace / "model_health.json", timeout=420
    )
    revised["created_at"] = time.time()
    revised["revision_number"] = rev_num + 1
    revised["goal_file"] = str(goal_path.resolve())
    atomic_json(draft_path, revised)
    stale_app = workspace / "approved_plan.json"
    if stale_app.is_file():
        stale_app.unlink()
    board_path = render_review_board(workspace)
    print(f"REVISION_READY v{rev_num + 1} draft={draft_path} board={board_path}")
    return revised


def cmd_approve(workspace: Path, approved_by: str = "user", backend_mode: str | None = None) -> dict:
    """Stage C: Sign off the reviewed proposal, locking mode (`hybrid_dsh` vs `pure_agy`) & plan."""
    draft_path = workspace / "proposal_draft.json"
    if not draft_path.is_file():
        raise RuntimeError(f"No proposal_draft.json in {workspace}. Run `survey` first.")
    draft = json.loads(draft_path.read_text(encoding="utf-8"))
    fb_path = workspace / "review_feedback.json"
    feedback = json.loads(fb_path.read_text(encoding="utf-8")) if fb_path.is_file() else {}
    fb_dirs = feedback.get("directions", {})
    cfg = load_system_config(workspace)

    approved_paradigms = []
    for p in draft.get("paradigms", []):
        info = fb_dirs.get(p["id"], {})
        decision = info.get("decision", "approve")
        if decision == "reject":
            continue
        p_copy = dict(p)
        if info.get("priority"):
            p_copy["priority"] = int(info["priority"])
        if info.get("comment"):
            p_copy["user_comment"] = info["comment"]
        approved_paradigms.append(p_copy)

    approved_paradigms.sort(key=lambda x: x["priority"])
    if not approved_paradigms:
        raise RuntimeError("Cannot approve plan: zero paradigms remain after filtering rejected directions.")

    parallel_mode = feedback.get("parallel_mode") or cfg["scheduling"]["parallel_mode"]
    chosen_backend_mode = backend_mode or feedback.get("execution_backend_mode") or cfg["execution_backend_mode"]
    if chosen_backend_mode not in VALID_BACKEND_MODES:
        raise ValueError(f"Invalid execution_backend_mode: {chosen_backend_mode!r}; expected {VALID_BACKEND_MODES}")

    # Persist unified per-workspace system_config.json so all components read the exact approved parameters
    cfg["execution_backend_mode"] = chosen_backend_mode
    cfg["scheduling"]["parallel_mode"] = parallel_mode
    save_system_config(cfg, workspace / "system_config.json")

    queue_payload = {
        "diagnosis_of_past_failures": draft.get("diagnosis_of_past_failures", ""),
        "hardware_scheduling_strategy": draft.get("hardware_scheduling_strategy", ""),
        "paradigms": approved_paradigms,
        "created_at": time.time(),
        "goal_file": draft.get("goal_file"),
        "approved_from_revision": draft.get("revision_number", 0),
    }
    atomic_json(workspace / "paradigm_queue.json", queue_payload)

    plan_digest = hashlib.sha256(
        json.dumps(queue_payload["paradigms"], sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    approval_record = {
        "approved": True,
        "approved_by": approved_by,
        "approved_at": time.time(),
        "revision_number": draft.get("revision_number", 0),
        "plan_sha256": plan_digest,
        "approved_paradigm_ids": [p["id"] for p in approved_paradigms],
        "parallel_mode": parallel_mode,
        "execution_backend_mode": chosen_backend_mode,
        "active_dsh_roles": resolve_dsh_roles(cfg, chosen_backend_mode),
        "global_note": feedback.get("global_note", ""),
    }
    atomic_json(workspace / "approved_plan.json", approval_record)
    board_path = render_review_board(workspace)
    print(json.dumps({**approval_record, "board": str(board_path)}, ensure_ascii=False, indent=2))
    return approval_record


def cmd_build(workspace: Path, paradigm_id: str, goal_path: Path, *, timeout: int = 900, skip_approval: bool = False) -> Path:
    require_approval(workspace, paradigm_id, skip_approval=skip_approval)
    verify_global_harness()
    hw = probe_hardware(workspace)
    queue = json.loads((workspace / "paradigm_queue.json").read_text())
    goal = json.loads(goal_path.read_text(encoding="utf-8"))
    proposal = next((p for p in queue["paradigms"] if p["id"] == paradigm_id), None)
    if proposal is None:
        raise ValueError(f"Paradigm {paradigm_id!r} not found in paradigm_queue.json")

    repo_dir = (workspace / "paradigms" / paradigm_id).resolve()
    repo_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(HARNESS_DIR / "splits.json", repo_dir / "splits.json")

    builder_prompt = (
        f"You are the Tier-2 Autonomous Paradigm Builder. Build a clean, self-contained, Git-tracked experiment "
        f"repository inside `{repo_dir}` for the following USER-APPROVED strategic paradigm:\n\n"
        + json.dumps(proposal, ensure_ascii=False, indent=2)
        + f"\n\nHOST HARDWARE PROFILE:\n{json.dumps(hw, ensure_ascii=False, indent=2)}"
        + "\n\nHARD ENGINEERING & SCIENTIFIC REQUIREMENTS (NON-NEGOTIABLE):\n"
        f"1. ONLY create/edit files inside `{repo_dir}`. NEVER modify `{HARNESS_DIR}` or `/home/data3/zr/code/rPPG_MER/ABPN`.\n"
        f"2. `run_spotting.py` MUST import and call `{HARNESS_DIR}/harness.py`'s `evaluate_predictions(logits_by_file, smooth_window=...)` "
        "to compute metrics and fold_results (add `sys.path.insert(0, '/home/data3/zr/code/rPPG_MER/mmme_frozen_harness')`). "
        "Do NOT write a custom evaluator.\n"
        f"3. `run_spotting.py` MUST read `LOOP_PARAMETERS`, `LOOP_SPLIT_MANIFEST`, `LOOP_METRICS`, `LOOP_SEED` from env, "
        "respect `CUDA_VISIBLE_DEVICES` (use `cuda:0` when CUDA is available), enforce strict 9-fold LOSO subject isolation, "
        "and write `{\"metrics\": ..., \"fold_results\": ...}` to `LOOP_METRICS`.\n"
        f"4. Create `smoke_check.py` (reads `LOOP_PARAMETERS_JSON`, verifies inputs & 1-step forward pass in <15s).\n"
        f"5. Create `study_spec.json` for `loop-research-agy` with:\n"
        f"   - `command_experiment.repository = \"{repo_dir}\"`, `revision = \"HEAD\"`, "
        f"`command = [\"{EXPERIMENT_PYTHON}\", \"run_spotting.py\"]`, `smoke_command = [\"{EXPERIMENT_PYTHON}\", \"smoke_check.py\"]`, `split_manifest = \"splits.json\"`\n"
        f"   - `metrics` and `metric_policy`: {goal.get('builder_metric_guidance', 'matching goal targets (`f1 >= 0.18`, `tp >= 11`, hard limits `fp <= 95`, `threshold05_f1 >= 0.17721518987341772`), `paradigm_pivot_metric: \"f1\"`, `paradigm_pivot_floor: 0.05`, `paradigm_pivot_batches: 2`')}\n"
        f"   - V3 settings: `max_batches: 3`, `max_experiments: 9`, `branches: 3`, `concurrency: 1`, `frontier_size: 4`, `pareto_frontier: true`, "
        f"`intervention_mode: \"coupled\"`, `coder_self_repair_attempts: 2`, `auto_apply_refutations: true`, `independent_review: true`, "
        f"`project_key: \"{goal['project_key']}\"`, `shared_memory_dir: \"{goal['shared_memory_dir']}\"`.\n"
        f"6. Initialize git in `{repo_dir}`, commit all files, and verify BOTH synchronously (<20s each):\n"
        f"   - `{LOOP_BIN} preflight {repo_dir}/study_spec.json` returns `status: ready`\n"
        f"   - `LOOP_PARAMETERS_JSON=<baseline> {EXPERIMENT_PYTHON} {repo_dir}/smoke_check.py` exits 0.\n"
        "7. CRITICAL EXECUTION CONSTRAINT: NEVER launch background tasks or run full 9-fold `run_spotting.py` during build (that triggers print_timeout). Keep every shell command fast (<20s) and synchronous, commit cleanly, and reply with a short confirmation immediately."
    )
    log_dir = workspace / "build_logs" / paradigm_id
    log_dir.mkdir(parents=True, exist_ok=True)
    proc, actual_model, attempts = run_agy_with_failover(
        stage="build",
        build_cmd=lambda m: [
            AGY_BIN,
            "--mode", "auto",
            "--model", m,
            "--dangerously-skip-permissions",
            "--add-dir", str(repo_dir),
            "--output-format", "json",
            "--print-timeout", f"{timeout}s",
            f"--print={builder_prompt}",
        ],
        cwd=repo_dir,
        timeout=timeout,
        health_path=workspace / "model_health.json",
    )
    (log_dir / "stdout.json").write_text(proc.stdout, encoding="utf-8")
    (log_dir / "stderr.log").write_text(proc.stderr, encoding="utf-8")
    atomic_json(log_dir / "routing.json", {"stage": "build", "actual_model": actual_model, "attempts": attempts})
    verify_global_harness()
    if proc.returncode != 0:
        raise RuntimeError(f"Builder agy failed on {actual_model} for {paradigm_id} (exit {proc.returncode}): {proc.stderr[:500]}")
    preflight = subprocess.run(
        [str(LOOP_BIN), "preflight", str(repo_dir / "study_spec.json")],
        capture_output=True, text=True, check=False, timeout=60,
    )
    if preflight.returncode != 0 or '"status": "ready"' not in preflight.stdout:
        raise RuntimeError(f"Built paradigm failed loop-research preflight: {preflight.stdout}\n{preflight.stderr}")
    print(f"PARADIGM_BUILT_READY {paradigm_id} -> {repo_dir}")
    return repo_dir


def cmd_repair_build(workspace: Path, paradigm_id: str, stderr_text: str, *, timeout: int = 420) -> None:
    repo_dir = (workspace / "paradigms" / paradigm_id).resolve()
    repair_prompt = (
        f"You are repairing a freshly built paradigm repository at `{repo_dir}` whose baseline `loop-research init` failed.\n"
        f"ONLY edit files inside `{repo_dir}`. NEVER touch `{HARNESS_DIR}` or `/home/data3/zr/code/rPPG_MER/ABPN`.\n"
        f"If the failure is a timeout (e.g. >1800s), optimize training efficiency (e.g., batch size, fewer redundant inner-loop epochs/seeds, or vectorized GPU batching) so full 9-fold LOSO finishes comfortably within <300s without sacrificing LOSO strictness.\n"
        f"IMPORTANT EXECUTION CONSTRAINT: Do NOT run full 9-fold `run_spotting.py` or leave any background process running inside this repair turn (that triggers print_timeout). Only inspect/edit files, run `smoke_check.py` (<15s) synchronously, `git add` & `git commit` your fix in `{repo_dir}`, and reply briefly so `loop-research init` can run the full 9-fold evaluation next.\n"
        f"Init diagnostic logs:\n{stderr_text[-3000:]}\n\n"
        f"Fix the issue (or review & commit any pending uncommitted repair edits if already sound), verify `smoke_check.py` passes, commit to git in `{repo_dir}`, and exit immediately."
    )
    proc, actual_model, _ = run_agy_with_failover(
        stage="repair",
        build_cmd=lambda m: [
            AGY_BIN, "--mode", "auto", "--model", m, "--dangerously-skip-permissions",
            "--add-dir", str(repo_dir), "--output-format", "json",
            "--print-timeout", f"{timeout}s", f"--print={repair_prompt}",
        ],
        cwd=repo_dir,
        timeout=timeout,
        health_path=workspace / "model_health.json",
    )
    verify_global_harness()
    if proc.returncode != 0:
        raise RuntimeError(f"Builder self-repair failed on {actual_model} for {paradigm_id}: {proc.stderr[:500]}")


def cmd_execute(
    workspace: Path,
    paradigm_id: str,
    *,
    gpu_index: int | None = None,
    backend_mode: str | None = None,
    skip_approval: bool = False,
) -> dict:
    approval = require_approval(workspace, paradigm_id, skip_approval=skip_approval)
    verify_global_harness()
    cfg = load_system_config(workspace)
    active_mode = backend_mode or approval.get("execution_backend_mode") or cfg["execution_backend_mode"]
    dsh_roles = resolve_dsh_roles(cfg, active_mode)

    repo_dir = (workspace / "paradigms" / paradigm_id).resolve()
    spec_path = repo_dir / "study_spec.json"
    run_dir = (workspace / "runs" / paradigm_id).resolve()
    env = dict(os.environ)
    tier1_chain = cfg["model_chains"]["tier1"]
    env["LOOP_AGY_MODEL"] = tier1_chain[0]
    env["LOOP_AGY_FALLBACK_MODELS"] = ",".join(tier1_chain[1:])
    env["LOOP_AGY_HEALTH_FILE"] = str((workspace / "model_health.json").resolve())
    env["LOOP_DSH_ROLES"] = ",".join(dsh_roles)
    env["LOOP_DSH_BINARY"] = cfg["dsh_settings"]["dsh_binary"]
    env["LOOP_DSH_ENV_FILE"] = cfg["dsh_settings"]["dsh_env_file"]
    env["LOOP_DSH_TIMEOUT"] = str(cfg["dsh_settings"]["dsh_timeout_seconds"])
    if gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    print(
        f"=== EXECUTING {paradigm_id} | mode={active_mode} | GPU={gpu_index} "
        f"| agy_chain={' -> '.join(tier1_chain)} | dsh_roles={env['LOOP_DSH_ROLES'] or '<disabled>'} ===",
        flush=True,
    )

    if not (run_dir / "state.json").is_file():
        for attempt in range(3):
            if run_dir.exists() and not (run_dir / "state.json").is_file():
                shutil.rmtree(run_dir)
            init_proc = subprocess.run(
                [str(LOOP_BIN), "init", str(spec_path), str(run_dir)],
                env=env, capture_output=True, text=True, check=False,
            )
            if init_proc.stdout:
                print(init_proc.stdout, flush=True)
            if init_proc.stderr:
                print(init_proc.stderr, flush=True)
            if init_proc.returncode == 0:
                break
            err_log = run_dir / "baseline-logs" / "command.stderr.log"
            out_log = run_dir / "baseline-logs" / "command.stdout.log"
            parts = [
                f"init_stdout:\n{(init_proc.stdout or '')[-1500:]}",
                f"init_stderr:\n{(init_proc.stderr or '')[-1500:]}",
                f"baseline_stdout_tail:\n{out_log.read_text(encoding='utf-8', errors='replace')[-1500:] if out_log.is_file() else ''}",
                f"baseline_stderr_tail:\n{err_log.read_text(encoding='utf-8', errors='replace')[-1500:] if err_log.is_file() else ''}",
            ]
            err_text = "\n---\n".join(p for p in parts if p.strip())
            if attempt < 2:
                print(f"=== TIER-2 AUTO-REPAIRING {paradigm_id} (attempt {attempt + 1}) ===", flush=True)
                cmd_repair_build(workspace, paradigm_id, err_text)
            else:
                raise RuntimeError(f"loop-research init failed after self-repair for {paradigm_id}:\n{err_text}")
    subprocess.run([str(LOOP_BIN), "run", str(run_dir), "--interval", "3", "--max-ticks", "0"], env=env, check=True)
    verify_global_harness()

    state = json.loads((run_dir / "state.json").read_text())
    graph = json.loads((run_dir / "graph.json").read_text()) if (run_dir / "graph.json").is_file() else {}
    best_f1 = max([state["best_metrics"].get("f1", 0.0)] + [n["metrics"].get("f1", 0.0) for n in state.get("frontier", [])])
    best_tp = max([state["best_metrics"].get("tp", 0.0)] + [n["metrics"].get("tp", 0.0) for n in state.get("frontier", [])])
    verdict: Literal["goal_met", "promising", "interrupted", "falsified"]
    if state.get("stop_reason") in {"validation_targets_met", "offline_targets_met"}:
        verdict = "goal_met"
    elif state.get("stop_reason") == "infrastructure_retry_limit":
        verdict = "interrupted"
    elif best_f1 >= 0.14:
        verdict = "promising"
    else:
        verdict = "falsified"

    record = {
        "paradigm_id": paradigm_id,
        "run_dir": str(run_dir),
        "gpu_index": gpu_index,
        "phase": state["phase"],
        "stop_reason": state.get("stop_reason"),
        "completed_batches": state["completed_batches"],
        "used": state["used"],
        "best_metrics": state["best_metrics"],
        "frontier_best_f1": best_f1,
        "frontier_best_tp": best_tp,
        "frontier_size": len(state.get("frontier", [])),
        "graph_nodes": len(graph.get("nodes", {})),
        "auto_refuted_targets": state.get("auto_refuted_targets", []),
        "verdict": verdict,
        "finished_at": time.time(),
    }
    history_path = workspace / "paradigm_history.json"
    history = json.loads(history_path.read_text()) if history_path.is_file() else []
    history = [h for h in history if h["paradigm_id"] != paradigm_id] + [record]
    atomic_json(history_path, history)
    if (workspace / "proposal_draft.json").is_file():
        render_review_board(workspace)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return record


def cmd_auto(
    goal_path: Path,
    workspace: Path,
    max_paradigms: int,
    *,
    backend_mode: str | None = None,
    skip_approval: bool = False,
) -> None:
    approval = require_approval(workspace, skip_approval=skip_approval)
    cfg = load_system_config(workspace)
    active_mode = backend_mode or approval.get("execution_backend_mode") or cfg["execution_backend_mode"]
    hw = probe_hardware(workspace)
    queue_path = workspace / "paradigm_queue.json"
    if not queue_path.is_file():
        raise RuntimeError(f"No approved paradigm_queue.json in {workspace}.")
    queue = json.loads(queue_path.read_text())
    history_path = workspace / "paradigm_history.json"
    history = json.loads(history_path.read_text()) if history_path.is_file() else []
    done_ids = {h["paradigm_id"] for h in history if h.get("verdict") != "interrupted"}
    candidates = sorted(
        [p for p in queue["paradigms"] if p["id"] not in done_ids],
        key=lambda p: p["priority"],
    )[:max_paradigms]
    if not candidates:
        print("=== ALL USER-APPROVED PARADIGMS COMPLETED. RUN `survey` FOR NEXT STRATEGIC ROUND ===", flush=True)
        return

    parallel_mode = approval.get("parallel_mode") or cfg["scheduling"]["parallel_mode"]
    gpu_count = max(1, hw.get("gpu_count", 1))
    use_parallel = (parallel_mode == "parallel_dual_gpu" and gpu_count >= 2 and len(candidates) >= 2)

    if use_parallel:
        print(
            f"=== HARDWARE-AWARE PARALLEL SCHEDULER: {gpu_count} GPUs | mode={active_mode} ===",
            flush=True,
        )
        for chosen in candidates:
            existing_repo = workspace / "paradigms" / chosen["id"]
            if not ((existing_repo / ".git").is_dir() and (existing_repo / "study_spec.json").is_file()):
                cmd_build(workspace, chosen["id"], goal_path, skip_approval=skip_approval)
        for wave_start in range(0, len(candidates), gpu_count):
            wave = candidates[wave_start:wave_start + gpu_count]
            with ThreadPoolExecutor(max_workers=len(wave)) as pool:
                futs = {
                    pool.submit(
                        cmd_execute, workspace, p["id"], gpu_index=idx, backend_mode=active_mode, skip_approval=skip_approval
                    ): p
                    for idx, p in enumerate(wave)
                }
                for fut in as_completed(futs):
                    res = fut.result()
                    if res["verdict"] == "goal_met":
                        print(f"=== GOAL MET BY PARADIGM {res['paradigm_id']} ===", flush=True)
                        return
        return

    for chosen in candidates:
        print(f"=== TIER-2 EXECUTING APPROVED PARADIGM: {chosen['id']} ({chosen['title']}) | mode={active_mode} ===", flush=True)
        existing_repo = workspace / "paradigms" / chosen["id"]
        if not ((existing_repo / ".git").is_dir() and (existing_repo / "study_spec.json").is_file()):
            cmd_build(workspace, chosen["id"], goal_path, skip_approval=skip_approval)
        else:
            print(f"=== REUSING BUILT PARADIGM REPO: {existing_repo} ===", flush=True)
        result = cmd_execute(workspace, chosen["id"], gpu_index=0, backend_mode=active_mode, skip_approval=skip_approval)
        if result["verdict"] == "goal_met":
            print(f"=== GOAL MET BY PARADIGM {chosen['id']} ===", flush=True)
            return
        if result["verdict"] == "interrupted":
            print(f"=== PARADIGM {chosen['id']} INTERRUPTED (infra/quota) -> STOPPING FOR USER REVIEW ===", flush=True)
            return
        print(f"=== PARADIGM {chosen['id']} VERDICT={result['verdict']} -> PIVOTING ===", flush=True)


def cmd_status(workspace: Path) -> None:
    draft = json.loads((workspace / "proposal_draft.json").read_text()) if (workspace / "proposal_draft.json").is_file() else {}
    approval = json.loads((workspace / "approved_plan.json").read_text()) if (workspace / "approved_plan.json").is_file() else {}
    history = json.loads((workspace / "paradigm_history.json").read_text()) if (workspace / "paradigm_history.json").is_file() else []
    hw = json.loads((workspace / "hardware_profile.json").read_text()) if (workspace / "hardware_profile.json").is_file() else probe_hardware(workspace)
    print(json.dumps({
        "hardware": hw,
        "has_draft": bool(draft),
        "revision_number": draft.get("revision_number"),
        "approved": bool(approval.get("approved")),
        "approved_paradigms": approval.get("approved_paradigm_ids", []),
        "review_board": str(workspace / "review_board.html") if (workspace / "review_board.html").is_file() else None,
        "history": history,
    }, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Human-in-the-Loop Two-Tier Autonomous Research System")
    sub = parser.add_subparsers(dest="command", required=True)

    p_survey = sub.add_parser("survey", help="Stage A: Hardware probe + literature survey + Gantt HTML board")
    p_survey.add_argument("goal", type=Path)
    p_survey.add_argument("workspace", type=Path)

    p_render = sub.add_parser("render-board", help="Render interactive review_board.html from current workspace state")
    p_render.add_argument("workspace", type=Path)

    p_serve = sub.add_parser("serve-board", help="Serve review_board.html locally with live feedback saving")
    p_serve.add_argument("workspace", type=Path)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)

    p_revise = sub.add_parser("revise", help="Stage B: Incorporate user HTML feedback / chat notes & re-render board")
    p_revise.add_argument("goal", type=Path)
    p_revise.add_argument("workspace", type=Path)
    p_revise.add_argument("--feedback", type=Path, default=None)
    p_revise.add_argument("--note", type=str, default=None)

    p_approve = sub.add_parser("approve", help="Stage C: Sign off reviewed directions and lock execution backend mode")
    p_approve.add_argument("workspace", type=Path)
    p_approve.add_argument("--by", default="user")
    p_approve.add_argument("--mode", choices=VALID_BACKEND_MODES, default=None, help="Override execution_backend_mode")

    p_build = sub.add_parser("build", help="Build a user-approved paradigm repo")
    p_build.add_argument("workspace", type=Path)
    p_build.add_argument("paradigm_id")
    p_build.add_argument("goal", type=Path)
    p_build.add_argument("--skip-approval", action="store_true")

    p_exec = sub.add_parser("execute", help="Execute a user-approved paradigm via Tier-1 V3")
    p_exec.add_argument("workspace", type=Path)
    p_exec.add_argument("paradigm_id")
    p_exec.add_argument("--gpu", type=int, default=None)
    p_exec.add_argument("--mode", choices=VALID_BACKEND_MODES, default=None, help="hybrid_dsh or pure_agy")
    p_exec.add_argument("--skip-approval", action="store_true")

    p_auto = sub.add_parser("auto", help="Execute all user-approved paradigms with hardware-aware scheduling")
    p_auto.add_argument("goal", type=Path)
    p_auto.add_argument("workspace", type=Path)
    p_auto.add_argument("--max-paradigms", type=int, default=4)
    p_auto.add_argument("--mode", choices=VALID_BACKEND_MODES, default=None, help="hybrid_dsh or pure_agy")
    p_auto.add_argument("--skip-approval", action="store_true")

    p_status = sub.add_parser("status", help="Inspect hardware, workflow stage, approval, and history")
    p_status.add_argument("workspace", type=Path)

    p_cfg = sub.add_parser("show-config", help="Print resolved unified system_config.json")
    p_cfg.add_argument("workspace", type=Path, nargs="?", default=None)

    args = parser.parse_args()
    if args.command == "survey":
        cmd_survey(args.goal, args.workspace)
    elif args.command == "render-board":
        probe_hardware(args.workspace)
        p = render_review_board(args.workspace)
        print(f"BOARD_RENDERED {p}")
    elif args.command == "serve-board":
        probe_hardware(args.workspace)
        serve_review_board(args.workspace, host=args.host, port=args.port)
    elif args.command == "revise":
        cmd_revise(args.goal, args.workspace, feedback_path=args.feedback, note=args.note)
    elif args.command == "approve":
        cmd_approve(args.workspace, approved_by=args.by, backend_mode=args.mode)
    elif args.command == "build":
        cmd_build(args.workspace, args.paradigm_id, args.goal, skip_approval=args.skip_approval)
    elif args.command == "execute":
        cmd_execute(args.workspace, args.paradigm_id, gpu_index=args.gpu, backend_mode=args.mode, skip_approval=args.skip_approval)
    elif args.command == "auto":
        cmd_auto(args.goal, args.workspace, args.max_paradigms, backend_mode=args.mode, skip_approval=args.skip_approval)
    elif args.command == "status":
        cmd_status(args.workspace)
    elif args.command == "show-config":
        print(json.dumps(load_system_config(args.workspace), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
