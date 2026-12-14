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
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from pathlib import Path
from typing import Literal

try:
    from filelock import FileLock
except ImportError:  # pragma: no cover
    FileLock = None

from pydantic import BaseModel, ConfigDict, Field

from config_loader import (
    DEFAULT_CONFIG_PATH,
    VALID_BACKEND_MODES,
    is_backend_mode_confirmed,
    load_system_config,
    resolve_codex_roles,
    resolve_dsh_roles,
    save_system_config,
)
from live_literature import (
    collect_live_literature,
    format_live_literature_for_prompt,
    sanitize_paradigm_references,
    verify_survey_literature,
)
from model_router import DSH_DELEGATED_TIER1_ROLES, MODEL_CHAINS, run_agy_with_failover
from review_board import render_review_board, serve_review_board

_SYS_CFG = load_system_config()
_THIS_DIR = Path(__file__).resolve().parent
_HISTORY_THREAD_LOCK = threading.Lock()


def _resolve_loop_bin(cfg: dict | None = None) -> Path:
    c = cfg or _SYS_CFG
    configured = (c.get("paths", {}).get("loop_bin") or "").strip()
    if configured:
        return Path(configured).expanduser()
    found = shutil.which("loop-research")
    if found:
        return Path(found)
    local_venv = _THIS_DIR.parent / "loop-research-agy" / ".venv" / "bin" / "loop-research"
    if local_venv.is_file():
        return local_venv
    return Path("loop-research")


def _resolve_agy_bin(cfg: dict | None = None) -> str:
    c = cfg or _SYS_CFG
    configured = (c.get("paths", {}).get("agy_bin") or "").strip()
    if configured:
        return str(Path(configured).expanduser())
    return shutil.which("agy") or "agy"


def _resolve_harness_dir(goal: dict | None = None, cfg: dict | None = None) -> Path | None:
    c = cfg or _SYS_CFG
    raw = (goal or {}).get("frozen_harness_dir") or c.get("paths", {}).get("harness_dir") or ""
    raw = str(raw).strip()
    return Path(raw).expanduser().resolve() if raw else None


def _resolve_experiment_python(cfg: dict | None = None) -> str:
    c = cfg or _SYS_CFG
    configured = (c.get("paths", {}).get("experiment_python") or "").strip()
    return str(Path(configured).expanduser()) if configured else sys.executable


def _resolve_workspace_runtime(workspace: Path | None = None) -> tuple[dict, Path, str, str]:
    cfg = load_system_config(workspace)
    return cfg, _resolve_loop_bin(cfg), _resolve_agy_bin(cfg), _resolve_experiment_python(cfg)


def _load_workspace_goal(workspace: Path, goal_path: Path | None = None) -> dict:
    if goal_path is not None and goal_path.is_file():
        return json.loads(goal_path.read_text(encoding="utf-8"))
    for candidate_file in (workspace / "paradigm_queue.json", workspace / "proposal_draft.json"):
        if candidate_file.is_file():
            try:
                gfile = json.loads(candidate_file.read_text(encoding="utf-8")).get("goal_file")
                if gfile and Path(gfile).is_file():
                    return json.loads(Path(gfile).read_text(encoding="utf-8"))
            except Exception:
                pass
    return {}


LOOP_BIN = _resolve_loop_bin()
AGY_BIN = _resolve_agy_bin()
HARNESS_DIR = _resolve_harness_dir()
EXPERIMENT_PYTHON = _resolve_experiment_python()


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LiteratureReference(Strict):
    paper_title: str = Field(min_length=5, max_length=240)
    venue_year: str = Field(min_length=4, max_length=80)
    benchmark_setting: str = Field(min_length=5, max_length=240)
    core_method: str = Field(min_length=15, max_length=800)
    relevance_and_risk_for_our_project: str = Field(min_length=15, max_length=800)
    doi_or_url: str = Field(default="", max_length=300)
    citations: int = Field(default=-1, ge=-1)
    access_level: Literal["body_excerpt", "abstract_page", "metadata_only", "model_prior"] = "model_prior"
    verified_by_live_search: bool = False
    source_id: str = Field(default="", max_length=128)
    relevance_score: int = Field(default=-1, ge=-1, le=10)
    subtopic: str = Field(default="", max_length=120)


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
    paper_references: list[str] = Field(min_length=1, max_length=8)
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
    derived_from_conclusions: list[str] = Field(default_factory=list, max_length=6)
    workflow_tier: Literal["fast_verify", "targeted_tune", "full_explore"] = "full_explore"
    workflow_tier_rationale: str = Field(default="", max_length=400)
    depends_on: list[str] = Field(default_factory=list, max_length=6)


class QueryPlan(Strict):
    queries: list[str] = Field(min_length=2, max_length=5)


class LiteratureScreenItem(Strict):
    candidate_id: str = Field(min_length=4, max_length=64)
    relevance_score: int = Field(ge=0, le=10)
    subtopic: str = Field(default="", max_length=120)
    keep: bool
    reason: str = Field(min_length=5, max_length=400)


class LiteratureScreenBatch(Strict):
    decisions: list[LiteratureScreenItem] = Field(default_factory=list, max_length=64)


class ProgressBrief(Strict):
    what_improved: str = Field(default="", max_length=1500)
    how_it_improved: str = Field(default="", max_length=1500)
    why_it_worked: str = Field(default="", max_length=1500)
    key_dead_ends: str = Field(default="", max_length=1500)


class SurveyProposal(Strict):
    progress_brief: ProgressBrief = Field(default_factory=ProgressBrief)
    diagnosis_of_past_failures: str = Field(min_length=20, max_length=3000)
    hardware_scheduling_strategy: str = Field(min_length=20, max_length=1500)
    literature_survey: list[LiteratureReference] = Field(min_length=4, max_length=15)
    paradigms: list[ParadigmProposal] = Field(min_length=1, max_length=12)
    research_questions_for_user: list[str] = Field(min_length=2, max_length=5)


def atomic_json(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _compact_prompt_for_cli(prompt: str, max_bytes: int = 110_000) -> str:
    """Keep `--print=...` safely below Linux MAX_ARG_STRLEN (131,072 bytes) to prevent Errno 7."""
    encoded = prompt.encode("utf-8")
    if len(encoded) <= max_bytes:
        return prompt
    head_budget = int(max_bytes * 0.70)
    tail_budget = max_bytes - head_budget - 128
    head = encoded[:head_budget].decode("utf-8", errors="ignore")
    tail = encoded[-tail_budget:].decode("utf-8", errors="ignore") if tail_budget > 0 else ""
    return f"{head}\n...[truncated {len(encoded) - max_bytes} bytes to stay below Linux CLI arg limit]...\n{tail}"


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


def verify_global_harness(goal: dict | None = None) -> dict:
    """Optionally verify a user-configured frozen evaluation harness has zero tampering."""
    hdir = _resolve_harness_dir(goal)
    if hdir is None:
        return {"status": "skipped_optional"}
    harness_script = hdir / "harness.py"
    if not harness_script.is_file():
        return {"status": "skipped_no_script", "harness_dir": str(hdir)}
    proc = subprocess.run(
        [sys.executable, str(harness_script)],
        capture_output=True, text=True, check=False, timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Global frozen harness integrity check failed: {proc.stderr or proc.stdout}")
    manifest = hdir / "harness_manifest.json"
    if manifest.is_file():
        return json.loads(manifest.read_text(encoding="utf-8"))
    return {"status": "ok", "harness_dir": str(hdir)}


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


def _repair_survey_execution_stages(structured: dict, raw_response: str = "") -> dict:
    """Recover or backfill `execution_stages` if `--json-schema` emitted an empty list."""
    paradigms = structured.get("paradigms")
    if not isinstance(paradigms, list):
        return structured
    needs_fix = any(not isinstance(p, dict) or len(p.get("execution_stages") or []) < 2 for p in paradigms)
    if not needs_fix:
        return structured

    recovered_by_idx: dict[int, list] = {}
    recovered_by_id: dict[str, list] = {}
    if isinstance(raw_response, str) and raw_response.strip():
        dec = json.JSONDecoder()
        pos = 0
        n = len(raw_response)
        while pos < n:
            while pos < n and raw_response[pos] != "{":
                pos += 1
            if pos >= n:
                break
            try:
                obj, end = dec.raw_decode(raw_response, pos)
                pos = end
            except json.JSONDecodeError:
                pos += 1
                continue
            if isinstance(obj, dict) and isinstance(obj.get("paradigms"), list):
                for idx, rp in enumerate(obj["paradigms"]):
                    if not isinstance(rp, dict):
                        continue
                    stages = rp.get("execution_stages")
                    if isinstance(stages, list) and len(stages) >= 2:
                        recovered_by_idx[idx] = stages
                        pid = rp.get("id") or (rp.get("name", "").split()[0] if isinstance(rp.get("name"), str) else "")
                        if pid:
                            recovered_by_id[pid] = stages

    for idx, p in enumerate(paradigms):
        if not isinstance(p, dict):
            continue
        stages = p.get("execution_stages")
        if isinstance(stages, list) and len(stages) >= 2:
            continue
        pid = p.get("id", "")
        cand = recovered_by_id.get(pid) or recovered_by_idx.get(idx)
        if cand and len(cand) >= 2:
            p["execution_stages"] = cand[:5]
        else:
            p["execution_stages"] = [
                {
                    "stage_name": "Data & Feature Preparation",
                    "resource_type": "cpu",
                    "estimated_minutes": 2.0,
                    "can_overlap_with_other_paradigms": True,
                    "detail": "Load datasets/caches and assemble fold-isolated features.",
                },
                {
                    "stage_name": "Training & Cross-Validation",
                    "resource_type": "cpu+gpu",
                    "estimated_minutes": 5.0,
                    "can_overlap_with_other_paradigms": True,
                    "detail": "Run hyperparameter search and full evaluation protocol.",
                },
                {
                    "stage_name": "Verification & Audit",
                    "resource_type": "cpu",
                    "estimated_minutes": 1.5,
                    "can_overlap_with_other_paradigms": False,
                    "detail": "Verify reproducibility, constraints, and zero-leakage invariants.",
                },
            ]
    return structured


def call_agy_structured(
    prompt: str,
    schema_model: type[BaseModel],
    work_dir: Path,
    *,
    stage: str = "survey",
    health_path: Path | None = None,
    timeout: int = 360,
    workspace: Path | None = None,
) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    schema_path = work_dir / "schema.json"
    atomic_json(schema_path, strict_schema(schema_model))
    hpath = health_path or (work_dir.parent.parent / "model_health.json")
    cfg, _, agy_bin, _ = _resolve_workspace_runtime(workspace)
    stage_chain = cfg.get("model_chains", {}).get(stage)
    safe_prompt = _compact_prompt_for_cli(prompt)

    def _build(model: str) -> list[str]:
        return [
            agy_bin,
            "--model", model,
            "--output-format", "json",
            "--json-schema", str(schema_path),
            "--disable-slash-commands",
            "--print-timeout", f"{timeout}s",
            f"--print={safe_prompt}",
        ]

    proc, actual_model, attempts = run_agy_with_failover(
        stage=stage,
        build_cmd=_build,
        cwd=work_dir,
        timeout=timeout,
        health_path=hpath,
        chain=stage_chain,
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
    if schema_model is SurveyProposal and isinstance(structured, dict):
        structured = _repair_survey_execution_stages(structured, envelope.get("response", ""))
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


def cmd_survey(
    goal_path: Path,
    workspace: Path,
    *,
    offline: bool = False,
    max_papers: int = 14,
    lit_timeout: int = 90,
) -> dict:
    """Stage A: Hardware probe + multi-perspective live literature survey & relevance gate -> HTML Review Board."""
    goal = json.loads(goal_path.read_text(encoding="utf-8"))
    verify_global_harness(goal)
    hw = probe_hardware(workspace)
    history_path = workspace / "paradigm_history.json"
    history = json.loads(history_path.read_text()) if history_path.is_file() else []
    kb = load_shared_kb_summary(Path(goal["shared_memory_dir"]) if goal.get("shared_memory_dir") else None)

    def _plan_english_queries(g: dict, feedback: str | None = None) -> list[str]:
        q_prompt = (
            "Generate 4-5 orthogonal, domain-exact English academic search queries (3-6 standard scientific terms each) "
            "for OpenAlex/arXiv to thoroughly survey relevant methods for the research goal below. "
            "Cover distinct technical subtopics (e.g., primary task/benchmark, representation/alignment, fusion/architecture, "
            "and small-sample/causal robustness). "
            "STRICT RULES: NEVER include private project slugs, track numbers (track2/p1/phase4), local filenames, "
            "or ambiguous single words alone. Return ONLY valid JSON.\n\n"
            + json.dumps({
                "project_title": g.get("project_title") or g.get("title") or "",
                "research_objective": (g.get("research_objective") or g.get("high_level_goal") or g.get("objective") or "")[:3000],
                "known_refuted_approaches": (g.get("known_refuted_approaches") or g.get("historically_refuted_paradigms") or [])[:6],
                "refinement_feedback": feedback or "",
            }, ensure_ascii=False, indent=2)
        )
        q_dir = workspace / "surveys" / f"queries-{int(time.time())}-{uuid.uuid4().hex[:6]}"
        res = call_agy_structured(
            q_prompt,
            QueryPlan,
            q_dir,
            stage="survey",
            health_path=workspace / "model_health.json",
            timeout=90,
            workspace=workspace,
        )
        return list(res.get("queries") or [])

    def _screen_candidates(g: dict, candidates: list[dict]) -> list[dict]:
        compact = [
            {
                "candidate_id": c["candidate_id"],
                "title": c.get("title", ""),
                "year": c.get("year"),
                "venue": c.get("venue", ""),
                "citations": c.get("citations", 0),
                "abstract": (c.get("abstract") or "")[:900],
            }
            for c in candidates
        ]
        s_prompt = (
            "You are a strict peer-review Literature Relevance Screener. Score EVERY candidate paper from 0 to 10 "
            "on direct technical relevance to the research objective below:\n"
            "- 8-10: Directly studies the target task, core modalities, or directly transferable alignment/fusion method.\n"
            "- 7: Clearly transferable methodological tool/architecture with genuine scientific relevance.\n"
            "- 0-6: Unrelated domain (e.g. nuclear fusion, immunology, unrelated medical imaging/NLP/IR fusion) or superficial keyword collision -> MUST set keep=false!\n"
            "Be ruthless: rejecting irrelevant papers is far better than polluting the survey. "
            "Return one decision per candidate_id in JSON.\n\n"
            + json.dumps({
                "research_objective": (g.get("research_objective") or g.get("high_level_goal") or g.get("objective") or "")[:2500],
                "candidates": compact,
            }, ensure_ascii=False, indent=2)
        )
        s_dir = workspace / "surveys" / f"screen-{int(time.time())}-{uuid.uuid4().hex[:6]}"
        res = call_agy_structured(
            s_prompt,
            LiteratureScreenBatch,
            s_dir,
            stage="survey",
            health_path=workspace / "model_health.json",
            timeout=150,
            workspace=workspace,
        )
        return list(res.get("decisions") or [])

    live_lit = collect_live_literature(
        goal,
        workspace,
        offline=offline,
        max_papers=max_papers,
        timeout_seconds=lit_timeout,
        query_planner_fn=_plan_english_queries,
        screener_fn=_screen_candidates,
    )
    live_lit_prompt = format_live_literature_for_prompt(live_lit)

    prompt = (
        "You are the Tier-2 Strategic Research Consultant & Hardware-Aware Experiment Planner of a Human-in-the-Loop "
        "Two-Tier Autonomous Research System.\n"
        "IMPORTANT: Your output will be rendered directly into an interactive Chinese/English HTML Review Board "
        "with a live Progress Dashboard & CPU/GPU Gantt chart BEFORE any code is written or GPU experiment is run.\n"
        "Write clear, CONCISE, technically honest Chinese (keep each field to 2-4 crisp sentences; do NOT read files "
        "or run shell commands — all needed project, screened literature, & hardware context is already provided below).\n"
        "Your job:\n"
        "1. Fill `progress_brief` for the human researcher so they can grasp our current standing in 10 seconds:\n"
        "   - `what_improved`: concrete metric gains so far from initial baseline to current best (or initial baseline state if Round 0);\n"
        "   - `how_it_improved`: which concrete methods/changes drove those gains;\n"
        "   - `why_it_worked`: empirical mechanism explanation grounded in actual measurements;\n"
        "   - `key_dead_ends`: refuted directions and pitfalls to avoid.\n"
        "2. Survey 8-12 representative, HIGH-RELEVANCE papers/methods grouped across technical subtopics (`subtopic`). "
        "STRICT GROUNDING & RELEVANCE RULE: Prioritize papers in `live_literature_evidence.papers` (all pre-screened with relevance >= 7), "
        "copying their exact `source_id`, `doi_or_url`, `citations`, `relevance_score`, and `access_level` (`verified_by_live_search: true`). "
        "You may also include user-specified anchor papers from `goal.reference_paper` or classic domain benchmarks with "
        "`source_id: \"\"`, `doi_or_url: \"\"`, `citations: -1`, `access_level: \"model_prior\"`, `verified_by_live_search: false` — "
        "NEVER invent URLs/citations and NEVER include off-topic papers.\n"
        "3. Diagnose prior empirical failures AND promising partial results in `completed_paradigm_history`.\n"
        "4. Formulate `hardware_scheduling_strategy`: explain how to maximally utilize the detected CPU threads, RAM, "
        "and multiple GPUs.\n"
        "5. Propose the exact number of orthogonal, well-justified candidate directions warranted by the research goal "
        "(typically 1-8; up to 12 if needed). STRICT ANTI-PADDING & ANTI-MERGING RULE: NEVER invent filler directions "
        "just to hit 4, and NEVER cram two independent hypotheses into one paradigm just to stay within 4; if `goal.json` "
        "lists explicit directions, preserve them 1-to-1. For EACH direction:\n"
        "   - Fill `derived_from_conclusions`: 1-3 crisp bullets stating WHICH prior empirical conclusion/bottleneck directly motivated this direction;\n"
        "   - Judge and set `workflow_tier` (`fast_verify` for clear ablation/audit/calibration/reproduction checks; "
        "`targeted_tune` for well-defined architecture/hyperparameter refinement; `full_explore` for novel architectures "
        "or high-uncertainty exploration) and explain your choice in 1 sentence in `workflow_tier_rationale`;\n"
        "   - Set `depends_on` to any upstream paradigm IDs in this proposal that must finish first (empty list if independent);\n"
        "   - Cite ONLY genuinely relevant papers in `paper_references`;\n"
        "   - NEVER leave `execution_stages` empty (2-4 stages) and list 2-6 `tunable_axes`.\n"
        "6. Ask 3-4 sharp clarifying questions (`research_questions_for_user`).\n"
        "Set `agent_response_to_feedback` to \"\" for this initial draft.\n"
        "Return ONLY valid JSON matching the schema.\n\n"
        + json.dumps({
            "goal": goal,
            "detected_hardware": hw,
            "live_literature_evidence": live_lit_prompt,
            "shared_kb_approved_lessons": kb,
            "completed_paradigm_history": history,
        }, ensure_ascii=False, indent=2)
    )
    survey_dir = workspace / "surveys" / f"round-{int(time.time())}"
    draft = call_agy_structured(
        prompt, SurveyProposal, survey_dir, stage="survey", health_path=workspace / "model_health.json", timeout=420, workspace=workspace
    )
    draft["literature_survey"] = verify_survey_literature(draft.get("literature_survey", []), live_lit)
    draft["paradigms"] = sanitize_paradigm_references(draft.get("paradigms", []), live_lit)
    draft["live_literature_meta"] = {
        "status": live_lit.get("status"),
        "provider": live_lit.get("provider"),
        "queries": live_lit.get("queries", []),
        "seed_refs": live_lit.get("seed_refs", []),
        "unique_hits": live_lit.get("unique_hits", 0),
        "screened_count": live_lit.get("screened_count", 0),
        "retrieved_count": live_lit.get("retrieved_count", 0),
        "rejected_count": live_lit.get("rejected_count", 0),
        "refinement_rounds": live_lit.get("refinement_rounds", 0),
        "verified_refs_count": sum(1 for x in draft["literature_survey"] if x.get("verified_by_live_search")),
        "errors": live_lit.get("errors", []),
    }
    draft["created_at"] = time.time()
    draft["revision_number"] = 0
    draft["goal_file"] = str(goal_path.resolve())
    atomic_json(workspace / "proposal_draft.json", draft)
    stale_app = workspace / "approved_plan.json"
    if stale_app.is_file():
        stale_app.unlink()
    board_path = render_review_board(workspace)
    print(
        f"SURVEY_READY draft={workspace / 'proposal_draft.json'} board={board_path} "
        f"live_lit={live_lit.get('status')} verified_refs={draft['live_literature_meta']['verified_refs_count']} "
        f"rejected_noise={draft['live_literature_meta']['rejected_count']}"
    )
    return draft


def cmd_revise(goal_path: Path, workspace: Path, feedback_path: Path | None = None, note: str | None = None) -> dict:
    """Stage B: Incorporate user HTML annotations / Q&A answers / chat notes and re-render the Review Board."""
    goal = json.loads(goal_path.read_text(encoding="utf-8"))
    verify_global_harness(goal)
    hw = probe_hardware(workspace)
    draft_path = workspace / "proposal_draft.json"
    if not draft_path.is_file():
        raise RuntimeError(f"No proposal_draft.json in {workspace}. Run `survey` first.")
    prev_draft = json.loads(draft_path.read_text(encoding="utf-8"))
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
        prompt, SurveyProposal, rev_dir, stage="revise", health_path=workspace / "model_health.json", timeout=420, workspace=workspace
    )
    live_lit_path = workspace / "live_literature.json"
    live_lit = json.loads(live_lit_path.read_text(encoding="utf-8")) if live_lit_path.is_file() else {}
    revised["literature_survey"] = verify_survey_literature(revised.get("literature_survey", []), live_lit)
    if prev_draft.get("live_literature_meta"):
        meta = dict(prev_draft["live_literature_meta"])
        meta["verified_refs_count"] = sum(1 for x in revised["literature_survey"] if x.get("verified_by_live_search"))
        revised["live_literature_meta"] = meta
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

    # Persist unified per-workspace system_config.json so all components read the exact approved parameters.
    # Sticky backend choice: once confirmed at experiment start, remember it for all subsequent waves/rounds
    # unless the user explicitly asks to switch via `--mode` or feedback.
    cfg["execution_backend_mode"] = chosen_backend_mode
    cfg["backend_mode_confirmed"] = True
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
        "backend_mode_confirmed": True,
        "active_dsh_roles": resolve_dsh_roles(cfg, chosen_backend_mode),
        "active_codex_roles": resolve_codex_roles(cfg, chosen_backend_mode),
        "global_note": feedback.get("global_note", ""),
    }
    atomic_json(workspace / "approved_plan.json", approval_record)
    board_path = render_review_board(workspace)
    print(json.dumps({**approval_record, "board": str(board_path)}, ensure_ascii=False, indent=2))
    return approval_record


def cmd_build(workspace: Path, paradigm_id: str, goal_path: Path, *, timeout: int = 900, skip_approval: bool = False) -> Path:
    require_approval(workspace, paradigm_id, skip_approval=skip_approval)
    cfg, loop_bin, agy_bin, exp_python = _resolve_workspace_runtime(workspace)
    hw = probe_hardware(workspace)
    queue = json.loads((workspace / "paradigm_queue.json").read_text())
    goal = json.loads(goal_path.read_text(encoding="utf-8"))
    verify_global_harness(goal)
    proposal = next((p for p in queue["paradigms"] if p["id"] == paradigm_id), None)
    if proposal is None:
        raise ValueError(f"Paradigm {paradigm_id!r} not found in paradigm_queue.json")

    repo_dir = (workspace / "paradigms" / paradigm_id).resolve()
    repo_dir.mkdir(parents=True, exist_ok=True)
    shared_cache_dir = (workspace / "shared_cache").resolve()
    paradigm_cache_dir = (shared_cache_dir / paradigm_id).resolve()
    paradigm_cache_dir.mkdir(parents=True, exist_ok=True)

    hdir = _resolve_harness_dir(goal, cfg)
    split_src = goal.get("split_manifest_source") or (str(hdir / "splits.json") if hdir and (hdir / "splits.json").is_file() else "")
    if split_src and Path(split_src).expanduser().is_file():
        shutil.copy2(Path(split_src).expanduser(), repo_dir / "splits.json")

    entry_script = goal.get("entrypoint_script", "run_experiment.py")
    read_only = list(goal.get("read_only_paths") or [])
    if hdir is not None:
        read_only.append(str(hdir))
    ro_clause = f" NEVER modify read-only paths: {read_only}." if read_only else ""
    harness_clause = (
        f"2. `{entry_script}` MUST import and invoke the frozen evaluation harness inside `{hdir}` to compute metrics and `fold_results`. Do NOT write a custom evaluator.\n"
        if hdir is not None
        else f"2. `{entry_script}` MUST implement a deterministic, leakage-free evaluator matching `evaluation_protocol` in the goal specification and write `metrics` and `fold_results`.\n"
    )
    eval_proto = goal.get("evaluation_protocol", "Follow the exact validation split and zero-leakage protocol defined in the goal JSON.")
    metric_guidance = goal.get(
        "builder_metric_guidance",
        "matching goal targets (`target_metric`, `target_score`, `metric_direction`, hard limits, and `paradigm_pivot_metric` / `paradigm_pivot_floor` / `paradigm_pivot_batches: 2`)",
    )
    shared_mem = goal.get("shared_memory_dir") or str((workspace / "shared_research_memory").resolve())
    project_key = goal.get("project_key", "research-project")
    v3_cfg = cfg.get("tier1_v3_defaults", {})
    v3_settings_str = (
        f"`max_batches: {v3_cfg.get('max_batches', 3)}`, `max_experiments: {v3_cfg.get('max_experiments', 9)}`, "
        f"`branches: {v3_cfg.get('branches', 3)}`, `concurrency: {v3_cfg.get('concurrency', 1)}`, "
        f"`frontier_size: {v3_cfg.get('frontier_size', 4)}`, `pareto_frontier: {str(bool(v3_cfg.get('pareto_frontier', True))).lower()}`, "
        f"`intervention_mode: \"{v3_cfg.get('intervention_mode', 'coupled')}\"`, "
        f"`coder_self_repair_attempts: {v3_cfg.get('coder_self_repair_attempts', 2)}`, "
        f"`auto_apply_refutations: {str(bool(v3_cfg.get('auto_apply_refutations', True))).lower()}`, "
        f"`independent_review: {str(bool(v3_cfg.get('independent_review', True))).lower()}`"
    )

    builder_prompt = _compact_prompt_for_cli(
        f"You are the Tier-2 Autonomous Paradigm Builder. Build a clean, self-contained, Git-tracked experiment "
        f"repository inside `{repo_dir}` for the following USER-APPROVED strategic paradigm:\n\n"
        + json.dumps(proposal, ensure_ascii=False, indent=2)
        + f"\n\nRESEARCH GOAL SPECIFICATION:\n{json.dumps(goal, ensure_ascii=False, indent=2)}"
        + f"\n\nHOST HARDWARE PROFILE:\n{json.dumps(hw, ensure_ascii=False, indent=2)}"
        + "\n\nHARD ENGINEERING & SCIENTIFIC REQUIREMENTS (NON-NEGOTIABLE):\n"
        f"1. ONLY create/edit files inside `{repo_dir}`.{ro_clause}\n"
        + harness_clause
        + f"3. `{entry_script}` MUST read `LOOP_PARAMETERS`, `LOOP_SPLIT_MANIFEST`, `LOOP_METRICS`, `LOOP_SEED` from env, "
        f"respect `CUDA_VISIBLE_DEVICES` (use `cuda:0` when CUDA is available), strictly enforce `{eval_proto}`, "
        "and write `{\"metrics\": ..., \"fold_results\": ...}` to `LOOP_METRICS`. "
        "METRIC NAMING RULE: Every key inside `metrics` MUST use ONLY ASCII alphanumerics, `_`, `-`, and `.` "
        "(NEVER `<`, `>`, `%`, `()`, `@`, `:`, or non-ASCII characters — MLflow rejects them).\n"
        f"4. PERSISTENT CACHE & PARAM-HASH RULE (CRITICAL): Tier-1 runs each candidate inside an ephemeral `checkout-*/repo/` temp directory that is deleted immediately after exit. "
        f"NEVER write large precomputed features/embeddings/checkpoints under `Path(__file__).resolve().parent`! "
        f"MUST write and read persistent caches inside `Path(os.environ.get('LOOP_PARADIGM_CACHE_DIR', '{paradigm_cache_dir}'))` "
        f"(and read cross-paradigm caches from `LOOP_SHARED_CACHE_DIR` if needed) using atomic `.tmp` + `os.replace()` writes. "
        "CACHE KEY RULE: Every persistent cache filename/key MUST include a deterministic hash of ALL tunable parameters that affect that cached artifact, so changing any parameter NEVER returns a stale baseline cache!\n"
        "4b. CROSS-PARADIGM ARTIFACT CONTRACT (OOF / PREDICTIONS): Whenever exporting OOF predictions or intermediate features for downstream paradigms, ALWAYS include explicit metadata fields: "
        "`score_semantics` (`probability` | `logit` | `rank` | `raw_score`), `default_threshold`, `sample_ids_sha256`, `split_protocol`, `paradigm_id`, and `generated_at`. "
        "Downstream paradigms MUST assert `score_semantics` and `sample_ids_sha256` match before fusing (fail fast on mismatch instead of silently computing zero scores).\n"
        f"5. Create `smoke_check.py`: `LOOP_PARAMETERS_JSON` is a FILE PATH (NOT a raw JSON string) — read it via `json.loads(Path(os.environ['LOOP_PARAMETERS_JSON']).read_text())`, verify inputs & 1-step forward pass in <15s.\n"
        f"6. Create `study_spec.json` for `loop-research-agy` with:\n"
        f"   - `command_experiment.repository = \"{repo_dir}\"`, `revision = \"HEAD\"`, "
        f"`command = [\"{exp_python}\", \"{entry_script}\"]`, `smoke_command = [\"{exp_python}\", \"smoke_check.py\"]`, `split_manifest = \"splits.json\"`\n"
        f"   - `metrics` and `metric_policy`: {metric_guidance}\n"
        f"   - V3 settings (from system_config.json): {v3_settings_str}, "
        f"`project_key: \"{project_key}\"`, `shared_memory_dir: \"{shared_mem}\"`.\n"
        f"7. Initialize git in `{repo_dir}`, commit all files, and verify BOTH synchronously (<20s each):\n"
        f"   - `{loop_bin} preflight {repo_dir}/study_spec.json` returns `status: ready`\n"
        f"   - `LOOP_PARAMETERS_JSON=<baseline> {exp_python} {repo_dir}/smoke_check.py` exits 0.\n"
        f"8. CRITICAL EXECUTION CONSTRAINT: NEVER launch background tasks or run full `{entry_script}` during build (that triggers print_timeout). Keep every shell command fast (<20s) and synchronous, commit cleanly, and reply with a short confirmation immediately."
    )
    log_dir = workspace / "build_logs" / paradigm_id
    log_dir.mkdir(parents=True, exist_ok=True)
    proc, actual_model, attempts = run_agy_with_failover(
        stage="build",
        build_cmd=lambda m: [
            agy_bin,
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
        chain=cfg.get("model_chains", {}).get("build"),
    )
    (log_dir / "stdout.json").write_text(proc.stdout, encoding="utf-8")
    (log_dir / "stderr.log").write_text(proc.stderr, encoding="utf-8")
    atomic_json(log_dir / "routing.json", {"stage": "build", "actual_model": actual_model, "attempts": attempts})
    verify_global_harness(goal)
    if proc.returncode != 0:
        raise RuntimeError(f"Builder agy failed on {actual_model} for {paradigm_id} (exit {proc.returncode}): {proc.stderr[:500]}")
    preflight = subprocess.run(
        [str(loop_bin), "preflight", str(repo_dir / "study_spec.json")],
        capture_output=True, text=True, check=False, timeout=60,
    )
    if preflight.returncode != 0 or '"status": "ready"' not in preflight.stdout:
        raise RuntimeError(f"Built paradigm failed loop-research preflight: {preflight.stdout}\n{preflight.stderr}")
    print(f"PARADIGM_BUILT_READY {paradigm_id} -> {repo_dir}")
    return repo_dir


def cmd_repair_build(workspace: Path, paradigm_id: str, stderr_text: str, *, timeout: int = 420, goal: dict | None = None) -> None:
    cfg, _, agy_bin, _ = _resolve_workspace_runtime(workspace)
    resolved_goal = goal if goal is not None else _load_workspace_goal(workspace)
    repo_dir = (workspace / "paradigms" / paradigm_id).resolve()
    repair_prompt = _compact_prompt_for_cli(
        f"You are repairing a freshly built paradigm repository at `{repo_dir}` whose baseline `loop-research init` failed.\n"
        f"ONLY edit files inside `{repo_dir}`. NEVER touch any frozen evaluation harness or read-only dataset directories.\n"
        f"If the failure is a timeout (e.g. >1800s), ensure large caches use `LOOP_PARADIGM_CACHE_DIR` with atomic `.tmp` + `os.replace()` writes, and optimize training efficiency so full validation finishes comfortably within budget.\n"
        f"IMPORTANT EXECUTION CONSTRAINT: Do NOT run the full experiment script or leave any background process running inside this repair turn (that triggers print_timeout). Only inspect/edit files, run `smoke_check.py` (<15s) synchronously, `git add` & `git commit` your fix in `{repo_dir}`, and reply briefly so `loop-research init` can run the full baseline next.\n"
        f"Init diagnostic logs:\n{stderr_text[-3000:]}\n\n"
        f"Fix the issue (or review & commit any pending uncommitted repair edits if already sound), verify `smoke_check.py` passes, commit to git in `{repo_dir}`, and exit immediately."
    )
    proc, actual_model, _ = run_agy_with_failover(
        stage="repair",
        build_cmd=lambda m: [
            agy_bin, "--model", m, "--dangerously-skip-permissions",
            "--add-dir", str(repo_dir), "--output-format", "json",
            "--print-timeout", f"{timeout}s", f"--print={repair_prompt}",
        ],
        cwd=repo_dir,
        timeout=timeout,
        health_path=workspace / "model_health.json",
        chain=cfg.get("model_chains", {}).get("repair"),
    )
    verify_global_harness(resolved_goal)
    if proc.returncode != 0:
        raise RuntimeError(f"Builder self-repair failed on {actual_model} for {paradigm_id}: {proc.stderr[:500]}")


VALID_WORKFLOW_TIERS = ("auto", "fast_verify", "targeted_tune", "full_explore")


def route_paradigm_workflow_tier(
    workspace: Path,
    paradigm_id: str,
    cfg: dict,
    override: str | None = None,
) -> tuple[str, dict]:
    """LLM-driven Workflow Router (zero keyword hacks): CLI override -> LLM/user-assigned paradigm tier -> safe fallback."""
    router_cfg = cfg.get("workflow_router", {})
    tiers = router_cfg.get("tiers", {})
    if not router_cfg.get("enabled", True):
        return "full_explore", tiers.get("full_explore", {})

    explicit_override = (override or "").strip().lower()
    if explicit_override in {"fast_verify", "targeted_tune", "full_explore"}:
        return explicit_override, tiers.get(explicit_override, {})

    meta: dict = {}
    for qfile in (workspace / "paradigm_queue.json", workspace / "proposal_draft.json"):
        if qfile.is_file():
            try:
                qdata = json.loads(qfile.read_text(encoding="utf-8"))
                meta = next((p for p in qdata.get("paradigms", []) if p.get("id") == paradigm_id), {})
                if meta:
                    break
            except Exception:
                meta = {}

    assigned = str(meta.get("workflow_tier") or "").strip().lower()
    if assigned in {"fast_verify", "targeted_tune", "full_explore"}:
        return assigned, tiers.get(assigned, {})

    default_tier = str(router_cfg.get("default_tier") or "auto").strip().lower()
    if default_tier in {"fast_verify", "targeted_tune", "full_explore"}:
        return default_tier, tiers.get(default_tier, {})

    fallback = str(router_cfg.get("fallback_tier") or "full_explore").strip().lower()
    if fallback not in {"fast_verify", "targeted_tune", "full_explore"}:
        fallback = "full_explore"
    return fallback, tiers.get(fallback, {})


def _snapshot_upstream_dependencies(workspace: Path, paradigm_id: str) -> tuple[list[dict], bool]:
    """Record live provenance of declared `depends_on` upstream paradigms at launch time (never hard-blocks manual runs)."""
    deps: list[str] = []
    for qfile in (workspace / "paradigm_queue.json", workspace / "proposal_draft.json"):
        if qfile.is_file():
            try:
                qdata = json.loads(qfile.read_text(encoding="utf-8"))
                meta = next((p for p in qdata.get("paradigms", []) if p.get("id") == paradigm_id), None)
                if meta:
                    deps = [str(d).strip() for d in (meta.get("depends_on") or []) if str(d).strip()]
                    break
            except Exception:
                pass
    if not deps:
        return [], False

    history_path = workspace / "paradigm_history.json"
    hist_by_id: dict[str, dict] = {}
    if history_path.is_file():
        try:
            for item in json.loads(history_path.read_text(encoding="utf-8")):
                if item.get("paradigm_id"):
                    hist_by_id[item["paradigm_id"]] = item
        except Exception:
            pass

    now_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    snapshots: list[dict] = []
    any_incomplete = False
    for dep in deps:
        h = hist_by_id.get(dep)
        if h and h.get("verdict") != "interrupted" and h.get("phase") == "complete":
            snapshots.append({
                "paradigm_id": dep,
                "status_at_launch": "completed",
                "verdict": h.get("verdict"),
                "best_primary": h.get("frontier_best_primary"),
                "checked_at": now_str,
            })
            continue
        any_incomplete = True
        live_p = workspace / "runs" / dep / "live_summary.json"
        state_p = workspace / "runs" / dep / "state.json"
        if live_p.is_file():
            try:
                ls = json.loads(live_p.read_text(encoding="utf-8"))
                snapshots.append({
                    "paradigm_id": dep,
                    "status_at_launch": "in_progress",
                    "phase": ls.get("phase"),
                    "completed_batches": ls.get("completed_batches", 0),
                    "used": ls.get("used", 0),
                    "best_metrics": ls.get("best_metrics") or {},
                    "updated_at": ls.get("updated_at") or now_str,
                    "checked_at": now_str,
                })
                continue
            except Exception:
                pass
        if state_p.is_file():
            try:
                st = json.loads(state_p.read_text(encoding="utf-8"))
                snapshots.append({
                    "paradigm_id": dep,
                    "status_at_launch": "in_progress",
                    "phase": st.get("phase"),
                    "completed_batches": st.get("completed_batches", 0),
                    "used": st.get("used", 0),
                    "best_metrics": st.get("best_metrics") or {},
                    "checked_at": now_str,
                })
                continue
            except Exception:
                pass
        snapshots.append({
            "paradigm_id": dep,
            "status_at_launch": "missing",
            "checked_at": now_str,
        })
    return snapshots, any_incomplete


def _compute_paradigm_verdict(
    state: dict,
    *,
    primary_metric: str,
    direction: str,
    best_primary: float,
    best_metrics: dict,
    baseline_metrics: dict,
    goal_baseline_val: float | int | None,
    frontier_vals: list[float],
) -> Literal["goal_met", "promising", "interrupted", "falsified"]:
    """Strict, honest paradigm verdict: honors explicit falsification flags, review/interrupt stops, and true baseline deltas."""
    stop_reason = str(state.get("stop_reason") or "")
    phase = str(state.get("phase") or "")
    if stop_reason in {"validation_targets_met", "offline_targets_met"}:
        return "goal_met"
    if phase == "review" or stop_reason in {
        "infrastructure_retry_limit",
        "infra_circuit_breaker",
        "review_replay_timeout",
        "planner_contract_retry_limit",
        "analysis_contract_retry_limit",
        "independent_review_disagreement",
        "candidate_contract_retry_limit",
        "unclassified_training_failure",
        "research_evidence_insufficient",
    }:
        return "interrupted"
    if stop_reason in {"paradigm_pivot", "paradigm_pivot_triggered"}:
        return "falsified"
    # Honor explicit self-reported falsification flags emitted by the paradigm code (e.g. falsified=1 / refuted=1).
    for flag_key in ("falsified", "refuted", "hypothesis_falsified", "is_falsified"):
        flag_val = (best_metrics or {}).get(flag_key)
        if isinstance(flag_val, bool) and flag_val:
            return "falsified"
        if isinstance(flag_val, (int, float)) and float(flag_val) >= 1.0:
            return "falsified"
    ref_baseline = goal_baseline_val
    if ref_baseline is None and isinstance((baseline_metrics or {}).get(primary_metric), (int, float)):
        ref_baseline = float(baseline_metrics[primary_metric])
    if ref_baseline is not None and frontier_vals:
        eps = 1e-9
        improved = (best_primary < float(ref_baseline) - eps) if direction.startswith("min") else (best_primary > float(ref_baseline) + eps)
        return "promising" if improved else "falsified"
    return "falsified"


def cmd_execute(
    workspace: Path,
    paradigm_id: str,
    *,
    gpu_index: int | None = None,
    backend_mode: str | None = None,
    workflow_tier: str | None = None,
    skip_approval: bool = False,
) -> dict:
    approval = require_approval(workspace, paradigm_id, skip_approval=skip_approval)
    goal_cfg = _load_workspace_goal(workspace)
    verify_global_harness(goal_cfg)
    cfg, loop_bin, _, _ = _resolve_workspace_runtime(workspace)
    active_mode = backend_mode or approval.get("execution_backend_mode") or cfg["execution_backend_mode"]
    dsh_roles = resolve_dsh_roles(cfg, active_mode)
    codex_roles = resolve_codex_roles(cfg, active_mode)
    codex_cfg = cfg.get("codex_settings", {})
    eff_tier, tier_cfg = route_paradigm_workflow_tier(workspace, paradigm_id, cfg, override=workflow_tier)
    upstream_snapshot, upstream_incomplete = _snapshot_upstream_dependencies(workspace, paradigm_id)
    if upstream_incomplete:
        incomplete_names = [s["paradigm_id"] for s in upstream_snapshot if s.get("status_at_launch") != "completed"]
        print(
            f"=== NOTICE: Launching {paradigm_id} with incomplete upstream dependencies {incomplete_names} "
            f"(recorded in provenance snapshot; report will be tagged upstream_incomplete=true) ===",
            flush=True,
        )

    repo_dir = (workspace / "paradigms" / paradigm_id).resolve()
    spec_path = repo_dir / "study_spec.json"
    run_dir = (workspace / "runs" / paradigm_id).resolve()
    shared_cache_dir = (workspace / "shared_cache").resolve()
    paradigm_cache_dir = (shared_cache_dir / paradigm_id).resolve()
    paradigm_cache_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    tier1_chain = cfg["model_chains"]["tier1"]
    env["LOOP_AGY_MODEL"] = tier1_chain[0]
    env["LOOP_AGY_FALLBACK_MODELS"] = ",".join(tier1_chain[1:])
    env["LOOP_AGY_HEALTH_FILE"] = str((workspace / "model_health.json").resolve())
    env["LOOP_PARADIGM_CACHE_DIR"] = str(paradigm_cache_dir)
    env["LOOP_SHARED_CACHE_DIR"] = str(shared_cache_dir)
    env["LOOP_WORKFLOW_TIER"] = eff_tier
    env["LOOP_WORKFLOW_AUTO_ESCALATE"] = "1" if cfg.get("workflow_router", {}).get("auto_escalate_on_stagnation", True) else "0"
    if tier_cfg.get("max_batches"):
        env["LOOP_MAX_BATCHES_OVERRIDE"] = str(int(tier_cfg["max_batches"]))
    for cfg_key, env_key in (
        ("skip_orthogonality_review", "LOOP_SKIP_ORTHOGONALITY_REVIEW"),
        ("skip_independent_review", "LOOP_SKIP_INDEPENDENT_REVIEW"),
        ("skip_progressive_research", "LOOP_SKIP_PROGRESSIVE_RESEARCH"),
        ("skip_curation_llm", "LOOP_SKIP_CURATION_LLM"),
    ):
        if cfg_key in tier_cfg:
            env[env_key] = "1" if tier_cfg[cfg_key] else "0"
    env["LOOP_DSH_ROLES"] = ",".join(dsh_roles)
    dsh_bin_raw = str(cfg["dsh_settings"].get("dsh_binary") or "").strip()
    dsh_env_raw = str(cfg["dsh_settings"].get("dsh_env_file") or "").strip()
    env["LOOP_DSH_BINARY"] = str(Path(dsh_bin_raw).expanduser()) if dsh_bin_raw else ""
    env["LOOP_DSH_ENV_FILE"] = str(Path(dsh_env_raw).expanduser()) if dsh_env_raw else str(Path.home() / ".dsh" / ".env")
    env["LOOP_DSH_TIMEOUT"] = str(cfg["dsh_settings"]["dsh_timeout_seconds"])
    env["LOOP_CODEX_ROLES"] = ",".join(codex_roles)
    codex_bin_raw = str(codex_cfg.get("codex_binary") or shutil.which("codex") or "").strip()
    env["LOOP_CODEX_BINARY"] = str(Path(codex_bin_raw).expanduser()) if codex_bin_raw else ""
    env["LOOP_CODEX_MODEL"] = str(codex_cfg.get("codex_model") or "")
    env["LOOP_CODEX_TIMEOUT"] = str(codex_cfg.get("codex_timeout_seconds", 180))
    env["LOOP_CODEX_SANDBOX"] = str(codex_cfg.get("codex_sandbox", "read-only"))
    if gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    print(
        f"=== EXECUTING {paradigm_id} | tier={eff_tier} (max_b={env.get('LOOP_MAX_BATCHES_OVERRIDE', 'spec')}) "
        f"| mode={active_mode} | GPU={gpu_index} "
        f"| cache={paradigm_cache_dir} "
        f"| agy_chain={' -> '.join(tier1_chain)} "
        f"| dsh_roles={env['LOOP_DSH_ROLES'] or '<disabled>'} "
        f"| codex_roles={env['LOOP_CODEX_ROLES'] or '<disabled>'} ===",
        flush=True,
    )

    if not (run_dir / "state.json").is_file():
        for attempt in range(3):
            if (run_dir / "state.json").is_file():
                break
            if run_dir.exists() and not (run_dir / "state.json").is_file():
                shutil.rmtree(run_dir)
            init_proc = subprocess.run(
                [str(loop_bin), "init", str(spec_path), str(run_dir)],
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
                cmd_repair_build(workspace, paradigm_id, err_text, goal=goal_cfg)
            else:
                raise RuntimeError(f"loop-research init failed after self-repair for {paradigm_id}:\n{err_text}")
    subprocess.run([str(loop_bin), "run", str(run_dir), "--interval", "3", "--max-ticks", "0"], env=env, check=True)
    verify_global_harness(goal_cfg)

    state = json.loads((run_dir / "state.json").read_text())
    graph = json.loads((run_dir / "graph.json").read_text()) if (run_dir / "graph.json").is_file() else {}
    esc_path = run_dir / "escalations.json"
    esc_doc = json.loads(esc_path.read_text(encoding="utf-8")) if esc_path.is_file() else {}
    quarantined_targets = list(state.get("quarantined_targets") or esc_doc.get("quarantined_targets") or [])
    escalations = list(state.get("escalations") or esc_doc.get("escalations") or [])
    unrecoverable_tech = int(state.get("unrecoverable_tech_failures", esc_doc.get("unrecoverable_tech_failures", len(escalations))))

    best_metrics = state.get("best_metrics") or {}
    primary_metric = goal_cfg.get("target_metric") or next(iter(best_metrics.keys()), "primary_score")
    direction = str(goal_cfg.get("metric_direction", "maximize")).lower()
    baseline_val = goal_cfg.get("baseline_score")
    frontier_vals = [
        n["metrics"][primary_metric]
        for n in state.get("frontier", [])
        if isinstance(n.get("metrics"), dict) and primary_metric in n["metrics"]
    ]
    if primary_metric in best_metrics:
        frontier_vals.append(best_metrics[primary_metric])
    best_primary = (
        (min(frontier_vals) if direction.startswith("min") else max(frontier_vals))
        if frontier_vals
        else 0.0
    )
    live_summary_path = run_dir / "live_summary.json"
    live_summary = json.loads(live_summary_path.read_text(encoding="utf-8")) if live_summary_path.is_file() else {}
    batch_timeline = list(live_summary.get("batch_timeline") or [])
    baseline_metrics = dict(live_summary.get("baseline_metrics") or {})
    if not baseline_metrics and state.get("baseline_evidence"):
        base_ev = run_dir / "evidence" / f"{state['baseline_evidence']}.json"
        if base_ev.is_file():
            try:
                baseline_metrics = dict(json.loads(base_ev.read_text(encoding="utf-8")).get("content", {}).get("metrics") or {})
            except Exception:
                baseline_metrics = {}
    delta_vs_baseline = dict(live_summary.get("delta_vs_baseline") or {})
    verdict = _compute_paradigm_verdict(
        state,
        primary_metric=primary_metric,
        direction=direction,
        best_primary=best_primary,
        best_metrics=best_metrics,
        baseline_metrics=baseline_metrics,
        goal_baseline_val=baseline_val,
        frontier_vals=frontier_vals,
    )
    last_batch = batch_timeline[-1] if batch_timeline else {}
    mechanism_takeaway = str(last_batch.get("explanation") or last_batch.get("summary") or "")[:800]
    derived_next_directions = list(last_batch.get("next_directions") or [])[:6]
    winning_change_summary = ""
    for b_item in reversed(batch_timeline):
        for t_item in (b_item.get("tasks") or []):
            if t_item.get("status") == "succeeded" and (t_item.get("delta_vs_baseline") or {}).get(primary_metric, 0):
                d_val = t_item["delta_vs_baseline"][primary_metric]
                is_gain = (d_val < 0) if direction.startswith("min") else (d_val > 0)
                if is_gain:
                    winning_change_summary = str(t_item.get("what_changed") or t_item.get("change") or t_item.get("title") or "")[:400]
                    break
        if winning_change_summary:
            break

    record = {
        "paradigm_id": paradigm_id,
        "run_dir": str(run_dir),
        "gpu_index": gpu_index,
        "workflow_tier": eff_tier,
        "phase": state["phase"],
        "stop_reason": state.get("stop_reason"),
        "completed_batches": state["completed_batches"],
        "used": state["used"],
        "primary_metric": primary_metric,
        "frontier_best_primary": best_primary,
        "baseline_metrics": baseline_metrics,
        "best_metrics": best_metrics,
        "delta_vs_baseline": delta_vs_baseline,
        "winning_change_summary": winning_change_summary,
        "mechanism_takeaway": mechanism_takeaway,
        "derived_next_directions": derived_next_directions,
        "batch_timeline": batch_timeline,
        "frontier_size": len(state.get("frontier", [])),
        "graph_nodes": len(graph.get("nodes", {})),
        "auto_refuted_targets": state.get("auto_refuted_targets", []),
        "quarantined_targets": quarantined_targets,
        "unrecoverable_tech_failures": unrecoverable_tech,
        "escalations": escalations,
        "upstream_dependencies_snapshot": upstream_snapshot,
        "upstream_incomplete": upstream_incomplete,
        "verdict": verdict,
        "finished_at": time.time(),
    }
    history_path = workspace / "paradigm_history.json"
    lock_ctx = FileLock(str(history_path) + ".lock") if FileLock is not None else nullcontext()
    with _HISTORY_THREAD_LOCK, lock_ctx:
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
    max_paradigms: int | None = None,
    *,
    backend_mode: str | None = None,
    workflow_tier: str | None = None,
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
    effective_max = (
        int(max_paradigms)
        if max_paradigms is not None
        else int(cfg.get("scheduling", {}).get("max_paradigms", 0) or 0)
    )
    candidates = sorted(
        [p for p in queue["paradigms"] if p["id"] not in done_ids],
        key=lambda p: p["priority"],
    )
    if effective_max > 0:
        candidates = candidates[:effective_max]
    if not candidates:
        print("=== ALL USER-APPROVED PARADIGMS COMPLETED. RUN `survey` FOR NEXT STRATEGIC ROUND ===", flush=True)
        return

    parallel_mode = approval.get("parallel_mode") or cfg["scheduling"]["parallel_mode"]
    overlap_build = bool(cfg.get("scheduling", {}).get("overlap_build_and_execute", True))
    gpu_count = max(1, hw.get("gpu_count", 1))
    use_parallel = (parallel_mode == "parallel_dual_gpu" and gpu_count >= 2 and len(candidates) >= 2)

    def _is_built(pid: str) -> bool:
        d = workspace / "paradigms" / pid
        return (d / ".git").is_dir() and (d / "study_spec.json").is_file()

    def _ensure_built(pid: str) -> None:
        if not _is_built(pid):
            cmd_build(workspace, pid, goal_path, skip_approval=skip_approval)

    if use_parallel:
        print(
            f"=== HARDWARE-AWARE PARALLEL SCHEDULER: {gpu_count} GPUs | mode={active_mode} "
            f"| overlap_build={overlap_build} | router={workflow_tier or cfg.get('workflow_router', {}).get('default_tier', 'auto')} ===",
            flush=True,
        )
        completed_ids = set(done_ids)
        remaining = list(candidates)
        build_pool = ThreadPoolExecutor(max_workers=1) if overlap_build else None
        build_futs: dict[str, object] = {}
        try:
            if not overlap_build:
                for chosen in candidates:
                    _ensure_built(chosen["id"])
            else:
                # Submit each unbuilt paradigm as its OWN future on the single-worker build pool so
                # Wave 1 starts as soon as Wave 1 paradigms finish building while Wave 2+ builds in background!
                ordered_ready = [p for p in remaining if set(p.get("depends_on") or []) <= completed_ids]
                ordered_rest = [p for p in remaining if p not in ordered_ready]
                build_order = ordered_ready + ordered_rest
                if build_order:
                    _ensure_built(build_order[0]["id"])
                for p in build_order[1:]:
                    if not _is_built(p["id"]) and build_pool is not None:
                        build_futs[p["id"]] = build_pool.submit(_ensure_built, p["id"])

            while remaining:
                ready = [p for p in remaining if set(p.get("depends_on") or []) <= completed_ids]
                if not ready:
                    ready = [remaining[0]]
                wave = ready[:gpu_count]
                for p in wave:
                    pid = p["id"]
                    if pid in build_futs:
                        build_futs.pop(pid).result()
                    if not _is_built(pid):
                        _ensure_built(pid)

                wave_goal_met: str | None = None
                wave_errors: list[tuple[str, Exception]] = []
                with ThreadPoolExecutor(max_workers=len(wave)) as pool:
                    futs = {
                        pool.submit(
                            cmd_execute,
                            workspace,
                            p["id"],
                            gpu_index=idx,
                            backend_mode=active_mode,
                            workflow_tier=workflow_tier,
                            skip_approval=skip_approval,
                        ): p
                        for idx, p in enumerate(wave)
                    }
                    for fut in as_completed(futs):
                        p = futs[fut]
                        try:
                            res = fut.result()
                        except Exception as exc:
                            wave_errors.append((p["id"], exc))
                            print(f"=== PARADIGM {p['id']} FAILED WITH EXCEPTION: {exc} (continuing sibling GPU(s)) ===", flush=True)
                            continue
                        completed_ids.add(p["id"])
                        if res["verdict"] == "goal_met":
                            wave_goal_met = res["paradigm_id"]
                            print(f"=== GOAL MET BY PARADIGM {wave_goal_met} (waiting cleanly for in-flight sibling GPU(s) to finish wave) ===", flush=True)
                wave_ids = {p["id"] for p in wave}
                remaining = [p for p in remaining if p["id"] not in wave_ids]
                if wave_goal_met:
                    return
                if wave_errors:
                    summary = "; ".join(f"{pid}: {exc}" for pid, exc in wave_errors)
                    raise RuntimeError(f"One or more parallel paradigms failed in wave: {summary}")
        finally:
            if build_pool is not None:
                build_pool.shutdown(wait=False, cancel_futures=True)
        return

    completed_ids = set(done_ids)
    remaining = list(candidates)
    while remaining:
        ready = [p for p in remaining if set(p.get("depends_on") or []) <= completed_ids]
        chosen = ready[0] if ready else remaining[0]
        remaining.remove(chosen)
        print(f"=== TIER-2 EXECUTING APPROVED PARADIGM: {chosen['id']} ({chosen['title']}) | mode={active_mode} ===", flush=True)
        if _is_built(chosen["id"]):
            print(f"=== REUSING BUILT PARADIGM REPO: {workspace / 'paradigms' / chosen['id']} ===", flush=True)
        else:
            _ensure_built(chosen["id"])
        result = cmd_execute(
            workspace,
            chosen["id"],
            gpu_index=0,
            backend_mode=active_mode,
            workflow_tier=workflow_tier,
            skip_approval=skip_approval,
        )
        completed_ids.add(chosen["id"])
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
    cfg = load_system_config(workspace)
    print(json.dumps({
        "hardware": hw,
        "execution_backend_mode": cfg.get("execution_backend_mode"),
        "backend_mode_confirmed": is_backend_mode_confirmed(cfg),
        "has_draft": bool(draft),
        "revision_number": draft.get("revision_number"),
        "approved": bool(approval.get("approved")),
        "approved_paradigms": approval.get("approved_paradigm_ids", []),
        "review_board": str(workspace / "review_board.html") if (workspace / "review_board.html").is_file() else None,
        "history": history,
    }, ensure_ascii=False, indent=2))


def cmd_brief(workspace: Path) -> str:
    """Compile an instant, grounded human-readable Markdown progress & conclusion brief."""
    draft = json.loads((workspace / "proposal_draft.json").read_text(encoding="utf-8")) if (workspace / "proposal_draft.json").is_file() else {}
    history = json.loads((workspace / "paradigm_history.json").read_text(encoding="utf-8")) if (workspace / "paradigm_history.json").is_file() else []
    live_runs: list[dict] = []
    runs_dir = workspace / "runs"
    if runs_dir.is_dir():
        for lp in sorted(runs_dir.glob("*/live_summary.json")):
            try:
                live_runs.append({"paradigm_id": lp.parent.name, **json.loads(lp.read_text(encoding="utf-8"))})
            except Exception:
                continue

    lines: list[str] = [f"# 科研进展与实验结论简报 · {workspace.name}", ""]
    pb = draft.get("progress_brief") or {}
    if any(pb.get(k) for k in ("what_improved", "how_it_improved", "why_it_worked", "key_dead_ends")):
        lines += [
            "## 1. 当前总体进展（What / How / Why）",
            f"- **提升了哪些**：{pb.get('what_improved') or '尚无历史对比'}",
            f"- **怎么提升的**：{pb.get('how_it_improved') or '尚无'}",
            f"- **为什么有效**：{pb.get('why_it_worked') or '尚无'}",
            f"- **已证伪/避坑**：{pb.get('key_dead_ends') or '尚无'}",
            "",
        ]

    active_runs = [r for r in live_runs if r.get("phase") not in {"complete", "stopped", "review"}]
    if active_runs:
        lines.append("## 2. 当前正在运行的实验")
        for r in active_runs:
            pm = r.get("primary_metric") or "score"
            best_v = (r.get("best_metrics") or {}).get(pm)
            delta_v = (r.get("delta_vs_baseline") or {}).get(pm)
            delta_s = f" (Δ={delta_v:+.5f})" if isinstance(delta_v, (int, float)) else ""
            lines.append(
                f"- **{r['paradigm_id']}** | phase=`{r.get('phase')}` | Batch {r.get('batch', 0)} "
                f"| 已测 `{r.get('used', 0)}/{r.get('max_experiments', '?')}` | 最优 `{pm}={best_v}`{delta_s}"
            )
            for t in (r.get("active_tasks") or []):
                lines.append(f"  - 小实验 `{t.get('task_id')}` [{t.get('status')}]: {t.get('title')} — 改动: {t.get('change', '')[:120]}")
        lines.append("")

    if history or live_runs:
        lines.append("## 3. 历史范式与小实验结论链")
        seen_pids: set[str] = set()
        for h in history:
            pid = h.get("paradigm_id", "")
            seen_pids.add(pid)
            pm = h.get("primary_metric") or "score"
            bv = h.get("frontier_best_primary")
            dv = (h.get("delta_vs_baseline") or {}).get(pm)
            ds = f" (Δ={dv:+.5f})" if isinstance(dv, (int, float)) else ""
            up_tag = " · ⚠️ 启动时上游未完成" if h.get("upstream_incomplete") else ""
            lines.append(f"### {pid} (`{h.get('verdict')}`, `{pm}={bv}`{ds}{up_tag})")
            if h.get("upstream_incomplete") and h.get("upstream_dependencies_snapshot"):
                inc = [
                    f"{u.get('paradigm_id')}({u.get('status_at_launch')}@{u.get('checked_at', '')})"
                    for u in h["upstream_dependencies_snapshot"]
                    if u.get("status_at_launch") != "completed"
                ]
                if inc:
                    lines.append("- **⚠️ 上游依赖状态（启动快照）**：" + "、".join(inc))
            if h.get("winning_change_summary"):
                lines.append(f"- **关键有效改动**：{h['winning_change_summary']}")
            if h.get("mechanism_takeaway"):
                lines.append(f"- **实测结论与原因**：{h['mechanism_takeaway']}")
            for b in (h.get("batch_timeline") or []):
                lines.append(f"- **Batch {b.get('batch')}**：{b.get('summary') or ''}")
                for t in (b.get("tasks") or []):
                    td = (t.get("delta_vs_baseline") or {}).get(pm)
                    tds = f"Δ={td:+.5f}" if isinstance(td, (int, float)) else t.get("status", "")
                    why = t.get("why_it_worked_or_failed") or t.get("error") or ""
                    nxt = t.get("next_step_implication") or ""
                    lines.append(
                        f"  - `{t.get('task_id')}` ({t.get('status')}, {tds}): {t.get('what_changed') or t.get('title')}"
                        + (f" → 原因: {why[:160]}" if why else "")
                        + (f" → 推导下一步: {nxt[:120]}" if nxt else "")
                    )
            if h.get("derived_next_directions"):
                lines.append("- **由此推导出的下一步方向**：" + "；".join(h["derived_next_directions"][:3]))
            lines.append("")

    if draft.get("paradigms"):
        lines.append("## 4. 下一轮候选方向及其推导依据")
        for p in draft["paradigms"]:
            deriv = "；".join(p.get("derived_from_conclusions") or [])
            lines.append(f"- **P{p.get('priority')} · {p.get('title')}** (`{p.get('id')}`)" + (f" — 推导自：{deriv}" if deriv else ""))
        lines.append("")

    md = "\n".join(lines).strip() + "\n"
    print(md)
    return md


def main():
    parser = argparse.ArgumentParser(description="Human-in-the-Loop Two-Tier Autonomous Research System")
    sub = parser.add_subparsers(dest="command", required=True)

    p_survey = sub.add_parser("survey", help="Stage A: Hardware probe + live OpenAlex literature survey + Gantt HTML board")
    p_survey.add_argument("goal", type=Path)
    p_survey.add_argument("workspace", type=Path)
    p_survey.add_argument("--offline", action="store_true", help="Skip live OpenAlex/arXiv retrieval and use offline fallback")
    p_survey.add_argument("--max-papers", type=int, default=14, help="Max screened high-relevance live papers (default: 14)")
    p_survey.add_argument("--lit-timeout", type=int, default=90, help="Wall-clock timeout in seconds for live retrieval + screening (default: 90)")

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
    p_exec.add_argument("--mode", choices=VALID_BACKEND_MODES, default=None, help="Override execution backend mode")
    p_exec.add_argument("--workflow-tier", choices=VALID_WORKFLOW_TIERS, default=None, help="Override adaptive workflow tier")
    p_exec.add_argument("--skip-approval", action="store_true")

    p_auto = sub.add_parser("auto", help="Execute all user-approved paradigms with hardware-aware scheduling")
    p_auto.add_argument("goal", type=Path)
    p_auto.add_argument("workspace", type=Path)
    p_auto.add_argument("--max-paradigms", type=int, default=None, help="Max approved paradigms to run (0 or omitted = run all approved per system_config.json)")
    p_auto.add_argument("--mode", choices=VALID_BACKEND_MODES, default=None, help="Override execution backend mode")
    p_auto.add_argument("--workflow-tier", choices=VALID_WORKFLOW_TIERS, default=None, help="Override adaptive workflow tier")
    p_auto.add_argument("--skip-approval", action="store_true")

    p_status = sub.add_parser("status", help="Inspect hardware, workflow stage, approval, and history")
    p_status.add_argument("workspace", type=Path)

    p_brief = sub.add_parser("brief", help="Print a concise human-readable Markdown brief of progress, sub-experiment conclusions, and next directions")
    p_brief.add_argument("workspace", type=Path)

    p_cfg = sub.add_parser("show-config", help="Print resolved unified system_config.json")
    p_cfg.add_argument("workspace", type=Path, nargs="?", default=None)

    args = parser.parse_args()
    if args.command == "survey":
        cmd_survey(
            args.goal,
            args.workspace,
            offline=args.offline,
            max_papers=args.max_papers,
            lit_timeout=args.lit_timeout,
        )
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
        cmd_execute(
            args.workspace,
            args.paradigm_id,
            gpu_index=args.gpu,
            backend_mode=args.mode,
            workflow_tier=args.workflow_tier,
            skip_approval=args.skip_approval,
        )
    elif args.command == "auto":
        cmd_auto(
            args.goal,
            args.workspace,
            args.max_paradigms,
            backend_mode=args.mode,
            workflow_tier=args.workflow_tier,
            skip_approval=args.skip_approval,
        )
    elif args.command == "status":
        cmd_status(args.workspace)
    elif args.command == "brief":
        cmd_brief(args.workspace)
    elif args.command == "show-config":
        print(json.dumps(load_system_config(args.workspace), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
