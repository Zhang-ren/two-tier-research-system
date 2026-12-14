"""Comprehensive tests for Task 1 (GPU/cache env passthrough) and Task 2 (5-class triage, budget decoupling, AI repair, quarantine & escalations)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from loop_research.command_experiment import build_command_env
from loop_research.engine import Research
from loop_research.failure_triage import triage_runtime_failure
from loop_research.models import (
    Analysis,
    BatchAccounting,
    CodeResult,
    Curation,
    DirectionProposal,
    FailureBatchAnalysis,
    Hypothesis,
    LiteratureScreen,
    OrthogonalityReview,
    PaperQuote,
    Plan,
    Project,
    SourceRejection,
)
from loop_research.training import BASELINE_CODE


def _make_engine(tmp_path: Path, *, branches: int = 2, concurrency: int | None = None,
                 max_experiments: int = 6,
                 resource_retries: int = 1, runtime_repairs: int = 2, max_tech: int = 4,
                 infrastructure_retries: int | None = None,
                 independent_review: bool = False) -> Research:
    spec = json.loads((Path(__file__).parents[1] / "examples/breast-cancer.json").read_bytes())
    spec["branches"] = branches
    spec["concurrency"] = concurrency if concurrency is not None else branches
    spec["max_experiments"] = max_experiments
    spec["max_batches"] = 3
    spec["resource_retry_attempts"] = resource_retries
    spec["runtime_self_repair_attempts"] = runtime_repairs
    spec["max_unrecoverable_tech_failures"] = max_tech
    if infrastructure_retries is not None:
        spec["infrastructure_retries"] = infrastructure_retries
    spec["independent_review"] = independent_review
    engine = Research.initialize(tmp_path / "run", Project.model_validate(spec))
    # Pre-seed a valid direction_pool so tests jump straight to plan -> execute -> monitor -> converge without live literature calls.
    paper_id = engine.evidence.put("paper_source", {
        "title": "Synthetic Methods Paper", "retracted": False, "access": "body_excerpt",
        "abstract": "Regularization and scaling affect logistic models.",
        "body_excerpt": "Feature scaling and L2 regularization improve convergence stability.",
    })
    directions = [
        {
            "id": "dir-c", "title": "Tune C", "machine_target": "classifier.LogisticRegression.C",
            "hypothesis": "Tuning C improves validation accuracy cleanly.",
            "rationale": "Paper suggests adjusting L2 strength.", "parameter_bounds": "C in [0.1, 10]",
            "quotes": [{"source_id": paper_id, "field": "body", "quote": "Feature scaling and L2 regularization improve convergence stability."}],
            "priority": 90, "limitations": ["Synthetic"], "classifier_name": None,
        },
        {
            "id": "dir-scale", "title": "Change scaler", "machine_target": "preprocessing",
            "hypothesis": "RobustScaler handles outlier features better.",
            "rationale": "Paper highlights feature scaling.", "parameter_bounds": "StandardScaler vs RobustScaler",
            "quotes": [{"source_id": paper_id, "field": "body", "quote": "Feature scaling and L2 regularization improve convergence stability."}],
            "priority": 80, "limitations": ["Synthetic"], "classifier_name": None,
        },
    ]
    pool_id = engine.evidence.put("direction_pool", {
        "directions": directions, "mode": "initial",
        "knowledge": engine.references()["knowledge"],
        "scope": engine.store.read().project_id, "batch": 0, "ready": True,
        "baseline_code": engine.store.read().best_code,
    }, [paper_id, engine.references()["knowledge"]])
    engine.store.change(lambda s: setattr(s, "direction_pool", pool_id), event="test_seed_pool")
    return engine


class _DeterministicWorker:
    """Offline mock worker that honors runtime_repair_feedback and returns valid contracts."""
    def __init__(self, c_values: list[str] | None = None):
        self.c_values = list(c_values or ["10.0", "5.0", "2.0"])
        self.coder_calls: list[dict] = []

    def run(self, role, payload, response, **kwargs):
        meta = {"call_id": f"mock-{role}", "model_actual": "mock"}
        if role == "planner":
            hyps = []
            for d in payload["direction_pool"][:payload["branches"]]:
                src = [q["source_id"] for q in d["quotes"]]
                hyps.append(Hypothesis(
                    title=d["title"], question=f"Does {d['title']} help?",
                    axis=d["machine_target"], change=d["title"],
                    prediction="Improves accuracy", falsification="No gain",
                    source_ids=src, parameter_bounds=d["parameter_bounds"],
                    single_variable=True, machine_target=d["machine_target"],
                    direction_id=d["id"], classifier_name=d.get("classifier_name"),
                ))
            return Plan(rationale="Test plan", hypotheses=hyps), meta
        if role == "orthogonality-review":
            return OrthogonalityReview(overlaps=[]), meta
        if role == "coder":
            self.coder_calls.append(payload)
            target = payload["hypothesis"]["machine_target"]
            if target == "classifier.LogisticRegression.C":
                val = self.c_values.pop(0) if self.c_values else "0.5"
                code = BASELINE_CODE.replace("C=1.0", f"C={val}")
            else:
                code = (
                    "from sklearn.pipeline import make_pipeline\n"
                    "from sklearn.preprocessing import RobustScaler\n"
                    "from sklearn.linear_model import LogisticRegression\n\n"
                    "def build_model(seed):\n"
                    "    return make_pipeline(RobustScaler(), LogisticRegression(C=1.0, max_iter=500, random_state=seed))\n"
                )
            return CodeResult(
                rationale="Apply target change", code=code,
                source_ids=payload["source_ids"], changed_axis=target,
            ), meta
        if role == "analyst":
            eids = list(dict.fromkeys(payload["required_measurement_citations"] + payload["required_context_citations"]))
            base_kwargs = dict(
                summary="Batch analyzed", evidence_ids=eids, explanation="Observed results cleanly.",
                confidence=0.8, next_directions=["Continue"], limitations=["Small sample"],
                metric_tradeoffs="None", research_questions=[],
            )
            if response is FailureBatchAnalysis:
                return FailureBatchAnalysis(**base_kwargs, accounting=BatchAccounting(**payload["execution_accounting"])), meta
            return Analysis(**base_kwargs), meta
        if role == "curator":
            return Curation(summary="No drafts", drafts=[], unresolved=[]), meta
        raise AssertionError(f"Unexpected role: {role}")


class _ScriptedPlatform:
    """Fake LocalPlatform returning scripted outcomes per machine_target or submission order."""
    def __init__(self, root: Path, baseline_measured: dict, outcomes_by_key: dict[str, list[dict]], evaluator_sha256: str = ""):
        self.root = root / "jobs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.baseline_measured = baseline_measured
        self.evaluator_sha256 = evaluator_sha256
        self.outcomes_by_key = {k: list(v) for k, v in outcomes_by_key.items()}
        self.submissions: list[tuple[str, str, str]] = []
        self._receipt_to_result: dict[str, dict] = {}
        self._counter = 0

    def submit(self, task_id: str, code: str, seed: int, *, split="validation") -> str:
        self._counter += 1
        receipt = f"rcpt-{self._counter:04d}"
        self.submissions.append((receipt, task_id, code))
        # Match by RobustScaler vs C=
        bucket = "preprocessing" if "RobustScaler" in code else "classifier.LogisticRegression.C"
        queue = self.outcomes_by_key.get(bucket) or [{"status": "succeeded"}]
        outcome = dict(queue.pop(0) if len(queue) > 1 else queue[0])
        if outcome["status"] == "succeeded":
            from loop_research.storage import digest
            outcome = {
                **self.baseline_measured,
                "status": "succeeded",
                "code_sha256": digest(code.encode()),
                "metrics": outcome.get("metrics", {"accuracy": 0.96, "roc_auc": 0.99}),
                **({"elapsed_seconds": outcome["elapsed_seconds"]} if "elapsed_seconds" in outcome else {}),
            }
        if outcome.get("stderr_tail"):
            jdir = self.root / receipt
            jdir.mkdir(parents=True, exist_ok=True)
            (jdir / "command.stderr.log").write_text(outcome["stderr_tail"], encoding="utf-8")
        self._receipt_to_result[receipt] = outcome
        return receipt

    def poll(self, key: str, required_metrics=None) -> dict:
        return dict(self._receipt_to_result[key])

    def reconcile(self, key: str, required_metrics=None) -> dict:
        return self.poll(key, required_metrics)

    def cancel(self, key: str) -> bool:
        return True


# 1. All 5 failure categories + system-wide vs single-branch hard_env_blocker
def test_five_class_failure_triage():
    d_oom = triage_runtime_failure({"status": "code_failed", "error": "CalledProcessError exit 1"},
                                   "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB")
    assert d_oom.category == "resource_sched" and not d_oom.counts_budget and d_oom.allow_deterministic_retry and d_oom.allow_ai_repair

    d_kill = triage_runtime_failure({"status": "unclassified_failed", "returncode": 137, "error": "SIGKILL"})
    assert d_kill.category == "resource_sched" and not d_kill.counts_budget

    d_to = triage_runtime_failure({"status": "code_failed", "failure_category": "training_deadline",
                                   "error": "TimeoutExpired: Training exceeded 600-second budget"})
    assert d_to.category == "timeout_perf" and not d_to.counts_budget and not d_to.allow_deterministic_retry and d_to.allow_ai_repair

    d_bug = triage_runtime_failure({"status": "code_failed", "error": "CalledProcessError"},
                                   "Traceback...\nKeyError: 'missing_col'")
    assert d_bug.category == "code_bug" and not d_bug.counts_budget and not d_bug.allow_deterministic_retry and d_bug.allow_ai_repair

    d_sci = triage_runtime_failure({"status": "code_failed", "error": "ValueError: Command returned missing or nonfinite metrics"})
    assert d_sci.category == "scientific_divergence" and d_sci.counts_budget and not d_sci.allow_deterministic_retry and not d_sci.allow_ai_repair

    d_branch = triage_runtime_failure({"status": "code_failed", "error": "CalledProcessError"},
                                      "FileNotFoundError: [Errno 2] No such file or directory: 'weights/backbone.pt'")
    assert d_branch.category == "hard_env_blocker" and not d_branch.system_wide and not d_branch.counts_budget

    d_sys = triage_runtime_failure({"status": "infra_failed", "failure_category": "os_enospc",
                                    "error": "OSError: [Errno 28] No space left on device"})
    assert d_sys.category == "hard_env_blocker" and d_sys.system_wide and not d_sys.counts_budget


# 2 & 4. OOM deterministic retry (0 budget) -> recovers on 2nd attempt; code_bug AI runtime self-repair -> recovers (total used = 1 per branch)
def test_oom_retry_and_code_bug_ai_self_repair_zero_budget_overhead(tmp_path: Path):
    engine = _make_engine(tmp_path, branches=2, resource_retries=1, runtime_repairs=2)
    baseline = engine.evidence.get(engine.store.read().baseline_evidence)["content"]
    worker = _DeterministicWorker(c_values=["10.0", "5.0"])
    engine.worker = worker
    engine.platform = _ScriptedPlatform(engine.root, baseline, {
        "preprocessing": [
            {"status": "code_failed", "error": "OOM", "stderr_tail": "torch.cuda.OutOfMemoryError: CUDA out of memory"},
            {"status": "succeeded", "metrics": {"accuracy": 0.96, "roc_auc": 0.99}},
        ],
        "classifier.LogisticRegression.C": [
            {"status": "code_failed", "error": "Runtime shape bug", "stderr_tail": "RuntimeError: mat1 and mat2 shapes cannot be multiplied"},
            {"status": "succeeded", "metrics": {"accuracy": 0.97, "roc_auc": 0.995}},
        ],
    }, evaluator_sha256=engine.platform.evaluator_sha256)
    # plan -> execute -> monitor (requeues both without consuming used!)
    engine.tick()  # plan
    engine.tick()  # execute
    s_after_fail = engine.tick()  # monitor
    assert s_after_fail.used == 0, "OOM and code_bug MUST NOT consume scientific budget!"
    assert s_after_fail.phase == "execute"
    t_prep = next(t for t in s_after_fail.active_tasks if t.hypothesis.machine_target == "preprocessing")
    t_c = next(t for t in s_after_fail.active_tasks if t.hypothesis.machine_target == "classifier.LogisticRegression.C")
    assert t_prep.resource_retries == 1 and t_prep.code_artifact is not None  # deterministic retry keeps code
    assert t_c.runtime_repairs == 1 and t_c.code_artifact is None and t_c.runtime_repair_feedback is not None  # AI repair clears code

    # Second execute -> monitor -> both succeed; used == 2 (only the 2 real measurements!)
    engine.tick()  # execute (re-codes C with runtime_repair_feedback; resubmits prep)
    s_ok = engine.tick()  # monitor
    assert s_ok.used == 2
    assert s_ok.phase == "converge"
    assert any("runtime_repair_feedback" in call for call in worker.coder_calls)


# 3. Scientific divergence consumes exactly 1 scientific budget and passes to Analyst
def test_scientific_divergence_consumes_budget(tmp_path: Path):
    engine = _make_engine(tmp_path, branches=1)
    baseline = engine.evidence.get(engine.store.read().baseline_evidence)["content"]
    engine.worker = _DeterministicWorker()
    engine.platform = _ScriptedPlatform(engine.root, baseline, {
        "classifier.LogisticRegression.C": [
            {"status": "code_failed", "error": "ValueError: Command returned missing or nonfinite metrics (NaN loss)"},
        ],
    }, evaluator_sha256=engine.platform.evaluator_sha256)
    engine.tick()  # plan
    engine.tick()  # execute
    s_mon = engine.tick()  # monitor
    assert s_mon.used == 1
    assert s_mon.phase == "converge"
    task = s_mon.active_tasks[0]
    assert task.status == "code_failed" and task.failure_category == "scientific_divergence" and task.non_scientific_failure is False


# 5. Single-branch hard_env_blocker quarantines branch, writes escalations.json, does NOT pollute auto_refuted_targets, sibling succeeds!
def test_single_branch_quarantine_isolates_failure_and_sibling_completes(tmp_path: Path):
    engine = _make_engine(tmp_path, branches=2, max_tech=4)
    baseline = engine.evidence.get(engine.store.read().baseline_evidence)["content"]
    engine.worker = _DeterministicWorker()
    engine.platform = _ScriptedPlatform(engine.root, baseline, {
        "preprocessing": [
            {"status": "code_failed", "error": "Missing weights", "stderr_tail": "FileNotFoundError: No such file or directory: 'pretrained/encoder.pth'"},
        ],
        "classifier.LogisticRegression.C": [
            {"status": "succeeded", "metrics": {"accuracy": 0.98, "roc_auc": 0.995}},
        ],
    }, evaluator_sha256=engine.platform.evaluator_sha256)
    engine.tick()  # plan
    engine.tick()  # execute
    s_mon = engine.tick()  # monitor
    assert s_mon.phase == "converge"
    assert s_mon.used == 1  # ONLY sibling counted; quarantined branch consumed 0!
    assert "preprocessing" in s_mon.quarantined_targets
    assert s_mon.auto_refuted_targets == []
    esc_path = engine.root / "escalations.json"
    assert esc_path.is_file()
    esc_doc = json.loads(esc_path.read_text(encoding="utf-8"))
    assert esc_doc["quarantined_targets"] == ["preprocessing"]
    assert esc_doc["escalations"][0]["category"] == "hard_env_blocker"
    # Converge runs cleanly with sibling branch succeeding and zero pollution of auto_refuted_targets
    s_conv = engine.tick()
    assert s_conv.phase == "curate"
    assert s_conv.auto_refuted_targets == []
    assert "Technical Alerts & Quarantined Branches" in (engine.root / "report.md").read_text(encoding="utf-8")


# 6. System-wide blocker (ENOSPC) and max_unrecoverable_tech_failures both trip infra_circuit_breaker with 0 used
def test_system_wide_blocker_and_tech_failure_limit_trip_circuit_breaker(tmp_path: Path):
    # Case A: system-wide ENOSPC trips circuit breaker immediately
    eng1 = _make_engine(tmp_path / "sys", branches=1, max_tech=4)
    base1 = eng1.evidence.get(eng1.store.read().baseline_evidence)["content"]
    eng1.worker = _DeterministicWorker()
    eng1.platform = _ScriptedPlatform(eng1.root, base1, {
        "classifier.LogisticRegression.C": [
            {"status": "infra_failed", "failure_category": "os_enospc", "error": "OSError: [Errno 28] No space left on device"},
        ],
    }, evaluator_sha256=eng1.platform.evaluator_sha256)
    eng1.tick()
    eng1.tick()
    s1 = eng1.tick()
    assert s1.phase == "review" and s1.stop_reason == "infra_circuit_breaker"
    assert s1.used == 0

    # Case B: hitting max_unrecoverable_tech_failures=1 on single-branch timeout exhaustion trips circuit breaker
    eng2 = _make_engine(tmp_path / "cap", branches=1, runtime_repairs=0, max_tech=1)
    base2 = eng2.evidence.get(eng2.store.read().baseline_evidence)["content"]
    eng2.worker = _DeterministicWorker()
    eng2.platform = _ScriptedPlatform(eng2.root, base2, {
        "classifier.LogisticRegression.C": [
            {"status": "code_failed", "failure_category": "training_deadline", "error": "TimeoutExpired: exceeded 600s"},
        ],
    }, evaluator_sha256=eng2.platform.evaluator_sha256)
    eng2.tick()
    eng2.tick()
    s2 = eng2.tick()
    assert s2.phase == "review" and s2.stop_reason == "infra_circuit_breaker"
    assert s2.used == 0 and s2.unrecoverable_tech_failures == 1


# 7. command_experiment.py whitelisted GPU & cache env passthrough (never leaking arbitrary API keys)
def test_command_experiment_env_passthrough(tmp_path: Path):
    base_env = {
        "CUDA_VISIBLE_DEVICES": "1",
        "LOOP_PARADIGM_CACHE_DIR": str(tmp_path / "shared_cache/p1"),
        "LOOP_SHARED_CACHE_DIR": str(tmp_path / "shared_cache"),
        "TORCH_HOME": str(tmp_path / "torch"),
        "HF_HOME": str(tmp_path / "hf"),
        "OPENAI_API_KEY": "sk-must-not-leak",
    }
    env = build_command_env(
        tmp_path, tmp_path / "tmp", tmp_path / "params.json",
        tmp_path / "metrics.json", tmp_path / "split.json", "validation", 42,
        base_environ=base_env,
    )
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert env["LOOP_PARADIGM_CACHE_DIR"] == str(tmp_path / "shared_cache/p1")
    assert env["LOOP_SHARED_CACHE_DIR"] == str(tmp_path / "shared_cache")
    assert env["TORCH_HOME"] == str(tmp_path / "torch")
    assert env["HF_HOME"] == str(tmp_path / "hf")
    assert "OPENAI_API_KEY" not in env


# 8. review_board.py renders amber technical alerts & quarantined branches card + generic goal fields
def test_review_board_renders_escalation_card_and_goal_template_fields(tmp_path: Path):
    meta_dir = Path(__file__).parents[2] / "meta-researcher"
    if str(meta_dir) not in sys.path:
        sys.path.insert(0, str(meta_dir))
    from review_board import render_review_board

    ws = tmp_path / "ws"
    (ws / "runs" / "dir_a").mkdir(parents=True)
    goal_file = ws / "goal.json"
    goal_file.write_text(json.dumps({
        "project_key": "demo-proj",
        "research_objective": "Improve forecasting MAE cleanly.",
        "hard_constraints": ["Zero test-fold leakage."],
    }), encoding="utf-8")
    (ws / "proposal_draft.json").write_text(json.dumps({
        "goal_file": str(goal_file), "revision_number": 0, "paradigms": [], "literature_survey": [],
    }), encoding="utf-8")
    (ws / "runs" / "dir_a" / "escalations.json").write_text(json.dumps({
        "project_id": "demo-proj",
        "quarantined_targets": ["preprocessing"],
        "unrecoverable_tech_failures": 1,
        "escalations": [{
            "category": "hard_env_blocker", "task_id": "b1-t1", "machine_target": "preprocessing",
            "system_wide": False, "resource_retries": 0, "runtime_repairs": 0,
            "reason": "Missing weights file", "error": "FileNotFoundError",
            "suggested_human_action": "Download weights to cache dir.",
        }],
    }), encoding="utf-8")
    html_text = render_review_board(ws).read_text(encoding="utf-8")
    assert "技术告警与隔离支路（未扣科学预算）" in html_text
    assert "Improve forecasting MAE cleanly." in html_text
    assert "Zero test-fold leakage." in html_text
    assert "Download weights to cache dir." in html_text
    assert "&#39;" in html_text
    for forbidden in ("9折 LOSO", "138 预算", "GTX 1080", "光流/应变"):
        assert forbidden not in html_text


# 9. Multi-poll parallel batch: system_wide fault on Task A while Task B is still running MUST NOT be forgotten!
def test_system_wide_breaker_persists_across_multi_poll_parallel_batch(tmp_path: Path):
    engine = _make_engine(tmp_path, branches=2, max_tech=4)
    baseline = engine.evidence.get(engine.store.read().baseline_evidence)["content"]
    engine.worker = _DeterministicWorker()

    class _DelayedSiblingPlatform(_ScriptedPlatform):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._poll_counts: dict[str, int] = {}

        def poll(self, receipt: str, metrics: list[str]) -> dict:
            self._poll_counts[receipt] = self._poll_counts.get(receipt, 0) + 1
            res = self._receipt_to_result[receipt]
            # Delay the succeeded sibling for 1 poll so Task A hits ENOSPC first while Task B is still running
            if res["status"] == "succeeded" and self._poll_counts[receipt] == 1:
                return {"status": "running"}
            return res

    engine.platform = _DelayedSiblingPlatform(engine.root, baseline, {
        "preprocessing": [
            {"status": "infra_failed", "failure_category": "os_enospc", "error": "OSError: [Errno 28] No space left on device"},
        ],
        "classifier.LogisticRegression.C": [
            {"status": "succeeded", "metrics": {"accuracy": 0.97, "roc_auc": 0.99}},
        ],
    }, evaluator_sha256=engine.platform.evaluator_sha256)
    engine.tick()  # plan
    engine.tick()  # execute (2 tasks submitted)
    s_poll1 = engine.tick()  # poll #1: Task A hits ENOSPC -> quarantined + escalation(system_wide=True); Task B still running
    assert s_poll1.phase == "monitor"
    assert any(e.get("system_wide") for e in s_poll1.escalations)
    s_poll2 = engine.tick()  # poll #2: Task B finishes -> system_wide fault MUST STILL trip infra_circuit_breaker!
    assert s_poll2.phase == "review"
    assert s_poll2.stop_reason == "infra_circuit_breaker"


# 10. Runtime self-repair coder contract failure quarantines ONLY that branch instead of halting the whole paradigm
def test_runtime_self_repair_coder_contract_failure_quarantines_single_branch(tmp_path: Path):
    engine = _make_engine(tmp_path, branches=2, runtime_repairs=2, resource_retries=1, max_tech=4, infrastructure_retries=1)
    baseline = engine.evidence.get(engine.store.read().baseline_evidence)["content"]

    class _RepairBrokenCoder(_DeterministicWorker):
        def run(self, role, payload, response, **kwargs):
            if role == "coder" and payload.get("runtime_repair_feedback"):
                # Simulate coder repeatedly producing syntactically broken code during runtime self-repair
                return CodeResult(
                    rationale="Broken repair attempt",
                    code="def build_model(seed):\n    return ((((broken_syntax",
                    source_ids=payload["source_ids"],
                    changed_axis=payload["hypothesis"]["machine_target"],
                ), {"call_id": "mock-coder-broken", "model_actual": "mock"}
            return super().run(role, payload, response, **kwargs)

    engine.worker = _RepairBrokenCoder()
    engine.platform = _ScriptedPlatform(engine.root, baseline, {
        "preprocessing": [
            # 1st attempt: OOM -> deterministic retry (attempts becomes 2 > infrastructure_retries=1)
            {"status": "code_failed", "error": "CUDA out of memory", "stderr_tail": "torch.OutOfMemoryError: CUDA out of memory"},
            # 2nd attempt: OOM again -> triggers AI runtime self-repair (runtime_repairs=1)
            {"status": "code_failed", "error": "CUDA out of memory", "stderr_tail": "torch.OutOfMemoryError: CUDA out of memory"},
        ],
        "classifier.LogisticRegression.C": [
            {"status": "succeeded", "metrics": {"accuracy": 0.98, "roc_auc": 0.995}},
        ],
    }, evaluator_sha256=engine.platform.evaluator_sha256)
    engine.tick()  # plan
    engine.tick()  # execute (both submitted)
    s1 = engine.tick()  # monitor: sibling succeeds (used=1), preprocessing OOM -> deterministic retry
    assert s1.phase == "execute" and s1.used == 1
    engine.tick()  # execute: preprocessing resubmitted (attempts=2)
    s2 = engine.tick()  # monitor: preprocessing OOM again -> AI runtime self-repair (runtime_repairs=1)
    assert s2.phase == "execute" and s2.used == 1
    engine.tick()  # execute: broken coder -> contract_rejected (worker_failures=1)
    s3 = engine.tick()  # monitor: worker_failures=1 <= infrastructure_retries=1 -> retries repair once
    assert s3.phase == "execute" and s3.used == 1
    engine.tick()  # execute: broken coder again -> contract_rejected (worker_failures=2 > 1)
    s4 = engine.tick()  # monitor: quarantines ONLY preprocessing, batch proceeds to converge (NOT review/halt)!
    assert s4.phase == "converge"
    assert s4.stop_reason is None
    assert s4.used == 1
    assert "preprocessing" in s4.quarantined_targets
    assert (engine.root / "escalations.json").is_file()


# 11. Planner secondary contract violation (e.g. missing paper source) retries cleanly without crashing process
def test_planner_contract_violation_retries_without_crashing(tmp_path: Path):
    engine = _make_engine(tmp_path, branches=1, max_tech=4)
    baseline = engine.evidence.get(engine.store.read().baseline_evidence)["content"]

    class _FlakyPlanner(_DeterministicWorker):
        def __init__(self):
            super().__init__()
            self.plan_calls = 0

        def run(self, role, payload, response, **kwargs):
            if role == "planner":
                self.plan_calls += 1
                plan, meta = super().run(role, payload, response, **kwargs)
                if self.plan_calls == 1:
                    # Omit original paper source -> previously raised uncaught ValueError and crashed!
                    plan.hypotheses[0].source_ids = []
                return plan, meta
            return super().run(role, payload, response, **kwargs)

    engine.worker = _FlakyPlanner()
    engine.platform = _ScriptedPlatform(engine.root, baseline, {
        "classifier.LogisticRegression.C": [{"status": "succeeded", "metrics": {"accuracy": 0.97, "roc_auc": 0.99}}],
    }, evaluator_sha256=engine.platform.evaluator_sha256)
    s1 = engine.tick()  # plan attempt 1 fails contract -> recorded as rejected_plan, stays in plan
    assert s1.phase == "plan"
    assert s1.rejected_batches == 1
    assert s1.last_rejection is not None
    s2 = engine.tick()  # plan attempt 2 succeeds -> moves to execute
    assert s2.phase == "execute"
    assert len(s2.active_tasks) == 1


# 12. Converge analyst failure retries cleanly, curate failure skips cleanly, and memory review sees batch_analysis content
def test_converge_analyst_retry_curate_skip_and_memory_batch_analysis(tmp_path: Path):
    from loop_research.workers import WorkerFailure

    engine = _make_engine(tmp_path, branches=1, max_tech=4)
    baseline = engine.evidence.get(engine.store.read().baseline_evidence)["content"]

    class _FlakyAnalystAndBrokenCurator(_DeterministicWorker):
        def __init__(self):
            super().__init__()
            self.analyst_calls = 0

        def run(self, role, payload, response, **kwargs):
            if role == "analyst":
                self.analyst_calls += 1
                if self.analyst_calls == 1:
                    raise WorkerFailure("transient analyst timeout")
            if role == "curator":
                raise WorkerFailure("transient curator failure")
            return super().run(role, payload, response, **kwargs)

    engine.worker = _FlakyAnalystAndBrokenCurator()
    engine.platform = _ScriptedPlatform(engine.root, baseline, {
        "classifier.LogisticRegression.C": [{"status": "succeeded", "metrics": {"accuracy": 0.98, "roc_auc": 0.995}}],
    }, evaluator_sha256=engine.platform.evaluator_sha256)
    engine.tick()  # plan
    engine.tick()  # execute
    engine.tick()  # monitor -> converge
    s_fail = engine.tick()  # converge attempt 1: analyst fails -> increments analysis_failures, stays in converge
    assert s_fail.phase == "converge"
    assert s_fail.analysis_failures == 1
    s_ok = engine.tick()  # converge attempt 2: analyst succeeds -> moves to curate
    assert s_ok.phase == "curate"
    assert s_ok.last_analysis is not None
    # Verify Memory._review_observation exposes non-empty batch_analysis summary/explanation
    obs = engine.memory._review_observation(s_ok.last_analysis)
    assert obs["kind"] == "batch_analysis"
    assert obs["content"].get("summary") == "Batch analyzed"
    assert obs["content"].get("explanation") == "Observed results cleanly."
    # Curate failure skips gracefully instead of crashing an already-converged batch!
    s_after = engine.tick()
    assert s_after.phase == s_ok.after_curation
    # Verify Tier-1 engine automatically wrote live_summary.json with exact delta & batch timeline
    live_path = engine.root / "live_summary.json"
    assert live_path.is_file()
    live_doc = json.loads(live_path.read_text(encoding="utf-8"))
    assert live_doc["used"] == 1
    assert len(live_doc["batch_timeline"]) == 1
    assert live_doc["batch_timeline"][0]["summary"] == "Batch analyzed"
    assert "accuracy" in live_doc["delta_vs_baseline"]


# 13. Adaptive workflow router: fast_verify caps max_batches & skips curation; stagnation escalates to full_explore & restores max_batches!
def test_workflow_router_fast_verify_and_escalation_restores_max_batches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    engine = _make_engine(tmp_path, branches=1, max_tech=4)
    monkeypatch.setenv("LOOP_WORKFLOW_TIER", "fast_verify")
    monkeypatch.setenv("LOOP_WORKFLOW_AUTO_ESCALATE", "1")
    monkeypatch.setenv("LOOP_MAX_BATCHES_OVERRIDE", "2")
    monkeypatch.setenv("LOOP_SKIP_CURATION_LLM", "1")
    monkeypatch.setenv("LOOP_SKIP_ORTHOGONALITY_REVIEW", "1")

    st = engine.store.read()
    assert engine._effective_workflow_tier(st) == "fast_verify"
    assert engine._effective_max_batches(st) == 2
    assert engine._workflow_skip(st, "LOOP_SKIP_CURATION_LLM", default_tiers={"fast_verify"}) is True
    assert engine._workflow_skip(st, "LOOP_SKIP_ORTHOGONALITY_REVIEW", default_tiers={"fast_verify", "targeted_tune"}) is True

    # Simulate stagnation -> MUST escalate to full_explore, restore project.max_batches (3), and re-enable all safeguards!
    st.stagnant_batches = 1
    assert engine._effective_workflow_tier(st) == "full_explore"
    assert engine._effective_max_batches(st) == engine.project.max_batches == 3
    assert engine._workflow_skip(st, "LOOP_SKIP_CURATION_LLM", default_tiers={"fast_verify"}) is False
    assert engine._workflow_skip(st, "LOOP_SKIP_ORTHOGONALITY_REVIEW", default_tiers={"fast_verify", "targeted_tune"}) is False


# 14. Concurrency=1 strictly serializes training submissions across multi-branch batches without re-calling coder
def test_concurrency_limit_serializes_training_submissions_without_recoding(tmp_path: Path):
    engine = _make_engine(tmp_path, branches=2, concurrency=1, max_tech=4)
    baseline = engine.evidence.get(engine.store.read().baseline_evidence)["content"]
    worker = _DeterministicWorker()
    engine.worker = worker
    engine.platform = _ScriptedPlatform(engine.root, baseline, {
        "preprocessing": [{"status": "succeeded", "metrics": {"accuracy": 0.96, "roc_auc": 0.99}}],
        "classifier.LogisticRegression.C": [{"status": "succeeded", "metrics": {"accuracy": 0.98, "roc_auc": 0.995}}],
    }, evaluator_sha256=engine.platform.evaluator_sha256)

    engine.tick()  # plan -> 2 reserved tasks
    s_exec1 = engine.tick()  # execute #1 -> codes both, submits ONLY 1 (concurrency=1), leaves 1 reserved
    assert len(worker.coder_calls) == 2
    assert len(engine.platform.submissions) == 1
    assert sum(1 for t in s_exec1.active_tasks if t.status == "submitted") == 1
    assert sum(1 for t in s_exec1.active_tasks if t.status == "reserved") == 1
    assert all(t.code_artifact is not None for t in s_exec1.active_tasks)

    s_mon1 = engine.tick()  # monitor #1 -> 1st succeeds, dispatches reserved queue back to execute
    assert s_mon1.used == 1
    assert s_mon1.phase == "execute"

    s_exec2 = engine.tick()  # execute #2 -> reuses frozen code_artifact (ZERO new coder calls!), submits 2nd
    assert len(worker.coder_calls) == 2
    assert len(engine.platform.submissions) == 2
    assert sum(1 for t in s_exec2.active_tasks if t.status == "submitted") == 1

    s_mon2 = engine.tick()  # monitor #2 -> 2nd succeeds, moves cleanly to converge
    assert s_mon2.used == 2
    assert s_mon2.phase == "converge"


# 15. converge() short-circuits while waiting for independent review replay (no repeated batch rewrites) and completes on ready
def test_converge_review_replay_short_circuits_without_rewriting_batch(tmp_path: Path):
    engine = _make_engine(tmp_path, branches=1, concurrency=1, max_tech=4, independent_review=True)
    baseline = engine.evidence.get(engine.store.read().baseline_evidence)["content"]
    engine.worker = _DeterministicWorker()

    class _ReplayPollPlatform(_ScriptedPlatform):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.replay_polls = 0
            self.cancelled_receipts: list[str] = []

        def poll(self, receipt: str, metrics: list[str]) -> dict:
            if receipt == "rcpt-replay-1":
                self.replay_polls += 1
                if self.replay_polls <= 3:
                    return {"status": "running"}
                return dict(self._receipt_to_result[receipt])
            return super().poll(receipt, metrics)

        def cancel(self, key: str) -> bool:
            self.cancelled_receipts.append(key)
            return True

    engine.platform = _ReplayPollPlatform(engine.root, baseline, {
        "classifier.LogisticRegression.C": [{"status": "succeeded", "metrics": {"accuracy": 0.98, "roc_auc": 0.995}}],
    }, evaluator_sha256=engine.platform.evaluator_sha256)
    engine.tick()  # plan
    engine.tick()  # execute
    engine.tick()  # monitor -> converge

    # Seed state as if independent_review passed and submitted review_receipt='rcpt-replay-1'
    st = engine.store.read()
    task = st.active_tasks[0]
    orig_measured = engine.evidence.get(task.evidence)["content"]
    engine.platform._receipt_to_result["rcpt-replay-1"] = dict(orig_measured)
    (engine.platform.root / "rcpt-replay-1").mkdir(parents=True, exist_ok=True)
    (engine.platform.root / "rcpt-replay-1" / "receipt.json").write_text(
        json.dumps({"key": "rcpt-replay-1", "submitted": time.time()}), encoding="utf-8"
    )
    payload = engine.analysis_payload(st)
    analysis_obj, meta = engine.worker.run("analyst", payload, Analysis)
    analysis_id = engine.evidence.put("batch_analysis", {"analysis": analysis_obj.model_dump(), "worker": meta}, payload["evidence_ids"])
    review_id = engine.evidence.put("independent_review", {
        "batch": st.batch, "analysis": analysis_id, "triggers": ["direction_decision"],
        "expected_evidence": task.evidence, "agreed": True, "replay_evidence": task.evidence,
    }, [analysis_id, task.evidence])
    engine.store.change(
        lambda s: (
            setattr(s, "review_analysis", analysis_id),
            setattr(s, "review_check", review_id),
            setattr(s, "review_receipt", "rcpt-replay-1"),
        ),
        event="test_seed_review_replay",
    )
    # Track analysis_payload calls and batch file writes during the 3 running polls
    ap_calls = 0
    orig_ap = engine.analysis_payload
    def _counted_ap(*args, **kwargs):
        nonlocal ap_calls
        ap_calls += 1
        return orig_ap(*args, **kwargs)
    engine.analysis_payload = _counted_ap

    batch_file = engine.root / "batches" / "000001.json"
    for i in range(1, 4):
        s_wait = engine.tick()
        assert s_wait.phase == "converge"
        assert engine.platform.replay_polls == i
        assert ap_calls == 0, "converge() must short-circuit without calling analysis_payload while replay is running!"
        assert not batch_file.exists(), "batches/000001.json must NOT be written while replay is still running!"

    # 4th tick: replay succeeds -> reuses prefetched result (no duplicate 5th poll!) and converges cleanly!
    s_done = engine.tick()
    assert engine.platform.replay_polls == 4
    assert ap_calls == 1
    assert batch_file.is_file()
    assert s_done.phase == "curate"


# 16. Stalled independent review replay exceeds timeout -> cancels receipt and pauses with review_replay_timeout
def test_converge_review_replay_timeout_pauses_for_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LOOP_REVIEW_REPLAY_TIMEOUT_SECONDS", "60")
    engine = _make_engine(tmp_path, branches=1, concurrency=1, max_tech=4, independent_review=True)
    baseline = engine.evidence.get(engine.store.read().baseline_evidence)["content"]
    engine.worker = _DeterministicWorker()

    class _HungReplayPlatform(_ScriptedPlatform):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.cancelled_receipts: list[str] = []

        def poll(self, receipt: str, metrics: list[str]) -> dict:
            if receipt == "rcpt-hung":
                return {"status": "running"}
            return super().poll(receipt, metrics)

        def cancel(self, key: str) -> bool:
            self.cancelled_receipts.append(key)
            return True

    engine.platform = _HungReplayPlatform(engine.root, baseline, {
        "classifier.LogisticRegression.C": [{"status": "succeeded", "metrics": {"accuracy": 0.98, "roc_auc": 0.995}}],
    }, evaluator_sha256=engine.platform.evaluator_sha256)
    engine.tick()  # plan
    engine.tick()  # execute
    engine.tick()  # monitor -> converge

    st = engine.store.read()
    task = st.active_tasks[0]
    (engine.platform.root / "rcpt-hung").mkdir(parents=True, exist_ok=True)
    # Submitted 120s ago > 60s timeout
    (engine.platform.root / "rcpt-hung" / "receipt.json").write_text(
        json.dumps({"key": "rcpt-hung", "submitted": time.time() - 120.0}), encoding="utf-8"
    )
    review_id = engine.evidence.put("independent_review", {
        "batch": st.batch, "analysis": None, "triggers": ["direction_decision"],
        "expected_evidence": task.evidence, "agreed": True, "replay_evidence": task.evidence,
    }, [task.evidence])
    engine.store.change(
        lambda s: (
            setattr(s, "review_check", review_id),
            setattr(s, "review_receipt", "rcpt-hung"),
        ),
        event="test_seed_hung_replay",
    )

    s_timeout = engine.tick()
    assert s_timeout.phase == "review"
    assert s_timeout.stop_reason == "review_replay_timeout"
    assert "rcpt-hung" in engine.platform.cancelled_receipts


# 17. MLflow metric name sanitization prevents crashes on '<', '%', etc. and persists name mapping
def test_mlflow_metric_name_sanitization_and_mapping(tmp_path: Path):
    engine = _make_engine(tmp_path, branches=1, concurrency=1, max_tech=4)
    st = engine.store.read()
    # Unit check static helper including collision handling
    used: set[str] = set()
    assert engine._sanitize_mlflow_metric_name("b_rescue_rate_<0.15", used) == "b_rescue_rate_lt_0.15"
    assert engine._sanitize_mlflow_metric_name("gain(%)", used) == "gain_pct"
    assert engine._sanitize_mlflow_metric_name("score>=0.5", used) == "score_ge_0.5"
    # Collision produces unique suffix
    assert engine._sanitize_mlflow_metric_name("b_rescue_rate_<0.15", used) == "b_rescue_rate_lt_0.15_2"

    # End-to-end track() with invalid MLflow metric names
    base_code = engine.evidence.get(st.frontier[0].code_artifact)["content"]["code"]
    base_res = dict(engine.evidence.get(st.baseline_evidence)["content"])
    base_res["metrics"] = {
        "accuracy": 0.91,
        "b_rescue_rate_<0.15": 0.42,
        "gain(%)": 3.5,
        "score>=0.5": 0.88,
        "f1_中文": 0.77,
    }
    art = engine.evidence.put("measured_test", base_res)
    run_id = engine.track("test-sanitize", base_res, base_code, art)
    assert run_id
    mapping_path = engine.root / "tracking-artifacts" / art / "mlflow_metric_name_mapping.json"
    assert mapping_path.is_file()
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    assert mapping["b_rescue_rate_<0.15"] == "b_rescue_rate_lt_0.15"
    assert mapping["gain(%)"] == "gain_pct"
    assert mapping["score>=0.5"] == "score_ge_0.5"
    # Frozen evidence remains completely untouched
    assert engine.evidence.get(art)["content"]["metrics"]["b_rescue_rate_<0.15"] == 0.42


# 18. Stale cache key detection: identical metrics in <5% of parent runtime (>=10s) -> 0 budget + AI self-repair
def test_stale_cache_detection_triggers_zero_budget_self_repair(tmp_path: Path):
    engine = _make_engine(tmp_path, branches=1, concurrency=1, max_tech=4)
    st = engine.store.read()
    # Patch baseline evidence to have elapsed_seconds=120.0
    base_rec = engine.evidence.get(st.baseline_evidence)
    base_with_elapsed = dict(base_rec["content"], elapsed_seconds=120.0)
    new_base_eid = engine.evidence.put("baseline_timed", base_with_elapsed)
    engine.store.change(
        lambda s: (
            setattr(s, "baseline_evidence", new_base_eid),
            setattr(s, "best_evidence", new_base_eid),
            setattr(s.frontier[0], "evidence_id", new_base_eid),
        ),
        event="test_seed_timed_baseline",
    )
    engine.worker = _DeterministicWorker()
    engine.platform = _ScriptedPlatform(engine.root, base_with_elapsed, {
        "classifier.LogisticRegression.C": [
            # Attempt 1: bit-for-bit identical metrics in 1.0s (< 5% of 120s) -> stale cache!
            {"status": "succeeded", "metrics": dict(base_with_elapsed["metrics"]), "elapsed_seconds": 1.0},
            # Attempt 2 (after AI self-repair): real improved measurement in 110s -> accepted!
            {"status": "succeeded", "metrics": {"accuracy": 0.99, "roc_auc": 0.999}, "elapsed_seconds": 110.0},
        ],
    }, evaluator_sha256=engine.platform.evaluator_sha256)

    engine.tick()  # plan
    engine.tick()  # execute (attempt 1)
    s_repaired = engine.tick()  # monitor detects stale cache -> 0 budget, routes to execute for AI self-repair
    assert s_repaired.used == 0
    assert s_repaired.phase == "execute"
    t = s_repaired.active_tasks[0]
    assert t.runtime_repairs == 1
    assert t.failure_category == "code_bug"
    assert t.non_scientific_failure is True
    assert "stale cache" in json.dumps(t.runtime_repair_feedback or {}).lower()

    # Negative check: fast baseline (<10s) must NOT trigger false positive
    fast_base = dict(base_with_elapsed, elapsed_seconds=2.0)
    fast_eid = engine.evidence.put("baseline_fast", fast_base)
    s_fast = engine.store.read()
    s_fast.baseline_evidence = fast_eid
    s_fast.best_evidence = fast_eid
    s_fast.frontier[0].evidence_id = fast_eid
    assert engine._detect_stale_cache(s_fast, t, {"metrics": dict(base_with_elapsed["metrics"]), "elapsed_seconds": 0.01}) is None

    # Complete attempt 2 -> succeeds and consumes 1 scientific budget
    engine.tick()  # execute (attempt 2)
    s_done = engine.tick()  # monitor -> converge
    assert s_done.used == 1
    assert s_done.phase == "converge"
    assert s_done.active_tasks[0].status == "succeeded"
