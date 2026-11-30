"""Unit tests for V3 enhancements: CyclicGraph Pareto frontier, coder self-repair,
coupled interventions, automatic direction refutation, and cross-run shared KB.
"""
from __future__ import annotations

import json
from pathlib import Path

from loop_research.graph_search import (
    load_graph,
    make_baseline_node,
    pareto_front,
    record_graph,
    update_frontier,
)
from loop_research.memory import Memory
from loop_research.models import (
    CodeResult,
    FrontierNode,
    Hypothesis,
    MemoryDraft,
    MemoryLogicAssessment,
    Metric,
    Project,
    Task,
)
from loop_research.refutations import evaluate_auto_refutations, rollback_auto_refutation
from loop_research.storage import Evidence, StateStore, atomic, canonical, digest


def test_pareto_frontier_retains_non_dominated_and_persists_graph(tmp_path: Path):
    metrics = [
        Metric(name="f1", direction="max", threshold=0.9),
        Metric(name="latency_ms", direction="min", threshold=10.0),
    ]
    n0 = make_baseline_node("e0" * 32, "c0" * 32, {"f1": 0.70, "latency_ms": 20.0})
    # n1 improves f1, n2 improves latency -> both non-dominated
    n1 = FrontierNode(id="n1", parent_ids=[n0.id], evidence_id="e1" * 32, code_artifact="c1" * 32,
                      metrics={"f1": 0.85, "latency_ms": 18.0}, axis="a1", depth=1, batch=1, operation="branch")
    n2 = FrontierNode(id="n2", parent_ids=[n0.id], evidence_id="e2" * 32, code_artifact="c2" * 32,
                      metrics={"f1": 0.78, "latency_ms": 8.0}, axis="a2", depth=1, batch=1, operation="branch")
    # n3 is dominated by n1
    n3 = FrontierNode(id="n3", parent_ids=[n0.id], evidence_id="e3" * 32, code_artifact="c3" * 32,
                      metrics={"f1": 0.80, "latency_ms": 19.0}, axis="a3", depth=1, batch=1, operation="branch")
    # n4 merges n1 and n2
    n4 = FrontierNode(id="n4", parent_ids=["n1", "n2"], evidence_id="e4" * 32, code_artifact="c4" * 32,
                      metrics={"f1": 0.84, "latency_ms": 9.0}, axis="merge", depth=2, batch=2, operation="merge")

    front = pareto_front([n0, n1, n2, n3, n4], metrics)
    assert {n.id for n in front} == {"n1", "n2", "n4"}

    updated = update_frontier([n0], [n1, n2, n3, n4], metrics, max_size=2, pareto=True)
    assert {n.id for n in updated} == {"n1", "n2", "n4"}

    record_graph(tmp_path, [n0], [n0])
    record_graph(tmp_path, [n1, n2, n3, n4], updated)
    graph = load_graph(tmp_path)
    assert set(graph["nodes"]) == {n0.id, "n1", "n2", "n3", "n4"}
    assert set(graph["frontier_ids"]) == {"n1", "n2", "n4"}
    assert any(e["operation"] == "merge" and e["to"] == "n4" for e in graph["edges"])


def test_cross_run_shared_knowledge_base(tmp_path: Path):
    shared_kb = tmp_path / "shared-kb"
    run1 = tmp_path / "run-1"
    run2 = tmp_path / "run-2"
    run1.mkdir()
    run2.mkdir()
    project_key = "demo-ml-project"

    # Initialize minimal StateStore for publication_gate in run1
    ev1 = Evidence(run1)
    StateStore(run1).initialize(
        __import__("loop_research.models", fromlist=["State"]).State(project_id=project_key)
    )
    obs = ev1.put("measured_baseline", {
        "status": "succeeded",
        "metrics": {"f1": 0.81},
        "code_sha256": "a" * 64,
        "data_sha256": "b" * 64,
    })

    class GroundedReviewer:
        def run(self, role, payload, response, **kwargs):
            return MemoryLogicAssessment(
                verdict="grounded",
                observed_result="Observed f1=0.81 on frozen validation split.",
                explanation="Supported by measured baseline observation.",
                limitations=["Single dataset split."],
                evidence_ids=[obs],
            ), {"call_id": "rev-1"}

    mem1 = Memory(run1, ev1, project_scope=project_key, shared_root=shared_kb)
    draft = MemoryDraft(
        title="Temporal normalization improves sequence modeling stability",
        content="Applying per-window temporal normalization reduced variance on validation.",
        evidence_ids=[obs],
        applicability="Valid for sliding-window time-series benchmarks.",
        kind="experience",
    )
    key = mem1.propose(draft, project_key, batch=1)
    review = mem1.review(key, GroundedReviewer())
    assert review["status"] == "eligible_for_human_review"
    mem1.approve(key, reviewer="alice", expected_hash=key, explanation="Verified locally.")

    # Now open a brand-new Run 2 with empty local memory, pointing to the same shared KB
    ev2 = Evidence(run2)
    mem2 = Memory(run2, ev2, project_scope=project_key, shared_root=shared_kb)
    hits = mem2.search("temporal normalization sequence", project_key)
    assert len(hits) == 1
    assert hits[0]["id"] == key
    assert hits[0]["origin"] == "shared_kb"


def test_coder_self_repair_and_coupled_intervention_config():
    project = Project(
        name="v3-test",
        objective="Improve validation macro F1 on breast cancer benchmark",
        knowledge="Standard tabular features with class imbalance considerations.",
        archive_uri="file:///tmp/archive",
        metrics=[Metric(name="f1", direction="max", threshold=0.95)],
        max_experiments=6,
        branches=2,
        reversible=True,
        affordable=True,
        confirmed_knowledge=True,
        frontier_size=4,
        pareto_frontier=True,
        intervention_mode="coupled",
        coder_self_repair_attempts=2,
        auto_apply_refutations=True,
        auto_refutation_threshold=2,
        project_key="demo-ml",
        shared_memory_dir="/tmp/shared-kb",
    )
    assert project.frontier_size == 4
    assert project.intervention_mode == "coupled"
    assert project.coder_self_repair_attempts == 2
    assert project.auto_apply_refutations is True
    assert project.project_key == "demo-ml"

    h = Hypothesis(
        title="Merge branch 1 and 2",
        question="Does combining both improve F1?",
        axis="coupled.merge",
        change="Combine preprocessing and classifier changes",
        prediction="Higher F1",
        falsification="Lower F1",
        source_ids=["src1"],
        parameter_bounds="bounded",
        single_variable=False,
        parent_node_id="n1",
        merge_node_ids=["n1", "n2"],
    )
    assert h.merge_node_ids == ["n1", "n2"]


def test_auto_refutation_and_rollback(tmp_path: Path):
    from loop_research.engine import Research

    project = Project(
        name="auto-refute",
        objective="Improve validation accuracy on breast cancer benchmark",
        knowledge="Baseline logistic regression on standard features.",
        archive_uri="file:///tmp/archive",
        metrics=[Metric(name="accuracy", direction="max", threshold=0.99)],
        max_experiments=6,
        branches=1,
        reversible=True,
        affordable=True,
        confirmed_knowledge=True,
        auto_apply_refutations=True,
        auto_refutation_threshold=2,
    )
    run_dir = tmp_path / "run"
    ev = Evidence(run_dir)
    atomic(run_dir / "project.json", canonical(project.model_dump()))
    protocol = ev.put("frozen_protocol", {"project": project.model_dump(), "evaluator_sha256": "x" * 64})
    atomic(run_dir / "protocol-ref.json", canonical({"protocol": protocol, "knowledge": protocol}))
    base = ev.put("measured_baseline", {"status": "succeeded", "metrics": {"accuracy": 0.90}})
    worse1 = ev.put("training_result", {"status": "succeeded", "metrics": {"accuracy": 0.80}})
    worse2 = ev.put("training_result", {"status": "succeeded", "metrics": {"accuracy": 0.82}})
    StateStore(run_dir).initialize(
        __import__("loop_research.models", fromlist=["State"]).State(
            project_id="p1", baseline_evidence=base, best_evidence=base, best_metrics={"accuracy": 0.90},
        )
    )
    for idx, wid in enumerate((worse1, worse2), start=1):
        snap = ev.put("batch_snapshot", {
            "batch": idx,
            "baseline": base,
            "tasks": [{
                "status": "succeeded",
                "evidence": wid,
                "metrics": {"accuracy": 0.80 + 0.02 * (idx - 1)},
                "hypothesis": {"machine_target": "classifier.LogisticRegression.C"},
            }],
        })
        atomic(run_dir / "batches" / f"{idx:06d}.json", canonical({"evidence": snap}))

    class StubEngine:
        def __init__(self):
            self.root = run_dir
            self.project = project
            self.evidence = ev
            self.store = StateStore(run_dir)

        def references(self):
            return {"protocol": protocol}

        def dominates(self, a, b):
            return a["accuracy"] > b["accuracy"]

    engine = StubEngine()
    state = engine.store.read()
    found = evaluate_auto_refutations(engine, state)
    assert len(found) == 1
    assert found[0]["target"] == "classifier.LogisticRegression.C"

    rollback_id = rollback_auto_refutation(engine, "classifier.LogisticRegression.C", "alice", "Re-test with new scaler")
    assert rollback_id
    # After rollback, it should not re-trigger automatically
    assert evaluate_auto_refutations(engine, engine.store.read()) == []


def test_end_to_end_v3_cyclic_graph_self_repair_coupled_and_merge(tmp_path: Path):
    """End-to-end runtime test: real detached training + coder self-repair + coupled parallel batch + CyclicGraph merge."""
    import time
    from loop_research.engine import Research
    from loop_research.models import (
        Analysis,
        Curation,
        DirectionProposal,
        LiteratureScreen,
        OrthogonalityReview,
        PaperQuote,
        Plan,
        ResearchQuery,
        ResearchRequest,
    )
    from loop_research.training import BASELINE_CODE

    class V3WorkerDouble:
        def __init__(self):
            self.coder_attempts = {}
            self.seen_frontier_in_planner = False
            self.seen_merge_sources_in_coder = False
            self.seen_self_repair_feedback = False

        def run(self, role, payload, response, **kwargs):
            meta = {"TEST_DOUBLE": True, "role": role}
            if role == "research-query":
                n = len(payload["previous_queries"])
                return ResearchRequest(
                    rationale="V3 test research query",
                    criteria=["method", "applicability"],
                    queries=[ResearchQuery(query=f"v3 query {n} {k}", gap="missing knowledge") for k in ("A", "B")],
                ), meta
            if role == "literature-screen":
                targets = payload["allowed_machine_targets"][:2]
                directions = [
                    DirectionProposal(
                        title=f"V3 direction {t}",
                        machine_target=t,
                        hypothesis="Check measured validation improvement under frozen split",
                        rationale="Paper-backed proposal",
                        parameter_bounds="bounded",
                        quotes=[PaperQuote(source_id=p["source_id"], field="body", quote=p["body_excerpt"])],
                        priority=90 - i,
                        limitations=["fixture source"],
                        classifier_name="RandomForestClassifier" if t == "classifier.family" else None,
                    )
                    for i, (t, p) in enumerate(zip(targets, payload["papers"], strict=True))
                ]
                return LiteratureScreen(summary="screened", directions=directions, excluded_sources=[], unresolved=[]), meta
            if role == "orthogonality-review":
                return OrthogonalityReview(overlaps=[]), meta
            if role == "curator":
                return Curation(summary="curated", drafts=[], unresolved=[]), meta
            if role == "planner":
                frontier = payload.get("frontier", [])
                if len(frontier) >= 2:
                    self.seen_frontier_in_planner = True
                    # Batch 2: propose a cross-branch merge of 2 frontier nodes + 1 branch from frontier
                    n_a, n_b = frontier[0], frontier[1]
                    d0 = payload["direction_pool"][0]
                    h_merge = Hypothesis(
                        title="Merge top two frontier nodes",
                        question="Does combining two frontier nodes improve performance?",
                        axis="merge.frontier",
                        change="Combine scaling and regularization",
                        prediction="Better generalization",
                        falsification="No gain",
                        source_ids=payload["source_ids"],
                        parameter_bounds="bounded",
                        single_variable=False,
                        machine_target="coupled.merge",
                        parent_node_id=n_a["id"],
                        merge_node_ids=[n_a["id"], n_b["id"]],
                    )
                    h_branch = Hypothesis(
                        title="Branch from second frontier node",
                        question="Does adjusting C from second frontier node help?",
                        axis="coupled.branch_alt",
                        change="Adjust C and scaler",
                        prediction="Better score",
                        falsification="No gain",
                        source_ids=payload["source_ids"],
                        parameter_bounds="bounded",
                        single_variable=False,
                        machine_target=d0["machine_target"],
                        direction_id=d0["id"],
                        classifier_name=d0.get("classifier_name"),
                        parent_node_id=n_b["id"],
                    )
                    return Plan(rationale="CyclicGraph batch 2 merge + branch", hypotheses=[h_merge, h_branch]), meta
                # Batch 1: two parallel coupled hypotheses
                pool = payload["direction_pool"]
                hyps = [
                    Hypothesis(
                        title=f"coupled-{i}",
                        question="Does coupled edit help?",
                        axis=f"coupled_axis_{i}",
                        change=f"coupled change {i}",
                        prediction="potential gain",
                        falsification="no gain",
                        source_ids=payload["source_ids"],
                        parameter_bounds="bounded",
                        single_variable=False,
                        machine_target=d["machine_target"],
                        direction_id=d["id"],
                        classifier_name=d.get("classifier_name"),
                    )
                    for i, d in enumerate(pool[: payload["branches"]])
                ]
                return Plan(rationale="Batch 1 coupled", hypotheses=hyps), meta
            if role == "coder":
                hyp = payload["hypothesis"]
                axis = hyp["axis"]
                count = self.coder_attempts.get(axis, 0) + 1
                self.coder_attempts[axis] = count
                if payload.get("self_repair_feedback"):
                    self.seen_self_repair_feedback = True
                if payload.get("merge_sources"):
                    self.seen_merge_sources_in_coder = True
                # Deliberately return invalid syntax on first attempt of coupled_axis_0 to verify self-repair!
                if axis == "coupled_axis_0" and count == 1:
                    return CodeResult(
                        rationale="broken first attempt",
                        code="def build_model(seed):\n    return ((((broken syntax",
                        source_ids=hyp["source_ids"],
                        changed_axis=axis,
                    ), meta
                if axis == "coupled_axis_0":
                    code = (
                        "from sklearn.preprocessing import StandardScaler\n"
                        "from sklearn.linear_model import LogisticRegression\n"
                        "from sklearn.pipeline import make_pipeline\n"
                        "def build_model(seed):\n"
                        "    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500, random_state=seed))\n"
                    )
                elif axis == "coupled_axis_1":
                    code = (
                        "from sklearn.preprocessing import RobustScaler\n"
                        "from sklearn.linear_model import LogisticRegression\n"
                        "from sklearn.pipeline import make_pipeline\n"
                        "def build_model(seed):\n"
                        "    return make_pipeline(RobustScaler(), LogisticRegression(C=2.0, max_iter=500, random_state=seed))\n"
                    )
                elif axis == "merge.frontier":
                    code = (
                        "from sklearn.preprocessing import StandardScaler\n"
                        "from sklearn.linear_model import LogisticRegression\n"
                        "from sklearn.pipeline import make_pipeline\n"
                        "def build_model(seed):\n"
                        "    return make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=500, random_state=seed))\n"
                    )
                else:
                    code = (
                        "from sklearn.ensemble import RandomForestClassifier\n"
                        "def build_model(seed):\n"
                        "    return RandomForestClassifier(n_estimators=25, max_depth=5, random_state=seed)\n"
                    )
                return CodeResult(rationale="valid code", code=code, source_ids=hyp["source_ids"], changed_axis=axis), meta
            return Analysis(
                summary="Batch analysis",
                evidence_ids=payload["evidence_ids"],
                explanation="Observed metrics on validation split",
                confidence=0.8,
                next_directions=["continue"],
                limitations=["fixture"],
                metric_tradeoffs="checked",
            ), meta

    class V3RadarDouble:
        def __init__(self, evidence):
            self.evidence, self.queries = evidence, []

        def history(self):
            return self.queries

        def search(self, queries):
            self.queries.extend(queries)
            s = self.evidence.put("paper_search", {"queries": queries})
            sources = [
                self.evidence.put("paper_source", {
                    "title": f"Fixture paper {i}",
                    "retracted": False,
                    "access": "body_excerpt",
                    "abstract": "Fixture abstract text for testing.",
                    "body_excerpt": f"Fixture body excerpt number {i} describing regularization and scaling.",
                    "url": f"https://example.invalid/paper-{i}",
                }, [s])
                for i in range(2)
            ]
            return {"searches": [{"query": queries[0], "evidence": s}], "source_ids": sources}

        def cards(self, source_ids):
            return [{"source_id": sid, **self.evidence.get(sid)["content"]} for sid in source_ids]

    project = Project(
        name="v3-e2e-test",
        objective="Maximize F1 and accuracy on breast cancer benchmark",
        knowledge="Standard tabular classification with scaling and regularization.",
        archive_uri="file:///tmp/archive",
        metrics=[
            Metric(name="accuracy", direction="max", threshold=0.999),
            Metric(name="roc_auc", direction="max", threshold=0.9999),
        ],
        max_experiments=4,
        max_batches=2,
        branches=2,
        concurrency=2,
        reversible=True,
        affordable=True,
        confirmed_knowledge=True,
        frontier_size=4,
        pareto_frontier=True,
        intervention_mode="coupled",
        coder_self_repair_attempts=2,
        auto_apply_refutations=True,
        auto_refutation_threshold=2,
    )
    run_dir = tmp_path / "v3-run"
    engine = Research.initialize(run_dir, project)
    worker = V3WorkerDouble()
    engine.worker = worker
    engine.reviewer = worker
    engine.radar = V3RadarDouble(engine.evidence)

    for _ in range(40):
        state = engine.tick()
        if state.phase == "complete":
            break
        if state.phase in {"monitor", "finalize"}:
            time.sleep(0.1)

    final_state = engine.store.read()
    assert final_state.phase == "complete", f"Expected complete, got {final_state.phase} ({final_state.stop_reason})"
    assert final_state.completed_batches == 2
    assert worker.seen_self_repair_feedback, "Coder self-repair loop was not triggered"
    assert worker.coder_attempts["coupled_axis_0"] == 2
    assert worker.seen_frontier_in_planner, "Frontier was not passed to planner in batch 2"
    assert worker.seen_merge_sources_in_coder, "Merge sources were not passed to coder in batch 2"

    graph = load_graph(run_dir)
    assert len(graph["nodes"]) >= 4
    assert any(edge["operation"] == "merge" for edge in graph["edges"])
    report_text = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "## Exploration graph (CyclicGraph frontier)" in report_text


def test_smoke_command_runtime_self_repair(tmp_path: Path):
    """Verify _run_smoke_check catches real subprocess runtime failure and succeeds after repair."""
    import sys
    from loop_research.engine import Research
    from loop_research.models import CommandExperiment

    cfg = CommandExperiment(
        repository=str(tmp_path),
        revision="HEAD",
        command=[sys.executable, "train.py"],
        split_manifest="splits.json",
        baseline={"lr": 0.05},
        choices={"lr": [0.05, 0.5]},
        smoke_command=[
            sys.executable,
            "-c",
            "import json, os, sys; p = json.load(open(os.environ['LOOP_PARAMETERS_JSON'])); "
            "print('bad lr', file=sys.stderr) if p['lr'] > 0.1 else None; "
            "sys.exit(1 if p['lr'] > 0.1 else 0)",
        ],
        smoke_timeout_seconds=15,
    )
    stub = object.__new__(Research)
    stub.command = cfg

    # Bad parameter triggers real subprocess failure
    try:
        stub._run_smoke_check(json.dumps({"lr": 0.5}))
        raise AssertionError("Expected smoke check failure for lr=0.5")
    except ValueError as exc:
        assert "Smoke check failed (exit 1)" in str(exc)
        assert "bad lr" in str(exc)

    # Repaired parameter passes real subprocess smoke check
    stub._run_smoke_check(json.dumps({"lr": 0.05}))


def test_paradigm_pivot_early_stop_gate():
    """Verify _paradigm_below_floor triggers when best/frontier metrics stay below floor."""
    from loop_research.engine import Research
    from loop_research.models import State

    project = Project(
        name="pivot-test",
        objective="Test paradigm early-stop pivot gate on frozen benchmark",
        knowledge="Standard benchmark knowledge for pivot gate verification.",
        archive_uri="file:///tmp/archive",
        metrics=[Metric(name="f1", direction="max", threshold=0.18)],
        max_experiments=15,
        max_batches=5,
        branches=3,
        reversible=True,
        affordable=True,
        confirmed_knowledge=True,
        paradigm_pivot_metric="f1",
        paradigm_pivot_floor=0.05,
        paradigm_pivot_batches=2,
    )
    stub = object.__new__(Research)
    stub.project = project

    low_state = State(
        project_id="p1",
        best_metrics={"f1": 0.0},
        frontier=[
            FrontierNode(id="n1", evidence_id="e1" * 32, code_artifact="c1" * 32, metrics={"f1": 0.015}),
        ],
    )
    assert stub._paradigm_below_floor(low_state) is True

    good_state = State(
        project_id="p1",
        best_metrics={"f1": 0.0},
        frontier=[
            FrontierNode(id="n2", evidence_id="e2" * 32, code_artifact="c2" * 32, metrics={"f1": 0.12}),
        ],
    )
    assert stub._paradigm_below_floor(good_state) is False
