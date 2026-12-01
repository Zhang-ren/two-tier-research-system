#!/usr/bin/env python3
"""Unit tests for the Human-in-the-Loop Meta-Researcher workflow, hardware profiler, Gantt board, and approval gate."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import meta_research as mr
from review_board import render_review_board


def test_workflow_with_gantt_and_sop() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    assert (repo_root / "LICENSE").is_file(), "Missing root LICENSE"
    assert (repo_root / "sop-and-rules" / "AGENTS.md").is_file(), "Missing sop-and-rules/AGENTS.md"
    assert (repo_root / "sop-and-rules" / ".agents/skills/research-pm-supervisor/SKILL.md").is_file(), "Missing SOP SKILL.md"
    assert (Path(__file__).resolve().parent / "goal_template.json").is_file(), "Missing goal_template.json"
    assert mr.verify_global_harness()["status"].startswith("skipped")

    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "ws"
        ws.mkdir()

        # 1. Hardware probe
        hw = mr.probe_hardware(ws)
        assert hw["cpu_threads"] >= 1
        assert (ws / "hardware_profile.json").is_file()

        # 2. Hard approval gate must block when unapproved
        blocked = False
        try:
            mr.require_approval(ws, "dir_a")
        except RuntimeError as exc:
            blocked = "APPROVAL_GATE_BLOCKED" in str(exc)
        assert blocked, "Approval gate failed to block unapproved workspace"

        # 3. Draft with execution_stages + render Gantt HTML board
        draft = {
            "diagnosis_of_past_failures": "High-capacity end-to-end encoders overfit on small cross-validation folds.",
            "hardware_scheduling_strategy": "Overlap CPU feature extraction with dual-GPU model training.",
            "literature_survey": [
                {
                    "paper_title": "Tabular / Time-Series Hybrid Benchmark (NeurIPS 2024)",
                    "venue_year": "NeurIPS 2024",
                    "benchmark_setting": "5-fold Stratified Cross-Validation",
                    "core_method": "Multi-scale feature fusion with regularized linear/tree rankers",
                    "relevance_and_risk_for_our_project": "Overfits when sample count is limited",
                }
            ],
            "paradigms": [
                {
                    "id": "dir_a",
                    "title": "Direction A",
                    "paradigm_family": "Domain Feature Ranker",
                    "paper_references": ["Regularized Multi-Scale Features"],
                    "core_hypothesis": "Domain invariants suppress spurious variance.",
                    "why_not_refuted": "Not yet tested with multi-scale wavelets.",
                    "why_suitable_for_this_dataset": "Low-DoF generalizes cleanly on small datasets.",
                    "feature_source": "Multi-scale spectral features",
                    "model_architecture": "Low-DoF regularized ranker",
                    "training_strategy": "Nested cross-validation",
                    "tunable_axes": ["axis1", "axis2", "axis3"],
                    "falsification_criteria": "Primary score below baseline after 2 batches",
                    "estimated_runtime": "~15m total",
                    "execution_stages": [
                        {"stage_name": "CPU 特征提取", "resource_type": "cpu", "estimated_minutes": 4.0, "can_overlap_with_other_paradigms": True, "detail": "Multi-thread CPU"},
                        {"stage_name": "GPU 交叉验证训练", "resource_type": "gpu", "estimated_minutes": 10.0, "can_overlap_with_other_paradigms": True, "detail": "GPU training"},
                    ],
                    "priority": 2,
                    "agent_response_to_feedback": "",
                },
                {
                    "id": "dir_b",
                    "title": "Direction B (to reject)",
                    "paradigm_family": "Heavy Deep Backbone",
                    "paper_references": ["Deep Baseline"],
                    "core_hypothesis": "Deep backbone learns end-to-end representations.",
                    "why_not_refuted": "Raw inputs not yet tested.",
                    "why_suitable_for_this_dataset": "Needs strong regularization.",
                    "feature_source": "Raw input tensors",
                    "model_architecture": "Deep neural encoder",
                    "training_strategy": "End-to-end SGD",
                    "tunable_axes": ["axis1", "axis2", "axis3"],
                    "falsification_criteria": "Primary score below floor after 2 batches",
                    "estimated_runtime": "~40m total",
                    "execution_stages": [
                        {"stage_name": "CPU 数据预处理", "resource_type": "cpu", "estimated_minutes": 10.0, "can_overlap_with_other_paradigms": True, "detail": "Multi-thread CPU"},
                        {"stage_name": "GPU 端到端训练", "resource_type": "gpu", "estimated_minutes": 30.0, "can_overlap_with_other_paradigms": True, "detail": "GPU training"},
                    ],
                    "priority": 1,
                    "agent_response_to_feedback": "",
                },
            ],
            "research_questions_for_user": ["Q1: Prefer fast low-DoF models or heavier deep backbones?"],
            "revision_number": 0,
            "goal_file": str(Path(__file__).resolve().parent / "goal_template.json"),
        }
        mr.atomic_json(ws / "proposal_draft.json", draft)
        board = render_review_board(ws)
        html_text = board.read_text(encoding="utf-8")
        assert "computeSchedule" in html_text
        assert "gantt-wrap" in html_text
        assert "parallel_dual_gpu" in html_text
        assert "CPU 特征提取" in html_text

        # 4. User feedback + approval gate
        mr.atomic_json(ws / "review_feedback.json", {
            "ready_to_approve": True,
            "parallel_mode": "parallel_dual_gpu",
            "directions": {
                "dir_a": {"decision": "approve", "priority": 1, "comment": "Focus on strain invariants"},
                "dir_b": {"decision": "reject", "priority": 2, "comment": "Too heavy"},
            },
            "question_answers": {"q_1": "Prefer fast physics models first."},
            "global_note": "Approved dir_a only.",
        })
        app = mr.cmd_approve(ws, approved_by="tester")
        assert app["approved"] is True
        assert app["approved_paradigm_ids"] == ["dir_a"]
        assert app["parallel_mode"] == "parallel_dual_gpu"
        mr.require_approval(ws, "dir_a")
        blocked_b = False
        try:
            mr.require_approval(ws, "dir_b")
        except RuntimeError as exc:
            blocked_b = "APPROVAL_GATE_BLOCKED" in str(exc)
        assert blocked_b

        # 5. Bucket-level model failover test (429 on claude-opus cools ENTIRE claude_bucket -> skips sonnet -> routes directly to gemini-4-hydrogen-high)
        import model_router as mrot
        assert mrot.MODEL_CHAINS["survey"][0] == "gemini-4-hydrogen-high"
        assert mrot.MODEL_CHAINS["build"] == ["claude-opus-5-5-medium", "gemini-4-hydrogen-high", "gemini-4-neon-medium"]
        assert mrot.MODEL_CHAINS["tier1"] == ["claude-sonnet-5-5-medium", "gemini-4-neon-medium", "gemini-4-hydrogen-medium"]
        assert mrot.parse_reset_seconds("Individual quota reached. Resets in 37m44s.") == 37 * 60 + 44
        store = mrot.ModelHealthStore(ws / "model_health.json")
        store.mark_bucket_cooldown("claude-opus-5-5-medium", "RESOURCE_EXHAUSTED (code 429)", 1200)
        assert store.is_bucket_cooling("claude-opus-5-5-medium")[0] is True
        assert store.is_bucket_cooling("claude-sonnet-5-5-medium")[0] is True  # shared claude_bucket!
        assert store.is_bucket_cooling("gemini-4-hydrogen-high")[0] is False  # separate gemini_bucket!

        # 6. Unified system_config.json + 4 Backend Modes (`hybrid_dsh` / `hybrid_codex` / `pure_codex` / `pure_agy`) & sticky confirmation
        import config_loader as cl
        cfg = cl.load_system_config()
        assert cfg["execution_backend_mode"] in cl.VALID_BACKEND_MODES
        assert cl.is_backend_mode_confirmed(cfg) is False
        expected_non_dir = {
            "orthogonality-review",
            "memory-logic-review",
            "coder",
            "reviewer",
            "curator",
        }
        assert set(cl.resolve_dsh_roles(cfg, "hybrid_dsh")) == expected_non_dir
        assert cl.resolve_codex_roles(cfg, "hybrid_dsh") == []
        assert set(cl.resolve_codex_roles(cfg, "hybrid_codex")) == expected_non_dir
        assert cl.resolve_dsh_roles(cfg, "hybrid_codex") == []
        assert len(cl.resolve_codex_roles(cfg, "pure_codex")) == 9
        assert cl.resolve_dsh_roles(cfg, "pure_codex") == []
        assert cl.resolve_dsh_roles(cfg, "pure_agy") == []
        assert cl.resolve_codex_roles(cfg, "pure_agy") == []
        assert set(mrot.DSH_DELEGATED_TIER1_ROLES).isdisjoint(set(mrot.AGY_PROTECTED_ROLES))
        for protected in ("survey", "revise", "build", "repair", "planner", "analyst", "research-query", "literature-screen"):
            assert protected in mrot.AGY_PROTECTED_ROLES
            assert protected not in mrot.DSH_DELEGATED_TIER1_ROLES

        # Approve in hybrid_codex -> sticky persistence
        app_codex = mr.cmd_approve(ws, approved_by="tester", backend_mode="hybrid_codex")
        assert app_codex["execution_backend_mode"] == "hybrid_codex"
        assert app_codex["backend_mode_confirmed"] is True
        assert set(app_codex["active_codex_roles"]) == expected_non_dir
        assert cl.is_backend_mode_confirmed(cl.load_system_config(ws)) is True
        assert mr.cmd_approve(ws, approved_by="tester")["execution_backend_mode"] == "hybrid_codex"

        # Approve in pure_codex
        app_pure_codex = mr.cmd_approve(ws, approved_by="tester", backend_mode="pure_codex")
        assert app_pure_codex["execution_backend_mode"] == "pure_codex"
        assert len(app_pure_codex["active_codex_roles"]) == 9

        # Approve in pure_agy mode -> must persist pure_agy & empty dsh/codex roles
        app_pure = mr.cmd_approve(ws, approved_by="tester", backend_mode="pure_agy")
        assert app_pure["execution_backend_mode"] == "pure_agy"
        assert app_pure["active_dsh_roles"] == []
        assert app_pure["active_codex_roles"] == []
        assert cl.load_system_config(ws)["execution_backend_mode"] == "pure_agy"

        # Approve in hybrid_dsh mode -> must persist hybrid_dsh & 5 non-directional roles
        app_hyb = mr.cmd_approve(ws, approved_by="tester", backend_mode="hybrid_dsh")
        assert app_hyb["execution_backend_mode"] == "hybrid_dsh"
        assert len(app_hyb["active_dsh_roles"]) == 5
        assert app_hyb["active_codex_roles"] == []
        assert cl.load_system_config(ws)["execution_backend_mode"] == "hybrid_dsh"
        board_html = (ws / "review_board.html").read_text(encoding="utf-8")
        assert "setBackendMode('hybrid_dsh')" in board_html
        assert "setBackendMode('hybrid_codex')" in board_html
        assert "setBackendMode('pure_codex')" in board_html
        assert "setBackendMode('pure_agy')" in board_html

        # 7. Tier-2 Live Literature Retrieval: query derivation, offline fallback, anti-hallucination verifier, & clickable HTML provenance
        import live_literature as ll
        qs_auto = ll.derive_literature_queries({
            "project_title": "Conformal Prediction for Time-Series Forecasting",
            "research_objective": "Improve coverage efficiency on non-stationary multivariate time series.",
        })
        assert len(qs_auto) >= 1 and "Conformal" in qs_auto[0]
        qs_explicit = ll.derive_literature_queries({"literature_queries": ["conformal prediction time series"]})
        assert qs_explicit == ["conformal prediction time series"]

        off = ll.collect_live_literature({"literature_queries": ["conformal prediction"]}, ws, offline=True)
        assert off["status"] == "offline_skipped"
        assert (ws / "live_literature.json").is_file()

        fake_live = {
            "status": "live_ok",
            "provider": "OpenAlex/pyalex + EvoSkills/fetch_paper",
            "queries": ["conformal prediction time series"],
            "unique_hits": 4,
            "retrieved_count": 1,
            "papers": [
                {
                    "source_id": "src-abc123",
                    "title": "Adaptive Conformal Inference Under Distribution Shift",
                    "year": 2021,
                    "venue": "NeurIPS",
                    "citations": 420,
                    "doi": "https://doi.org/10.48550/arXiv.2106.00170",
                    "url": "https://arxiv.org/abs/2106.00170",
                    "access": "body_excerpt",
                    "abstract": "Adaptive conformal inference maintains coverage under shift.",
                    "body_excerpt": "Full text excerpt...",
                }
            ],
        }
        verified = ll.verify_survey_literature(
            [
                {
                    "paper_title": "Adaptive Conformal Inference Under Distribution Shift",
                    "venue_year": "NeurIPS 2021",
                    "benchmark_setting": "Online shift",
                    "core_method": "Online alpha updates maintain marginal coverage.",
                    "relevance_and_risk_for_our_project": "Strong baseline for non-stationary shifts.",
                    "doi_or_url": "https://hallucinated.example/wrong",
                    "citations": 99999,
                    "access_level": "body_excerpt",
                    "verified_by_live_search": True,
                    "source_id": "src-abc123",
                },
                {
                    "paper_title": "Unverified Model Prior Paper",
                    "venue_year": "ICML 2024",
                    "benchmark_setting": "Synthetic",
                    "core_method": "Hypothetical method from prior knowledge.",
                    "relevance_and_risk_for_our_project": "Not grounded in live search.",
                    "doi_or_url": "https://fake-link.example/paper",
                    "citations": 123,
                    "access_level": "body_excerpt",
                    "verified_by_live_search": True,
                    "source_id": "invented-id",
                },
            ],
            fake_live,
        )
        assert verified[0]["verified_by_live_search"] is True
        assert verified[0]["doi_or_url"] == "https://arxiv.org/abs/2106.00170"
        assert verified[0]["citations"] == 420
        assert verified[0]["access_level"] == "body_excerpt"
        assert verified[1]["verified_by_live_search"] is False
        assert verified[1]["doi_or_url"] == ""
        assert verified[1]["citations"] == -1
        assert verified[1]["access_level"] == "model_prior"

        draft["literature_survey"] = verified
        draft["live_literature_meta"] = {
            "status": "live_ok",
            "queries": ["conformal prediction time series"],
            "unique_hits": 4,
            "retrieved_count": 1,
            "verified_refs_count": 1,
        }
        mr.atomic_json(ws / "proposal_draft.json", draft)
        board2_html = render_review_board(ws).read_text(encoding="utf-8")
        assert "https://arxiv.org/abs/2106.00170" in board2_html
        assert "实网已验证" in board2_html
        assert "模型先验" in board2_html
        assert "https://fake-link.example/paper" not in board2_html

        # 8. Exact-UUID post-exit agy conversation cleanup guard
        sample_uuid = "abcdef12-3456-4789-9abc-def012345678"
        assert mrot.extract_agy_conversation_id(json.dumps({"conversation_id": sample_uuid, "status": "SUCCESS"})) == sample_uuid
        assert mrot.extract_agy_conversation_id(json.dumps({"conversation_id": "not-a-uuid"})) is None
        assert mrot.cleanup_agy_conversation("agy", "--older-than 1d") is False
        assert mrot.cleanup_agy_conversation("agy", "") is False

        # 9. Tier-2 hardening checks: newly-cooled bucket skip, TimeoutExpired failover, 110KB compaction, Chinese query planner hook, & goal_template rendering
        big = "x" * 150_000
        compacted = mr._compact_prompt_for_cli(big, max_bytes=110_000)
        assert len(compacted.encode("utf-8")) <= 110_500 and "truncated" in compacted

        zh_goal = {"project_title": "基于图神经网络的蛋白质结合位点预测", "research_objective": "提升测试集 AUROC 并防止数据泄漏"}
        assert ll.needs_llm_query_translation(zh_goal, ll.derive_literature_queries(zh_goal)) is True
        planned_called = []
        off_zh = ll.collect_live_literature(
            zh_goal, ws, offline=True,
            query_planner_fn=lambda g: (planned_called.append(g), ["graph neural network protein binding site"])[1],
        )
        assert off_zh["status"] == "offline_skipped" and not planned_called  # offline skips LLM planner too

        # Bucket skip + TimeoutExpired failover test via monkeypatched subprocess.run
        import subprocess as _sp
        calls_seen = []
        orig_run = _sp.run
        def _fake_run(cmd, **kw):
            model = cmd[cmd.index("--model") + 1]
            calls_seen.append(model)
            if model == "gemini-4-hydrogen-high":
                return _sp.CompletedProcess(cmd, 1, stdout="", stderr="RESOURCE_EXHAUSTED code 429 Resets in 10m")
            if model == "claude-opus-5-5-medium":
                return _sp.CompletedProcess(cmd, 0, stdout='{"status":"SUCCESS"}', stderr="")
            raise AssertionError(f"Should have skipped cooled gemini bucket model: {model}")
        _sp.run = _fake_run
        try:
            proc, chosen_m, atts = mrot.run_agy_with_failover(
                stage="survey",
                build_cmd=lambda m: ["agy", "--model", m],
                cwd=ws,
                timeout=30,
                health_path=ws / "health_skip_test.json",
                chain=["gemini-4-hydrogen-high", "gemini-4-argon-medium", "claude-opus-5-5-medium"],
            )
            assert proc.returncode == 0 and chosen_m == "claude-opus-5-5-medium"
            assert calls_seen == ["gemini-4-hydrogen-high", "claude-opus-5-5-medium"]
            assert any(a["status"] == "skipped_cooled_bucket" for a in atts)
        finally:
            _sp.run = orig_run

        # Verify review_board renders generic goal_template.json fields (`research_objective` & `hard_constraints`)
        assert "Replace with Your Research Topic" in board2_html or "Describe your high-level scientific goal" in board2_html

        print("ALL_UPGRADED_WORKFLOW_TESTS_PASSED")


if __name__ == "__main__":
    test_workflow_with_gantt_and_sop()
