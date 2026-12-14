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

        # Verify literature relevance screening, high_level_goal query extraction, arXiv AND-clause builder,
        # rejected-paper anti-pollution guard, live_summary cockpit & `brief` command!
        from live_literature import (
            collect_live_literature,
            derive_literature_queries,
            extract_seed_references,
            sanitize_paradigm_references,
            verify_survey_literature,
        )
        from loop_research.literature_backend import _build_arxiv_search_query
        from review_board import _collect_live_status

        legacy_goal = {
            "project_key": "rppg-mer-track2-contact-physio-rgb-alignment-fusion",
            "high_level_goal": (
                "Evaluate multimodal physiological ECG PPG EEG alignment and fusion "
                "for micro-expression spotting using arXiv:2611.27206v1 and DOI 10.1016/j.inffus.2025.103123."
            ),
        }
        q_derived = derive_literature_queries(legacy_goal, max_queries=5)
        assert q_derived and all("track2" not in q.lower() for q in q_derived), q_derived
        assert any("micro-expression" in q.lower() or "physiological" in q.lower() for q in q_derived), q_derived
        seeds = extract_seed_references(legacy_goal)
        assert "arXiv:2611.27206" in seeds and "10.1016/j.inffus.2025.103123" in seeds, seeds

        arxiv_sq = _build_arxiv_search_query("multimodal physiological alignment micro-expression spotting")
        assert "+AND+" in arxiv_sq and "ti:" in arxiv_sq and "abs:" in arxiv_sq, arxiv_sq

        # Mocked end-to-end screening gate: rejects nuclear fusion & immune system noise, keeps relevant papers!
        import live_literature as ll_mod
        orig_import = ll_mod._import_literature_radar

        class _FakeEvidence:
            def __init__(self, root):
                self._items = {"s1": {"content": {"errors": []}}}
            def get(self, k):
                return self._items.get(k, {"content": {"errors": []}})

        class _FakeRadar:
            def __init__(self, root, ev):
                self.calls = 0
            def search_candidates(self, queries, *, per_query=8, max_candidates=32, seed_refs=None):
                self.calls += 1
                if self.calls == 1:
                    cands = [
                        {"candidate_id": "c-good-1", "identity": "id1", "search_id": "s1", "title": "Multimodal Micro-Expression Spotting with ECG", "year": 2025, "venue": "Information Fusion", "citations": 18, "doi": "https://doi.org/10.1016/j.inffus.2025.1", "url": "https://doi.org/10.1016/j.inffus.2025.1", "abstract": "Micro-expression spotting with ECG and optical flow.", "record": {"id": "id1", "title": "Multimodal Micro-Expression Spotting with ECG", "cited_by_count": 18}},
                        {"candidate_id": "c-noise-1", "identity": "id2", "search_id": "s1", "title": "Challenges and opportunities for AI to help deliver fusion energy", "year": 2026, "venue": "arXiv", "citations": 0, "doi": "", "url": "https://arxiv.org/abs/2601.00001", "abstract": "Nuclear tokamak plasma control.", "record": {"id": "id2", "title": "Challenges and opportunities for AI to help deliver fusion energy", "cited_by_count": 0}},
                        {"candidate_id": "c-noise-2", "identity": "id3", "search_id": "s1", "title": "Information Fusion in the Immune System", "year": 2010, "venue": "arXiv", "citations": 0, "doi": "", "url": "https://arxiv.org/abs/1001.00002", "abstract": "Biological T-cell immune signaling.", "record": {"id": "id3", "title": "Information Fusion in the Immune System", "cited_by_count": 0}},
                    ]
                else:
                    cands = [
                        {"candidate_id": "c-good-2", "identity": "id4", "search_id": "s1", "title": "Contrastive Alignment of PPG and Remote Photoplethysmography", "year": 2025, "venue": "CVPR", "citations": 25, "doi": "https://doi.org/10.1109/cvpr.2025.2", "url": "https://doi.org/10.1109/cvpr.2025.2", "abstract": "Self-supervised alignment between contact PPG and facial rPPG.", "record": {"id": "id4", "title": "Contrastive Alignment of PPG and Remote Photoplethysmography", "cited_by_count": 25}},
                    ]
                return {"searches": [{"evidence": "s1"}], "candidates": cands, "unique_hits": len(cands)}
            def materialize_candidates(self, selected, *, fetch_fulltext_limit=8):
                return [
                    {
                        "source_id": "sid-" + c["candidate_id"], "identity": c["identity"],
                        "title": c["title"], "year": c["year"], "venue": c["venue"],
                        "citations": c["citations"], "doi": c["doi"], "url": c["url"],
                        "access": "abstract_page", "abstract": c["abstract"], "body_excerpt": "",
                    }
                    for c in selected
                ]

        ll_mod._import_literature_radar = lambda: (_FakeRadar, _FakeEvidence)
        planner_feedbacks = []
        try:
            def _mock_planner(g, fb=None):
                planner_feedbacks.append(fb)
                if fb:
                    return ["contrastive alignment PPG remote photoplethysmography"]
                return ["multimodal micro-expression spotting ECG EEG"]

            def _mock_screener(g, cands):
                out = []
                for c in cands:
                    if "fusion energy" in c["title"].lower() or "immune" in c["title"].lower():
                        out.append({"candidate_id": c["candidate_id"], "relevance_score": 1, "subtopic": "irrelevant", "keep": False, "reason": "Unrelated domain (nuclear/immunology)"})
                    else:
                        out.append({"candidate_id": c["candidate_id"], "relevance_score": 9, "subtopic": "Multimodal Alignment", "keep": True, "reason": "Directly aligned with task"})
                return out

            lit_ws = ws.parent / "ws_screen"
            lit_res = collect_live_literature(
                legacy_goal, lit_ws, offline=False, max_papers=10, min_relevant=2,
                query_planner_fn=_mock_planner, screener_fn=_mock_screener,
            )
            assert lit_res["status"] == "live_ok"
            assert lit_res["retrieved_count"] == 2
            assert lit_res["rejected_count"] == 2
            assert lit_res["refinement_rounds"] == 1
            assert len(planner_feedbacks) == 2 and planner_feedbacks[1] is not None
            kept_titles = {p["title"] for p in lit_res["papers"]}
            assert "Multimodal Micro-Expression Spotting with ECG" in kept_titles
            assert "Contrastive Alignment of PPG and Remote Photoplethysmography" in kept_titles
            # Anti-pollution check: even if LLM sneaks rejected paper back into survey/paradigms, verifier strips it!
            verified = verify_survey_literature([
                {"paper_title": "Multimodal Micro-Expression Spotting with ECG", "source_id": "sid-c-good-1"},
                {"paper_title": "Information Fusion in the Immune System", "source_id": ""},
            ], lit_res)
            assert len(verified) == 1 and verified[0]["relevance_score"] == 9
            sanitized_p = sanitize_paradigm_references([{
                "id": "p1",
                "paper_references": ["Multimodal Micro-Expression Spotting with ECG", "Information Fusion in the Immune System (arXiv 2010)"],
            }], lit_res)
            assert sanitized_p[0]["paper_references"] == ["Multimodal Micro-Expression Spotting with ECG"]
        finally:
            ll_mod._import_literature_radar = orig_import

        # Verify live_summary cockpit, Progress Hero (What/How/Why), SVG chart, rejected drawer, derived_from & `brief`!
        (ws / "live_literature.json").write_text(json.dumps(lit_res, ensure_ascii=False), encoding="utf-8")
        draft_cur = json.loads((ws / "proposal_draft.json").read_text(encoding="utf-8"))
        draft_cur["progress_brief"] = {
            "what_improved": "主指标从 0.35 提升至 0.42 (+0.07)。",
            "how_it_improved": "引入多尺度特征与低容量正则融合。",
            "why_it_worked": "小样本下抑制了高维过拟合。",
            "key_dead_ends": "宽窗口搜索已证伪。",
        }
        draft_cur["paradigms"][0]["derived_from_conclusions"] = ["Batch 1 证明低容量融合显著降低方差 → 推导方向 A"]
        (ws / "proposal_draft.json").write_text(json.dumps(draft_cur, ensure_ascii=False), encoding="utf-8")
        run_live_dir = ws / "runs" / "dir_a"
        run_live_dir.mkdir(parents=True, exist_ok=True)
        (run_live_dir / "live_summary.json").write_text(json.dumps({
            "project_id": "demo", "phase": "monitor", "batch": 1, "completed_batches": 1, "max_batches": 3,
            "used": 2, "max_experiments": 9, "primary_metric": "f1", "primary_direction": "max",
            "baseline_metrics": {"f1": 0.35}, "best_metrics": {"f1": 0.42}, "delta_vs_baseline": {"f1": 0.07},
            "active_tasks": [{"task_id": "b1-t2", "status": "submitted", "title": "Tune C", "change": "C=0.05", "metrics": {}}],
            "batch_timeline": [{
                "batch": 1, "summary": "正则化显著提升验证集 F1", "explanation": "C=0.02 抑制过拟合",
                "next_directions": ["测试多尺度特征融合"],
                "tasks": [{"task_id": "b1-t1", "status": "succeeded", "title": "Tune C=0.02", "what_changed": "降低正则强度 C=0.02", "metrics": {"f1": 0.42}, "delta_vs_baseline": {"f1": 0.07}, "why_it_worked_or_failed": "小样本方差大幅下降", "next_step_implication": "固定 C=0.02 后叠加轻量特征"}],
            }],
            "updated_at": "2026-12-02 08:00:00",
        }, ensure_ascii=False), encoding="utf-8")
        live_st = _collect_live_status(ws)
        assert len(live_st["live_runs"]) == 1 and live_st["live_runs"][0]["delta_vs_baseline"]["f1"] == 0.07
        cockpit_html = render_review_board(ws).read_text(encoding="utf-8")
        assert "科研进展总览 & 实时实验驾驶舱" in cockpit_html
        assert "/api/live-status" in cockpit_html
        assert "主指标从 0.35 提升至 0.42" in cockpit_html
        assert "由前期实验结论推导而来" in cockpit_html
        assert "已自动淘汰的不相关候选论文" in cockpit_html
        assert "Information Fusion in the Immune System" in cockpit_html
        brief_md = mr.cmd_brief(ws)
        assert "主指标从 0.35 提升至 0.42" in brief_md and "dir_a" in brief_md

        # Verify LLM-driven workflow_router (zero keyword hacks) + per-paradigm overlap_build_and_execute + depends_on DAG!
        draft_cur["paradigms"][0]["workflow_tier"] = "targeted_tune"
        draft_cur["paradigms"][0]["workflow_tier_rationale"] = "Well-defined regularization sweep on proven backbone."
        draft_cur["paradigms"][0]["depends_on"] = ["upstream_p0"]
        (ws / "proposal_draft.json").write_text(json.dumps(draft_cur, ensure_ascii=False), encoding="utf-8")
        board_tier_html = render_review_board(ws).read_text(encoding="utf-8")
        assert "targeted_tune" in board_tier_html and "Agent 路由判定依据" in board_tier_html and "upstream_p0" in board_tier_html

        cfg_rt = mr.load_system_config(ws)
        (ws / "paradigm_queue.json").write_text(json.dumps({
            "paradigms": [
                {"id": "p_llm_full", "title": "Novel fusion cache architecture", "workflow_tier": "full_explore", "priority": 1},
                {"id": "p_llm_fast", "title": "Simple ablation check", "workflow_tier": "fast_verify", "priority": 2},
                {"id": "p_legacy_no_tier", "title": "Legacy fusion cache task", "priority": 3},
            ]
        }), encoding="utf-8")
        # Even though title has 'fusion' & 'cache', LLM-assigned `full_explore` is strictly respected (NO keyword hacks!)
        t1, tc1 = mr.route_paradigm_workflow_tier(ws, "p_llm_full", cfg_rt)
        assert t1 == "full_explore" and tc1.get("skip_curation_llm") is False
        t2, tc2 = mr.route_paradigm_workflow_tier(ws, "p_llm_fast", cfg_rt)
        assert t2 == "fast_verify" and tc2.get("skip_curation_llm") is True
        # Legacy task without `workflow_tier` safely falls back to `full_explore` (NOT blind fast_verify!)
        t3, _ = mr.route_paradigm_workflow_tier(ws, "p_legacy_no_tier", cfg_rt)
        assert t3 == "full_explore"
        # Explicit CLI override takes highest precedence
        t4, _ = mr.route_paradigm_workflow_tier(ws, "p_llm_full", cfg_rt, override="targeted_tune")
        assert t4 == "targeted_tune"

        # Verify per-paradigm overlap_build_and_execute & depends_on DAG (Wave 1 starts BEFORE p3 finishes building!)
        dag_ws = ws.parent / "ws_dag"
        dag_ws.mkdir(parents=True, exist_ok=True)
        (dag_ws / "approved_plan.json").write_text(json.dumps({
            "approved": True, "approved_paradigm_ids": ["p1", "p2", "p3"],
            "parallel_mode": "parallel_dual_gpu", "execution_backend_mode": "pure_agy",
        }), encoding="utf-8")
        (dag_ws / "paradigm_queue.json").write_text(json.dumps({
            "paradigms": [
                {"id": "p1", "title": "P1", "priority": 1, "depends_on": []},
                {"id": "p2", "title": "P2", "priority": 2, "depends_on": []},
                {"id": "p3", "title": "P3", "priority": 3, "depends_on": ["p1"]},
            ]
        }), encoding="utf-8")
        import threading as _th
        p3_release = _th.Event()
        events_log = []
        orig_probe, orig_build, orig_exec = mr.probe_hardware, mr.cmd_build, mr.cmd_execute
        try:
            mr.probe_hardware = lambda w=None: {"gpu_count": 2, "gpus": [{"index": 0}, {"index": 1}]}
            def _fake_build(w, pid, gp, skip_approval=False):
                events_log.append(f"build_start:{pid}")
                if pid == "p3":
                    # Block p3 build until p1 has ALREADY started executing! Proves Wave 1 does NOT block on p3!
                    assert p3_release.wait(timeout=5.0), "Wave 1 deadlocked waiting for p3 build!"
                repo = w / "paradigms" / pid
                (repo / ".git").mkdir(parents=True, exist_ok=True)
                (repo / "study_spec.json").write_text("{}", encoding="utf-8")
                events_log.append(f"build_done:{pid}")
                return repo
            def _fake_exec(w, pid, *, gpu_index=None, backend_mode=None, workflow_tier=None, skip_approval=False):
                events_log.append(f"exec_start:{pid}")
                if pid == "p1":
                    p3_release.set()
                events_log.append(f"exec_done:{pid}")
                return {"paradigm_id": pid, "verdict": "promising"}
            mr.cmd_build = _fake_build
            mr.cmd_execute = _fake_exec
            mr.cmd_auto(ws / "goal.json", dag_ws, max_paradigms=None)
        finally:
            mr.probe_hardware, mr.cmd_build, mr.cmd_execute = orig_probe, orig_build, orig_exec
        assert events_log.index("exec_start:p1") < events_log.index("build_done:p3"), events_log
        assert events_log.index("exec_done:p1") < events_log.index("exec_start:p3"), events_log
        assert cfg_rt["scheduling"]["max_paradigms"] == 0
        # Verify SurveyProposal schema accepts flexible 1..12 paradigm counts (no forced 4-direction padding/merging)
        p_field = mr.SurveyProposal.model_fields["paradigms"]
        meta_bounds = {type(m).__name__: m for m in p_field.metadata}
        assert meta_bounds["MinLen"].min_length == 1 and meta_bounds["MaxLen"].max_length == 12

        # Verify _compute_paradigm_verdict (self-reported falsified/refuted, interrupted review, baseline fallback)
        assert mr._compute_paradigm_verdict(
            {"phase": "done", "stop_reason": "budget_exhausted"},
            primary_metric="f1", direction="max", best_primary=0.90,
            best_metrics={"f1": 0.90, "falsified": 1}, baseline_metrics={"f1": 0.80},
            goal_baseline_val=0.80, frontier_vals=[0.80, 0.90],
        ) == "falsified"
        assert mr._compute_paradigm_verdict(
            {"phase": "done", "stop_reason": "budget_exhausted"},
            primary_metric="f1", direction="max", best_primary=0.90,
            best_metrics={"f1": 0.90, "refuted": True}, baseline_metrics={"f1": 0.80},
            goal_baseline_val=None, frontier_vals=[0.80, 0.90],
        ) == "falsified"
        assert mr._compute_paradigm_verdict(
            {"phase": "review", "stop_reason": "review_replay_timeout"},
            primary_metric="f1", direction="max", best_primary=0.85,
            best_metrics={"f1": 0.85}, baseline_metrics={"f1": 0.80},
            goal_baseline_val=0.80, frontier_vals=[0.80, 0.85],
        ) == "interrupted"
        # Missing goal.baseline_score: falls back to own baseline_metrics (no improvement -> falsified!)
        assert mr._compute_paradigm_verdict(
            {"phase": "done", "stop_reason": "budget_exhausted"},
            primary_metric="f1", direction="max", best_primary=0.80,
            best_metrics={"f1": 0.80}, baseline_metrics={"f1": 0.80},
            goal_baseline_val=None, frontier_vals=[0.80],
        ) == "falsified"
        assert mr._compute_paradigm_verdict(
            {"phase": "done", "stop_reason": "budget_exhausted"},
            primary_metric="f1", direction="max", best_primary=0.85,
            best_metrics={"f1": 0.85}, baseline_metrics={"f1": 0.80},
            goal_baseline_val=None, frontier_vals=[0.80, 0.85],
        ) == "promising"

        # Verify _snapshot_upstream_dependencies + review_board.py ⚠️上游未完成 & Gantt CPU overlap + cmd_brief warning
        prov_ws = ws.parent / "ws_prov"
        prov_ws.mkdir(parents=True, exist_ok=True)
        (prov_ws / "goal.json").write_text(json.dumps({
            "objective": "Test upstream provenance", "primary_metric": "f1", "metric_direction": "max"
        }), encoding="utf-8")
        (prov_ws / "paradigm_queue.json").write_text(json.dumps({
            "paradigms": [
                {"id": "p_done", "title": "Done Up", "priority": 1, "depends_on": []},
                {"id": "p_running", "title": "Running Up", "priority": 2, "depends_on": []},
                {"id": "p_down", "title": "Downstream Fusion", "priority": 3, "depends_on": ["p_done", "p_running"]},
            ]
        }), encoding="utf-8")
        (prov_ws / "paradigm_history.json").write_text(json.dumps([
            {"paradigm_id": "p_done", "phase": "complete", "verdict": "promising", "best_metrics": {"f1": 0.82}, "completed_at": "2026-01-01T00:00:00Z"},
        ]), encoding="utf-8")
        (prov_ws / "runs" / "p_running").mkdir(parents=True, exist_ok=True)
        (prov_ws / "runs" / "p_running" / "state.json").write_text(json.dumps({
            "phase": "monitor", "completed_batches": 2, "best_metrics": {"f1": 0.79}
        }), encoding="utf-8")
        deps_snap, up_incomplete = mr._snapshot_upstream_dependencies(prov_ws, "p_down")
        assert up_incomplete is True
        by_dep = {d["paradigm_id"]: d for d in deps_snap}
        assert by_dep["p_done"]["status_at_launch"] == "completed"
        assert by_dep["p_running"]["status_at_launch"] == "in_progress" and by_dep["p_running"]["completed_batches"] == 2
        # Add p_down to history with upstream_incomplete=True and verify review_board + cmd_brief
        hist_prov = json.loads((prov_ws / "paradigm_history.json").read_text(encoding="utf-8"))
        hist_prov.append({
            "paradigm_id": "p_down", "phase": "complete", "verdict": "promising", "best_metrics": {"f1": 0.83},
            "upstream_incomplete": True, "upstream_dependencies_snapshot": deps_snap,
        })
        (prov_ws / "paradigm_history.json").write_text(json.dumps(hist_prov), encoding="utf-8")
        import review_board as _rb
        board_path = _rb.render_review_board(prov_ws)
        board_html = board_path.read_text(encoding="utf-8")
        assert "上游未完成" in board_html
        assert "canOverlapCpu" in board_html and "depEarliest" in board_html
        brief_md = mr.cmd_brief(prov_ws)
        assert "启动时上游未完成" in brief_md

        print("ALL_UPGRADED_WORKFLOW_TESTS_PASSED")


if __name__ == "__main__":
    test_workflow_with_gantt_and_sop()
