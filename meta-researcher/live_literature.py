#!/usr/bin/env python3
"""Tier-2 Live Literature Retrieval & Anti-Hallucination Provenance Verifier.

Reuses Tier-1's `LiteratureRadar` (OpenAlex via PyAlex + EvoSkills `fetch_paper.py` +
retraction filtering + DOI deduplication + SHA256 Evidence store) with a bounded wall-clock
timeout and graceful offline fallback so `meta_research.py survey` never blocks when offline.
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse


_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "into", "over", "under",
    "using", "based", "via", "towards", "toward", "study", "project", "research",
    "method", "methods", "approach", "approaches", "replace", "your", "topic",
    "describe", "high", "level", "scientific", "goal", "baseline", "score", "target",
    "metric", "evaluation", "benchmark", "here", "model", "models", "data", "dataset",
}


def _atomic_json(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _norm_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").casefold()))


def _title_tokens(title: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", (title or "").casefold()) if w not in _STOPWORDS}


def _safe_https_url(url: str) -> str:
    raw = (url or "").strip()
    if not raw:
        return ""
    if raw.startswith("10."):
        raw = "https://doi.org/" + raw
    parsed = urlparse(raw)
    if parsed.scheme == "https" and parsed.netloc:
        return raw
    return ""


def derive_literature_queries(goal: dict[str, Any], max_queries: int = 3) -> list[str]:
    """Extract 1-3 focused academic search queries from `goal.json`."""
    explicit = goal.get("literature_queries")
    if isinstance(explicit, list):
        cleaned = [str(q).strip() for q in explicit if str(q).strip()]
        if cleaned:
            return cleaned[:max_queries]

    queries: list[str] = []
    title = str(goal.get("project_title") or goal.get("title") or "").strip()
    objective = str(goal.get("research_objective") or goal.get("objective") or "").strip()
    project_key = str(goal.get("project_key") or "").replace("_", " ").replace("-", " ").strip()

    for source in (title, objective):
        tokens = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", source) if w.casefold() not in _STOPWORDS]
        # Deduplicate while preserving order
        seen: set[str] = set()
        uniq: list[str] = []
        for tok in tokens:
            low = tok.casefold()
            if low not in seen:
                seen.add(low)
                uniq.append(tok)
        if len(uniq) >= 3:
            q = " ".join(uniq[:8])
            if q.casefold() not in {x.casefold() for x in queries}:
                queries.append(q)
        if len(uniq) >= 10 and len(queries) < max_queries:
            q2 = " ".join(uniq[4:12])
            if q2.casefold() not in {x.casefold() for x in queries}:
                queries.append(q2)

    if not queries and project_key:
        queries.append(project_key[:80])

    return queries[:max_queries]


def _import_literature_radar():
    """Import Tier-1 `LiteratureRadar` and `Evidence`, adding sibling `loop-research-agy/src` if needed."""
    try:
        from loop_research.literature import LiteratureRadar
        from loop_research.storage import Evidence
        return LiteratureRadar, Evidence
    except ImportError:
        sibling_src = Path(__file__).resolve().parent.parent / "loop-research-agy" / "src"
        if sibling_src.is_dir() and str(sibling_src) not in sys.path:
            sys.path.insert(0, str(sibling_src))
        from loop_research.literature import LiteratureRadar
        from loop_research.storage import Evidence
        return LiteratureRadar, Evidence


def needs_llm_query_translation(goal: dict[str, Any], derived_queries: list[str]) -> bool:
    """Return True if `goal` has no explicit `literature_queries` and regex extraction yielded weak/no English terms."""
    explicit = goal.get("literature_queries")
    if isinstance(explicit, list) and any(str(q).strip() for q in explicit):
        return False
    if not derived_queries:
        return True
    eng_tokens = [w for q in derived_queries for w in re.findall(r"[A-Za-z]{3,}", q) if w.casefold() not in _STOPWORDS]
    return len(eng_tokens) < 3


def collect_live_literature(
    goal: dict[str, Any],
    workspace: Path,
    *,
    offline: bool = False,
    max_papers: int = 8,
    timeout_seconds: int = 45,
    query_planner_fn: Callable[[dict[str, Any]], list[str]] | None = None,
) -> dict[str, Any]:
    """Run bounded live OpenAlex + EvoSkills paper retrieval with graceful offline degradation."""
    queries = derive_literature_queries(goal, max_queries=3)
    if not offline and os.environ.get("META_SURVEY_OFFLINE") != "1" and query_planner_fn is not None:
        if needs_llm_query_translation(goal, queries):
            try:
                planned = [str(q).strip() for q in (query_planner_fn(goal) or []) if str(q).strip()]
                if planned:
                    queries = planned[:3]
            except Exception:
                pass
    out_path = workspace / "live_literature.json"
    base_result: dict[str, Any] = {
        "provider": "OpenAlex/pyalex + EvoSkills/fetch_paper",
        "collected_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "queries": queries,
        "status": "offline_skipped",
        "unique_hits": 0,
        "retrieved_count": 0,
        "papers": [],
        "errors": [],
    }

    if offline or os.environ.get("META_SURVEY_OFFLINE") == "1":
        _atomic_json(out_path, base_result)
        return base_result

    if not queries:
        base_result["status"] = "skipped_no_queries"
        _atomic_json(out_path, base_result)
        return base_result

    try:
        LiteratureRadar, Evidence = _import_literature_radar()
    except Exception as exc:
        base_result["status"] = "fallback_import_error"
        base_result["errors"].append(f"loop_research import failed: {exc}")
        _atomic_json(out_path, base_result)
        return base_result

    cache_root = workspace / "literature_cache"
    cache_root.mkdir(parents=True, exist_ok=True)

    def _run_search() -> dict[str, Any]:
        evidence = Evidence(cache_root)
        radar = LiteratureRadar(cache_root, evidence)
        summary = radar.search(queries, max_papers=max_papers)
        cards = radar.cards(summary["source_ids"])
        papers: list[dict[str, Any]] = []
        for card in cards:
            if card.get("retracted"):
                continue
            url = _safe_https_url(card.get("url") or card.get("doi") or "")
            doi = _safe_https_url(card.get("doi") or "")
            papers.append({
                "source_id": str(card.get("source_id") or ""),
                "title": str(card.get("title") or "").strip(),
                "year": card.get("year"),
                "venue": str(card.get("venue") or "").strip(),
                "citations": int(card.get("citations") or 0),
                "doi": doi,
                "url": url or doi,
                "access": str(card.get("access") or "metadata_only"),
                "abstract": str(card.get("abstract") or "")[:900],
                "body_excerpt": str(card.get("body_excerpt") or "")[:1200],
            })
        return {
            "unique_hits": int(summary.get("unique_hits", 0)),
            "papers": papers,
            "search_errors": [
                err
                for s in summary.get("searches", [])
                for err in (evidence.get(s["evidence"])["content"].get("errors") or [])
            ],
        }

    pool = ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(_run_search)
    try:
        res = fut.result(timeout=max(5, int(timeout_seconds)))
        papers = res["papers"]
        base_result["unique_hits"] = res["unique_hits"]
        base_result["retrieved_count"] = len(papers)
        base_result["papers"] = papers
        base_result["errors"] = res.get("search_errors", [])
        base_result["status"] = "live_ok" if papers else "fallback_no_results"
    except FuturesTimeoutError:
        base_result["status"] = "fallback_timeout"
        base_result["errors"].append(f"Live literature search exceeded {timeout_seconds}s timeout; degraded cleanly.")
    except Exception as exc:
        base_result["status"] = "fallback_error"
        base_result["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    _atomic_json(out_path, base_result)
    return base_result


def format_live_literature_for_prompt(live_lit: dict[str, Any]) -> dict[str, Any]:
    """Create a compact prompt-safe payload of verified live papers."""
    compact_papers = []
    for p in live_lit.get("papers", []):
        compact_papers.append({
            "source_id": p.get("source_id", ""),
            "title": p.get("title", ""),
            "year": p.get("year"),
            "venue": p.get("venue", ""),
            "citations": p.get("citations", 0),
            "doi_or_url": p.get("url") or p.get("doi") or "",
            "access_level": p.get("access", "metadata_only"),
            "abstract": (p.get("abstract") or "")[:650],
            "body_excerpt": (p.get("body_excerpt") or "")[:700],
        })
    return {
        "status": live_lit.get("status", "offline_skipped"),
        "provider": live_lit.get("provider", ""),
        "queries": live_lit.get("queries", []),
        "unique_hits": live_lit.get("unique_hits", 0),
        "retrieved_count": live_lit.get("retrieved_count", 0),
        "papers": compact_papers,
    }


def verify_survey_literature(
    literature_refs: list[dict[str, Any]],
    live_lit: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Code-enforced verification of LLM-emitted literature references against live OpenAlex results.

    - Matches against real retrieved papers by `source_id`, canonical DOI/URL, or >=60% title token overlap.
    - Matched papers receive canonical OpenAlex URL, citation count, access level, and `verified_by_live_search=True`.
    - Unmatched papers are honestly labeled `verified_by_live_search=False`, `access_level="model_prior"`,
      `citations=-1`, and have any unverified LLM-invented URL stripped so broken/hallucinated links never render.
    """
    papers = (live_lit or {}).get("papers") or []
    by_source_id: dict[str, dict[str, Any]] = {}
    by_url: dict[str, dict[str, Any]] = {}
    indexed_papers: list[tuple[set[str], str, dict[str, Any]]] = []

    for p in papers:
        sid = str(p.get("source_id") or "").strip()
        if sid:
            by_source_id[sid] = p
        for u_field in ("url", "doi"):
            u = _safe_https_url(str(p.get(u_field) or "")).casefold().rstrip("/")
            if u:
                by_url[u] = p
        toks = _title_tokens(str(p.get("title") or ""))
        norm_t = _norm_text(str(p.get("title") or ""))
        if toks:
            indexed_papers.append((toks, norm_t, p))

    verified_list: list[dict[str, Any]] = []
    for ref in literature_refs:
        item = dict(ref)
        matched: dict[str, Any] | None = None

        sid = str(item.get("source_id") or "").strip()
        if sid and sid in by_source_id:
            matched = by_source_id[sid]

        if matched is None:
            cand_url = _safe_https_url(str(item.get("doi_or_url") or "")).casefold().rstrip("/")
            if cand_url and cand_url in by_url:
                matched = by_url[cand_url]

        if matched is None and indexed_papers:
            ref_title = str(item.get("paper_title") or "")
            ref_toks = _title_tokens(ref_title)
            ref_norm = _norm_text(ref_title)
            best_score = 0.0
            for p_toks, p_norm, p in indexed_papers:
                if ref_norm and p_norm and (ref_norm in p_norm or p_norm in ref_norm):
                    matched = p
                    break
                if not ref_toks or not p_toks:
                    continue
                inter = len(ref_toks & p_toks)
                overlap = inter / max(1, min(len(ref_toks), len(p_toks)))
                jaccard = inter / max(1, len(ref_toks | p_toks))
                score = 0.5 * overlap + 0.5 * jaccard
                if inter >= 3 and overlap >= 0.65 and score > best_score:
                    best_score = score
                    matched = p

        if matched is not None:
            canon_url = _safe_https_url(str(matched.get("url") or matched.get("doi") or ""))
            access = str(matched.get("access") or "metadata_only")
            if access not in {"body_excerpt", "abstract_page", "metadata_only"}:
                access = "metadata_only"
            item["verified_by_live_search"] = True
            item["doi_or_url"] = canon_url
            item["citations"] = max(0, int(matched.get("citations") or 0))
            item["access_level"] = access
            item["source_id"] = str(matched.get("source_id") or "")
        else:
            item["verified_by_live_search"] = False
            item["doi_or_url"] = ""
            item["citations"] = -1
            item["access_level"] = "model_prior"
            item["source_id"] = ""

        verified_list.append(item)
    return verified_list
