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
    "track1", "track2", "track3", "phase1", "phase2", "phase3", "phase4", "sota",
    "separate", "strict", "strictly", "verified", "disk", "fold", "folds", "loso",
}

_INTERNAL_SLUG_RE = re.compile(r"^(?:track\d+|phase\d+|p\d+|d\d+|v\d+|dir\d+|run\d+)$", re.IGNORECASE)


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


def extract_seed_references(goal: dict[str, Any]) -> list[str]:
    """Extract user-specified DOIs and arXiv IDs from `goal.json` for OpenAlex citation snowballing."""
    blob_parts: list[str] = []
    for key in ("seed_papers", "reference_paper", "high_level_goal", "research_objective", "objective"):
        val = goal.get(key)
        if val:
            blob_parts.append(json.dumps(val, ensure_ascii=False) if isinstance(val, (dict, list)) else str(val))
    blob = "\n".join(blob_parts)
    refs: list[str] = []
    seen: set[str] = set()
    for m in re.finditer(r"10\.\d{4,9}/[^\s\"'<>)\]]+", blob):
        doi = m.group(0).rstrip(".,);]")
        if doi.casefold() not in seen:
            seen.add(doi.casefold())
            refs.append(doi)
    for m in re.finditer(r"(?:arXiv\s*:\s*|arxiv\.org/(?:abs|pdf)/)?\b(\d{4}\.\d{4,5})(?:v\d+)?\b", blob, re.IGNORECASE):
        aid = m.group(1)
        key = f"arxiv:{aid}"
        if key not in seen:
            seen.add(key)
            refs.append(f"arXiv:{aid}")
    return refs[:6]


def derive_literature_queries(goal: dict[str, Any], max_queries: int = 5) -> list[str]:
    """Extract focused academic search queries from `goal.json` (fallback when LLM query planning is offline/unavailable)."""
    explicit = goal.get("literature_queries")
    if isinstance(explicit, list):
        cleaned = [str(q).strip() for q in explicit if str(q).strip()]
        if cleaned:
            return cleaned[:max_queries]

    queries: list[str] = []
    title = str(goal.get("project_title") or goal.get("title") or "").strip()
    objective = str(
        goal.get("research_objective")
        or goal.get("high_level_goal")
        or goal.get("objective")
        or ""
    ).strip()
    project_key = str(goal.get("project_key") or "").replace("_", " ").replace("-", " ").strip()

    for source in (title, objective):
        tokens = [
            w for w in re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", source)
            if w.casefold() not in _STOPWORDS and not _INTERNAL_SLUG_RE.match(w)
        ]
        seen: set[str] = set()
        uniq: list[str] = []
        for tok in tokens:
            low = tok.casefold()
            if low not in seen:
                seen.add(low)
                uniq.append(tok)
        if len(uniq) >= 3:
            q = " ".join(uniq[:6])
            if q.casefold() not in {x.casefold() for x in queries}:
                queries.append(q)
        if len(uniq) >= 9 and len(queries) < max_queries:
            q2 = " ".join(uniq[4:10])
            if q2.casefold() not in {x.casefold() for x in queries}:
                queries.append(q2)
        if len(uniq) >= 15 and len(queries) < max_queries:
            q3 = " ".join(uniq[9:15])
            if q3.casefold() not in {x.casefold() for x in queries}:
                queries.append(q3)

    if not queries and project_key:
        clean_pk = " ".join(
            w for w in project_key.split()
            if w.casefold() not in _STOPWORDS and not _INTERNAL_SLUG_RE.match(w)
        )
        if clean_pk:
            queries.append(clean_pk[:80])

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
    max_papers: int = 14,
    per_query: int = 8,
    max_candidates: int = 32,
    min_relevant: int = 6,
    min_relevance_score: int = 7,
    timeout_seconds: int = 90,
    query_planner_fn: Callable[..., list[str]] | None = None,
    screener_fn: Callable[[dict[str, Any], list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Run bounded multi-perspective live retrieval + OpenAlex seed snowballing + LLM Relevance Screening Gate."""
    explicit = goal.get("literature_queries")
    has_explicit = isinstance(explicit, list) and any(str(q).strip() for q in explicit)
    queries = derive_literature_queries(goal, max_queries=5)
    seed_refs = extract_seed_references(goal)

    def _call_planner(feedback: str | None = None) -> list[str]:
        if query_planner_fn is None:
            return []
        try:
            try:
                planned = query_planner_fn(goal, feedback)
            except TypeError:
                planned = query_planner_fn(goal)
            return [str(q).strip() for q in (planned or []) if str(q).strip()][:5]
        except Exception:
            return []

    if not offline and os.environ.get("META_SURVEY_OFFLINE") != "1" and not has_explicit and query_planner_fn is not None:
        planned = _call_planner(None)
        if planned:
            queries = planned

    out_path = workspace / "live_literature.json"
    base_result: dict[str, Any] = {
        "provider": "OpenAlex/pyalex + EvoSkills/fetch_paper",
        "collected_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "queries": queries,
        "seed_refs": seed_refs,
        "status": "offline_skipped",
        "unique_hits": 0,
        "screened_count": 0,
        "retrieved_count": 0,
        "rejected_count": 0,
        "refinement_rounds": 0,
        "papers": [],
        "rejected_papers": [],
        "errors": [],
    }

    if offline or os.environ.get("META_SURVEY_OFFLINE") == "1":
        _atomic_json(out_path, base_result)
        return base_result

    if not queries and not seed_refs:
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

    def _apply_screening(candidates: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if not candidates:
            return [], []
        if screener_fn is None:
            return candidates, []
        decisions_raw = screener_fn(goal, candidates) or []
        by_cid = {str(d.get("candidate_id") or ""): d for d in decisions_raw if isinstance(d, dict)}
        kept_list: list[dict[str, Any]] = []
        rej_list: list[dict[str, Any]] = []
        for cand in candidates:
            dec = by_cid.get(cand["candidate_id"])
            if dec is None:
                # Unscored candidate defaults to rejected under strict screening
                rej_list.append({
                    **cand,
                    "relevance_score": 0,
                    "subtopic": "",
                    "screening_reason": "Omitted by relevance screener",
                })
                continue
            score = int(dec.get("relevance_score", 0))
            keep_flag = bool(dec.get("keep", score >= min_relevance_score)) and score >= min_relevance_score
            annotated = {
                **cand,
                "relevance_score": max(0, min(10, score)),
                "subtopic": str(dec.get("subtopic") or "").strip(),
                "screening_reason": str(dec.get("reason") or "").strip(),
            }
            if keep_flag:
                kept_list.append(annotated)
            else:
                rej_list.append(annotated)
        kept_list.sort(key=lambda x: (x.get("relevance_score", 0), x.get("citations", 0)), reverse=True)
        return kept_list, rej_list

    def _run_search() -> dict[str, Any]:
        evidence = Evidence(cache_root)
        radar = LiteratureRadar(cache_root, evidence)

        use_wide_screening = hasattr(radar, "search_candidates") and hasattr(radar, "materialize_candidates")
        if not use_wide_screening:
            summary = radar.search(queries, max_papers=max_papers)
            cards = radar.cards(summary["source_ids"])
            papers = _cards_to_dicts(cards)
            return {
                "unique_hits": int(summary.get("unique_hits", 0)),
                "screened_count": len(papers),
                "refinement_rounds": 0,
                "queries": queries,
                "papers": papers,
                "rejected_papers": [],
                "search_errors": [],
            }

        round1 = radar.search_candidates(
            queries,
            per_query=per_query,
            max_candidates=max_candidates,
            seed_refs=seed_refs or None,
        )
        all_searches = list(round1.get("searches") or [])
        all_candidates = list(round1.get("candidates") or [])
        seen_ids = {c["identity"] for c in all_candidates}
        kept, rejected = _apply_screening(all_candidates)
        used_queries = list(queries)
        refinement_rounds = 0

        # Adaptive Round-2 query refinement if Round-1 yielded too few high-relevance papers
        if screener_fn is not None and len(kept) < min_relevant and query_planner_fn is not None:
            rej_sample = "; ".join(f"{r['title'][:70]} ({r.get('screening_reason', '')[:60]})" for r in rejected[:6])
            fb = (
                f"Round-1 queries {used_queries} yielded only {len(kept)} relevant papers (need >= {min_relevant}). "
                f"Rejected irrelevant hits included: {rej_sample}. "
                "Generate 3 sharper, domain-exact English academic queries avoiding ambiguous single words."
            )
            q2 = [q for q in _call_planner(fb) if q.casefold() not in {x.casefold() for x in used_queries}]
            if q2:
                refinement_rounds = 1
                used_queries.extend(q2)
                round2 = radar.search_candidates(q2, per_query=per_query, max_candidates=max_candidates)
                all_searches.extend(round2.get("searches") or [])
                new_cands = [c for c in (round2.get("candidates") or []) if c["identity"] not in seen_ids]
                for c in new_cands:
                    seen_ids.add(c["identity"])
                kept2, rej2 = _apply_screening(new_cands)
                kept.extend(kept2)
                rejected.extend(rej2)
                kept.sort(key=lambda x: (x.get("relevance_score", 0), x.get("citations", 0)), reverse=True)

        selected_kept = kept[:max_papers]
        cards = radar.materialize_candidates(selected_kept, fetch_fulltext_limit=min(8, max_papers))
        meta_by_identity = {c["identity"]: c for c in selected_kept}
        papers = _cards_to_dicts(cards, screening_meta_by_identity=meta_by_identity)
        rejected_compact = [
            {
                "title": r.get("title", ""),
                "year": r.get("year"),
                "venue": r.get("venue", ""),
                "citations": int(r.get("citations") or 0),
                "url": _safe_https_url(r.get("url") or r.get("doi") or ""),
                "relevance_score": int(r.get("relevance_score") or 0),
                "reason": r.get("screening_reason", ""),
            }
            for r in rejected
        ]
        search_errors = [
            err
            for s in all_searches
            for err in (evidence.get(s["evidence"])["content"].get("errors") or [])
        ]
        return {
            "unique_hits": len(seen_ids),
            "screened_count": len(all_candidates) + (len(seen_ids) - len(all_candidates)),
            "refinement_rounds": refinement_rounds,
            "queries": used_queries,
            "papers": papers,
            "rejected_papers": rejected_compact,
            "search_errors": search_errors,
        }

    pool = ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(_run_search)
    try:
        res = fut.result(timeout=max(5, int(timeout_seconds)))
        papers = res["papers"]
        rejected_papers = res.get("rejected_papers", [])
        base_result["queries"] = res.get("queries", queries)
        base_result["unique_hits"] = res["unique_hits"]
        base_result["screened_count"] = res.get("screened_count", len(papers) + len(rejected_papers))
        base_result["retrieved_count"] = len(papers)
        base_result["rejected_count"] = len(rejected_papers)
        base_result["refinement_rounds"] = res.get("refinement_rounds", 0)
        base_result["papers"] = papers
        base_result["rejected_papers"] = rejected_papers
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


def _cards_to_dicts(
    cards: list[dict[str, Any]],
    *,
    screening_meta_by_identity: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    papers: list[dict[str, Any]] = []
    meta_map = screening_meta_by_identity or {}
    for card in cards:
        if card.get("retracted"):
            continue
        url = _safe_https_url(card.get("url") or card.get("doi") or "")
        doi = _safe_https_url(card.get("doi") or "")
        ident = str(card.get("identity") or "").strip().casefold()
        smeta = meta_map.get(ident, {})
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
            "relevance_score": int(smeta.get("relevance_score", -1)),
            "subtopic": str(smeta.get("subtopic") or ""),
            "screening_reason": str(smeta.get("screening_reason") or ""),
        })
    return papers


def format_live_literature_for_prompt(live_lit: dict[str, Any]) -> dict[str, Any]:
    """Create a compact prompt-safe payload of screened, verified live papers."""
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
            "relevance_score": p.get("relevance_score", -1),
            "subtopic": p.get("subtopic", ""),
            "screening_reason": p.get("screening_reason", ""),
            "abstract": (p.get("abstract") or "")[:650],
            "body_excerpt": (p.get("body_excerpt") or "")[:700],
        })
    return {
        "status": live_lit.get("status", "offline_skipped"),
        "provider": live_lit.get("provider", ""),
        "queries": live_lit.get("queries", []),
        "seed_refs": live_lit.get("seed_refs", []),
        "unique_hits": live_lit.get("unique_hits", 0),
        "screened_count": live_lit.get("screened_count", 0),
        "retrieved_count": live_lit.get("retrieved_count", 0),
        "rejected_count": live_lit.get("rejected_count", 0),
        "papers": compact_papers,
    }


def verify_survey_literature(
    literature_refs: list[dict[str, Any]],
    live_lit: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Code-enforced verification of LLM-emitted literature references against screened OpenAlex/arXiv results.

    - Rejects any paper that was explicitly filtered out in `rejected_papers` so irrelevant noise NEVER leaks back in.
    - Matches surviving real papers by `source_id`, canonical DOI/URL, or >=65% title token overlap.
    - Unmatched papers are labeled `verified_by_live_search=False`, `access_level="model_prior"`, `citations=-1`,
      with unverified URLs stripped.
    """
    papers = (live_lit or {}).get("papers") or []
    rejected_titles = {_norm_text(str(r.get("title") or "")) for r in ((live_lit or {}).get("rejected_papers") or []) if r.get("title")}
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
        ref_norm = _norm_text(str(item.get("paper_title") or ""))
        if ref_norm and ref_norm in rejected_titles:
            # Hard block: never allow a screened-out irrelevant paper back into the survey!
            continue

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
            if int(matched.get("relevance_score", -1)) >= 0:
                item["relevance_score"] = int(matched["relevance_score"])
            if matched.get("subtopic") and not item.get("subtopic"):
                item["subtopic"] = str(matched["subtopic"])
        else:
            item["verified_by_live_search"] = False
            item["doi_or_url"] = ""
            item["citations"] = -1
            item["access_level"] = "model_prior"
            item["source_id"] = ""

        verified_list.append(item)
    return verified_list


def sanitize_paradigm_references(
    paradigms: list[dict[str, Any]],
    live_lit: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Strip any citation in ParadigmProposal.paper_references that points to a screened-out irrelevant paper."""
    rejected_norms = [
        (_norm_text(str(r.get("title") or "")), _title_tokens(str(r.get("title") or "")))
        for r in ((live_lit or {}).get("rejected_papers") or [])
        if r.get("title")
    ]
    if not rejected_norms:
        return paradigms
    cleaned: list[dict[str, Any]] = []
    for p in paradigms:
        item = dict(p)
        refs = list(item.get("paper_references") or [])
        kept_refs: list[str] = []
        for r in refs:
            rn = _norm_text(str(r))
            rt = _title_tokens(str(r))
            is_rej = False
            for rej_n, rej_t in rejected_norms:
                if rej_n and rn and (rej_n in rn or rn in rej_n):
                    is_rej = True
                    break
                if rej_t and rt and len(rej_t & rt) >= 3 and (len(rej_t & rt) / max(1, min(len(rej_t), len(rt)))) >= 0.65:
                    is_rej = True
                    break
            if not is_rej:
                kept_refs.append(r)
        if kept_refs:
            item["paper_references"] = kept_refs
        cleaned.append(item)
    return cleaned
