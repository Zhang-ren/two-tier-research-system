"""Run OpenAlex (`pyalex`) with optional free OPENALEX_API_KEY and automatic free arXiv fallback."""
from __future__ import annotations

import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from urllib.parse import quote_plus

import httpx
import pyalex
from pyalex import Works


_ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}


def _configure_pyalex() -> None:
    api_key = (os.environ.get("OPENALEX_API_KEY") or "").strip()
    email = (os.environ.get("OPENALEX_EMAIL") or "").strip()
    if api_key:
        pyalex.config.api_key = api_key
    if email:
        pyalex.config.email = email


def _search_openalex(query: str, limit: int) -> list[dict]:
    _configure_pyalex()
    works = Works().search(query).filter(is_retracted=False).get(per_page=max(1, min(50, int(limit))))
    records = []
    for work in works:
        record = dict(work)
        record["abstract_text"] = work["abstract"] if work.get("abstract_inverted_index") else ""
        records.append(record)
    return records


def _snowball_openalex(seed_refs: list[str], limit: int) -> list[dict]:
    """Use existing PyAlex/OpenAlex to fetch citing & referenced papers from user/top seed DOIs or arXiv IDs."""
    _configure_pyalex()
    records: list[dict] = []
    seen_ids: set[str] = set()
    per_seed = max(2, min(10, int(limit)))

    def _append_work(work: dict) -> None:
        wid = str(work.get("id") or work.get("doi") or "").strip().casefold()
        if not wid or wid in seen_ids or work.get("is_retracted"):
            return
        seen_ids.add(wid)
        rec = dict(work)
        rec["abstract_text"] = work["abstract"] if work.get("abstract_inverted_index") else ""
        records.append(rec)

    for raw_ref in seed_refs[:4]:
        ref = str(raw_ref or "").strip()
        if not ref:
            continue
        seed_work = None
        try:
            # Resolve DOI or arXiv ID to OpenAlex work
            m_arxiv = re.search(r"(\d{4}\.\d{4,5})(?:v\d+)?", ref)
            m_doi = re.search(r"(10\.\d{4,9}/[^\s\"'<>]+)", ref)
            if m_doi:
                doi_url = "https://doi.org/" + m_doi.group(1).rstrip(".,);]")
                hits = Works().filter(doi=doi_url).get(per_page=1)
                seed_work = hits[0] if hits else None
            elif m_arxiv:
                arxiv_doi = f"https://doi.org/10.48550/arXiv.{m_arxiv.group(1)}"
                hits = Works().filter(doi=arxiv_doi).get(per_page=1)
                seed_work = hits[0] if hits else None
            else:
                hits = Works().search(ref).filter(is_retracted=False).get(per_page=1)
                seed_work = hits[0] if hits else None
        except Exception:
            seed_work = None
        if not seed_work:
            continue
        _append_work(seed_work)
        oa_id = str(seed_work.get("id") or "").rsplit("/", 1)[-1]
        if not oa_id:
            continue
        # Forward snowballing: top cited works citing this seed
        try:
            citing = Works().filter(cites=oa_id, is_retracted=False).sort(cited_by_count="desc").get(per_page=per_seed)
            for w in citing:
                _append_work(w)
        except Exception:
            pass
        # Backward snowballing: top cited references of this seed
        try:
            ref_ids = [str(x).rsplit("/", 1)[-1] for x in (seed_work.get("referenced_works") or [])[:15] if x]
            if ref_ids:
                cited = Works().filter(openalex="|".join(ref_ids), is_retracted=False).sort(cited_by_count="desc").get(per_page=per_seed)
                for w in cited:
                    _append_work(w)
        except Exception:
            pass
        if len(records) >= limit * 2:
            break
    return records[: max(limit, 1)]


def _parse_arxiv_atom(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    records: list[dict] = []
    for entry in root.findall("atom:entry", _ATOM_NS):
        raw_id = (entry.findtext("atom:id", default="", namespaces=_ATOM_NS) or "").strip()
        if not raw_id:
            continue
        abs_url = raw_id.replace("http://", "https://")
        arxiv_id = abs_url.rsplit("/", 1)[-1]
        base_id = re.sub(r"v\d+$", "", arxiv_id)
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
        for link in entry.findall("atom:link", _ATOM_NS):
            if link.attrib.get("title") == "pdf" and link.attrib.get("href"):
                pdf_url = link.attrib["href"].replace("http://", "https://")
                break
        title = " ".join((entry.findtext("atom:title", default="", namespaces=_ATOM_NS) or "").split())
        summary = " ".join((entry.findtext("atom:summary", default="", namespaces=_ATOM_NS) or "").split())
        published = (entry.findtext("atom:published", default="", namespaces=_ATOM_NS) or "").strip()
        year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
        authors = [
            {"author": {"display_name": (a.findtext("atom:name", default="", namespaces=_ATOM_NS) or "").strip()}}
            for a in entry.findall("atom:author", _ATOM_NS)
        ]
        doi_elem = entry.findtext("arxiv:doi", default="", namespaces=_ATOM_NS)
        doi_url = f"https://doi.org/{doi_elem.strip()}" if doi_elem and doi_elem.strip() else f"https://doi.org/10.48550/arXiv.{base_id}"
        oa_loc = {
            "pdf_url": pdf_url,
            "landing_page_url": abs_url,
            "is_oa": True,
            "source": {"display_name": "arXiv"},
        }
        records.append({
            "id": abs_url,
            "doi": doi_url,
            "title": title,
            "publication_year": year,
            "type": "preprint",
            "is_retracted": False,
            "cited_by_count": 0,
            "authorships": authors,
            "abstract_text": summary,
            "best_oa_location": oa_loc,
            "primary_location": oa_loc,
            "locations": [oa_loc],
        })
    return records


_ARXIV_STOP = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "into", "over", "under",
    "using", "based", "via", "towards", "toward", "method", "methods", "approach",
    "model", "models", "data", "dataset", "study", "analysis",
})


def _build_arxiv_search_query(query: str, max_terms: int = 5) -> str:
    """Build an AND-constrained ti:/abs: arXiv query so single generic words (e.g. 'fusion') never pull unrelated fields."""
    raw_tokens = [
        t for t in re.findall(r"[A-Za-z][A-Za-z0-9-]{1,}", query or "")
        if t.casefold() not in _ARXIV_STOP
    ]
    seen: set[str] = set()
    terms: list[str] = []
    for tok in raw_tokens:
        low = tok.casefold()
        if low not in seen:
            seen.add(low)
            terms.append(tok)
    if not terms:
        return f"all:{quote_plus(query)}"
    selected = terms[:max_terms]
    clauses = [f"(ti:{quote_plus(t)}+OR+abs:{quote_plus(t)})" for t in selected]
    return "+AND+".join(clauses)


def _search_arxiv(query: str, limit: int) -> list[dict]:
    max_res = max(1, min(30, int(limit)))
    headers = {"User-Agent": "two-tier-research-system/1.0"}
    with httpx.Client(timeout=20.0, follow_redirects=True, headers=headers) as client:
        for term_cap in (5, 3):
            sq = _build_arxiv_search_query(query, max_terms=term_cap)
            url = (
                "https://export.arxiv.org/api/query?"
                f"search_query={sq}&start=0&max_results={max_res}"
                "&sortBy=relevance&sortOrder=descending"
            )
            resp = client.get(url)
            resp.raise_for_status()
            parsed = _parse_arxiv_atom(resp.text)
            if parsed:
                return parsed
    return []


def main():
    request = json.loads(sys.stdin.read())
    mode = str(request.get("mode") or "search")
    limit = int(request.get("limit", 4))
    provider = "OpenAlex/pyalex"
    openalex_error = ""
    records: list[dict] = []

    if mode == "snowball":
        seed_refs = list(request.get("seed_refs") or [])
        if seed_refs and os.environ.get("LOOP_LITERATURE_FORCE_ARXIV") != "1":
            try:
                records = _snowball_openalex(seed_refs, limit)
                provider = "OpenAlex/pyalex (seed-snowball)"
            except Exception as exc:
                openalex_error = f"{type(exc).__name__}: {exc}"
        payload = {"provider": provider, "records": records}
        if openalex_error:
            payload["openalex_fallback_reason"] = openalex_error
        sys.stdout.write(json.dumps(payload, allow_nan=False))
        return

    query = request["query"]
    if os.environ.get("LOOP_LITERATURE_FORCE_ARXIV") != "1":
        try:
            records = _search_openalex(query, limit)
        except Exception as exc:
            openalex_error = f"{type(exc).__name__}: {exc}"

    if not records:
        try:
            records = _search_arxiv(query, limit)
            provider = "arXiv/Atom (OpenAlex fallback)" if openalex_error else "arXiv/Atom"
        except Exception as arxiv_exc:
            hint = (
                "Hint: OpenAlex's anonymous IP quota is ~100 credits/day (shared across NAT/campus/VPN IPs). "
                "Register a FREE account (no credit card) at https://openalex.org (Settings -> API key) for "
                "$1/day (~100,000 free credits/day) and set `export OPENALEX_API_KEY=...`."
            )
            sys.stderr.write(f"OpenAlex failed ({openalex_error or '0 hits'}); arXiv fallback failed ({arxiv_exc}). {hint}\n")
            sys.exit(1)

    payload = {"provider": provider, "records": records}
    if openalex_error:
        payload["openalex_fallback_reason"] = openalex_error
    sys.stdout.write(json.dumps(payload, allow_nan=False))


if __name__ == "__main__":
    main()
