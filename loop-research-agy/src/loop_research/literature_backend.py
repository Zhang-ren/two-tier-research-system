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
    works = Works().search(query).filter(is_retracted=False).get(per_page=limit)
    records = []
    for work in works:
        record = dict(work)
        record["abstract_text"] = work["abstract"] if work.get("abstract_inverted_index") else ""
        records.append(record)
    return records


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


def _search_arxiv(query: str, limit: int) -> list[dict]:
    url = (
        "https://export.arxiv.org/api/query?"
        f"search_query=all:{quote_plus(query)}&start=0&max_results={max(1, int(limit))}"
        "&sortBy=relevance&sortOrder=descending"
    )
    with httpx.Client(timeout=20.0, follow_redirects=True, headers={"User-Agent": "two-tier-research-system/1.0"}) as client:
        resp = client.get(url)
        resp.raise_for_status()
        return _parse_arxiv_atom(resp.text)


def main():
    request = json.loads(sys.stdin.read())
    query = request["query"]
    limit = int(request.get("limit", 4))
    provider = "OpenAlex/pyalex"
    openalex_error = ""
    records: list[dict] = []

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
