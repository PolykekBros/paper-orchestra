# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import html
import os
import re
import requests
from typing import Dict, List, Optional
from thefuzz import fuzz  # type: ignore
import datetime

from dotenv import load_dotenv  # type: ignore

cur_dir = os.path.dirname(os.path.realpath(__file__))
load_dotenv(os.path.join(cur_dir, "../.env"))
S2_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")


# --- SEMANTIC SCHOLAR UTILS ---

PAPER_FIELDS = (
    "title,authors,venue,year,abstract,citationCount,journal,publicationDate,"
    "externalIds"
)
OPENALEX_FIELDS = (
    "title,publication_year,publication_date,authorships,primary_location,biblio,"
    "cited_by_count,abstract_inverted_index,doi"
)
OPENALEX_STOPWORDS = {
    "and",
    "analysis",
    "application",
    "applications",
    "are",
    "based",
    "before",
    "between",
    "broad",
    "cited",
    "described",
    "density",
    "data",
    "each",
    "estimate",
    "estimation",
    "exact",
    "experimental",
    "extract",
    "find",
    "for",
    "from",
    "identify",
    "idea",
    "introducing",
    "measurement",
    "measurements",
    "model",
    "models",
    "into",
    "most",
    "number",
    "only",
    "paper",
    "papers",
    "record",
    "research",
    "report",
    "review",
    "search",
    "series",
    "specific",
    "study",
    "technical",
    "that",
    "the",
    "their",
    "these",
    "this",
    "through",
    "time",
    "using",
    "verify",
    "which",
    "with",
    "work",
}


def _clean_openalex_query(query: str) -> str:
    quote_pattern = r"""['"]([^'"]+)['"]"""
    phrases = re.findall(quote_pattern, query)
    remainder = re.sub(r"""['"][^'"]+['"]""", " ", query)
    remainder = re.sub(
        r"^\s*(?:search|find|identify|research paper or technical report introducing)\s+",
        "",
        remainder,
        flags=re.I,
    )
    remainder = re.sub(r"\bfor\b.*$", "", remainder, flags=re.I)
    cleaned = re.sub(
        r"\.\s+(?:record|extract|verify|trace|include|compare)\b.*$",
        " ",
        remainder,
        flags=re.I,
    )
    cleaned = re.sub(r"\b(?:AND|OR)\b|[()'\"]", " ", cleaned, flags=re.I)
    cleaned_phrases = []
    for phrase in phrases:
        phrase = re.sub(
            r"\b(?:cited|referenced|described|used)\s+in\s+"
            r"(?:the\s+)?(?:idea|outline|experimental_log)(?:\.md)?\b.*$",
            "",
            phrase,
            flags=re.IGNORECASE,
        )
        phrase = re.sub(r"\[[^\]]+\]", "", phrase).strip()
        if phrase:
            cleaned_phrases.append(phrase)
    return " ".join(" ".join(cleaned_phrases + [cleaned]).split())


def _query_term_match(term: str, text_terms: set[str]) -> bool:
    stem = term.rstrip("s")
    return any(
        token == term
        or token.rstrip("s") == stem
        or (len(token) >= 5 and len(term) >= 5 and token[:5] == term[:5])
        for token in text_terms
    )


def _decode_openalex_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> str:
    if not inverted_index:
        return ""
    positioned_words = sorted(
        (position, word)
        for word, positions in inverted_index.items()
        for position in positions
    )
    return " ".join(word for _, word in positioned_words)


def _normalize_openalex_paper(work: Dict) -> Dict:
    location = work.get("primary_location") or {}
    source = location.get("source") or {}
    venue = source.get("display_name") or ""
    biblio = work.get("biblio") or {}
    first_page = biblio.get("first_page")
    last_page = biblio.get("last_page")
    pages = (
        f"{first_page}--{last_page}"
        if first_page and last_page and first_page != last_page
        else first_page or last_page
    )
    return {
        "title": work.get("title"),
        "year": work.get("publication_year"),
        "publicationDate": work.get("publication_date"),
        "authors": [
            {"name": authorship["author"]["display_name"]}
            for authorship in work.get("authorships") or []
            if (authorship.get("author") or {}).get("display_name")
        ],
        "venue": venue,
        "journal": {
            "name": venue,
            "volume": biblio.get("volume"),
            "pages": pages,
        },
        "citationCount": work.get("cited_by_count") or 0,
        "abstract": _decode_openalex_abstract(work.get("abstract_inverted_index")),
        "doi": work.get("doi"),
    }


def _openalex_paper_search(
    query: str,
    cutoff_date: Optional[str],
    limit: int,
    domain_terms: Optional[List[str]] = None,
) -> List[Dict]:
    search_query = _clean_openalex_query(query)
    query_terms = {
        term
        for term in re.findall(r"[a-z0-9]+", search_query.lower())
        if len(term) >= 4 and term not in OPENALEX_STOPWORDS
    }
    try:
        safe_domain_terms = [
            re.sub(r"[^a-z0-9-]", "", term.lower())
            for term in (domain_terms or [])
        ]
        safe_domain_terms = [term for term in safe_domain_terms if term]

        def search(use_domain_filter: bool) -> List[tuple[int, Dict]]:
            params = {
                "search": search_query,
                "per-page": max(10, min(limit * 3, 100)),
                "select": OPENALEX_FIELDS,
            }
            if use_domain_filter and safe_domain_terms:
                params["filter"] = (
                    "title_and_abstract.search:"
                    + "|".join(safe_domain_terms[:10])
                )
            response = requests.get(
                "https://api.openalex.org/works", params=params, timeout=20
            )
            response.raise_for_status()
            papers = [
                _normalize_openalex_paper(work)
                for work in response.json().get("results", [])
                if work.get("title")
            ]
            scored = []
            for paper in papers:
                if paper.get("year") is None or not _is_date_valid(
                    paper, cutoff_date
                ):
                    continue
                text_terms = set(
                    re.findall(
                        r"[a-z0-9]+",
                        f"{paper['title']} {paper['abstract']}".lower(),
                    )
                )
                title_terms = set(
                    re.findall(r"[a-z0-9]+", paper["title"].lower())
                )
                relevance = sum(
                    _query_term_match(term, text_terms) for term in query_terms
                )
                min_relevance = 3 if len(query_terms) > 2 else 1
                if use_domain_filter and safe_domain_terms and not any(
                    _query_term_match(term, title_terms)
                    for term in safe_domain_terms
                ):
                    continue
                if relevance >= min_relevance:
                    scored.append((relevance, paper))
            scored.sort(
                key=lambda result: (
                    -result[0],
                    -(result[1].get("citationCount") or 0),
                )
            )
            return scored

        scored_papers = search(use_domain_filter=True)
        if not scored_papers and safe_domain_terms:
            scored_papers = search(use_domain_filter=False)
        return [paper for _, paper in scored_papers[:limit]]
    except (requests.RequestException, ValueError) as e:
        print(f"OpenAlex search failed for '{search_query}': {e}")
        return []


def _normalize_crossref_paper(work: Dict) -> Dict:
    date_info = (
        work.get("published-print")
        or work.get("published-online")
        or work.get("issued")
        or {}
    )
    date_parts = (date_info.get("date-parts") or [[]])[0]
    year = date_parts[0] if date_parts else None
    publication_date = (
        "-".join(f"{part:02d}" if index else str(part) for index, part in enumerate(date_parts))
        if date_parts
        else None
    )
    authors = []
    for author in work.get("author") or []:
        name = author.get("name") or " ".join(
            part for part in (author.get("given"), author.get("family")) if part
        )
        if name:
            authors.append({"name": name})

    venue = (work.get("container-title") or [""])[0]
    abstract = html.unescape(work.get("abstract") or "")
    abstract = re.sub(r"<[^>]+>", " ", abstract)
    abstract = " ".join(abstract.split())
    return {
        "title": (work.get("title") or [""])[0],
        "year": year,
        "publicationDate": publication_date,
        "authors": authors,
        "venue": venue or work.get("publisher") or "",
        "journal": {
            "name": venue,
            "volume": work.get("volume"),
            "pages": work.get("page"),
        },
        "citationCount": work.get("is-referenced-by-count") or 0,
        "abstract": abstract,
        "doi": work.get("DOI"),
    }


def _crossref_paper_search(
    query: str,
    cutoff_date: Optional[str],
    limit: int,
    domain_terms: Optional[List[str]] = None,
) -> List[Dict]:
    search_query = _clean_openalex_query(query)
    query_terms = {
        term
        for term in re.findall(r"[a-z0-9]+", search_query.lower())
        if len(term) >= 4 and term not in OPENALEX_STOPWORDS
    }
    try:
        response = requests.get(
            "https://api.crossref.org/works",
            params={
                "query.bibliographic": search_query,
                "rows": max(10, min(limit * 3, 100)),
                "select": (
                    "title,author,published-print,published-online,issued,abstract,"
                    "DOI,container-title,publisher,page,volume,is-referenced-by-count"
                ),
            },
            headers={"User-Agent": "PaperOrchestra/1.0"},
            timeout=20,
        )
        response.raise_for_status()
        papers = [
            _normalize_crossref_paper(work)
            for work in response.json().get("message", {}).get("items", [])
            if (work.get("title") or [""])[0]
        ]
        scored = []
        for paper in papers:
            if paper.get("year") is None or not _is_date_valid(
                paper, cutoff_date
            ):
                continue
            text_terms = set(
                re.findall(
                    r"[a-z0-9]+",
                    f"{paper['title']} {paper['abstract']}".lower(),
                )
            )
            relevance = sum(
                _query_term_match(term, text_terms) for term in query_terms
            )
            min_relevance = 3 if len(query_terms) > 2 else 1
            if relevance >= min_relevance:
                title_terms = set(re.findall(r"[a-z0-9]+", paper["title"].lower()))
                domain_match = any(
                    _query_term_match(term.lower(), title_terms)
                    for term in (domain_terms or [])
                )
                scored.append((relevance, domain_match, paper))

        if any(domain_match for _, domain_match, _ in scored):
            scored = [result for result in scored if result[1]]
        scored.sort(
            key=lambda result: (
                -result[0],
                -(result[2].get("citationCount") or 0),
            )
        )
        return [paper for _, _, paper in scored[:limit]]
    except (requests.RequestException, ValueError) as e:
        print(f"Crossref search failed for '{search_query}': {e}")
        return []


def _is_date_valid(paper: Dict, cutoff_date: Optional[str]) -> bool:
    if not cutoff_date:
        return True
    try:
        cutoff_year, cutoff_month = map(int, cutoff_date.split("-")[:2])
        cutoff_dt = datetime.datetime(cutoff_year, cutoff_month, 1)
        publication_date = paper.get("publicationDate")
        if publication_date:
            try:
                paper_dt = datetime.datetime.strptime(publication_date, "%Y-%m-%d")
                return paper_dt < cutoff_dt
            except (TypeError, ValueError):
                pass

        year = paper.get("year")
        if year is None:
            return True
        if year < cutoff_year:
            return True
        return year == cutoff_year and cutoff_month > 1
    except (TypeError, ValueError):
        return True


def s2_paper_search(
    query: str,
    cutoff_date: Optional[str] = None,
    limit: int = 5,
    domain_terms: Optional[List[str]] = None,
) -> List[Dict]:
    """Search for verified literature, falling back to OpenAlex when needed."""
    if not query.strip():
        return []

    if not S2_API_KEY:
        papers = _openalex_paper_search(query, cutoff_date, limit, domain_terms)
        return papers or _crossref_paper_search(
            query, cutoff_date, limit, domain_terms
        )

    headers = {"X-API-KEY": S2_API_KEY} if S2_API_KEY else {}
    try:
        rsp = requests.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            headers=headers,
            params={
                "query": query,
                "limit": max(1, min(limit, 100)),
                "fields": PAPER_FIELDS,
            },
            timeout=15,
        )
        rsp.raise_for_status()
        papers = [
            paper
            for paper in rsp.json().get("data", [])
            if paper.get("title") and _is_date_valid(paper, cutoff_date)
        ]
        if papers:
            return papers
    except (requests.RequestException, ValueError) as e:
        print(
            f"Semantic Scholar search failed ({type(e).__name__}); "
            f"trying OpenAlex instead."
        )

    papers = _openalex_paper_search(query, cutoff_date, limit, domain_terms)
    return papers or _crossref_paper_search(
        query, cutoff_date, limit, domain_terms
    )


def s2_title_search(
    title_query: str, year_hint: int = None, cutoff_date: str = None
) -> Optional[Dict]:
    results = s2_paper_search(title_query, cutoff_date=cutoff_date, limit=3)
    if not results:
        return None

    best_match = max(
        results,
        key=lambda paper: fuzz.ratio(title_query.lower(), paper["title"].lower())
        + (10 if year_hint and paper.get("year") == year_hint else 0),
    )
    score = fuzz.ratio(title_query.lower(), best_match["title"].lower())
    if year_hint and best_match.get("year") == year_hint:
        score += 10
    return best_match if score > 70 else None
