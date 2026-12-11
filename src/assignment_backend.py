from dotenv import load_dotenv

load_dotenv()

from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from langchain_tavily import TavilySearch
from langgraph.types import interrupt, Command, RetryPolicy
import uuid
import logging
import re
import unicodedata
from urllib.parse import urlsplit
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
import os
from pathlib import Path
from export_assignment import export_assignment

logger = logging.getLogger(__name__)

generate_draft_model = init_chat_model(
    model="google_genai:gemini-3.1-flash-lite", timeout=60
)
evaluator_model = init_chat_model(
    model="google_genai:gemini-3.1-flash-lite", timeout=60
)
optimizer_model = init_chat_model(
    model="google_genai:gemini-3.1-flash-lite", timeout=60
)


# Project root (folder above src/), independent of where the app is launched.
# ASSIGNMENT_DB_PATH can override it (used by the tests for isolation).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.getenv("ASSIGNMENT_DB_PATH", PROJECT_ROOT / "chatbot.db"))

conn = sqlite3.connect(database=str(DB_PATH), check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)
checkpointer.setup()


class EvaluationSchema(BaseModel):
    topic_relevance: bool = Field(
        description="True if the draft is relevant to the given subject and topic."
    )

    follows_description: bool = Field(
        description="True if the draft follows the assignment description, including any specified word count, format, and required sections."
    )

    references_ok: bool = Field(
        description="True if the citations and references match the provided research sources."
    )

    methodology_ok: bool = Field(
        description="True if the methodology is adequately covered when required by the assignment description; otherwise True."
    )

    feedback: str = Field(
        description="Explain which criteria failed and provide specific suggestions for improvement. If all criteria pass, provide a brief positive evaluation."
    )

    references_feedback: str = Field(
        default="",
        description="Comments about citations and references only. Leave empty if there are none.",
    )


evaluator_llm = evaluator_model.with_structured_output(EvaluationSchema)


class AssignmentState(TypedDict):
    # User input
    topic: str
    subject: str
    deadline: str
    description: str
    max_iterations: int

    # Agent data
    validated_error: list[str]
    draft: str
    research_results: str
    sources: list[dict] | None
    evaluation: dict
    human_feedback: str
    iterations: int
    decisions: str
    docx_path: str
    pdf_path: str
    is_valid: bool
    export_error: str | None


def input_validation(state: AssignmentState):
    error = []
    if not state["topic"].strip():
        error.append("Topic is required.")
    if not state["subject"].strip():
        error.append("subject is required.")
    if not state["description"].strip():
        error.append("description is required.")
    if not state["deadline"].strip():
        error.append("Deadline is required.")
    if state.get("max_iterations", 0) < 1:
        error.append("Maximum iterations must be at least 1.")

    return {"validated_error": error, "is_valid": len(error) == 0}


search_tool = TavilySearch(max_results=5, topic="general", search_depth="basic")


class ResearchError(Exception):
    """Tavily search failed.

    Plain Exception subclass on purpose: LangGraph's default RetryPolicy
    does not retry RuntimeError/ValueError, but does retry this.
    """


# Tavily rejects queries longer than 1500 characters (HTTP 400). Stay well
# below that, with margin for providers counting characters differently.
RESEARCH_QUERY_MAX_CHARS = 1000


def _clip_to_words(text: str, limit: int, *, hard_cut_ok: bool) -> str:
    """Shorten text to at most `limit` characters, ending on a whole word.

    If no word boundary fits, return a hard cut (hard_cut_ok) or "".
    """
    if len(text) <= limit:
        return text
    if limit <= 0:
        return ""
    cut = text[:limit]
    if text[limit] == " ":  # the cut already ends on a whole word
        return cut.rstrip()
    space = cut.rfind(" ")
    if space > 0:
        return cut[:space].rstrip()
    return cut if hard_cut_ok else ""


def build_research_query(
    subject: str,
    topic: str,
    description: str,
    max_chars: int = RESEARCH_QUERY_MAX_CHARS,
) -> str:
    """Web-search query for Tavily, guaranteed to be at most max_chars long.

    Whitespace (newlines, tabs, repeated spaces) is collapsed to single
    spaces. Subject and topic come first and are kept in full whenever they
    fit; the description is appended and, if needed, shortened at a word
    boundary. Only this search query is shortened: the full description is
    still used in every Gemini prompt (draft, evaluation, optimization).

    Raises ValueError if max_chars is not a positive integer.
    """
    # bool is a subclass of int, so reject it explicitly (True would mean 1).
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0:
        raise ValueError(f"max_chars must be a positive integer, got {max_chars!r}")

    def norm(value) -> str:
        return " ".join(str(value or "").split())

    head = " ".join(part for part in (norm(subject), norm(topic)) if part)
    desc = norm(description)
    full = " ".join(part for part in (head, desc) if part)
    if len(full) <= max_chars:
        return full

    # Only if subject + topic alone exceed the limit are they shortened too.
    head = _clip_to_words(head, max_chars, hard_cut_ok=True)
    room = max_chars - len(head) - (1 if head else 0)  # separator only if needed
    tail = _clip_to_words(desc, room, hard_cut_ok=False) if room > 0 else ""
    query = " ".join(part for part in (head, tail) if part)  # no stray spaces

    logger.info(
        "Research query shortened from %d to %d characters (limit %d); "
        "the full description is still used for drafting and evaluation.",
        len(full),
        len(query),
        max_chars,
    )
    return query


def research_node(state: AssignmentState):
    query = build_research_query(state["subject"], state["topic"], state["description"])

    results = search_tool.invoke({"query": query})

    # TavilySearch errors raise nahi karta: API/network error par {"error": e}
    # deta hai, aur "no results" par error message string. Dono ko fail karo
    # taake error text LLM ko research ke taur par na jaye.
    if isinstance(results, str):
        raise ResearchError(f"Tavily search failed: {results}")
    if isinstance(results, dict) and "error" in results:
        raise ResearchError(f"Tavily search failed: {results['error']!r}")

    sources, research_text = format_sources(results)
    return {"research_results": research_text, "sources": sources}


# ---------------------------------------------------------------
# Reference check against the retrieved Tavily sources
# ---------------------------------------------------------------
# Plain Python, no model: the same draft and sources always give the same
# result. "Matched" only means a reference corresponds to the Tavily evidence
# that was available; it is not an independent check of the bibliography.

MATCHED_RETRIEVED_SOURCE = "MATCHED_RETRIEVED_SOURCE"
INCOMPLETE_REFERENCE = "INCOMPLETE_REFERENCE"
METADATA_MISMATCH = "METADATA_MISMATCH"
SECONDARY_MENTION = "SECONDARY_MENTION"
POSSIBLE_MENTION = "POSSIBLE_MENTION"
NEEDS_MANUAL_VERIFICATION = "NEEDS_MANUAL_VERIFICATION"
UNVERIFIABLE = "UNVERIFIABLE"

# Verdicts the automatic optimizer cannot fix: the missing evidence does not exist.
MANUAL_VERDICTS = {POSSIBLE_MENTION, NEEDS_MANUAL_VERIFICATION}

# reference_check["status"] values for which the code decides references_ok
CHECKED_STATUSES = ("matched", "failed", "needs_manual_verification")

CITATION_RULES = """
Citation rules (the research findings are numbered sources [S1], [S2], ...):
- Cite a retrieved source in the text with its number, for example [S1].
  For several sources write [S1][S3] or [S1, S3].
- Do NOT write a References section. It is added automatically from the
  numbers you cite, with the exact titles and URLs.
- A work that is only mentioned inside a source (for example "(Smith & Lee,
  2020)" in its text) may be cited only in the text, as "(Smith & Lee, 2020,
  as cited in [S#])".
- If a claim cannot be supported by the sources, write
  "[further research needed]" instead of a citation.
"""

REFERENCE_AUTHORITY_RULES = """
Reference rules for this revision:
- The "Automated reference check" section is the only authority on citations
  and references.
- Ignore any comment about references or citations in the
  "General evaluator feedback".
- If the automated check passed, keep the References section and every
  in-text citation exactly as they are.
- If it failed, fix only the problems it lists, using only the numbered
  sources provided. Change nothing else in the references.
- Never change a reference that the check marks as needing the student's
  manual verification.
"""

EVALUATOR_REFERENCE_RULES = """
Reference comments:
- Put every comment about citations or references in the references_feedback
  field only. Do not mention citations or references in the feedback field.
- Still set references_ok with your own judgement. A separate automated check
  also compares the references with the retrieved sources.
"""

_TYPOGRAPHY = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "-",
        "−": "-",
    }
)
_PAGE_TITLE_PREFIXES = ("[pdf]", "(pdf)")
_PAGE_TITLE_SUFFIXES = ("| pdf", "- pdf")
_REFERENCES_REQUIRED = re.compile(
    r"\b(references?|referencing|citations?|cite|cited|sources|bibliography"
    r"|works cited|apa|harvard|mla|ieee|chicago)\b",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_MARKER_RE = re.compile(r"\[S(\d+)\]")
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})[a-z]?\b")
_NAME = r"[A-Z][A-Za-z'\-]+"
_NOT_NAMES = {"the", "in", "and", "see", "as", "also", "cited", "e", "g", "i"}
_REF_HEADING = re.compile(
    r"^\s{0,3}(?:#{1,6}\s*)?(?:\*\*|__)?\s*"
    r"(?:references|reference list|bibliography|works cited|sources)"
    r"\s*:?\s*(?:\*\*|__)?\s*:?\s*$",
    re.IGNORECASE,
)
_HEADING = re.compile(r"^\s{0,3}(?:#{1,6}\s+\S|(?:\*\*|__)[^*_]+(?:\*\*|__)\s*:?\s*$)")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+•]|\d+[.)]|\[\d+\])\s+(.*)$")
_QUOTED = re.compile(r'"([^"]+)"')
_ITALIC = re.compile(r"\*\*([^*]+)\*\*|\*([^*]+)\*|(?<!\w)_([^_]+)_(?!\w)")
_NO_DATE = re.compile(r"\bn\.\s?d\.?", re.IGNORECASE)
_ACCESS_DATE = re.compile(
    r"\b(?:retrieved|accessed|available)\b(?:\s+(?:on|at|from))?\s*"
    r"(?:\d{1,2}\s+[A-Za-z]+\s+\d{4}|[A-Za-z]+\s+\d{1,2},?\s+\d{4}|\d{4}-\d{2}-\d{2})?",
    re.IGNORECASE,
)
_ALLOWED_WORDS = {
    "pdf",
    "online",
    "retrieved",
    "accessed",
    "available",
    "at",
    "from",
    "on",
    "via",
    "the",
    "and",
    "of",
    "in",
    "web",
    "page",
    "url",
}

# Named laws and standards identify themselves and are never an author. Only
# an exact name is ignored: "(GDPR, 2018)" is skipped, but
# "(GDPR researchers, 2018)" is still a possible citation.
REGULATION_NAMES = frozenset(
    {
        "gdpr",
        "general data protection regulation",
        "ccpa",
        "hipaa",
        "pci dss",
        "payment card industry data security standard",
        "sarbanes oxley act",
        "basel ii",
        "basel iii",
        "payment services directive",
    }
)
# "(Some Words, 2018)": author-like text, a comma, then a year (and optional page)
_LOOSE_CITATION = re.compile(
    r"\s*([^,()]{1,80}?),\s*(?:19|20)\d{2}[a-z]?(?:\s*,\s*pp?\.\s*[\d\-]+)?\s*"
)


def _is_regulation(text, narrative=False) -> bool:
    """Exact regulation/standard name.

    Bracket form: the whole author text before the year must be the name.
    Narrative form: the name must end right before the bracket and follow a
    sentence boundary or a lowercase word, e.g. "the Sarbanes-Oxley Act (2002)".
    """
    if not narrative:
        return _norm_text(text) in REGULATION_NAMES
    boundary = r"(?:^|[.!?;:,()\[\]\n]\s*|(?<![A-Za-z])[a-z]+\s+)"
    for name in REGULATION_NAMES:
        name_re = r"[\s\-]+".join(re.escape(word) for word in name.split())
        if re.search(rf"{boundary}(?i:{name_re})\s*$", text):
            return True
    return False


def format_sources(results) -> tuple[list[dict], str]:
    """Number the Tavily results as S1, S2, ... for the prompts and the checker."""
    raw = results.get("results") if isinstance(results, dict) else None
    sources = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        source = {
            "id": f"S{len(sources) + 1}",
            "title": str(item.get("title") or "").strip(),
            "url": str(item.get("url") or "").strip(),
            "content": str(item.get("content") or "").strip(),
        }
        # Tavily sometimes gives the URL as the title; treat that as "no title"
        # so Gemini sees "(no title)" and the checker asks for manual verification.
        if source["title"] == source["url"]:
            source["title"] = ""
        if item.get("published_date"):
            source["published_date"] = str(item["published_date"]).strip()
        sources.append(source)

    blocks = []
    for s in sources:
        block = (
            f"[{s['id']}] Title: {s['title'] or '(no title)'}\n"
            f"URL: {s['url'] or '(no URL)'}\n"
        )
        if s.get("published_date"):
            block += f"Published: {s['published_date']}\n"
        block += f"Content: {s['content'] or '(no content)'}"
        blocks.append(block)
    return sources, "\n\n".join(blocks) or "No research results available."


# A citation bracket with one or more sources: [S1], [S1, S5] or [S1; S5]
_CITE_GROUP_RE = re.compile(r"\[(S\d+(?:\s*[,;]\s*S\d+)*)\]")


def _cited_ids(text):
    """Source ids in order of first use, also inside groups like [S1, S5]."""
    ids = []
    for group in _CITE_GROUP_RE.findall(str(text or "")):
        ids.extend(re.findall(r"S\d+", group))
    return list(dict.fromkeys(ids))


def build_references(body, sources):
    """Build the References section in code from the [S#] markers in the body.

    Titles and URLs are copied from the Tavily sources, never written by the LLM.
    A source without a title is listed by its website and URL only.
    """
    by_id = {s["id"]: s for s in sources}
    cited_ids = _cited_ids(body)
    lines = []
    for sid in cited_ids:
        source = by_id.get(sid)
        if source is None:
            continue
        domain = urlsplit(_norm_url(source["url"])).netloc
        if source["title"]:
            lines.append(f'[{sid}] "{source["title"]}". {domain}. {source["url"]}')
        else:
            lines.append(f"[{sid}] {domain}. {source['url']}")
    return "## References\n" + "\n".join(f"- {line}" for line in lines)


def attach_references(draft, sources):
    """Swap any References section the model wrote for one built in code."""
    if not sources:
        return draft
    body, _ = _split_reference_section(draft)
    body = body.rstrip()
    if not _cited_ids(body):
        return body
    return body + "\n\n" + build_references(body, sources)


def _norm_text(text) -> str:
    text = unicodedata.normalize("NFKC", str(text or "")).translate(_TYPOGRAPHY).lower()
    return " ".join(re.sub(r"[\W_]+", " ", text).split())


def _norm_url(url) -> str:
    url = str(url or "").strip().strip("<>").rstrip(").,;:]>\"'*_")
    if not url:
        return ""
    parts = urlsplit(url)
    host = parts.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    query = f"?{parts.query}" if parts.query else ""
    return f"{parts.scheme.lower()}://{host}{parts.path.rstrip('/')}{query}"


def _clean_page_title(title) -> tuple[str, bool]:
    """Remove the fixed [PDF]/| PDF tags; a trailing '...' marks the title as cut off."""
    text = (
        unicodedata.normalize("NFKC", str(title or "")).translate(_TYPOGRAPHY).strip()
    )
    truncated = False
    changed = True
    while changed:
        changed = False
        low = text.lower()
        if low.endswith("..."):
            text, truncated, changed = text[:-3].rstrip(), True, True
            continue
        for prefix in _PAGE_TITLE_PREFIXES:
            if low.startswith(prefix):
                text, changed = text[len(prefix) :].lstrip(), True
        for suffix in _PAGE_TITLE_SUFFIXES:
            if not changed and low.endswith(suffix):
                text, changed = text[: -len(suffix)].rstrip(), True
    return text, truncated


def _split_reference_section(draft):
    """Return (draft without the References section, its lines or None)."""
    lines = str(draft or "").splitlines()
    start = None
    for i, line in enumerate(lines):
        if _REF_HEADING.match(line):
            start = i  # the last References heading wins
    if start is None:
        return "\n".join(lines), None
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if _HEADING.match(lines[j]):
            end = j
            break
    return "\n".join(lines[:start] + lines[end:]), lines[start + 1 : end]


def _parse_entries(lines) -> list[str]:
    entries, current = [], None
    for line in lines:
        if not line.strip():
            current = None
            continue
        item = _LIST_ITEM.match(line)
        if item:
            current = [item.group(1).strip()]
            entries.append(current)
        elif current is not None and line[:1] in (" ", "\t"):
            # only an indented line continues the previous entry
            current.append(line.strip())
        else:
            current = [line.strip()]
            entries.append(current)
    return [" ".join(parts) for parts in entries if " ".join(parts).strip()]


def _entry_title(entry):
    """(title in quotes or italics or None, entry text without URLs and title)."""
    text = _URL_RE.sub(" ", unicodedata.normalize("NFKC", entry).translate(_TYPOGRAPHY))
    match = _QUOTED.search(text) or _ITALIC.search(text)
    if not match:
        return None, text
    title = next(g for g in match.groups() if g is not None).strip()
    rest = text[: match.start()] + " " + text[match.end() :]
    return (title if _norm_text(title) else None), rest


def _authors_year(text):
    """Surnames and year of an author-year reference or citation (APA/Harvard style)."""
    text = _MARKER_RE.sub(" ", str(text or ""))
    year_match = _YEAR_RE.search(text)
    year = year_match.group(1) if year_match else None
    head = text[: year_match.start()] if year_match else text
    names = re.findall(rf"({_NAME}),\s*(?:[A-Z]\.\s*)+", head)
    if not names:
        pair = re.search(rf"({_NAME})\s+(?:&|and)\s+({_NAME})", head)
        if pair:
            names = [pair.group(1), pair.group(2)]
    if not names:
        etal = re.search(rf"({_NAME})\s+et\s+al\b", head)
        if etal:
            names = [etal.group(1)]
    if not names and year_match:
        single = re.search(rf"({_NAME})\s*,?\s*\(?\s*$", head)
        if single:
            names = [single.group(1)]
    return [n for n in names if n.lower() not in _NOT_NAMES], year


def _near(content, terms, window=60):
    """True if all terms appear in order within `window` characters."""
    for first in re.finditer(rf"\b{re.escape(terms[0])}\b", content):
        segment = content[first.start() : first.start() + window]
        pos = first.end() - first.start()
        for term in terms[1:]:
            found = re.compile(rf"\b{re.escape(term)}\b").search(segment, pos)
            if not found:
                break
            pos = found.end()
        else:
            return True
    return False


def _mention_in(source, surnames, year, title=None):
    """'strong', 'partial' or None: is this work mentioned inside the source's text?"""
    content = _norm_text(source.get("content"))
    if not content:
        return None
    names = [n for n in (_norm_text(s) for s in surnames) if n]
    if names and year and _near(content, names + [year]):
        return "strong"
    if any(re.search(rf"\b{re.escape(n)}\b", content) for n in names):
        return "partial"
    norm_title = _norm_text(title) if title else ""
    if len(norm_title.split()) >= 3 and f" {norm_title} " in f" {content} ":
        return "partial"
    return None


def _cite_form(surnames, year, source_id):
    if len(surnames) == 1:
        names = surnames[0]
    elif len(surnames) == 2:
        names = f"{surnames[0]} & {surnames[1]}"
    else:
        names = f"{surnames[0]} et al."
    return f"({names}, {year or 'n.d.'}, as cited in [{source_id}])"


def _leftover(rest, source) -> str:
    """Entry text that is not the number, URL, title, site name, n.d. or access date."""
    text = _MARKER_RE.sub(" ", rest)
    text = _NO_DATE.sub(" ", text)
    text = _ACCESS_DATE.sub(" ", text)
    host = urlsplit(_norm_url(source.get("url"))).netloc
    labels = [label for label in re.split(r"[.\-]", host) if label]
    words = [
        w
        for w in _norm_text(text).split()
        if w not in _ALLOWED_WORDS
        and not any(w == label or (len(w) >= 3 and w in label) for label in labels)
    ]
    return " ".join(words)


def _classify_entry(entry, sources) -> dict:
    by_id = {s["id"]: s for s in sources}
    by_url = {}
    for s in sources:
        if _norm_url(s.get("url")):
            by_url.setdefault(_norm_url(s.get("url")), s["id"])

    def verdict(name, reasons, source=None, mentioned_in=None):
        return {
            "entry": entry,
            "verdict": name,
            "source": source,
            "mentioned_in": mentioned_in,
            "reasons": reasons,
        }

    ids = list(dict.fromkeys(f"S{n}" for n in _MARKER_RE.findall(entry)))
    urls = [u for u in (_norm_url(u) for u in _URL_RE.findall(entry)) if u]
    unknown_ids = [i for i in ids if i not in by_id]
    if unknown_ids:
        return verdict(
            METADATA_MISMATCH,
            [f"[{unknown_ids[0]}] does not match any retrieved source"],
        )
    url_ids = list(dict.fromkeys(by_url[u] for u in urls if u in by_url))
    unknown_urls = [u for u in urls if u not in by_url]
    if len(ids) > 1 or len(url_ids) > 1:
        return verdict(
            METADATA_MISMATCH, ["one entry points to several retrieved sources"]
        )
    if ids and url_ids and ids != url_ids:
        return verdict(
            METADATA_MISMATCH,
            [f"[{ids[0]}] is given with the URL of {url_ids[0]}"],
            source=ids[0],
        )

    title, rest = _entry_title(entry)
    surnames, year = _authors_year(rest)
    clean_title, _ = _clean_page_title(title)  # ✅ result save hua
    norm_title = _norm_text(clean_title) if clean_title else ""  # ✅

    linked = (ids or url_ids or [None])[0]
    if linked is None and norm_title:
        candidates = []
        for s in sources:
            page, truncated = _clean_page_title(s.get("title"))
            norm_page = _norm_text(page)
            if norm_page and (
                norm_title.startswith(norm_page)
                if truncated
                else norm_title == norm_page
            ):
                candidates.append(s["id"])
        if len(candidates) == 1:
            linked = candidates[0]

    if linked is None:
        return _classify_unlinked(
            entry, sources, title, surnames, year, unknown_urls, verdict
        )

    source = by_id[linked]
    contradictions, missing, manual = [], [], []
    if unknown_urls and not url_ids:
        contradictions.append(f"the URL is not the URL of {linked}")
    elif unknown_urls:
        # the source's own URL is present; an extra link (e.g. a DOI) is unconfirmed
        manual.extend(
            f'additional URL not among the retrieved sources: "{u}"'
            for u in unknown_urls
        )

    page, truncated = _clean_page_title(source.get("title"))
    norm_page = _norm_text(page)
    if not norm_title:
        missing.append("the page title in quotes")
    elif not norm_page:
        manual.append(
            f"{linked} has no title in the search results, so the title cannot be matched"
        )
    elif truncated:
        if norm_title.startswith(norm_page):
            manual.append(
                f"the title of {linked} is cut off in the search results, so it cannot "
                "be fully matched; check the original page"
            )
        else:
            contradictions.append(
                f"the title does not match the page title of {linked}"
            )
    elif norm_title != norm_page:
        contradictions.append(f"the title does not match the page title of {linked}")

    if surnames and year and _mention_in(source, surnames, year) == "strong":
        contradictions.append(
            f"the authors and year ({', '.join(surnames)}, {year}) belong to a work cited "
            f"inside {linked}, not to the {linked} page itself"
        )
    published = str(source.get("published_date") or "")[:4]
    if year and published.isdigit() and year != published:
        contradictions.append(
            f"the year {year} differs from the publication date given for {linked} ({published})"
        )
    if contradictions:
        return verdict(METADATA_MISMATCH, contradictions, source=linked)

    if not ids:
        missing.append(f"the source number [{linked}]")
    if not url_ids:
        if _norm_url(source.get("url")):
            missing.append(f"the exact URL of {linked}")
        else:
            manual.append(f"{linked} has no URL in the search results")
    leftover = _leftover(rest, source)
    if leftover:
        manual.append(f'details not shown in the search results: "{leftover}"')

    if missing:
        reasons = [f"missing {m}" for m in missing] + manual
        return verdict(INCOMPLETE_REFERENCE, reasons, source=linked)
    if manual:
        return verdict(NEEDS_MANUAL_VERIFICATION, manual, source=linked)
    return verdict(MATCHED_RETRIEVED_SOURCE, [], source=linked)


def _classify_unlinked(entry, sources, title, surnames, year, unknown_urls, verdict):
    kind, where = None, None
    for s in sources:
        found = _mention_in(s, surnames, year, title)
        if found == "strong":
            kind, where = found, s["id"]
            break
        if found == "partial" and kind is None:
            kind, where = found, s["id"]

    norm_title = _norm_text(title) if title else ""
    borrowed = None
    if len(norm_title.split()) >= 3:
        for s in sources:
            if _norm_text(_clean_page_title(s.get("title"))[0]).startswith(norm_title):
                borrowed = s["id"]
                break
    title_in_evidence = bool(borrowed) or any(
        norm_title and f" {norm_title} " in f" {_norm_text(s.get('content'))} "
        for s in sources
    )

    notes = []
    if borrowed:
        notes.append(f"the title appears to come from the page title of {borrowed}")
    if unknown_urls:
        notes.append("its URL is not one of the retrieved sources")

    if kind == "strong":
        reasons = [
            f"this work is mentioned inside {where}, not retrieved; cite it in the text as "
            f'"{_cite_form(surnames, year, where)}" and remove it from References'
        ]
        if norm_title and not title_in_evidence:
            reasons.append("its title was not found in the retrieved evidence")
        return verdict(SECONDARY_MENTION, reasons + notes, mentioned_in=where)
    if kind == "partial":
        reasons = [
            f"possible mention in {where} / needs verification: only part of the author "
            "names, year or title was found there"
        ]
        return verdict(POSSIBLE_MENTION, reasons + notes, mentioned_in=where)
    reasons = [
        "not found in the retrieved Tavily evidence; remove it or replace it with a "
        "retrieved source"
    ]
    return verdict(UNVERIFIABLE, reasons + notes)


def _check_in_text(body, sources, referenced_ids):
    """Problems with in-text citations, and whether the body cites anything."""
    ids = {s["id"] for s in sources}
    problems, cited = [], []
    has_citations = False
    author_pattern = re.compile(
        rf"{_NAME},\s*(?:[A-Z]\.\s*)+|{_NAME}\s+(?:&|and)\s+{_NAME}|{_NAME}\s+et\s+al\b"
    )

    def add(kind, message):
        if all(p["message"] != message for p in problems):
            problems.append({"kind": kind, "message": message})

    for n in _MARKER_RE.findall(body):
        has_citations = True
        sid = f"S{n}"
        if sid not in ids:
            add("fix", f"In-text citation [{sid}] does not match any retrieved source.")
        else:
            cited.append(sid)
    for sid in dict.fromkeys(cited):
        if sid not in referenced_ids:
            add("fix", f"[{sid}] is cited in the text but has no References entry.")

    for paren in re.finditer(r"\(([^()]*)\)", body):
        for part in paren.group(1).split(";"):
            if not _YEAR_RE.search(part):
                continue
            names, year = _authors_year(part)
            label = f"({part.strip()})"
            narrative = False
            loose_candidate = False
            if not names and re.fullmatch(
                r"\s*(?:19|20)\d{2}[a-z]?\s*(?:,\s*as cited in\s*\[S\d+\])?\s*",
                part,
                re.I,
            ):
                before = re.search(
                    rf"({_NAME}(?:\s+(?:&|and)\s+{_NAME}|\s+et\s+al\.?)?)\s*$",
                    body[: paren.start()],
                )
                if before:
                    names, _ = _authors_year(f"{before.group(1)} {year}")
                    label = f"{before.group(1)} ({part.strip()})"
                    narrative = True
            if not names:
                # "(Some Words, 2018)" with no capitalised word right before the
                # year, e.g. "(GDPR researchers, 2018)": still a possible citation
                loose = _LOOSE_CITATION.fullmatch(part)
                if loose:
                    names = re.findall(rf"\b{_NAME}", loose.group(1))
                    loose_candidate = True  # always manual, even with source evidence
            if not names:
                continue
            strong = [
                s["id"] for s in sources if _mention_in(s, names, year) == "strong"
            ]
            partial = [
                s["id"] for s in sources if _mention_in(s, names, year) == "partial"
            ]
            as_cited = re.search(r"as cited in\s*\[S(\d+)\]", part, re.I)
            # Not clearly a citation (no author pattern, no "as cited in", not
            # found in the sources). An exact regulation or standard name is
            # ignored; anything else is a possible citation that needs manual
            # checking. It is never a fixable problem, so the optimizer is told
            # not to change it.
            if loose_candidate or not (
                as_cited or author_pattern.search(label) or strong
            ):
                if narrative:
                    regulation = _is_regulation(body[: paren.start()], narrative=True)
                else:
                    year_at = _YEAR_RE.search(part)
                    regulation = _is_regulation(
                        part[: year_at.start()] if year_at else part
                    )
                if regulation:
                    continue
                if strong or partial:
                    add(
                        "manual",
                        f'"{label}": possible mention in {(strong or partial)[0]} / needs verification.',
                    )
                else:
                    add(
                        "manual",
                        f'"{label}" looks like a citation, but it is not in the retrieved '
                        "sources. Check it, or cite a retrieved source instead. If it names "
                        "an organisation, product or place rather than an author, this note "
                        "can be ignored.",
                    )
                continue
            has_citations = True
            if as_cited:
                sid = f"S{as_cited.group(1)}"
                if sid in ids and sid not in strong:
                    add("fix", f'"{label}" is not found in {sid}.')
            elif strong:
                add(
                    "fix",
                    f'"{label}" is a work mentioned inside {strong[0]} but is presented as '
                    f'if it were retrieved directly; write it as "{_cite_form(names, year, strong[0])}".',
                )
            elif partial:
                add(
                    "manual",
                    f'"{label}": possible mention in {partial[0]} / needs verification.',
                )
            else:
                add(
                    "fix",
                    f'"{label}" was not found in the retrieved Tavily evidence; remove it or '
                    "replace it with a cited retrieved source.",
                )
    return problems, has_citations


def references_required(description, has_citations=False) -> bool:
    return has_citations or bool(_REFERENCES_REQUIRED.search(str(description or "")))


def verify_references(draft, sources, description="") -> dict:
    """Compare the draft's references with the retrieved Tavily sources.

    status: matched | failed | needs_manual_verification | not_applicable
    | skipped_legacy (session saved before sources were stored).
    """
    if sources is None:
        return {"status": "skipped_legacy", "entries": [], "problems": []}

    body, section = _split_reference_section(draft)
    entries = [_classify_entry(e, sources) for e in _parse_entries(section or [])]
    linked = {
        e["source"]
        for e in entries
        if e["source"]
        and e["verdict"] not in (SECONDARY_MENTION, POSSIBLE_MENTION, UNVERIFIABLE)
    }
    in_text, has_citations = _check_in_text(body, sources, linked)
    required = references_required(description, has_citations)
    if section is None and not required and not in_text:
        return {"status": "not_applicable", "entries": [], "problems": []}

    problems = []
    if section is None and required:
        problems.append(
            {
                "kind": "fix",
                "message": "The assignment requires references, but the draft has no References section.",
            }
        )
    elif section is not None and not entries:
        problems.append({"kind": "fix", "message": "The References section is empty."})
    for e in entries:
        if e["verdict"] == MATCHED_RETRIEVED_SOURCE:
            continue
        short = e["entry"] if len(e["entry"]) <= 120 else e["entry"][:117] + "..."
        problems.append(
            {
                "kind": "manual" if e["verdict"] in MANUAL_VERDICTS else "fix",
                "message": f'"{short}" ({e["verdict"]}): {"; ".join(e["reasons"])}.',
            }
        )
    problems.extend(in_text)

    if not problems:
        status = "matched"
    elif all(p["kind"] == "manual" for p in problems):
        status = "needs_manual_verification"
    else:
        status = "failed"
    return {"status": status, "entries": entries, "problems": problems}


def reference_check_text(report) -> str:
    """Readable result of verify_references, used in the evaluator feedback."""
    if report["status"] == "matched":
        entries = report["entries"]
        ids = sorted({e["source"] for e in entries}, key=lambda i: int(i[1:]))
        if len(entries) == 1:
            return f"The reference matches the retrieved Tavily source ({ids[0]})."
        return (
            f"All {len(entries)} references match the retrieved Tavily sources "
            f"({', '.join(ids)})."
        )
    fix = [p["message"] for p in report["problems"] if p["kind"] == "fix"]
    manual = [p["message"] for p in report["problems"] if p["kind"] == "manual"]
    lines = []
    if fix:
        lines.append("Problems to fix:")
        lines += [f"- {m}" for m in fix]
    if manual:
        lines.append(
            "Needs your manual verification (the search results do not contain "
            "enough information to confirm these):"
        )
        lines += [f"- {m}" for m in manual]
    return "\n".join(lines)


def _reference_instruction(report) -> str:
    """One explicit reference instruction for the automatic optimizer."""
    if report["status"] == "matched":
        return (
            "Reference instruction: PRESERVE the References section and all in-text "
            "citations exactly as they are. Do not rewrite, replace, add or remove "
            "any reference."
        )
    fix = [p["message"] for p in report["problems"] if p["kind"] == "fix"]
    manual = [p["message"] for p in report["problems"] if p["kind"] == "manual"]
    lines = []
    if fix:
        lines.append(
            "Reference instruction: FIX ONLY these reference problems, using only the "
            "numbered sources above. Keep every other reference and citation exactly "
            "as it is:"
        )
        lines += [f"- {m}" for m in fix]
    if manual:
        prefix = "" if fix else "Reference instruction: "
        lines.append(
            f"{prefix}DO NOT CHANGE these references; the student must verify them manually:"
        )
        lines += [f"- {m}" for m in manual]
        if not fix:
            lines.append("Keep every other reference and citation exactly as it is.")
    return "\n".join(lines)


def only_manual_reference_problems(evaluation) -> bool:
    """True when manual reference checking is the sole failing criterion."""
    return (
        bool(evaluation.get("topic_relevance"))
        and bool(evaluation.get("follows_description"))
        and bool(evaluation.get("methodology_ok"))
        and not evaluation.get("references_ok")
        and (evaluation.get("reference_check") or {}).get("status")
        == "needs_manual_verification"
    )


class EmptyModelOutputError(Exception):
    """Gemini returned an empty draft or no structured evaluation.

    The SDK only retries HTTP/network failures; an HTTP 200 with empty
    output (safety block, max-tokens cutoff) arrives here as success.
    LLM_RETRY retries only this exception, so permanent API errors
    (bad key, quota) and ConnectionError behave exactly as before.
    """


LLM_RETRY = RetryPolicy(max_attempts=3, retry_on=EmptyModelOutputError)


def extract_text(content):
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []

        for block in content:
            if isinstance(block, dict) and "text" in block:
                text_parts.append(block["text"])
            elif isinstance(block, str):
                text_parts.append(block)

        return "\n".join(text_parts).strip()

    return str(content)


def generate_draft(state: AssignmentState):

    system_message = SystemMessage(
        content="""
    You are an AI Assignment Draft Generator for university students.

    Your task is to generate a well-structured academic assignment draft
    based on the student's input, assignment requirements, and available
    research findings.

    Follow these rules:

    1. Use the subject, topic, and assignment description to understand
       the assignment requirements.
    2. Follow the provided requirements carefully. Do not invent
       additional requirements.
    3. Use the provided research findings to support the assignment.
       Do not fabricate references, authors, publication dates, URLs,
       quotations, or research findings.
    4. Treat search results as potentially unverified information.
       Use only relevant information supported by the provided sources.
       Do not claim that a source has been verified if it has not.
    5. If research findings are insufficient, do not invent missing
       evidence or references. Indicate where further research is needed.
    6. Organize the assignment logically with an appropriate title,
       introduction, main sections, and conclusion.
       Include specifically required sections, such as Methodology,
       when requested.
    7. Use clear, formal academic language suitable for a university
       assignment.
    8. Follow the required word count, referencing requirements, and
       citation style when specified. Avoid repetitive or irrelevant
       content.
    9. If essential requirements are ambiguous, identify the uncertainty
       rather than silently inventing details.
    10. Treat the output as a draft for the student to review and improve.
    11. Do not generate an evaluation score or evaluator feedback.
        A separate Evaluator node will assess the draft.

    Return only the assignment draft in a clear, readable structure
    suitable for later evaluation and export to DOCX or PDF.
    """
    )

    human_message = HumanMessage(
        content=f"""
    Generate an assignment draft using the following information.

    Subject: {state["subject"]}

    Topic: {state["topic"]}

    Assignment Description and Requirements:
    {state["description"]}

    Available Research Findings from Tavily:
    {state.get("research_results", "No research results available.")}

    Follow the assignment requirements and include all specifically
    requested sections.

    Use relevant research findings where appropriate. Do not invent
    references or claim that unsupported information comes from a source.
    """
    )

    if state.get("sources"):
        system_message = SystemMessage(content=system_message.content + CITATION_RULES)

    result = generate_draft_model.invoke([system_message, human_message]).content

    draft = extract_text(result)
    if not draft.strip():
        raise EmptyModelOutputError("Draft generator returned an empty draft.")

    return {"draft": attach_references(draft, state.get("sources"))}


def evaluate_node(state: AssignmentState):
    word_count = len(state["draft"].split())

    system_message = SystemMessage(
        content="""
You are an academic assignment evaluator for university students.

Evaluate the generated assignment draft using the student's original assignment details and the research findings provided.

Return these fields (exactly as in the output schema):

1. **topic_relevance:** True if the draft is relevant to the given subject, topic, and assignment description, and addresses the main objective of the assignment.

2. **follows_description:** True if the draft satisfies ALL explicit requirements in the assignment description, such as length, format, required sections, structure, or any other stated instruction. Check each requirement one by one. If the description gives no such requirements, set this to True. A word count of the draft is provided to you; compare it with any length requirement in the description. Do not count words yourself.

3. **references_ok:** True if the citations and references in the draft correspond to the research sources provided. Compare source titles, URLs, and supporting information. Do not mark references as correct merely because markers such as [1] or [2] exist. Never invent sources or claim verification without sufficient evidence. If evidence is insufficient to verify, set False and explain the limitation.

4. **methodology_ok:** True if a methodology section is present and adequately explained, but only if the assignment instructions explicitly require it. If methodology is not required, set True.

5. **feedback:** Clearly explain every failed criterion and give specific, actionable suggestions for improvement. Mention which criterion each point belongs to. If all criteria pass, give a brief positive evaluation.

Rules:
- Evaluate the draft against the provided assignment details, not your own additional expectations.
- Do not invent research findings, references, or assignment requirements.
- Do not rewrite the assignment. Only evaluate it.
- Be fair and consistent; minor stylistic preferences must not cause failure unless they conflict with the assignment instructions.
- If a criterion fails, set its boolean to False and explain the problem in feedback.
- Treat the assignment as a draft that the student must review and improve.
"""
    )

    human_message = HumanMessage(
        content=f"""
Evaluate the following assignment draft.

**Subject:**
{state["subject"]}

**Topic:**
{state["topic"]}

**Assignment Description and Requirements:**
{state["description"]}

**Research Findings and Sources:**
{state.get("research_results", "No research results available.")}

**Generated Assignment Draft ({word_count} words):**
{state["draft"]}

Return the structured evaluation: topic_relevance, follows_description, references_ok, methodology_ok, and feedback.
"""
    )

    sources = state.get("sources")
    if sources is not None:
        system_message = SystemMessage(
            content=system_message.content + EVALUATOR_REFERENCE_RULES
        )

    result = evaluator_llm.invoke([system_message, human_message])
    if result is None:
        raise EmptyModelOutputError(
            "Evaluator returned no structured output (empty or invalid response from Gemini)."
        )
    # convert in dict
    evaluation = result.model_dump()
    llm_reference_feedback = (evaluation.pop("references_feedback", "") or "").strip()

    report = verify_references(state["draft"], sources, state.get("description", ""))
    evaluation["reference_check"] = report
    if report["status"] in CHECKED_STATUSES:
        # The code decides references_ok; the model's view is kept for transparency.
        evaluation["references_llm_ok"] = bool(result.references_ok)
        evaluation["references_llm_feedback"] = llm_reference_feedback
        evaluation["references_ok"] = report["status"] == "matched"
        evaluation["feedback"] = (
            "General evaluator feedback:\n"
            + (result.feedback or "").strip()
            + "\n\nAutomated reference check (authoritative for references):\n"
            + reference_check_text(report)
        )
    else:
        extra = [llm_reference_feedback] if llm_reference_feedback else []
        if report["status"] == "skipped_legacy":
            extra.append(
                "Note: references were not machine-checked (this session was "
                "created before source tracking)."
            )
        if extra:
            evaluation["feedback"] = "\n\n".join(
                [(evaluation["feedback"] or "").rstrip(), *extra]
            ).strip()
    #  store in evaluation dict key "passed"
    # all() tumhari charon conditions ko check karta hai; evaluation["passed"] us check ka final result save karta hai. Abhi yeh code sirf pass/fail calculate kar raha hai, Optimizer ya HITL par routing baad mein conditional edges mein define hogi.
    evaluation["passed"] = all(
        [
            evaluation["topic_relevance"],
            evaluation["follows_description"],
            evaluation["references_ok"],
            evaluation["methodology_ok"],
        ]
    )

    return {"evaluation": evaluation}


def human_review(state: AssignmentState):
    decision = interrupt(
        {
            "draft": state["draft"],
            "question": "Do you approve this draft?",
            "options": ["approve", "request_changes"],
        }
    )

    return {"decisions": decision, "human_feedback": ""}


def route_after_human_review(
    state: AssignmentState,
) -> Literal["approved", "request_changes"]:
    if state["decisions"] == "approve":
        return "approved"

    return "request_changes"


def get_feedback(state: AssignmentState):
    human_feedback = interrupt(
        {"question": "What changes would you like?", "current_draft": state["draft"]}
    )
    return {"human_feedback": human_feedback}


OPTIMIZER_BASE_RULES = """
- Follow all original assignment requirements.
- Use only the provided research findings and sources.
- Do not invent facts, citations, sources, URLs, or statistics.
- Write in a clear, formal academic tone.
- Return only the complete revised assignment draft, with no explanation.
"""

AUTO_MODE_PROMPT = (
    """
You are an academic writing assistant that improves university assignment drafts.

Revise the draft to fix the issues listed in the Evaluator Feedback.

Rules:
- Address every issue mentioned in the evaluator feedback.
- Preserve parts of the draft that are already good.
"""
    + OPTIMIZER_BASE_RULES
)

HUMAN_EDIT_PROMPT = (
    """
You are an academic writing assistant making a TARGETED EDIT to a draft.

The student has requested specific changes. Apply exactly those changes.

Rules:
- Change ONLY the parts the Human Reviewer Feedback asks for.
- Every other section, heading, bullet, sentence and reference must stay
  word-for-word identical to the Current Draft.
- Do not remove, shorten, reorder or rewrite anything that was not requested.
- Do not make improvements nobody asked for.
"""
    + OPTIMIZER_BASE_RULES
)


def optimize_node(state: AssignmentState):
    human_feedback = (state.get("human_feedback") or "").strip()
    reference_line = ""

    if human_feedback:
        system_text = HUMAN_EDIT_PROMPT
        feedback_block = (
            f"Human Reviewer Feedback (apply exactly this):\n{human_feedback}"
        )
    else:
        system_text = AUTO_MODE_PROMPT
        feedback_block = f"Evaluator Feedback:\n{state['evaluation']['feedback']}"
        report = state["evaluation"].get("reference_check") or {}
        if report.get("status") in CHECKED_STATUSES:
            system_text += REFERENCE_AUTHORITY_RULES
            reference_line = "\n\n" + _reference_instruction(report)

    if state.get("sources"):
        system_text += CITATION_RULES
    system_message = SystemMessage(content=system_text)

    human_message = HumanMessage(
        content=f"""
Subject: {state["subject"]}
Topic: {state["topic"]}

Assignment Description:
{state["description"]}

Research Findings and Sources:
{state.get("research_results", "No research results available.")}

Current Draft:
{state["draft"]}

{feedback_block}{reference_line}

Return the complete revised draft now.
"""
    )

    response = optimizer_model.invoke([system_message, human_message]).content
    draft = extract_text(response)
    if not draft.strip():
        raise EmptyModelOutputError("Optimizer returned an empty draft.")

    result = {"draft": attach_references(draft, state.get("sources"))}
    if not human_feedback:  # sirf auto loop ginta hai
        result["iterations"] = state.get("iterations", 0) + 1
    return result


def export_assignment_node(state: AssignmentState):
    try:
        draft = state["draft"]
        topic = state["topic"]

        docx_path, pdf_path = export_assignment(
            draft, topic, deadline=state.get("deadline")
        )

        return {
            "docx_path": str(docx_path),
            "pdf_path": str(pdf_path) if pdf_path else None,
            "export_error": None,
        }

    except Exception as e:
        return {"docx_path": None, "pdf_path": None, "export_error": str(e)}


def route_after_evaluation(
    state: AssignmentState,
) -> Literal["optimize_node", "human_review"]:
    if state["evaluation"]["passed"]:
        return "human_review"
    elif only_manual_reference_problems(state["evaluation"]):
        # the optimizer cannot supply missing evidence; the student must check
        return "human_review"
    elif state.get("iterations", 0) < state["max_iterations"]:
        return "optimize_node"
    else:
        return "human_review"


def route_after_validation(state: AssignmentState) -> Literal["valid", "invalid"]:

    if state["is_valid"]:
        return "valid"

    return "invalid"


def route_after_optimize(
    state: AssignmentState,
) -> Literal["evaluate_node", "evaluate_after_human_edit"]:
    # agar yeh round human feedback par chala tha, seedha human ke paas jao
    if state.get("human_feedback"):
        return "evaluate_after_human_edit"
    return "evaluate_node"


builder = StateGraph(AssignmentState)

# Register nodes
builder.add_node("input_validation", input_validation)
builder.add_node(
    "research_node", research_node, retry_policy=RetryPolicy(max_attempts=3)
)
builder.add_node("generate_draft", generate_draft, retry_policy=LLM_RETRY)
builder.add_node("evaluate_node", evaluate_node, retry_policy=LLM_RETRY)
builder.add_node("evaluate_after_human_edit", evaluate_node, retry_policy=LLM_RETRY)
builder.add_node("human_review_node", human_review)
builder.add_node("get_feedback", get_feedback)
builder.add_node("optimize_node", optimize_node, retry_policy=LLM_RETRY)
builder.add_node("export_assignment_node", export_assignment_node)


# Start with input validation
builder.add_edge(START, "input_validation")

# Validation routing
builder.add_conditional_edges(
    "input_validation",
    route_after_validation,
    {
        "valid": "research_node",
        "invalid": END,
    },
)

# Research and draft generation
builder.add_edge("research_node", "generate_draft")
builder.add_edge("generate_draft", "evaluate_node")

# Evaluation routing
builder.add_conditional_edges(
    "evaluate_node",
    route_after_evaluation,
    {"optimize_node": "optimize_node", "human_review": "human_review_node"},
)

# Optimizer sends revised draft for re-evaluation
builder.add_conditional_edges(
    "optimize_node",
    route_after_optimize,
    {
        "evaluate_node": "evaluate_node",
        "evaluate_after_human_edit": "evaluate_after_human_edit",
    },
)

# Human-edited draft evaluation goes directly to human review
builder.add_edge("evaluate_after_human_edit", "human_review_node")
# Human review routing
builder.add_conditional_edges(
    "human_review_node",
    route_after_human_review,
    {
        "approved": "export_assignment_node",
        "request_changes": "get_feedback",
    },
)
builder.add_edge("get_feedback", "optimize_node")
builder.add_edge("export_assignment_node", END)

graph = builder.compile(checkpointer=checkpointer)


def start_assignment(form_data: dict):
    # form_data ko AssignmentState mein convert karo
    state = AssignmentState(
        topic=form_data.get("topic", ""),
        subject=form_data.get("subject", ""),
        deadline=form_data.get("deadline", ""),
        description=form_data.get("description", ""),
        max_iterations=int(form_data.get("max_iterations", 3)),
        validated_error=[],
        draft="",
        research_results="",
        sources=None,
        evaluation={},
        human_feedback="",
        iterations=0,
        decisions="",
        docx_path="",
        pdf_path="",
        is_valid=False,
        export_error=None,
    )

    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    result = graph.invoke(state, config=config)
    snapshot = graph.get_state(config)

    return snapshot.values, thread_id


def approve_assignment(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(Command(resume="approve"), config=config)
    snapshot = graph.get_state(config)
    return snapshot.values


def request_changes(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(Command(resume="request_changes"), config=config)
    snapshot = graph.get_state(config)
    return snapshot.values


def _find_feedback_checkpoint(config):
    """Current branch par peeche chal kar is round ka get_feedback checkpoint dhoondo.

    human_review_node pehle mil jaye to ruk jao, taake purane review round
    ka checkpoint galti se use na ho.
    """
    snapshot = graph.get_state(config)
    while snapshot is not None:
        if snapshot.next == ("get_feedback",):
            return snapshot
        if snapshot.next == ("human_review_node",):
            return None
        if not snapshot.parent_config:
            return None
        snapshot = graph.get_state(snapshot.parent_config)
    return None


def submit_human_feedback(thread_id: str, feedback: str):
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)

    # Pichli feedback submission beech mein fail hui thi: interrupt consume ho
    # chuka hai aur graph optimize/evaluate par ruka hai. Command(resume=...)
    # yahan purani feedback replay karta hai, is liye get_feedback checkpoint
    # se nayi branch banao jis mein nayi feedback ho (original draft par).
    if not snapshot.interrupts and {
        "optimize_node",
        "evaluate_after_human_edit",
    } & set(snapshot.next):
        feedback_checkpoint = _find_feedback_checkpoint(config)
        if feedback_checkpoint is None:
            raise RuntimeError(
                "Could not find the feedback checkpoint to retry from "
                f"(thread_id={thread_id})."
            )
        fork_config = graph.update_state(
            feedback_checkpoint.config,
            {"human_feedback": feedback},
            as_node="get_feedback",
        )
        graph.invoke(None, config=fork_config)
    else:
        result = graph.invoke(Command(resume=feedback), config=config)

    snapshot = graph.get_state(config)
    return snapshot.values


def restore_assignment(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}

    snapshot = graph.get_state(config)

    if not snapshot or not snapshot.values:
        return None

    state_values = snapshot.values
    pending_nodes = snapshot.next
    recovered = False

    # Workflow kis stage par pause hua tha?
    if "get_feedback" in pending_nodes:
        stage = "feedback"

    elif "human_review_node" in pending_nodes:
        stage = "review"

    elif not snapshot.interrupts and {
        "optimize_node",
        "evaluate_after_human_edit",
    } & set(pending_nodes):
        # Feedback run beech mein fail hua tha: user ko feedback page par wapas
        # bhejo, aur wohi draft/evaluation dikhao jo feedback dene se pehle tha.
        feedback_checkpoint = _find_feedback_checkpoint(config)

        if feedback_checkpoint is not None:
            state_values = feedback_checkpoint.values
            stage = "feedback"
            recovered = True
        else:
            stage = "input"

    elif state_values.get("docx_path") or state_values.get("export_error"):
        stage = "done"

    else:
        stage = "input"

    return {
        "values": state_values,
        "stage": stage,
        "recovered": recovered,
    }
