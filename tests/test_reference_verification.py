"""Tests for the deterministic reference check against retrieved Tavily sources.

Runs offline: Gemini and Tavily are faked, every SQLite / output path points
at a temporary directory, and outbound network connections are blocked.
Source fixtures are synthetic.

Run from the project root:
    uv run python -m unittest tests.test_reference_verification -v
"""

import os
import socket
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SRC = Path(__file__).resolve().parents[1] / "src"
PROJECT_ROOT = SRC.parent

b = None
_tmp = None
_old_cwd = None
_saver_conn = None

# ---------------------------------------------------------------
# Network guard (loopback only)
# ---------------------------------------------------------------
BLOCKED_NETWORK = []
_LOCAL_HOSTS = {None, "", "localhost", "127.0.0.1", "::1"}
_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_getaddrinfo = socket.getaddrinfo


def _guarded_connect(self, address):
    if isinstance(address, tuple) and address[0] not in _LOCAL_HOSTS:
        BLOCKED_NETWORK.append(address)
        raise OSError(f"Network blocked in tests: {address!r}")
    return _real_connect(self, address)


def _guarded_connect_ex(self, address):
    if isinstance(address, tuple) and address[0] not in _LOCAL_HOSTS:
        BLOCKED_NETWORK.append(address)
        raise OSError(f"Network blocked in tests: {address!r}")
    return _real_connect_ex(self, address)


def _guarded_getaddrinfo(host, *args, **kwargs):
    if host not in _LOCAL_HOSTS:
        BLOCKED_NETWORK.append(host)
        raise OSError(f"DNS lookup blocked in tests: {host!r}")
    return _real_getaddrinfo(host, *args, **kwargs)


def _assert_isolated(backend):
    export_module = sys.modules[backend.export_assignment.__module__]
    for what, p in (
        ("ASSIGNMENT_DB_PATH", backend.DB_PATH),
        ("ASSIGNMENT_OUTPUT_DIR", export_module.OUTPUT_DIR),
    ):
        p = Path(p).resolve()
        if p == PROJECT_ROOT or PROJECT_ROOT in p.parents:
            raise RuntimeError(
                f"Test isolation failure: {what} resolves to project path {p}"
            )


def setUpModule():
    global b, _tmp, _old_cwd, _saver_conn
    _tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    _old_cwd = os.getcwd()
    os.chdir(_tmp.name)
    socket.socket.connect = _guarded_connect
    socket.socket.connect_ex = _guarded_connect_ex
    socket.getaddrinfo = _guarded_getaddrinfo

    if "assignment_backend" in sys.modules:
        _assert_isolated(sys.modules["assignment_backend"])
    os.environ["ASSIGNMENT_DB_PATH"] = os.path.join(_tmp.name, "chatbot.db")
    os.environ["ASSIGNMENT_OUTPUT_DIR"] = os.path.join(_tmp.name, "output")
    os.environ.setdefault("GOOGLE_API_KEY", "test-dummy")
    os.environ.setdefault("TAVILY_API_KEY", "test-dummy")
    os.environ["LANGSMITH_TRACING"] = "false"

    sys.path.insert(0, str(SRC))
    import assignment_backend

    b = assignment_backend
    _assert_isolated(b)
    _saver_conn = sqlite3.connect(
        os.path.join(_tmp.name, "refcheck_checkpoints.db"), check_same_thread=False
    )


def tearDownModule():
    socket.socket.connect = _real_connect
    socket.socket.connect_ex = _real_connect_ex
    socket.getaddrinfo = _real_getaddrinfo
    if _saver_conn is not None:
        _saver_conn.close()
    os.chdir(_old_cwd)
    _tmp.cleanup()


# ---------------------------------------------------------------
# Synthetic sources and references
# ---------------------------------------------------------------
S4_TITLE = (
    "FRAUD DETECTION IN BANKING LEVERAGING AI TO IDENTIFY AND PREVENT "
    "FRAUDULENT ACTIVITIES IN REAL-TIME"
)
TAVILY_RAW = {
    "query": "q",
    "results": [
        {
            "title": "The Impact of Machine Learning on Fraud Detection | PDF",
            "url": "https://www.slideshare.net/slideshow/ml-fraud/123",
            "content": "Machine learning improves fraud detection in e-commerce.",
        },
        {
            "title": "(PDF) Analyzing Machine-Learning Techniques for Fraud",
            "url": "https://www.academia.edu/111/Analyzing_ML_Fraud",
            "content": "Classification and clustering both help to find fraud.",
        },
        {
            "title": "Fraud Detection: Leveraging AI to Identify Transaction Anomalies",
            "url": "https://ijecs.in/index.php/ijecs/article/view/1/2",
            "content": "Real-time anomaly detection reduces false positives.",
        },
        {
            "title": S4_TITLE,
            "url": "https://scholar.googleusercontent.com/scholar?q=cache%3Aabc&hl=en",
            "content": (
                "Supervised models classify transactions as fraudulent or\n\n"
                "legitimate based on historical data (Bergh & Junger,\n\n2018). "
                "Hybrid models identify anomalies in banking transactions "
                "(Hendri & Sari,\n\n2023). Deep Learning for Payment Security "
                "is discussed in related work."
            ),
        },
        {
            "title": "[PDF] Multi-Layered Machine Learning Approach for E-Commerce Fraud ...",
            "url": "https://computersciencejournal.org/wp-content/uploads/2-3.pdf",
            "content": "A multi-layered approach combines several models.",
        },
    ],
}

R1 = '[S1] "The Impact of Machine Learning on Fraud Detection". slideshare.net. https://www.slideshare.net/slideshow/ml-fraud/123'
R2 = '[S2] "Analyzing Machine Learning Techniques for Fraud". academia.edu. https://www.academia.edu/111/Analyzing_ML_Fraud'
R3 = '[S3] "Fraud Detection: Leveraging AI to Identify Transaction Anomalies". ijecs.in. https://ijecs.in/index.php/ijecs/article/view/1/2'
R4 = f'[S4] "{S4_TITLE}". scholar.googleusercontent.com. https://scholar.googleusercontent.com/scholar?q=cache%3Aabc&hl=en'
R5_TRUNCATED = '[S5] "Multi Layered Machine Learning Approach for E-Commerce Fraud Detection". computersciencejournal.org. https://computersciencejournal.org/wp-content/uploads/2-3.pdf'
SMITH = "Smith, J. (2021). *AI Fraud*."

DESC_REFS = "Write an assignment on fraud detection with credible academic references."
BODY = "Machine learning helps detect fraud [S1]. Anomaly detection reduces false positives [S3]."


def sources():
    return b.format_sources(TAVILY_RAW)[0]


def draft_with(refs, body=BODY):
    lines = "\n".join(f"- {r}" for r in refs)
    return f"# Fraud\n\n## Introduction\n{body}\n\n## References\n{lines}"


def classify(entry, srcs=None):
    return b._classify_entry(entry, srcs if srcs is not None else sources())


class Msg:
    def __init__(self, content):
        self.content = content


class FakeEval:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.messages = []

    def invoke(self, messages):
        self.messages.append(messages)
        values = dict(
            topic_relevance=True,
            follows_description=True,
            references_ok=True,
            methodology_ok=True,
            feedback="Good work.",
        )
        values.update(self.kwargs)
        return b.EvaluationSchema(**values)


class FakeModel:
    """Returns a fixed reply and records every prompt."""

    def __init__(self, reply):
        self.reply = reply
        self.messages = []

    def invoke(self, messages):
        self.messages.append(messages)
        return Msg(self.reply)


class Base(unittest.TestCase):
    def setUp(self):
        BLOCKED_NETWORK.clear()

    def tearDown(self):
        self.assertEqual(BLOCKED_NETWORK, [], "a test tried to reach the network")


# ---------------------------------------------------------------
# A. Numbered sources
# ---------------------------------------------------------------
class FormatSourcesTests(Base):
    def test_01_sources_are_numbered_and_formatted(self):
        srcs, text = b.format_sources(
            {
                "results": [
                    {"title": "A", "url": "https://a.org", "content": "x"},
                    {"title": "B"},
                ]
            }
        )
        self.assertEqual([s["id"] for s in srcs], ["S1", "S2"])
        self.assertEqual(srcs[1]["url"], "")
        self.assertIn("[S1] Title: A\nURL: https://a.org\nContent: x", text)
        self.assertIn("[S2] Title: B\nURL: (no URL)", text)

    def test_02_no_results(self):
        self.assertEqual(
            b.format_sources({"results": []}), ([], "No research results available.")
        )

    def test_62_url_as_title_becomes_no_title(self):
        srcs, text = b.format_sources(
            {
                "results": [
                    {
                        "title": "https://x.org/a.pdf",
                        "url": "https://x.org/a.pdf",
                        "content": "c",
                    }
                ]
            }
        )
        self.assertEqual(srcs[0]["title"], "")
        self.assertIn(
            "[S1] Title: (no title)\nURL: https://x.org/a.pdf\nContent: c", text
        )

    def test_63_build_references_from_markers(self):
        srcs = [
            {
                "id": "S1",
                "title": "Digital twins in smart cities",
                "url": "https://www.doi.org/10.1007/abc",
                "content": "",
            },
            {
                "id": "S3",
                "title": "",
                "url": "https://ijrpr.com/uploads/IJRPR38018.pdf",
                "content": "",
            },
        ]
        body = "Digital twins help cities [S1]. Traffic is managed [S3]. Again [S1]. Unknown [S9]."
        self.assertEqual(
            b.build_references(body, srcs),
            "## References\n"
            '- [S1] "Digital twins in smart cities". doi.org. https://www.doi.org/10.1007/abc\n'
            "- [S3] ijrpr.com. https://ijrpr.com/uploads/IJRPR38018.pdf",
        )

    def test_64_build_references_reads_grouped_citations(self):
        srcs = [
            {"id": "S1", "title": "A", "url": "https://a.org/x", "content": ""},
            {"id": "S5", "title": "B", "url": "https://b.org/y", "content": ""},
        ]
        body = "Sensors capture live data [S1, S5]."
        refs = b.build_references(body, srcs)
        self.assertIn("[S1]", refs)
        self.assertIn("[S5]", refs)


# ---------------------------------------------------------------
# B. Exact normalised title matching
# ---------------------------------------------------------------
class TitleTests(Base):
    def test_03_exact_after_normalisation_matches(self):
        entry = (
            "[S1] “THE IMPACT OF MACHINE LEARNING ON FRAUD DETECTION”. slideshare.net. "
            "https://slideshare.net/slideshow/ml-fraud/123/"
        )
        self.assertEqual(classify(entry)["verdict"], b.MATCHED_RETRIEVED_SOURCE)
        # hyphen vs space, "(PDF)" tag on the source title
        self.assertEqual(classify(R2)["verdict"], b.MATCHED_RETRIEVED_SOURCE)

    def test_04_shorter_title_is_mismatch(self):
        entry = R4.replace(" IN REAL-TIME", "")
        result = classify(entry)
        self.assertEqual(result["verdict"], b.METADATA_MISMATCH)
        self.assertIn(
            "does not match the page title of S4", " ".join(result["reasons"])
        )

    def test_05_longer_title_is_mismatch(self):
        entry = R1.replace('Fraud Detection"', 'Fraud Detection in Banks"')
        self.assertEqual(classify(entry)["verdict"], b.METADATA_MISMATCH)

    def test_06_truncated_source_title_needs_manual_verification(self):
        result = classify(R5_TRUNCATED)
        self.assertEqual(result["verdict"], b.NEEDS_MANUAL_VERIFICATION)
        self.assertIn("cut off", " ".join(result["reasons"]))

    def test_07_truncated_source_title_with_other_title_is_mismatch(self):
        entry = R5_TRUNCATED.replace("Multi Layered", "Deep")
        self.assertEqual(classify(entry)["verdict"], b.METADATA_MISMATCH)

    def test_08_title_without_quotes_or_italics_is_incomplete(self):
        entry = "[S3] Fraud Detection: Leveraging AI to Identify Transaction Anomalies. https://ijecs.in/index.php/ijecs/article/view/1/2"
        result = classify(entry)
        self.assertEqual(result["verdict"], b.INCOMPLETE_REFERENCE)
        self.assertIn("missing the page title in quotes", result["reasons"])

    def test_61_exact_copy_with_pdf_tag_matches(self):
        entry = '[S2] "(PDF) Analyzing Machine-Learning Techniques for Fraud". academia.edu. https://www.academia.edu/111/Analyzing_ML_Fraud'
        result = classify(entry)
        self.assertEqual(result["verdict"], b.MATCHED_RETRIEVED_SOURCE)


# ---------------------------------------------------------------
# C. Missing versus contradictory metadata
# ---------------------------------------------------------------
class MetadataTests(Base):
    def test_09_unconfirmed_authors_need_manual_verification(self):
        result = classify("Doe, J. (2021). " + R3)
        self.assertEqual(result["verdict"], b.NEEDS_MANUAL_VERIFICATION)
        self.assertIn(
            "details not shown in the search results", " ".join(result["reasons"])
        )

    def test_10_authors_of_a_cited_work_are_a_mismatch(self):
        result = classify("Bergh, A., & Junger, M. (2018). " + R4)
        self.assertEqual(result["verdict"], b.METADATA_MISMATCH)
        self.assertIn("belong to a work cited inside S4", " ".join(result["reasons"]))

    def test_11_published_date_contradiction(self):
        raw = {"results": [dict(TAVILY_RAW["results"][2], published_date="2022-05-01")]}
        srcs = b.format_sources(raw)[0]
        entry = R3.replace("[S3]", "[S1]") + " (2019)."
        result = classify(entry, srcs)
        self.assertEqual(result["verdict"], b.METADATA_MISMATCH)
        self.assertIn("differs from the publication date", " ".join(result["reasons"]))

    def test_12_marker_and_url_of_different_sources(self):
        entry = R3.replace(
            "https://ijecs.in/index.php/ijecs/article/view/1/2",
            "https://www.academia.edu/111/Analyzing_ML_Fraud",
        )
        self.assertEqual(classify(entry)["verdict"], b.METADATA_MISMATCH)

    def test_13_exact_title_without_number_and_url_is_incomplete(self):
        result = classify(
            '"The Impact of Machine Learning on Fraud Detection". slideshare.net.'
        )
        self.assertEqual(result["verdict"], b.INCOMPLETE_REFERENCE)
        self.assertEqual(result["source"], "S1")
        self.assertIn("missing the exact URL of S1", result["reasons"])
        self.assertIn("missing the source number [S1]", result["reasons"])


# ---------------------------------------------------------------
# D. Web page titles versus paper titles, mentions
# ---------------------------------------------------------------
class MentionTests(Base):
    def test_14_page_title_presented_as_paper_needs_manual_verification(self):
        entry = (
            '[S2] Smith, A. (2020). "Analyzing Machine Learning Techniques for Fraud". '
            "Journal of Fraud Studies, 4(2). https://www.academia.edu/111/Analyzing_ML_Fraud"
        )
        result = classify(entry)
        self.assertEqual(result["verdict"], b.NEEDS_MANUAL_VERIFICATION)
        self.assertNotEqual(result["verdict"], b.MATCHED_RETRIEVED_SOURCE)

    def test_15_title_only_inside_source_text_is_possible_mention(self):
        result = classify('"Deep Learning for Payment Security". (n.d.).')
        self.assertEqual(result["verdict"], b.POSSIBLE_MENTION)
        self.assertEqual(result["mentioned_in"], "S4")

    def test_16_bergh_without_url_is_secondary_mention(self):
        entry = (
            "Bergh, A., & Junger, M. (2018). *Fraud Detection in Banking: Leveraging AI "
            "to Identify and Prevent Fraudulent Activities.*"
        )
        result = classify(entry)
        reasons = " ".join(result["reasons"])
        self.assertEqual(result["verdict"], b.SECONDARY_MENTION)
        self.assertIn("(Bergh & Junger, 2018, as cited in [S4])", reasons)
        self.assertIn("title appears to come from the page title of S4", reasons)

    def test_17_bergh_with_s4_url_is_mismatch(self):
        entry = (
            "[S4] Bergh, A., & Junger, M. (2018). *Fraud Detection in Banking: Leveraging AI "
            "to Identify and Prevent Fraudulent Activities.* "
            "https://scholar.googleusercontent.com/scholar?q=cache%3Aabc&hl=en"
        )
        result = classify(entry)
        reasons = " ".join(result["reasons"])
        self.assertEqual(result["verdict"], b.METADATA_MISMATCH)
        self.assertIn("does not match the page title of S4", reasons)
        self.assertIn("belong to a work cited inside S4", reasons)

    def test_18_hendri_is_secondary_mention_with_unknown_title(self):
        entry = (
            "Hendri, P., & Sari, D. (2023). *Machine Learning Approaches to Anomaly "
            "Detection in Banking Transactions.*"
        )
        result = classify(entry)
        self.assertEqual(result["verdict"], b.SECONDARY_MENTION)
        self.assertIn(
            "its title was not found in the retrieved evidence", result["reasons"]
        )

    def test_19_surname_only_is_possible_mention(self):
        self.assertEqual(
            classify("Bergh, A. (2020). *Fraud Analytics*.")["verdict"],
            b.POSSIBLE_MENTION,
        )

    def test_20_names_too_far_apart_is_possible_mention(self):
        srcs = b.format_sources(
            {
                "results": [
                    {
                        "title": "T",
                        "url": "https://t.org",
                        "content": (
                            "Bergh wrote about fraud detection in many banks across several "
                            "countries over a long decade, and Junger 2018 extended it."
                        ),
                    }
                ]
            }
        )[0]
        result = classify("Bergh, A., & Junger, M. (2018). *Something*.", srcs)
        self.assertEqual(result["verdict"], b.POSSIBLE_MENTION)

    def test_21_no_evidence_is_unverifiable_not_fabricated(self):
        result = classify(SMITH)
        self.assertEqual(result["verdict"], b.UNVERIFIABLE)
        self.assertIn(
            "not found in the retrieved Tavily evidence", result["reasons"][0]
        )
        self.assertNotIn("fabricat", " ".join(result["reasons"]).lower())


# ---------------------------------------------------------------
# E. In-text citations, missing section, status
# ---------------------------------------------------------------
class ReportTests(Base):
    def report(self, draft, description=DESC_REFS, srcs="default"):
        return b.verify_references(
            draft, sources() if srcs == "default" else srcs, description
        )

    def test_22_as_cited_in_rules(self):
        refs = [R1, R3, R4]
        ok = (
            BODY
            + " Supervised models are common (Bergh & Junger, 2018, as cited in [S4])."
        )
        self.assertEqual(self.report(draft_with(refs, ok))["status"], "matched")

        direct = BODY + " Supervised models are common (Bergh & Junger, 2018) [S4]."
        rep = self.report(draft_with(refs, direct))
        self.assertEqual(rep["status"], "failed")
        self.assertIn(
            "presented as if it were retrieved directly", rep["problems"][0]["message"]
        )

        wrong = (
            BODY
            + " Supervised models are common (Bergh & Junger, 2018, as cited in [S1])."
        )
        rep = self.report(draft_with(refs, wrong))
        self.assertIn(
            "is not found in S1", " ".join(p["message"] for p in rep["problems"])
        )

    def test_23_unknown_marker_and_uncited_entry(self):
        rep = self.report(draft_with([R1], BODY + " More [S9]."))
        messages = " ".join(p["message"] for p in rep["problems"])
        self.assertIn("[S9] does not match any retrieved source", messages)
        self.assertIn("[S3] is cited in the text but has no References entry", messages)

    def test_24_missing_references_section_when_required(self):
        rep = self.report("# Fraud\n\nNo citations here.")
        self.assertEqual(rep["status"], "failed")
        self.assertIn("no References section", rep["problems"][0]["message"])

    def test_25_empty_references_section(self):
        rep = self.report("# Fraud\n\nText.\n\n## References\n\n## Appendix\nA.")
        self.assertEqual(rep["status"], "failed")
        self.assertEqual(
            rep["problems"][0]["message"], "The References section is empty."
        )

    def test_26_not_required_and_no_citations_is_not_applicable(self):
        self.assertEqual(
            self.report("# T\n\nPlain text.", description="Write 500 words.")["status"],
            "not_applicable",
        )

    def test_27_saved_session_without_sources_is_skipped(self):
        self.assertEqual(
            b.verify_references(draft_with([SMITH]), None, DESC_REFS)["status"],
            "skipped_legacy",
        )

    def test_28_status_manual_only_versus_mixed(self):
        rep = self.report(draft_with([R1, R3, R5_TRUNCATED]))
        self.assertEqual(rep["status"], "needs_manual_verification")
        self.assertTrue(all(p["kind"] == "manual" for p in rep["problems"]))
        rep = self.report(draft_with([R1, R3, R5_TRUNCATED, SMITH]))
        self.assertEqual(rep["status"], "failed")

    def test_29_matched_report_and_wording(self):
        rep = self.report(draft_with([R1, R3]))
        self.assertEqual(rep["status"], "matched")
        self.assertEqual(
            b.reference_check_text(rep),
            "All 2 references match the retrieved Tavily sources (S1, S3).",
        )

    def test_30_no_verified_or_fabricated_wording(self):
        bad = draft_with(
            [
                R1,
                SMITH,
                R5_TRUNCATED,
                "Bergh, A. (2020). *X*.",
                "[S9] x",
                "Hendri, P., & Sari, D. (2023). *Y*.",
            ],
            BODY + " (Brown, 2019) [S7].",
        )
        rep = self.report(bad)
        texts = [b.reference_check_text(rep), b._reference_instruction(rep)]
        texts += [r for e in rep["entries"] for r in e["reasons"]]
        for text in texts:
            self.assertNotIn("verified", text.lower())
            self.assertNotIn("fabricat", text.lower())


# ---------------------------------------------------------------
# F. evaluate_node: code-authoritative references_ok
# ---------------------------------------------------------------
class EvaluateNodeTests(Base):
    def state(self, draft, srcs="default", description=DESC_REFS):
        return {
            "subject": "S",
            "topic": "T",
            "description": description,
            "research_results": "R",
            "sources": sources() if srcs == "default" else srcs,
            "draft": draft,
        }

    def evaluate(self, state, **llm):
        fake = FakeEval(**llm)
        with patch.object(b, "evaluator_llm", fake):
            return b.evaluate_node(state)["evaluation"], fake

    def test_31_code_overrides_llm_true(self):
        ev, _ = self.evaluate(
            self.state(draft_with([R1, R3, SMITH])), references_ok=True
        )
        self.assertFalse(ev["references_ok"])
        self.assertTrue(ev["references_llm_ok"])
        self.assertFalse(ev["passed"])
        self.assertIn(
            "Automated reference check (authoritative for references):", ev["feedback"]
        )
        self.assertIn("Smith, J. (2021)", ev["feedback"])

    def test_32_code_overrides_llm_false_and_keeps_its_comment_separate(self):
        ev, fake = self.evaluate(
            self.state(draft_with([R1, R3])),
            references_ok=False,
            feedback="Well structured.",
            references_feedback="The references look invented.",
        )
        self.assertTrue(ev["references_ok"])
        self.assertFalse(ev["references_llm_ok"])
        self.assertTrue(ev["passed"])
        self.assertEqual(ev["references_llm_feedback"], "The references look invented.")
        self.assertNotIn("look invented", ev["feedback"])
        self.assertTrue(
            ev["feedback"].startswith("General evaluator feedback:\nWell structured.")
        )
        self.assertTrue(
            ev["feedback"].endswith(
                "All 2 references match the retrieved Tavily sources (S1, S3)."
            )
        )
        self.assertIn(b.EVALUATOR_REFERENCE_RULES, fake.messages[0][0].content)
        self.assertIn(
            "words):**", fake.messages[0][1].content
        )  # human message layout unchanged

    def test_33_saved_session_without_sources_keeps_llm_result(self):
        ev, fake = self.evaluate(
            self.state(draft_with([SMITH]), srcs=None),
            references_ok=True,
            feedback="Fine.",
            references_feedback="Refs look fine.",
        )
        self.assertTrue(ev["references_ok"])
        self.assertNotIn("references_llm_ok", ev)
        self.assertEqual(ev["reference_check"]["status"], "skipped_legacy")
        self.assertTrue(
            ev["feedback"].startswith(
                "Fine.\n\nRefs look fine.\n\nNote: references were not machine-checked"
            )
        )
        self.assertNotIn(b.EVALUATOR_REFERENCE_RULES, fake.messages[0][0].content)

    def test_34_not_applicable_keeps_existing_feedback(self):
        ev, _ = self.evaluate(
            self.state("Plain text.", description="Write 500 words."),
            references_ok=False,
            feedback="ok",
        )
        self.assertEqual(ev["reference_check"]["status"], "not_applicable")
        self.assertFalse(ev["references_ok"])
        self.assertEqual(ev["feedback"], "ok")

    def test_35_schema_default_keeps_existing_fakes_working(self):
        result = b.EvaluationSchema(
            topic_relevance=True,
            follows_description=True,
            references_ok=True,
            methodology_ok=True,
            feedback="x",
        )
        self.assertEqual(result.references_feedback, "")


# ---------------------------------------------------------------
# G. Prompts
# ---------------------------------------------------------------
class PromptTests(Base):
    def base_state(self, **extra):
        state = {
            "subject": "S",
            "topic": "T",
            "description": "D",
            "research_results": "R",
            "draft": "OLD DRAFT",
            "human_feedback": "",
            "iterations": 0,
            "evaluation": {"feedback": "needs work"},
        }
        state.update(extra)
        return state

    def optimize(self, state):
        fake = FakeModel("NEW DRAFT")
        with patch.object(b, "optimizer_model", fake):
            b.optimize_node(state)
        return fake.messages[0][0].content, fake.messages[0][1].content

    def test_36_generate_draft_adds_citation_rules_only_with_sources(self):
        for srcs, expected in ((sources(), True), ([], False), (None, False)):
            fake = FakeModel("D")
            with patch.object(b, "generate_draft_model", fake):
                b.generate_draft(self.base_state(sources=srcs))
            self.assertEqual(b.CITATION_RULES in fake.messages[0][0].content, expected)

    def test_37_saved_session_optimizer_prompt_unchanged(self):
        system, human = self.optimize(
            self.base_state()
        )  # no sources, no reference_check
        self.assertEqual(system, b.AUTO_MODE_PROMPT)
        self.assertNotIn("Reference instruction", human)
        self.assertIn(
            "Current Draft:\nOLD DRAFT\n\nEvaluator Feedback:\nneeds work\n\nReturn",
            human,
        )

    def test_38_not_applicable_gets_citation_rules_but_no_authority_rules(self):
        state = self.base_state(
            sources=sources(),
            evaluation={
                "feedback": "x",
                "reference_check": {"status": "not_applicable"},
            },
        )
        system, human = self.optimize(state)
        self.assertEqual(system, b.AUTO_MODE_PROMPT + b.CITATION_RULES)
        self.assertNotIn("Reference instruction", human)

    def test_39_human_edit_mode_gets_no_reference_instruction(self):
        rep = b.verify_references(draft_with([R1, R3]), sources(), DESC_REFS)
        state = self.base_state(
            sources=sources(),
            human_feedback="Expand the methodology.",
            evaluation={"feedback": "x", "reference_check": rep},
        )
        system, human = self.optimize(state)
        self.assertEqual(system, b.HUMAN_EDIT_PROMPT + b.CITATION_RULES)
        self.assertNotIn("Reference instruction", human)

    def test_40_failed_instruction_lists_only_code_problems(self):
        rep = b.verify_references(
            draft_with([R1, R3, SMITH, R5_TRUNCATED]), sources(), DESC_REFS
        )
        state = self.base_state(
            sources=sources(),
            evaluation={
                "feedback": "General: references look invented.",
                "reference_check": rep,
            },
        )
        system, human = self.optimize(state)
        self.assertIn(b.REFERENCE_AUTHORITY_RULES, system)
        block = human.split("Reference instruction: FIX ONLY", 1)[1].split(
            "\n\nReturn", 1
        )[0]
        fix = [p["message"] for p in rep["problems"] if p["kind"] == "fix"]
        manual = [p["message"] for p in rep["problems"] if p["kind"] == "manual"]
        listed = [line[2:] for line in block.splitlines() if line.startswith("- ")]
        self.assertEqual(listed, fix + manual)
        self.assertIn("DO NOT CHANGE these references", block)


# ---------------------------------------------------------------
# H. Routing and full workflow (temporary graph, faked models)
# ---------------------------------------------------------------
class RoutingTests(Base):
    def route(self, **evaluation):
        values = dict(
            topic_relevance=True,
            follows_description=True,
            methodology_ok=True,
            references_ok=True,
            passed=False,
        )
        values.update(evaluation)
        return b.route_after_evaluation(
            {"evaluation": values, "iterations": 0, "max_iterations": 2}
        )

    def test_41_route_after_evaluation(self):
        manual = {"status": "needs_manual_verification"}
        self.assertEqual(
            self.route(references_ok=False, reference_check=manual), "human_review"
        )
        self.assertEqual(
            self.route(
                references_ok=False, follows_description=False, reference_check=manual
            ),
            "optimize_node",
        )
        self.assertEqual(
            self.route(references_ok=False, reference_check={"status": "failed"}),
            "optimize_node",
        )
        self.assertEqual(
            self.route(references_ok=False), "optimize_node"
        )  # saved session
        self.assertEqual(self.route(follows_description=False), "optimize_node")

    def run_workflow(self, draft, **llm):
        from langgraph.checkpoint.sqlite import SqliteSaver

        saver = SqliteSaver(_saver_conn)
        saver.setup()
        opt = FakeModel(draft)
        with (
            patch.object(b, "graph", b.builder.compile(checkpointer=saver)),
            patch.object(b, "generate_draft_model", FakeModel(draft)),
            patch.object(b, "optimizer_model", opt),
            patch.object(b, "evaluator_llm", FakeEval(**llm)),
            patch.object(
                type(b.search_tool), "invoke", lambda self, payload, *a, **k: TAVILY_RAW
            ),
        ):
            values, tid = b.start_assignment(
                {
                    "topic": "T",
                    "subject": "S",
                    "deadline": "2026-12-01",
                    "description": DESC_REFS,
                    "max_iterations": 1,
                }
            )
            snapshot = b.graph.get_state({"configurable": {"thread_id": tid}})
        return values, snapshot, opt

    def test_42_sources_are_stored_in_state(self):
        values, _, _ = self.run_workflow(draft_with([R1, R3]))
        self.assertEqual(
            [s["id"] for s in values["sources"]], ["S1", "S2", "S3", "S4", "S5"]
        )
        self.assertTrue(values["research_results"].startswith("[S1] Title: "))

    def test_43_model_written_references_are_replaced(self):
        # The model listed S5 and a made-up Smith entry, but the body cites
        # only S1 and S3: References are rebuilt from the body in code.
        values, snapshot, opt = self.run_workflow(
            draft_with([R1, R3, R5_TRUNCATED, SMITH])
        )
        refs = values["draft"].split("## References", 1)[1]
        self.assertIn("[S1]", refs)
        self.assertIn("[S3]", refs)
        self.assertNotIn("[S5]", values["draft"])
        self.assertNotIn("Smith, J.", values["draft"])
        self.assertTrue(values["evaluation"]["references_ok"])
        self.assertEqual(opt.messages, [])
        self.assertEqual(snapshot.next, ("human_review_node",))

    def test_44_manual_plus_other_failure_keeps_optimizer_flow(self):
        body = BODY + " One study agrees (Smith, 2020)."
        _, snapshot, opt = self.run_workflow(
            draft_with([R1, R3], body), follows_description=False
        )
        self.assertEqual(len(opt.messages), 1)
        self.assertIn(
            "Reference instruction: DO NOT CHANGE these references",
            opt.messages[0][1].content,
        )
        self.assertEqual(snapshot.next, ("human_review_node",))

    def test_45_fixable_problem_goes_to_optimizer_with_fix_only(self):
        body = BODY + " More evidence [S9]."
        _, _, opt = self.run_workflow(draft_with([R1, R3], body))
        self.assertEqual(len(opt.messages), 1)
        human = opt.messages[0][1].content
        self.assertIn("Reference instruction: FIX ONLY", human)
        self.assertIn("[S9] does not match any retrieved source", human)

    def test_46_optimizer_told_to_preserve_references_when_check_passes(self):
        complaint = "The references look invented; replace them."
        values, _, opt = self.run_workflow(
            draft_with([R1, R3]),
            references_ok=False,
            follows_description=False,
            feedback=complaint + " Also add the required word count.",
        )
        ev = values["evaluation"]
        self.assertTrue(ev["references_ok"])
        self.assertFalse(ev["references_llm_ok"])
        feedback = ev["feedback"]
        general = feedback.index("General evaluator feedback:")
        said = feedback.index(complaint)
        automated = feedback.index(
            "Automated reference check (authoritative for references):"
        )
        self.assertLess(general, said)
        self.assertLess(said, automated)
        self.assertIn(
            "All 2 references match the retrieved Tavily sources", feedback[automated:]
        )

        self.assertEqual(len(opt.messages), 1)
        system, human = opt.messages[0][0].content, opt.messages[0][1].content
        self.assertIn(b.REFERENCE_AUTHORITY_RULES, system)
        self.assertIn(
            "Reference instruction: PRESERVE the References section and all in-text "
            "citations exactly as they are.",
            human,
        )
        self.assertNotIn("FIX ONLY", human)
        self.assertNotIn("DO NOT CHANGE", human)


# ---------------------------------------------------------------
# I. Review fixes: entry parsing, non-citations, extra URLs
# ---------------------------------------------------------------
class ReviewFixTests(Base):
    def test_47_plain_line_references_are_separate_entries(self):
        draft = f"# Fraud\n\n{BODY}\n\n## References\n{R1}\n{R3}"
        rep = b.verify_references(draft, sources(), DESC_REFS)
        self.assertEqual(rep["status"], "matched")
        self.assertEqual([e["source"] for e in rep["entries"]], ["S1", "S3"])

    def test_48_ieee_entries_and_indented_continuation(self):
        draft = f"# Fraud\n\n{BODY}\n\n## References\n[1] {R1}\n[2] {R3}"
        rep = b.verify_references(draft, sources(), DESC_REFS)
        self.assertEqual(rep["status"], "matched")
        self.assertEqual([e["source"] for e in rep["entries"]], ["S1", "S3"])

        wrapped = R1.replace(" https://", "\n    https://")  # URL on an indented line
        draft = f"# Fraud\n\n{BODY}\n\n## References\n- {wrapped}\n- {R3}"
        rep = b.verify_references(draft, sources(), DESC_REFS)
        self.assertEqual(len(rep["entries"]), 2)
        self.assertEqual(rep["status"], "matched")

    def test_49_regulation_name_with_year_is_not_a_citation(self):
        # Visa / Mastercard moved to test 57: they now need manual verification
        text = " The rules changed (GDPR, 2018)."
        rep = b.verify_references(
            draft_with([R1, R3], BODY + text), sources(), DESC_REFS
        )
        self.assertEqual(rep["status"], "matched")
        self.assertEqual(rep["problems"], [])

        # on its own it does not make references required
        rep = b.verify_references("# T\n\n" + text, sources(), "Write 500 words.")
        self.assertEqual(rep["status"], "not_applicable")

    def test_50_genuine_author_year_citations_are_still_detected(self):
        cases = {
            "(Smith & Lee, 2020)": "was not found in the retrieved Tavily evidence",
            "(Smith et al., 2020)": "was not found in the retrieved Tavily evidence",
            "Brown and Green (2019)": "was not found in the retrieved Tavily evidence",
            "(Smith, J., 2021)": "was not found in the retrieved Tavily evidence",
            "(Bergh, 2018)": "presented as if it were retrieved directly",  # evidence in S4
        }
        for citation, expected in cases.items():
            with self.subTest(citation=citation):
                body = BODY + f" One study agrees {citation}."
                rep = b.verify_references(
                    draft_with([R1, R3], body), sources(), DESC_REFS
                )
                self.assertEqual(rep["status"], "failed")
                self.assertIn(expected, " ".join(p["message"] for p in rep["problems"]))

        # a genuine citation alone still makes references required
        rep = b.verify_references(
            "# T\n\nOne study agrees (Smith & Lee, 2020).",
            sources(),
            "Write 500 words.",
        )
        self.assertEqual(rep["status"], "failed")
        self.assertIn("no References section", rep["problems"][0]["message"])

    def test_51_extra_doi_is_manual_not_mismatch(self):
        result = classify(R3 + " https://doi.org/10.1000/xyz123")
        self.assertEqual(result["verdict"], b.NEEDS_MANUAL_VERIFICATION)
        self.assertIn(
            'additional URL not among the retrieved sources: "https://doi.org/10.1000/xyz123"',
            result["reasons"],
        )

    def test_52_wrong_url_is_still_a_mismatch(self):
        result = classify(
            R3.replace(
                "https://ijecs.in/index.php/ijecs/article/view/1/2",
                "https://example.org/other",
            )
        )
        self.assertEqual(result["verdict"], b.METADATA_MISMATCH)
        self.assertIn("the URL is not the URL of S3", result["reasons"])


# ---------------------------------------------------------------
# J. Possible citations (Tier C): manual, never silently passed
# ---------------------------------------------------------------
POSSIBLE = "looks like a citation"


class PossibleCitationTests(Base):
    def check(self, text, draft=None, description=DESC_REFS):
        draft = draft if draft is not None else draft_with([R1, R3], BODY + " " + text)
        return b.verify_references(draft, sources(), description)

    def assert_manual_note(self, text):
        rep = self.check(text)
        self.assertEqual(rep["status"], "needs_manual_verification", text)
        self.assertEqual(len(rep["problems"]), 1, text)
        self.assertEqual(rep["problems"][0]["kind"], "manual", text)
        self.assertIn(POSSIBLE, rep["problems"][0]["message"], text)
        self.assertNotIn("fabricat", rep["problems"][0]["message"].lower())

    def test_53_single_author_bracket_citations_need_manual_check(self):
        for text in (
            "One study agrees (Smith, 2020).",
            "One study agrees (Johnson, 2021, p. 4).",
        ):
            with self.subTest(text=text):
                self.assert_manual_note(text)

    def test_54_narrative_citations_with_and_without_reporting_verb(self):
        for text in (
            "Smith (2020) built a model.",
            "Klarna (2022) launched a fraud system.",
        ):
            with self.subTest(text=text):
                self.assert_manual_note(text)

    def test_55_lone_possible_citation_is_not_not_applicable(self):
        rep = self.check(
            "",
            draft="# T\n\nOne study agrees (Smith, 2020).",
            description="Write 500 words.",
        )
        self.assertEqual(rep["status"], "needs_manual_verification")
        self.assertEqual([p["kind"] for p in rep["problems"]], ["manual"])

    def test_56_exact_regulation_names_are_ignored(self):
        texts = (
            "The rules changed (GDPR, 2018).",
            "Card data is protected (PCI DSS, 2022).",
            "Under the rules, the Sarbanes-Oxley Act (2002) requires audits.",
            "Basel III (2010) set capital rules.",
        )
        for text in texts:
            with self.subTest(text=text):
                rep = self.check(text)
                self.assertEqual(rep["status"], "matched")
                self.assertEqual(rep["problems"], [])
        rep = self.check(
            "", draft="# T\n\n" + " ".join(texts), description="Write 500 words."
        )
        self.assertEqual(rep["status"], "not_applicable")

    def test_57_organisations_and_places_need_manual_check(self):
        for text in (
            "Card payments grew (Visa, 2023).",
            "Mastercard (2019) launched a new fraud tool.",
            "In Europe (2020), losses rose.",
        ):
            with self.subTest(text=text):
                self.assert_manual_note(text)

    def test_58_only_exact_regulation_names_are_ignored(self):
        for text in (
            "Studies agree (GDPR researchers, 2018).",
            "Under GDPR, Smith (2020) argued for stricter rules.",
            "GDPR compliance was studied (Smith, 2020).",
        ):
            with self.subTest(text=text):
                self.assert_manual_note(text)

    def test_59_possible_citation_routing_and_optimizer_protection(self):
        draft = draft_with([R1, R3], BODY + " One study agrees (Smith, 2020).")

        values, snapshot, opt = RoutingTests.run_workflow(self, draft)
        ev = values["evaluation"]
        self.assertEqual(ev["reference_check"]["status"], "needs_manual_verification")
        self.assertFalse(ev["references_ok"])
        self.assertFalse(ev["passed"])
        self.assertEqual(snapshot.next, ("human_review_node",))
        self.assertEqual(opt.messages, [])

        _, _, opt = RoutingTests.run_workflow(self, draft, follows_description=False)
        self.assertEqual(len(opt.messages), 1)
        human = opt.messages[0][1].content
        block = human.split("Reference instruction: DO NOT CHANGE these references", 1)[
            1
        ]
        self.assertIn("(Smith, 2020)", block)
        self.assertNotIn("FIX ONLY", human)

    def test_60_loose_bracket_stays_manual_even_with_source_evidence(self):
        srcs = b.format_sources(
            {
                "results": [
                    {
                        "title": "Card Fraud Trends",
                        "url": "https://fed.example.org/fraud",
                        "content": "The Federal Reserve noted in 2021 that card fraud rose sharply.",
                    }
                ]
            }
        )[0]
        entry = (
            '[S1] "Card Fraud Trends". fed.example.org. https://fed.example.org/fraud'
        )
        draft = draft_with(
            [entry], "Card fraud rose [S1]. Losses grew (Federal Reserve report, 2021)."
        )
        rep = b.verify_references(draft, srcs, DESC_REFS)

        self.assertEqual(rep["status"], "needs_manual_verification")
        self.assertEqual(len(rep["problems"]), 1)
        self.assertEqual(rep["problems"][0]["kind"], "manual")
        self.assertIn(
            "possible mention in S1 / needs verification", rep["problems"][0]["message"]
        )
        instruction = b._reference_instruction(rep)
        self.assertIn("DO NOT CHANGE these references", instruction)
        self.assertNotIn("FIX ONLY", instruction)
        self.assertNotIn("as cited in", instruction)  # no automatic rewrite suggested


if __name__ == "__main__":
    unittest.main()
