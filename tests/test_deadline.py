"""Regression tests for Problem 5: the deadline is used only as export metadata.

Offline: Gemini and Tavily are mocked; every SQLite / output path points at a
temporary directory (the real chatbot.db and output/ are never touched).

Run from the project root:
    uv run python -m unittest discover -s tests -v
"""

import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SRC = Path(__file__).resolve().parents[1] / "src"

b = None   # assignment_backend
ex = None  # export_assignment module actually used by the backend
_tmp = None
_old_cwd = None

DEADLINE = "2031-07-19"            # unusual date: cannot match prompt text by accident
DEADLINE_TEXT = "19 July 2031"
DEADLINE_LINE = f"Submission deadline: {DEADLINE_TEXT}"

DRAFT = "# My Title\n\n## Introduction\n\nBody paragraph one.\n\n- bullet a\n1. numbered b"


PROJECT_ROOT = SRC.parent


def _assert_isolated(backend):
    """Abort if the backend's DB or output dir resolves inside the project."""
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
    global b, ex, _tmp, _old_cwd
    _tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    _old_cwd = os.getcwd()
    os.chdir(_tmp.name)

    # Backend already imported in this process (e.g. by another test module)?
    # Refuse to run if it was imported with real project paths.
    if "assignment_backend" in sys.modules:
        _assert_isolated(sys.modules["assignment_backend"])

    # Must be set before the first import: the backend resolves both paths
    # at import time. Direct assignment so a shell value can't leak in.
    os.environ["ASSIGNMENT_DB_PATH"] = os.path.join(_tmp.name, "chatbot.db")
    os.environ["ASSIGNMENT_OUTPUT_DIR"] = os.path.join(_tmp.name, "output")
    os.environ.setdefault("GOOGLE_API_KEY", "test-dummy")
    os.environ.setdefault("TAVILY_API_KEY", "test-dummy")
    os.environ["LANGSMITH_TRACING"] = "false"

    sys.path.insert(0, str(SRC))
    import assignment_backend

    b = assignment_backend
    _assert_isolated(b)
    # backend reloads export_assignment; use the exact module its node calls
    ex = sys.modules[b.export_assignment.__module__]


def tearDownModule():
    os.chdir(_old_cwd)
    _tmp.cleanup()


def docx_paragraphs(path):
    from docx import Document

    return [p.text for p in Document(str(path)).paragraphs if p.text.strip()]


def pdf_text(path):
    from pypdf import PdfReader

    return "\n".join(page.extract_text() for page in PdfReader(str(path)).pages)


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.out = Path(tempfile.mkdtemp(dir=_tmp.name))

    # ---------- formatting helper ----------
    def test_format_deadline(self):
        self.assertEqual(ex.format_deadline("2026-12-01"), "1 December 2026")
        self.assertEqual(ex.format_deadline(DEADLINE), DEADLINE_TEXT)
        self.assertIsNone(ex.format_deadline(None))
        self.assertIsNone(ex.format_deadline(""))
        self.assertIsNone(ex.format_deadline("   "))
        self.assertEqual(ex.format_deadline("next Friday"), "next Friday")  # no crash

    # ---------- DOCX ----------
    def test_docx_with_deadline_line_after_title(self):
        path = self.out / "a.docx"
        ex.export_to_docx(DRAFT, path, deadline=DEADLINE)
        paras = docx_paragraphs(path)
        self.assertEqual(paras[0], "My Title")
        self.assertEqual(paras[1], DEADLINE_LINE)
        self.assertEqual(paras.count(DEADLINE_LINE), 1)
        self.assertEqual(paras[2:], docx_paragraphs(self._docx_no_deadline())[1:])

    def test_docx_without_title_puts_deadline_first(self):
        path = self.out / "b.docx"
        ex.export_to_docx("Just a paragraph.", path, deadline=DEADLINE)
        self.assertEqual(docx_paragraphs(path), [DEADLINE_LINE, "Just a paragraph."])

    def _docx_no_deadline(self):
        path = self.out / "plain.docx"
        ex.export_to_docx(DRAFT, path)
        return path

    def test_docx_without_deadline_unchanged(self):
        expected = ["My Title", "Introduction", "Body paragraph one.", "bullet a", "numbered b"]
        old_call = self._docx_no_deadline()
        none_call = self.out / "none.docx"
        ex.export_to_docx(DRAFT, none_call, deadline=None)
        empty_call = self.out / "empty.docx"
        ex.export_to_docx(DRAFT, empty_call, deadline="")
        for p in (old_call, none_call, empty_call):
            self.assertEqual(docx_paragraphs(p), expected)

    # ---------- PDF ----------
    def test_pdf_with_deadline_line_after_title(self):
        path = self.out / "a.pdf"
        ex.export_to_pdf(DRAFT, path, deadline=DEADLINE)
        text = pdf_text(path)
        self.assertIn(DEADLINE_LINE, text)
        self.assertEqual(text.count("Submission deadline"), 1)
        self.assertLess(text.index("My Title"), text.index(DEADLINE_LINE))
        self.assertLess(text.index(DEADLINE_LINE), text.index("Introduction"))

    def test_pdf_without_deadline_unchanged(self):
        old_call = self.out / "old.pdf"
        ex.export_to_pdf(DRAFT, old_call)
        none_call = self.out / "none.pdf"
        ex.export_to_pdf(DRAFT, none_call, deadline=None)
        self.assertNotIn("Submission deadline", pdf_text(old_call))
        self.assertEqual(pdf_text(old_call), pdf_text(none_call))

    # ---------- export_assignment() ----------
    def test_export_assignment_passes_deadline_to_both_files(self):
        with patch.object(ex, "OUTPUT_DIR", self.out):
            docx_path, pdf_path = ex.export_assignment(DRAFT, "Topic A", deadline=DEADLINE)
        self.assertEqual(docx_path.parent, self.out)
        self.assertIn(DEADLINE_LINE, docx_paragraphs(docx_path))
        self.assertIn(DEADLINE_LINE, pdf_text(pdf_path))

    def test_export_assignment_old_two_arg_call_still_works(self):
        with patch.object(ex, "OUTPUT_DIR", self.out):
            docx_path, pdf_path = ex.export_assignment(DRAFT, "Topic B")
        self.assertNotIn(DEADLINE_LINE, docx_paragraphs(docx_path))
        self.assertNotIn("Submission deadline", pdf_text(pdf_path))


class ExportNodeTests(unittest.TestCase):
    def test_node_passes_state_deadline(self):
        state = {"draft": DRAFT, "topic": "T", "deadline": DEADLINE}
        with patch.object(b, "export_assignment", return_value=(Path("x.docx"), Path("x.pdf"))) as m:
            result = b.export_assignment_node(state)
        m.assert_called_once_with(DRAFT, "T", deadline=DEADLINE)
        self.assertEqual(result["export_error"], None)

    def test_node_without_deadline_key_passes_none(self):
        state = {"draft": DRAFT, "topic": "T"}
        with patch.object(b, "export_assignment", return_value=(Path("x.docx"), None)) as m:
            b.export_assignment_node(state)
        m.assert_called_once_with(DRAFT, "T", deadline=None)


# ---------- prompt guard: full real graph with recording fakes ----------
class Msg:
    def __init__(self, content):
        self.content = content


class Recorder:
    """Fake chat model that records every message it receives."""

    def __init__(self, reply, sink):
        self.reply, self.sink = reply, sink

    def invoke(self, messages):
        self.sink.extend(m.content for m in messages)
        return self.reply(messages)


class PromptGuardTests(unittest.TestCase):
    def test_deadline_never_sent_to_gemini_or_tavily(self):
        from langgraph.checkpoint.sqlite import SqliteSaver

        sent_to_llm, tavily_queries, evals = [], [], {"n": 0}

        def eval_reply(messages):
            evals["n"] += 1
            ok = evals["n"] > 1  # first evaluation fails -> auto optimize loop runs
            return b.EvaluationSchema(
                topic_relevance=True, follows_description=ok, references_ok=True,
                methodology_ok=True, feedback="fine" if ok else "needs work",
            )

        def tavily(self_tool, payload, *a, **k):
            tavily_queries.append(payload)
            return {"results": [{"title": "t", "url": "u", "content": "c"}]}

        conn = sqlite3.connect(os.path.join(_tmp.name, "guard.db"), check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()
        out = Path(tempfile.mkdtemp(dir=_tmp.name))
        try:
            with patch.object(b, "graph", b.builder.compile(checkpointer=saver)), \
                 patch.object(b, "generate_draft_model", Recorder(lambda m: Msg(DRAFT), sent_to_llm)), \
                 patch.object(b, "optimizer_model", Recorder(lambda m: Msg(DRAFT + "\n\nRevised."), sent_to_llm)), \
                 patch.object(b, "evaluator_llm", Recorder(eval_reply, sent_to_llm)), \
                 patch.object(type(b.search_tool), "invoke", tavily), \
                 patch.object(ex, "OUTPUT_DIR", out):
                values, tid = b.start_assignment(
                    {"topic": "Topic", "subject": "Subject", "deadline": DEADLINE,
                     "description": "Write about it.", "max_iterations": 2}
                )
                self.assertEqual(values["deadline"], DEADLINE)  # still stored in state
                b.request_changes(tid)
                b.submit_human_feedback(tid, "Add an example.")
                final = b.approve_assignment(tid)
        finally:
            conn.close()

        # every LLM-calling path ran: generate, evaluate x3, auto optimize, human optimize
        self.assertGreaterEqual(evals["n"], 3)
        self.assertTrue(any("Revise the draft to fix the issues" in s for s in sent_to_llm))
        self.assertTrue(any("TARGETED EDIT" in s for s in sent_to_llm))
        self.assertTrue(tavily_queries)

        forbidden = [DEADLINE, DEADLINE_TEXT, "2031", "Submission deadline"]
        for text in sent_to_llm:
            for f in forbidden:
                self.assertNotIn(f, text)
        for q in tavily_queries:
            for f in forbidden:
                self.assertNotIn(f, str(q))

        # ...but it does reach the exported document
        self.assertIsNone(final["export_error"])
        self.assertIn(DEADLINE_LINE, docx_paragraphs(final["docx_path"]))
        self.assertIn(DEADLINE_LINE, pdf_text(final["pdf_path"]))


if __name__ == "__main__":
    unittest.main()
