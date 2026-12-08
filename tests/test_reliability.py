"""Reliability tests for Step 3.

A. Empty / invalid Gemini output is retried (only that, nothing else).
B. Done page does not crash when an exported file is missing.
C. Download file names are the sanitized names the exporter used on disk.

Runs offline: Gemini and Tavily are mocked, and every SQLite / output path
points at a temporary directory (the real chatbot.db and output/ are never
touched).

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
PROJECT_ROOT = SRC.parent

b = None  # assignment_backend, imported in setUpModule after chdir
_tmp = None
_old_cwd = None
_patchers = []
_saver_conn = None


class Msg:
    def __init__(self, content):
        self.content = content


class ScriptedModel:
    """Returns the queued outputs in order, then `default` forever."""

    def __init__(self, default):
        self.default = default
        self.queue = []
        self.calls = 0

    def reset(self, *queue):
        self.queue = list(queue)
        self.calls = 0

    def next_output(self):
        self.calls += 1
        return self.queue.pop(0) if self.queue else self.default


class FakeGen(ScriptedModel):
    def invoke(self, messages):
        return Msg(self.next_output())


class FakeOpt(ScriptedModel):
    def invoke(self, messages):
        return Msg(self.next_output())


class FakeEval(ScriptedModel):
    """Queue entries: None -> return None, True -> return a valid evaluation."""

    def invoke(self, messages):
        out = self.next_output()
        if out is None:
            return None
        return b.EvaluationSchema(
            topic_relevance=True,
            follows_description=True,
            references_ok=True,
            methodology_ok=True,
            feedback="ok",
        )


FAKE_GEN = FakeGen("D0")
FAKE_OPT = FakeOpt("EDITED")
FAKE_EVAL = FakeEval(True)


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
    global b, _tmp, _old_cwd, _saver_conn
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
    # Dummy keys so .env real keys are never loaded (load_dotenv won't override).
    os.environ.setdefault("GOOGLE_API_KEY", "test-dummy")
    os.environ.setdefault("TAVILY_API_KEY", "test-dummy")
    os.environ["LANGSMITH_TRACING"] = "false"
    

    sys.path.insert(0, str(SRC))
    import assignment_backend

    b = assignment_backend
    _assert_isolated(b)

    from langgraph.checkpoint.sqlite import SqliteSaver

    _saver_conn = sqlite3.connect(
        os.path.join(_tmp.name, "test_checkpoints.db"), check_same_thread=False
    )
    saver = SqliteSaver(_saver_conn)
    saver.setup()

    _patchers.extend(
        [
            # real nodes/edges/routing/retry policies, temp checkpointer
            patch.object(b, "graph", b.builder.compile(checkpointer=saver)),
            patch.object(b, "generate_draft_model", FAKE_GEN),
            patch.object(b, "optimizer_model", FAKE_OPT),
            patch.object(b, "evaluator_llm", FAKE_EVAL),
            patch.object(
                type(b.search_tool),
                "invoke",
                return_value={"results": [{"title": "t", "url": "u", "content": "c"}]},
            ),
        ]
    )
    for p in _patchers:
        p.start()


def tearDownModule():
    for p in reversed(_patchers):
        p.stop()
    if _saver_conn is not None:
        _saver_conn.close()
    if b is not None:
        b.conn.close()
    os.chdir(_old_cwd)
    _tmp.cleanup()


FORM = {
    "topic": "T",
    "subject": "S",
    "deadline": "2026-12-01",
    "description": "D",
    "max_iterations": 2,
}


# ---------------------------------------------------------------
# A. Retry only empty / invalid model output
# ---------------------------------------------------------------
class EmptyOutputRetryTests(unittest.TestCase):
    def setUp(self):
        FAKE_GEN.reset()
        FAKE_OPT.reset()
        FAKE_EVAL.reset()

    def state(self, tid):
        return b.graph.get_state({"configurable": {"thread_id": tid}})

    def test_empty_draft_is_retried(self):
        FAKE_GEN.reset("", "D0")
        values, tid = b.start_assignment(FORM)
        self.assertEqual(FAKE_GEN.calls, 2)
        self.assertEqual(values["draft"], "D0")
        self.assertEqual(self.state(tid).next, ("human_review_node",))

    def test_whitespace_only_draft_is_retried(self):
        FAKE_GEN.reset("  \n ", "D0")
        values, tid = b.start_assignment(FORM)
        self.assertEqual(FAKE_GEN.calls, 2)
        self.assertEqual(values["draft"], "D0")

    def test_none_evaluation_is_retried(self):
        FAKE_EVAL.reset(None, True)
        values, tid = b.start_assignment(FORM)
        self.assertEqual(FAKE_EVAL.calls, 2)
        self.assertTrue(values["evaluation"]["passed"])
        self.assertEqual(self.state(tid).next, ("human_review_node",))

    def test_empty_optimizer_output_in_feedback_round_is_retried(self):
        _, tid = b.start_assignment(FORM)
        b.request_changes(tid)
        FAKE_OPT.reset("", "EDITED")
        values = b.submit_human_feedback(tid, "FB1")
        self.assertEqual(FAKE_OPT.calls, 2)
        self.assertEqual(values["draft"], "EDITED")
        snap = self.state(tid)
        self.assertEqual(snap.next, ("human_review_node",))
        self.assertEqual(b.restore_assignment(tid)["stage"], "review")

    def test_always_empty_draft_gives_up_after_three_attempts(self):
        FAKE_GEN.reset("", "", "", "", "")
        with self.assertRaises(b.EmptyModelOutputError):
            b.start_assignment(FORM)
        self.assertEqual(FAKE_GEN.calls, 3)
        self.assertEqual(FAKE_EVAL.calls, 0)  # nothing downstream ran

        # The run stopped before generate_draft committed anything.
        tid = self._latest_thread_id()
        snap = self.state(tid)
        self.assertEqual(snap.next, ("generate_draft",))
        self.assertEqual(snap.values["draft"], "")  # still the initial value
        self.assertEqual(snap.values["evaluation"], {})

    def _latest_thread_id(self):
        # start_assignment raised, so we never got the thread id back.
        rows = _saver_conn.execute(
            "SELECT thread_id FROM checkpoints ORDER BY rowid DESC LIMIT 1"
        ).fetchall()
        return rows[0][0]


# ---------------------------------------------------------------
# B + C. Done page
# ---------------------------------------------------------------
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
PDF_MIME = "application/pdf"
MISSING_DOCX_MSG = (
    "The Word document could not be found on disk. "
    "It may have been moved or deleted."
)
MISSING_PDF_MSG = "The PDF could not be found on disk. It may have been moved or deleted."


class DonePageTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(_tmp.name) / "done_page"
        self.dir.mkdir(exist_ok=True)

    def run_done_page(self, docx_path, pdf_path):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(SRC / "app.py"), default_timeout=30)
        at.session_state["stage"] = "done"
        # Topic contains characters the old UI sanitizer let through.
        at.session_state["form"] = {"topic": 'Bad: name? "x" <y>|z', "max_iterations": 2}
        at.session_state["docx_path"] = str(docx_path)
        at.session_state["pdf_path"] = str(pdf_path) if pdf_path else ""
        at.session_state["export_error"] = None
        at.run()
        self.assertEqual(len(at.exception), 0)
        return at

    def write(self, name, data):
        p = self.dir / name
        p.write_bytes(data)
        return p

    def assert_download(self, button, data, mime, file_name):
        from streamlit.runtime.memory_media_file_storage import _calculate_file_id

        # Streamlit's media URL id is a hash of (data, mimetype, file_name),
        # so a match proves which file_name the app passed.
        file_id = button.proto.url.rsplit("/", 1)[1].split(".")[0]
        self.assertEqual(file_id, _calculate_file_id(data, mime, file_name))

    def test_missing_files_show_errors_not_traceback(self):
        at = self.run_done_page(self.dir / "gone.docx", self.dir / "gone.pdf")
        self.assertIn(MISSING_DOCX_MSG, [e.value for e in at.error])
        self.assertIn(MISSING_PDF_MSG, [w.value for w in at.warning])
        self.assertEqual(len(at.get("download_button")), 0)
        self.assertIn("New assignment", [btn.label for btn in at.button])

    def test_existing_files_render_both_buttons_with_disk_names(self):
        docx = self.write("Bad_name_x_yz_2.docx", b"docx-bytes")
        pdf = self.write("Bad_name_x_yz_2.pdf", b"pdf-bytes")
        at = self.run_done_page(docx, pdf)
        self.assertEqual(len(at.error), 0)
        self.assertEqual(len(at.warning), 0)
        buttons = at.get("download_button")
        self.assertEqual(
            [btn.proto.label for btn in buttons],
            ["Download Word Document", "Download PDF"],
        )
        self.assert_download(buttons[0], b"docx-bytes", DOCX_MIME, docx.name)
        self.assert_download(buttons[1], b"pdf-bytes", PDF_MIME, pdf.name)

    def test_missing_pdf_keeps_docx_download(self):
        docx = self.write("Only_docx.docx", b"docx-only")
        at = self.run_done_page(docx, self.dir / "gone.pdf")
        self.assertEqual(len(at.error), 0)
        self.assertIn(MISSING_PDF_MSG, [w.value for w in at.warning])
        buttons = at.get("download_button")
        self.assertEqual(len(buttons), 1)
        self.assert_download(buttons[0], b"docx-only", DOCX_MIME, docx.name)

    def test_no_pdf_path_keeps_existing_warning(self):
        docx = self.write("No_pdf.docx", b"docx")
        at = self.run_done_page(docx, None)
        self.assertIn(
            "PDF could not be generated, but the Word document is still available.",
            [w.value for w in at.warning],
        )
        self.assertEqual(len(at.get("download_button")), 1)


if __name__ == "__main__":
    unittest.main()
