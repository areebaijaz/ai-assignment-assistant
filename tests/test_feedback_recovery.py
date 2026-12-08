"""Regression tests for Problem 4.5: retrying human feedback after a failure.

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
from types import SimpleNamespace
from unittest.mock import patch

SRC = Path(__file__).resolve().parents[1] / "src"

b = None  # assignment_backend, imported in setUpModule after chdir
_tmp = None
_old_cwd = None
_patchers = []
_saver_conn = None


class Msg:
    def __init__(self, content):
        self.content = content


def _between(text, start, end):
    return text.split(start, 1)[1].split(end, 1)[0].strip()


class FakeGen:
    def invoke(self, messages):
        return Msg("D0")


class FakeOpt:
    """Records (draft_in, feedback) and returns '<draft_in>+[<feedback>]'."""

    def __init__(self):
        self.calls = []
        self.fail_next = 0

    def invoke(self, messages):
        text = messages[1].content
        draft_in = _between(text, "Current Draft:", "\n\n")
        if "apply exactly this):\n" in text:
            fb = _between(text, "apply exactly this):\n", "\n")
        else:
            fb = "AUTO"
        self.calls.append((draft_in, fb))
        if self.fail_next:
            self.fail_next -= 1
            raise ConnectionError("simulated Gemini 503 in optimize")
        return Msg(f"{draft_in}+[{fb}]")


class FakeEval:
    def __init__(self):
        self.fail_next = 0
        self.passed = True

    def invoke(self, messages):
        if self.fail_next:
            self.fail_next -= 1
            raise ConnectionError("simulated Gemini 503 in evaluate")
        ok = self.passed
        evaluated = _between(messages[1].content, "words):**", "\n\n")
        return b.EvaluationSchema(
            topic_relevance=True,
            follows_description=ok,
            references_ok=True,
            methodology_ok=True,
            # feedback names the draft it evaluated, so tests can tell
            # which draft an evaluation belongs to
            feedback=f"eval of {evaluated}",
        )


FAKE_OPT = FakeOpt()
FAKE_EVAL = FakeEval()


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
            # real nodes/edges/routing/interrupts, temp checkpointer
            patch.object(b, "graph", b.builder.compile(checkpointer=saver)),
            patch.object(b, "generate_draft_model", FakeGen()),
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


class FeedbackRecoveryTests(unittest.TestCase):
    def setUp(self):
        FAKE_OPT.calls.clear()
        FAKE_OPT.fail_next = 0
        FAKE_EVAL.fail_next = 0
        FAKE_EVAL.passed = True

    # ---------- helpers ----------
    def new_thread_at_feedback(self):
        _, tid = b.start_assignment(
            {
                "topic": "T",
                "subject": "S",
                "deadline": "2026-12-01",
                "description": "D",
                "max_iterations": 2,
            }
        )
        b.request_changes(tid)
        snap = self.state(tid)
        self.assertEqual(snap.next, ("get_feedback",))
        self.assertEqual(snap.values["draft"], "D0")
        return tid

    def state(self, tid):
        return b.graph.get_state({"configurable": {"thread_id": tid}})

    def assert_safe_at_review(self, tid):
        snap = self.state(tid)
        self.assertEqual(snap.next, ("human_review_node",))
        self.assertEqual(len(snap.interrupts), 1)
        self.assertNotEqual(snap.values.get("decisions"), "approve")
        self.assertFalse(snap.values.get("docx_path"))
        self.assertEqual(b.restore_assignment(tid)["stage"], "review")

    # ---------- scenarios ----------
    def test_normal_submission_unchanged(self):
        tid = self.new_thread_at_feedback()
        values = b.submit_human_feedback(tid, "FB1")
        self.assertEqual(FAKE_OPT.calls, [("D0", "FB1")])
        self.assertEqual(values["draft"], "D0+[FB1]")
        self.assertEqual(values["human_feedback"], "FB1")
        self.assert_safe_at_review(tid)

    def test_optimizer_failure_then_new_feedback_uses_d0_and_new_text(self):
        tid = self.new_thread_at_feedback()
        FAKE_OPT.fail_next = 1
        with self.assertRaises(ConnectionError):
            b.submit_human_feedback(tid, "FB1")
        snap = self.state(tid)
        self.assertEqual(snap.next, ("optimize_node",))
        self.assertEqual(snap.interrupts, ())

        FAKE_OPT.calls.clear()
        values = b.submit_human_feedback(tid, "FB2")
        self.assertEqual(FAKE_OPT.calls, [("D0", "FB2")])
        self.assertEqual(values["draft"], "D0+[FB2]")
        self.assertEqual(values["human_feedback"], "FB2")
        self.assertEqual(self.state(tid).values["human_feedback"], "FB2")
        self.assert_safe_at_review(tid)

    def test_evaluator_failure_then_new_feedback_starts_from_d0_not_d1(self):
        tid = self.new_thread_at_feedback()
        FAKE_EVAL.fail_next = 1
        with self.assertRaises(ConnectionError):
            b.submit_human_feedback(tid, "FB1")
        snap = self.state(tid)
        self.assertEqual(snap.next, ("evaluate_after_human_edit",))
        self.assertEqual(snap.values["draft"], "D0+[FB1]")  # D1 exists

        FAKE_OPT.calls.clear()
        values = b.submit_human_feedback(tid, "FB2")
        self.assertEqual(FAKE_OPT.calls, [("D0", "FB2")])
        self.assertEqual(values["draft"], "D0+[FB2]")
        self.assertNotIn("FB1", values["draft"])
        self.assert_safe_at_review(tid)

    def test_repeated_failures_use_latest_feedback(self):
        tid = self.new_thread_at_feedback()
        FAKE_OPT.fail_next = 1
        with self.assertRaises(ConnectionError):
            b.submit_human_feedback(tid, "FB1")
        FAKE_OPT.fail_next = 1
        with self.assertRaises(ConnectionError):
            b.submit_human_feedback(tid, "FB2")
        self.assertEqual(self.state(tid).values["human_feedback"], "FB2")

        FAKE_OPT.calls.clear()
        values = b.submit_human_feedback(tid, "FB3")
        self.assertEqual(FAKE_OPT.calls, [("D0", "FB3")])
        self.assertEqual(values["draft"], "D0+[FB3]")
        self.assert_safe_at_review(tid)

    def test_later_round_uses_its_own_checkpoint(self):
        tid = self.new_thread_at_feedback()
        b.submit_human_feedback(tid, "R1")  # round 1 OK -> D0+[R1]
        b.request_changes(tid)
        FAKE_OPT.fail_next = 1
        with self.assertRaises(ConnectionError):
            b.submit_human_feedback(tid, "R2a")

        FAKE_OPT.calls.clear()
        values = b.submit_human_feedback(tid, "R2b")
        self.assertEqual(FAKE_OPT.calls, [("D0+[R1]", "R2b")])
        self.assertEqual(values["draft"], "D0+[R1]+[R2b]")
        self.assertNotIn("R2a", values["draft"])
        self.assert_safe_at_review(tid)

    def test_retry_text_approve_does_not_approve_or_export(self):
        tid = self.new_thread_at_feedback()
        FAKE_OPT.fail_next = 1
        with self.assertRaises(ConnectionError):
            b.submit_human_feedback(tid, "FB1")
        b.submit_human_feedback(tid, "approve")
        self.assertEqual(self.state(tid).values["human_feedback"], "approve")
        self.assert_safe_at_review(tid)

    def test_no_feedback_checkpoint_raises_runtime_error(self):
        # Auto-loop optimizer failure during start_assignment: thread is
        # stopped at optimize_node but no get_feedback exists in its lineage.
        FAKE_EVAL.passed = False
        FAKE_OPT.fail_next = 1
        config = None
        try:
            b.start_assignment(
                {
                    "topic": "T",
                    "subject": "S",
                    "deadline": "2026-12-01",
                    "description": "D",
                    "max_iterations": 2,
                }
            )
        except ConnectionError:
            pass
        # find that thread: newest thread whose state is stopped at optimize_node
        rows = _saver_conn.execute(
            "SELECT thread_id FROM checkpoints ORDER BY checkpoint_id DESC LIMIT 1"
        ).fetchall()
        tid = rows[0][0]
        config = {"configurable": {"thread_id": tid}}
        self.assertEqual(b.graph.get_state(config).next, ("optimize_node",))
        with self.assertRaisesRegex(RuntimeError, "feedback checkpoint"):
            b.submit_human_feedback(tid, "FB")

    def test_helper_stops_at_human_review_before_get_feedback(self):
        # Fabricated lineage: optimize -> human_review -> get_feedback.
        chain = {
            "c3": SimpleNamespace(next=("optimize_node",), parent_config="c2", config="c3"),
            "c2": SimpleNamespace(next=("human_review_node",), parent_config="c1", config="c2"),
            "c1": SimpleNamespace(next=("get_feedback",), parent_config=None, config="c1"),
        }
        fake_graph = SimpleNamespace(
            get_state=lambda cfg: chain["c3"] if isinstance(cfg, dict) else chain[cfg]
        )
        with patch.object(b, "graph", fake_graph):
            self.assertIsNone(b._find_feedback_checkpoint({"configurable": {}}))

    def test_helper_finds_nearest_get_feedback(self):
        chain = {
            "c3": SimpleNamespace(next=("evaluate_after_human_edit",), parent_config="c2", config="c3"),
            "c2": SimpleNamespace(next=("optimize_node",), parent_config="c1", config="c2"),
            "c1": SimpleNamespace(next=("get_feedback",), parent_config="c0", config="c1"),
            "c0": SimpleNamespace(next=("get_feedback",), parent_config=None, config="c0"),
        }
        fake_graph = SimpleNamespace(
            get_state=lambda cfg: chain["c3"] if isinstance(cfg, dict) else chain[cfg]
        )
        with patch.object(b, "graph", fake_graph):
            self.assertIs(b._find_feedback_checkpoint({"configurable": {}}), chain["c1"])


class RestoreAfterFailureTests(unittest.TestCase):
    """Problem 4.6: refresh (restore_assignment) after a failed feedback run."""

    def setUp(self):
        FAKE_OPT.calls.clear()
        FAKE_OPT.fail_next = 0
        FAKE_EVAL.fail_next = 0
        FAKE_EVAL.passed = True

    def new_thread(self, to_feedback=True):
        _, tid = b.start_assignment(
            {
                "topic": "T",
                "subject": "S",
                "deadline": "2026-12-01",
                "description": "D",
                "max_iterations": 2,
            }
        )
        if to_feedback:
            b.request_changes(tid)
        return tid

    def fail_feedback(self, tid, where):
        if where == "optimize":
            FAKE_OPT.fail_next = 1
        else:
            FAKE_EVAL.fail_next = 1
        with self.assertRaises(ConnectionError):
            b.submit_human_feedback(tid, "FB1")

    # ---------- backend: restore_assignment ----------
    def test_restore_after_optimizer_failure(self):
        tid = self.new_thread()
        self.fail_feedback(tid, "optimize")
        restored = b.restore_assignment(tid)
        self.assertEqual(restored["stage"], "feedback")
        self.assertTrue(restored["recovered"])
        self.assertEqual(restored["values"]["draft"], "D0")
        self.assertEqual(restored["values"]["evaluation"]["feedback"], "eval of D0")

    def test_restore_after_evaluator_failure_shows_d0_not_d1(self):
        tid = self.new_thread()
        self.fail_feedback(tid, "evaluate")
        latest = b.graph.get_state({"configurable": {"thread_id": tid}})
        self.assertEqual(latest.values["draft"], "D0+[FB1]")  # unevaluated D1 exists

        restored = b.restore_assignment(tid)
        self.assertEqual(restored["stage"], "feedback")
        self.assertTrue(restored["recovered"])
        self.assertEqual(restored["values"]["draft"], "D0")
        self.assertEqual(restored["values"]["evaluation"]["feedback"], "eval of D0")

    def test_restore_normal_review_unchanged(self):
        tid = self.new_thread(to_feedback=False)
        restored = b.restore_assignment(tid)
        self.assertEqual(restored["stage"], "review")
        self.assertFalse(restored["recovered"])
        self.assertEqual(restored["values"]["draft"], "D0")

    def test_restore_normal_feedback_unchanged(self):
        tid = self.new_thread()
        restored = b.restore_assignment(tid)
        self.assertEqual(restored["stage"], "feedback")
        self.assertFalse(restored["recovered"])
        self.assertEqual(restored["values"]["draft"], "D0")

    def test_restore_then_new_feedback_gives_d0_plus_fb2(self):
        tid = self.new_thread()
        self.fail_feedback(tid, "optimize")
        self.assertEqual(b.restore_assignment(tid)["stage"], "feedback")

        FAKE_OPT.calls.clear()
        values = b.submit_human_feedback(tid, "FB2")
        self.assertEqual(FAKE_OPT.calls, [("D0", "FB2")])
        self.assertEqual(values["draft"], "D0+[FB2]")
        self.assertNotIn("FB1", values["draft"])
        restored = b.restore_assignment(tid)
        self.assertEqual(restored["stage"], "review")
        self.assertFalse(restored["recovered"])

    # ---------- Streamlit: simulated browser refresh ----------
    def refresh(self, tid):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(SRC / "app.py"), default_timeout=30)
        at.query_params["thread_id"] = tid
        at.run()
        self.assertEqual(len(at.exception), 0)
        return at

    NOTICE = "Your last change request didn't finish. Please submit it again."

    def test_app_refresh_after_failure_shows_notice_and_d0(self):
        tid = self.new_thread()
        self.fail_feedback(tid, "evaluate")
        at = self.refresh(tid)
        self.assertEqual(at.session_state.stage, "feedback")
        self.assertEqual(at.session_state.thread_id, tid)
        self.assertEqual(at.session_state.draft, "D0")
        self.assertIn(self.NOTICE, [i.value for i in at.info])
        self.assertEqual(at.text_area[0].value, "")  # no pre-fill (option b not used)

        # submitting again clears the notice and moves to review with D0+[FB2]
        at.text_area[0].input("FB2")
        [x for x in at.button if x.label == "Apply changes"][0].click()
        at.run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(at.session_state.stage, "review")
        self.assertEqual(at.session_state.draft, "D0+[FB2]")
        self.assertFalse(at.session_state.recovery_notice)
        self.assertNotIn(self.NOTICE, [i.value for i in at.info])

    def test_app_refresh_normal_feedback_has_no_notice(self):
        tid = self.new_thread()
        at = self.refresh(tid)
        self.assertEqual(at.session_state.stage, "feedback")
        self.assertNotIn(self.NOTICE, [i.value for i in at.info])

    def test_app_refresh_normal_review_unchanged(self):
        tid = self.new_thread(to_feedback=False)
        at = self.refresh(tid)
        self.assertEqual(at.session_state.stage, "review")
        self.assertEqual(at.session_state.draft, "D0")
        self.assertNotIn(self.NOTICE, [i.value for i in at.info])


if __name__ == "__main__":
    unittest.main()
