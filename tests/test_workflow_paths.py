"""Step 5: tests for the remaining untested workflow paths.

A. Input validation          D. Research (Tavily) errors and retry
B. Approve / request changes E. Export and file naming
C. Auto-optimize loop        F. UI error handling

Runs offline: Gemini and Tavily are mocked, every SQLite / output path
points at a temporary directory (the real chatbot.db and output/ are never
touched), and outbound network connections are blocked for the whole module
(loopback stays allowed, so Streamlit's AppTest is unaffected).

Run from the project root:
    uv run python -m unittest discover -s tests -v
"""

import os
import socket
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

SRC = Path(__file__).resolve().parents[1] / "src"
PROJECT_ROOT = SRC.parent

b = None  # assignment_backend, imported in setUpModule after chdir
ex = None  # export_assignment module
_tmp = None
_old_cwd = None
_patchers = []
_saver_conn = None


# ---------------------------------------------------------------
# Network guard: refuse every non-loopback connection
# ---------------------------------------------------------------
BLOCKED_NETWORK = []
_LOCAL_HOSTS = {None, "", "localhost", "127.0.0.1", "::1"}
_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_getaddrinfo = socket.getaddrinfo


def _is_local(address):
    if not isinstance(address, tuple):  # AF_UNIX path etc.
        return True
    return address[0] in _LOCAL_HOSTS


def _guarded_connect(self, address):
    if not _is_local(address):
        BLOCKED_NETWORK.append(address)
        raise OSError(f"Network blocked in tests: {address!r}")
    return _real_connect(self, address)


def _guarded_connect_ex(self, address):
    if not _is_local(address):
        BLOCKED_NETWORK.append(address)
        raise OSError(f"Network blocked in tests: {address!r}")
    return _real_connect_ex(self, address)


def _guarded_getaddrinfo(host, *args, **kwargs):
    if host not in _LOCAL_HOSTS:
        BLOCKED_NETWORK.append(host)
        raise OSError(f"DNS lookup blocked in tests: {host!r}")
    return _real_getaddrinfo(host, *args, **kwargs)


# ---------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------
class Msg:
    def __init__(self, content):
        self.content = content


def _between(text, start, end):
    return text.split(start, 1)[1].split(end, 1)[0].strip()


class Scripted:
    """Returns queued outputs in order, then `default` forever."""

    def __init__(self, default):
        self.initial_default = default
        self.reset()

    def reset(self, *queue, default=None):
        self.queue = list(queue)
        self.default = self.initial_default if default is None else default
        self.calls = 0

    def next_output(self):
        self.calls += 1
        return self.queue.pop(0) if self.queue else self.default


class FakeGen(Scripted):
    def reset(self, *queue, default=None):
        super().reset(*queue, default=default)
        self.messages = []  # every prompt received, for assertions

    def invoke(self, messages):
        self.messages.append(messages)
        return Msg(self.next_output())


class FakeOpt(Scripted):
    """Returns '<current draft> EDIT(<feedback or AUTO>)' and records it."""

    def __init__(self):
        super().__init__(None)
        self.seen = []

    def reset(self, *queue, default=None):
        super().reset(*queue, default=default)
        self.seen = []

    def invoke(self, messages):
        self.calls += 1
        text = messages[1].content
        draft_in = _between(text, "Current Draft:", "\n\n")
        if "apply exactly this):\n" in text:
            fb = _between(text, "apply exactly this):\n", "\n")
        else:
            fb = "AUTO"
        self.seen.append(fb)
        return Msg(f"{draft_in} EDIT({fb})")


class FakeEval(Scripted):
    """Queue/default entries are booleans: did the draft pass?"""

    def invoke(self, messages):
        passed = self.next_output()
        return b.EvaluationSchema(
            topic_relevance=True,
            follows_description=passed,
            references_ok=True,
            methodology_ok=True,
            feedback="ok" if passed else "needs work",
        )


GOOD_TAVILY = {"results": [{"title": "t", "url": "u", "content": "c"}]}


class FakeTavily(Scripted):
    # Patched onto the tool class as `invoke`. A callable instance is not a
    # descriptor, so it is called with the payload only (no tool `self`).
    def reset(self, *queue, default=None):
        super().reset(*queue, default=default)
        self.payloads = []  # every search payload received, for assertions

    def __call__(self, payload, *args, **kwargs):
        self.payloads.append(payload)
        return self.next_output()


DRAFT = "ALPHA draft body"
FAKE_GEN = FakeGen(DRAFT)
FAKE_OPT = FakeOpt()
FAKE_EVAL = FakeEval(True)
FAKE_TAVILY = FakeTavily(GOOD_TAVILY)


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
    global b, ex, _tmp, _old_cwd, _saver_conn
    _tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    _old_cwd = os.getcwd()
    os.chdir(_tmp.name)

    socket.socket.connect = _guarded_connect
    socket.socket.connect_ex = _guarded_connect_ex
    socket.getaddrinfo = _guarded_getaddrinfo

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
    ex = sys.modules[b.export_assignment.__module__]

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
            patch.object(type(b.search_tool), "invoke", FAKE_TAVILY),
            # this module's own temp output dir (the env var may have been
            # consumed by an earlier test module's import)
            patch.object(ex, "OUTPUT_DIR", Path(_tmp.name) / "output"),
        ]
    )
    for p in _patchers:
        p.start()


def tearDownModule():
    for p in reversed(_patchers):
        p.stop()
    socket.socket.connect = _real_connect
    socket.socket.connect_ex = _real_connect_ex
    socket.getaddrinfo = _real_getaddrinfo
    if _saver_conn is not None:
        _saver_conn.close()
    if b is not None:
        b.conn.close()
    os.chdir(_old_cwd)
    _tmp.cleanup()


# ---------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------
def form(**overrides):
    data = {
        "topic": "T",
        "subject": "S",
        "deadline": "2026-12-01",
        "description": "D",
        "max_iterations": 2,
    }
    data.update(overrides)
    return data


def docx_paragraphs(path):
    from docx import Document

    return [p.text for p in Document(str(path)).paragraphs]


def pdf_text(path):
    from pypdf import PdfReader

    return "\n".join(page.extract_text() for page in PdfReader(str(path)).pages)


class Base(unittest.TestCase):
    def setUp(self):
        FAKE_GEN.reset()
        FAKE_OPT.reset()
        FAKE_EVAL.reset()
        FAKE_TAVILY.reset()
        BLOCKED_NETWORK.clear()

    def tearDown(self):
        self.assertEqual(BLOCKED_NETWORK, [], "a test tried to reach the network")

    def state(self, tid):
        return b.graph.get_state({"configurable": {"thread_id": tid}})

    def latest_thread_id(self):
        # for runs that raised before returning the thread id
        return _saver_conn.execute(
            "SELECT thread_id FROM checkpoints ORDER BY rowid DESC LIMIT 1"
        ).fetchone()[0]

    def app(self, tid=None):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(SRC / "app.py"), default_timeout=30)
        if tid:
            at.query_params["thread_id"] = tid
        at.run()
        self.assertEqual(len(at.exception), 0)
        return at

    def click(self, at, label):
        [x for x in at.button if x.label == label][0].click().run()
        self.assertEqual(len(at.exception), 0)
        return at


# ---------------------------------------------------------------
# A. Validation
# ---------------------------------------------------------------
class ValidationTests(Base):
    def test_01_invalid_input_ends_before_research_or_llm(self):
        values, tid = b.start_assignment(
            form(topic=" ", subject="", description="", deadline="", max_iterations=0)
        )
        self.assertFalse(values["is_valid"])
        self.assertEqual(
            values["validated_error"],
            [
                "Topic is required.",
                "subject is required.",
                "description is required.",
                "Deadline is required.",
                "Maximum iterations must be at least 1.",
            ],
        )
        self.assertEqual(self.state(tid).next, ())  # routed to END
        self.assertEqual(
            (FAKE_TAVILY.calls, FAKE_GEN.calls, FAKE_EVAL.calls, FAKE_OPT.calls),
            (0, 0, 0, 0),
        )
        self.assertEqual(b.restore_assignment(tid)["stage"], "input")

    def test_02_ui_empty_fields_show_errors_without_calling_backend(self):
        with patch.object(b, "start_assignment") as start:
            at = self.app()
            self.click(at, "Generate draft")
        start.assert_not_called()
        errors = [e.value for e in at.error]
        for msg in ("Topic is required.", "Subject is required.", "Description is required."):
            self.assertIn(msg, errors)
        self.assertEqual(at.session_state.stage, "input")


# ---------------------------------------------------------------
# B. Approve / request changes
# ---------------------------------------------------------------
class ApproveAndRequestChangesTests(Base):
    def test_03_direct_approve_exports_the_approved_draft(self):
        _, tid = b.start_assignment(form())
        self.assertEqual(self.state(tid).next, ("human_review_node",))

        final = b.approve_assignment(tid)

        snap = self.state(tid)
        self.assertEqual(snap.next, ())
        self.assertEqual(final["decisions"], "approve")
        self.assertIsNone(final["export_error"])
        docx, pdf = Path(final["docx_path"]), Path(final["pdf_path"])
        self.assertEqual(docx.parent, ex.OUTPUT_DIR)
        self.assertTrue(docx.exists() and pdf.exists())
        self.assertIn(DRAFT, docx_paragraphs(docx))
        self.assertIn(DRAFT, pdf_text(pdf))
        self.assertEqual(FAKE_OPT.calls, 0)
        self.assertEqual(b.restore_assignment(tid)["stage"], "done")

    def test_04_two_feedback_rounds_then_approve_exports_latest_draft(self):
        # initial eval fails once -> one auto round (iterations = 1);
        # both human-edit evaluations fail, which must NOT trigger auto rounds
        FAKE_EVAL.reset(False, True, False, False)
        _, tid = b.start_assignment(form(max_iterations=3))
        self.assertEqual(self.state(tid).values["iterations"], 1)

        b.request_changes(tid)
        b.submit_human_feedback(tid, "FB1")
        b.request_changes(tid)
        values = b.submit_human_feedback(tid, "FB2")
        self.assertEqual(values["iterations"], 1)  # human rounds not counted
        self.assertEqual(self.state(tid).next, ("human_review_node",))

        final = b.approve_assignment(tid)

        latest = f"{DRAFT} EDIT(AUTO) EDIT(FB1) EDIT(FB2)"
        self.assertEqual(final["draft"], latest)
        self.assertEqual(FAKE_OPT.seen, ["AUTO", "FB1", "FB2"])
        self.assertEqual(final["iterations"], 1)
        paragraphs = docx_paragraphs(final["docx_path"])
        self.assertIn(latest, paragraphs)
        self.assertNotIn(f"{DRAFT} EDIT(AUTO) EDIT(FB1)", paragraphs)
        self.assertIn(latest, pdf_text(final["pdf_path"]))

    def test_05_ui_approve_click_shows_done_page_with_downloads(self):
        _, tid = b.start_assignment(form())
        at = self.app(tid)
        self.assertEqual(at.session_state.stage, "review")

        self.click(at, "Approve")

        self.assertEqual(at.session_state.stage, "done")
        self.assertEqual(len(at.error), 0)
        self.assertEqual(
            [x.proto.label for x in at.get("download_button")],
            ["Download Word Document", "Download PDF"],
        )
        self.assertTrue(Path(at.session_state.docx_path).exists())
        self.assertEqual(self.state(tid).next, ())

    def test_06_ui_request_changes_click_opens_feedback_stage(self):
        _, tid = b.start_assignment(form())
        at = self.app(tid)

        self.click(at, "Request changes")

        self.assertEqual(at.session_state.stage, "feedback")
        self.assertEqual(len(at.error), 0)
        self.assertEqual(self.state(tid).next, ("get_feedback",))

    def test_07_paused_at_get_feedback_until_feedback_is_submitted(self):
        export = MagicMock(return_value=(Path("never.docx"), None))
        with patch.object(b, "export_assignment", export):
            _, tid = b.start_assignment(form())
            b.request_changes(tid)
            config = {"configurable": {"thread_id": tid}}

            snap = self.state(tid)
            self.assertEqual(snap.next, ("get_feedback",))
            self.assertEqual(len(snap.interrupts), 1)
            self.assertEqual(
                snap.interrupts[0].value["question"], "What changes would you like?"
            )

            # resuming without a feedback value: still paused, nothing runs
            b.graph.invoke(None, config=config)
            snap = self.state(tid)
            self.assertEqual(snap.next, ("get_feedback",))
            self.assertEqual(len(snap.interrupts), 1)
            self.assertEqual(FAKE_OPT.calls, 0)
            export.assert_not_called()
            self.assertFalse(snap.values.get("docx_path"))

            # no checkpoint in the thread's history ever scheduled export
            history = list(b.graph.get_state_history(config))
            self.assertTrue(history)
            self.assertFalse(
                any("export_assignment_node" in h.next for h in history)
            )

            # submitting feedback goes back to review, still not exported
            b.submit_human_feedback(tid, "FB1")
            self.assertEqual(self.state(tid).next, ("human_review_node",))
            export.assert_not_called()


# ---------------------------------------------------------------
# C. Auto-optimize loop
# ---------------------------------------------------------------
class AutoOptimizeLoopTests(Base):
    def test_08_route_after_evaluation_truth_table(self):
        route = b.route_after_evaluation
        cases = [
            (True, 0, 2, "human_review"),
            (True, 2, 2, "human_review"),
            (False, 0, 2, "optimize_node"),
            (False, 1, 2, "optimize_node"),
            (False, 2, 2, "human_review"),
            (False, 3, 2, "human_review"),
        ]
        for passed, iterations, max_iterations, expected in cases:
            with self.subTest(passed=passed, iterations=iterations):
                state = {
                    "evaluation": {"passed": passed},
                    "iterations": iterations,
                    "max_iterations": max_iterations,
                }
                self.assertEqual(route(state), expected)

    def test_09_always_failing_evaluator_stops_at_max_iterations(self):
        FAKE_EVAL.reset(default=False)
        values, tid = b.start_assignment(form(max_iterations=2))
        self.assertEqual(FAKE_OPT.calls, 2)
        self.assertEqual(FAKE_OPT.seen, ["AUTO", "AUTO"])
        self.assertEqual(FAKE_EVAL.calls, 3)
        self.assertEqual(values["iterations"], 2)
        self.assertFalse(values["evaluation"]["passed"])
        self.assertEqual(self.state(tid).next, ("human_review_node",))

    def test_10_loop_stops_as_soon_as_evaluation_passes(self):
        FAKE_EVAL.reset(False)  # fail once, then pass
        values, tid = b.start_assignment(form(max_iterations=3))
        self.assertEqual(FAKE_OPT.calls, 1)
        self.assertEqual(FAKE_EVAL.calls, 2)
        self.assertEqual(values["iterations"], 1)
        self.assertTrue(values["evaluation"]["passed"])
        self.assertEqual(values["draft"], f"{DRAFT} EDIT(AUTO)")
        self.assertEqual(self.state(tid).next, ("human_review_node",))


# ---------------------------------------------------------------
# D. Research (Tavily) errors
# ---------------------------------------------------------------
class ResearchErrorTests(Base):
    def test_11_research_node_raises_on_string_and_error_dict(self):
        state = {"subject": "S", "topic": "T", "description": "D"}
        for bad in ("No results found for query.", {"error": "HTTP 401"}):
            with self.subTest(result=bad):
                FAKE_TAVILY.reset(bad)
                with self.assertRaises(b.ResearchError) as ctx:
                    b.research_node(state)
                self.assertIn("Tavily search failed", str(ctx.exception))

    def test_12_tavily_failure_is_retried_then_succeeds(self):
        FAKE_TAVILY.reset({"error": "timeout"})
        values, tid = b.start_assignment(form())
        self.assertEqual(FAKE_TAVILY.calls, 2)
        self.assertEqual(values["draft"], DRAFT)
        self.assertEqual(self.state(tid).next, ("human_review_node",))

    def test_13_tavily_always_failing_gives_up_after_three_attempts(self):
        FAKE_TAVILY.reset(default={"error": "down"})
        with self.assertRaises(b.ResearchError):
            b.start_assignment(form())
        self.assertEqual(FAKE_TAVILY.calls, 3)
        self.assertEqual(FAKE_GEN.calls, 0)
        self.assertEqual(self.state(self.latest_thread_id()).next, ("research_node",))


# ---------------------------------------------------------------
# E. Export
# ---------------------------------------------------------------
class ExportTests(Base):
    def setUp(self):
        super().setUp()
        self.out = Path(tempfile.mkdtemp(dir=_tmp.name))
        p = patch.object(ex, "OUTPUT_DIR", self.out)
        p.start()
        self.addCleanup(p.stop)

    def test_14_empty_draft_raises_and_writes_nothing(self):
        for draft in ("", "   \n  "):
            with self.subTest(draft=draft):
                with self.assertRaises(ValueError):
                    ex.export_assignment(draft, "T")
        self.assertEqual(list(self.out.iterdir()), [])

    def test_15_pdf_failure_still_returns_valid_docx(self):
        with patch.object(ex, "export_to_pdf", side_effect=RuntimeError("pdf broke")):
            docx, pdf = ex.export_assignment(DRAFT, "T")
        self.assertIsNone(pdf)
        self.assertTrue(docx.exists() and docx.stat().st_size > 0)
        self.assertIn(DRAFT, docx_paragraphs(docx))

    def test_16_docx_failure_raises_runtime_error(self):
        with patch.object(ex, "export_to_docx", side_effect=OSError("disk full")):
            with self.assertRaises(RuntimeError) as ctx:
                ex.export_assignment(DRAFT, "T")
        self.assertTrue(str(ctx.exception).startswith("DOCX export failed"))
        self.assertIn("disk full", str(ctx.exception))

    def test_17_export_node_turns_exception_into_export_error(self):
        state = {"draft": DRAFT, "topic": "T", "deadline": "2026-12-01"}
        with patch.object(b, "export_assignment", side_effect=RuntimeError("boom")):
            result = b.export_assignment_node(state)
        self.assertEqual(
            result, {"docx_path": None, "pdf_path": None, "export_error": "boom"}
        )

    def test_18_approve_with_failing_export_shows_error_on_done_page(self):
        _, tid = b.start_assignment(form())
        with patch.object(ex, "export_to_docx", side_effect=OSError("disk full")):
            final = b.approve_assignment(tid)
        self.assertIn("DOCX export failed", final["export_error"])
        self.assertIsNone(final["docx_path"])
        self.assertEqual(self.state(tid).next, ())
        self.assertEqual(b.restore_assignment(tid)["stage"], "done")
        self.assertEqual(list(self.out.glob("*.pdf")), [])

        at = self.app(tid)
        self.assertEqual(at.session_state.stage, "done")
        self.assertIn(final["export_error"], [e.value for e in at.error])
        self.assertEqual(len(at.get("download_button")), 0)

    def test_19_unique_filename_sanitizes_topic(self):
        cases = {
            'a:b?c* d': "abc_d",
            '  My  Topic  ': "My_Topic",
            'x/y\\z|"<>': "xyz",
            "???": "assignment",
            "   ": "assignment",
        }
        for topic, expected in cases.items():
            with self.subTest(topic=topic):
                path = ex.create_unique_filename(topic)
                self.assertEqual(path.parent, self.out)
                self.assertEqual(path.name, expected)

    def test_20_unique_filename_avoids_collisions(self):
        self.assertEqual(ex.create_unique_filename("T").name, "T")
        (self.out / "T.docx").write_bytes(b"x")
        self.assertEqual(ex.create_unique_filename("T").name, "T_1")
        (self.out / "T_1.pdf").write_bytes(b"x")  # either extension counts
        self.assertEqual(ex.create_unique_filename("T").name, "T_2")


# ---------------------------------------------------------------
# F. UI error handling
# ---------------------------------------------------------------
class UiErrorHandlingTests(Base):
    def test_21_start_failure_shows_friendly_error_and_stays_on_input(self):
        at = self.app()
        at.text_input[0].input("Topic")
        at.text_input[1].input("Subject")
        at.text_area[0].input("Description")
        with patch.object(b, "start_assignment", side_effect=ConnectionError("503")) as start:
            self.click(at, "Generate draft")
        start.assert_called_once()
        self.assertIn(
            "Could not generate the draft because the research or AI service "
            "failed or timed out. Please try again in a moment.",
            [e.value for e in at.error],
        )
        self.assertEqual(at.session_state.stage, "input")
        self.assertIsNone(at.session_state.thread_id)

    def test_22_approve_failure_shows_friendly_error_and_stays_on_review(self):
        _, tid = b.start_assignment(form())
        at = self.app(tid)
        with patch.object(b, "approve_assignment", side_effect=ConnectionError("503")):
            self.click(at, "Approve")
        self.assertIn(
            "Could not approve the assignment. Please try again.",
            [e.value for e in at.error],
        )
        self.assertEqual(at.session_state.stage, "review")
        self.assertEqual(self.state(tid).next, ("human_review_node",))


# ---------------------------------------------------------------
# G. Tavily research query length (provider limit: 1500 characters)
# ---------------------------------------------------------------
def long_description(min_chars=5000):
    words, i = [], 0
    while len(" ".join(words)) < min_chars:
        words.append(f"requirement{i}")
        i += 1
    return " ".join(words)


class ResearchQueryLengthTests(Base):
    TAVILY_LIMIT = 1500

    def test_23_normal_short_query_is_unchanged(self):
        self.assertEqual(b.build_research_query("S", "T", "D"), "S T D")
        q = b.build_research_query(
            "Artificial Intelligence", "AI Agents", "Write 800 words with a Methodology section."
        )
        self.assertEqual(
            q, "Artificial Intelligence AI Agents Write 800 words with a Methodology section."
        )

    def test_24_very_long_description_is_shortened_within_limit(self):
        desc = long_description(5000)
        q = b.build_research_query("Computer Science", "Graph Neural Networks", desc)
        self.assertLessEqual(len(q), b.RESEARCH_QUERY_MAX_CHARS)
        self.assertTrue(q.startswith("Computer Science Graph Neural Networks requirement0 "))
        kept = q[len("Computer Science Graph Neural Networks "):]
        self.assertTrue(desc.startswith(kept))  # the start of the description is kept
        self.assertGreater(len(kept), 900)  # most of the room is used

    def test_25_subject_and_topic_are_preserved_in_full(self):
        subject = "Environmental Science and Sustainable Development"
        topic = "Renewable Energy Adoption in Developing Countries: Policy, Finance and Grids"
        q = b.build_research_query(subject, topic, long_description(8000))
        self.assertTrue(q.startswith(f"{subject} {topic} "))
        self.assertLessEqual(len(q), b.RESEARCH_QUERY_MAX_CHARS)

    def test_26_query_length_always_within_safe_limit(self):
        limit = b.RESEARCH_QUERY_MAX_CHARS
        self.assertLess(limit, self.TAVILY_LIMIT)
        cases = {
            "huge description": ("S", "T", long_description(20000)),
            "huge subject, no spaces": ("x" * 3000, "T", "D"),
            "huge topic with words": ("S", long_description(2500), "D"),
            "newlines and tabs": ("S\t", "\tT\n", ("line one\n\n\tline two  " * 400)),
            "unicode": ("Ciência", "Économie ünd Gesellschaft", "é " * 3000),
            "empty description": ("S", "T", ""),
            "exactly at the limit": ("S", "T", "d" * (limit - 4)),
            "one over the limit": ("S", "T", "word " * 300),
        }
        for name, (subject, topic, desc) in cases.items():
            with self.subTest(case=name):
                q = b.build_research_query(subject, topic, desc)
                self.assertLessEqual(len(q), limit)
                self.assertLess(len(q), self.TAVILY_LIMIT)
                self.assertNotIn("\n", q)
                self.assertNotIn("\t", q)
                self.assertNotIn("  ", q)
        self.assertEqual(
            len(b.build_research_query("S", "T", "d" * (limit - 4))), limit
        )  # nothing dropped when it fits exactly

    def test_27_description_is_cut_on_a_word_boundary(self):
        desc = long_description(5000)
        q = b.build_research_query("S", "T", desc)
        last_word = q.split(" ")[-1]
        self.assertIn(last_word, desc.split(" "))  # a whole word, not a fragment
        self.assertEqual(desc[len(q) - len("S T "):][:1], " ")  # next char was a space

    def test_28_research_node_sends_short_query_and_succeeds(self):
        desc = long_description(5000)
        state = {"subject": "Software Engineering", "topic": "Test Automation", "description": desc}
        result = b.research_node(state)
        self.assertEqual(FAKE_TAVILY.calls, 1)  # no failed attempts, no retries
        query = FAKE_TAVILY.payloads[0]["query"]
        self.assertLessEqual(len(query), b.RESEARCH_QUERY_MAX_CHARS)
        self.assertTrue(query.startswith("Software Engineering Test Automation "))
        self.assertIn("[S1] Title: t", result["research_results"])
        self.assertEqual(result["sources"][0]["url"], "u")

    def test_29_gemini_still_receives_the_full_description(self):
        desc = long_description(5000)
        values, tid = b.start_assignment(form(description=desc))
        self.assertEqual(self.state(tid).next, ("human_review_node",))
        self.assertEqual(values["description"], desc)  # state keeps it unchanged
        self.assertLessEqual(len(FAKE_TAVILY.payloads[0]["query"]), b.RESEARCH_QUERY_MAX_CHARS)
        draft_prompt = FAKE_GEN.messages[0][1].content
        self.assertIn(desc, draft_prompt)  # full text, not the shortened query

    def test_30_shortening_is_logged_at_info_only_when_it_happens(self):
        with self.assertLogs("assignment_backend", level="INFO") as logs:
            q = b.build_research_query("S", "T", long_description(5000))
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(logs.records[0].levelname, "INFO")
        self.assertIn("shortened from", logs.output[0])
        self.assertIn(f"to {len(q)} characters", logs.output[0])
        with self.assertNoLogs("assignment_backend", level="INFO"):
            b.build_research_query("S", "T", "short description")

    def test_31_invalid_max_chars_raises_value_error(self):
        invalid = [0, -1, -1000, 1.5, 1000.0, "1000", None, True, False, [1000]]
        for bad in invalid:
            with self.subTest(max_chars=bad):
                with self.assertRaises(ValueError) as ctx:
                    b.build_research_query("S", "T", "D", max_chars=bad)
                self.assertIn("max_chars must be a positive integer", str(ctx.exception))
                self.assertIn(repr(bad), str(ctx.exception))
        # validated even when the query would fit without shortening
        with self.assertRaises(ValueError):
            b.build_research_query("", "", "", max_chars=0)

    def test_32_smallest_positive_max_chars_is_accepted(self):
        self.assertEqual(b.build_research_query("S", "T", "D", max_chars=1), "S")
        self.assertEqual(b.build_research_query("S", "T", "D", max_chars=5), "S T D")
        q = b.build_research_query("S", "T", long_description(500), max_chars=1)
        self.assertLessEqual(len(q), 1)

    def test_33_empty_subject_and_topic_give_no_leading_or_trailing_space(self):
        desc = long_description(5000)
        for subject, topic in [("", ""), (None, None), ("  ", "\t\n")]:
            with self.subTest(subject=subject, topic=topic):
                # small limit: the whole room goes to the description
                q = b.build_research_query(subject, topic, "alpha beta gamma", max_chars=10)
                self.assertEqual(q, "alpha beta")
                # default limit with a long description
                q = b.build_research_query(subject, topic, desc)
                self.assertEqual(q, q.strip())
                self.assertFalse(q.startswith(" ") or q.endswith(" "))
                self.assertLessEqual(len(q), b.RESEARCH_QUERY_MAX_CHARS)
                self.assertTrue(desc.startswith(q))
                self.assertGreater(len(q), b.RESEARCH_QUERY_MAX_CHARS - 20)  # room used


if __name__ == "__main__":
    unittest.main()
