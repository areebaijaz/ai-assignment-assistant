"""Tests for the real-data guard in scripts/run_workflow_manually.py.

Never makes API calls and never imports the backend: the subprocess runs are
wrapped so that any network connection or backend/LLM import aborts the run
(and fails the test) instead of reaching Gemini, Tavily or the real database.

Run from the project root:
    uv run python -m unittest discover -s tests -v
"""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "run_workflow_manually.py"
MANUAL_RUN_DIR = PROJECT_ROOT / "scripts" / "manual_run"

REAL_DB = PROJECT_ROOT / "chatbot.db"
REAL_OUTPUT = PROJECT_ROOT / "output"

# Runs the script as __main__, but aborts with exit code 99 on any network
# connect or on importing the backend / LLM libraries. Exit 99 therefore
# means "the guard let it through".
WRAPPER = r"""
import runpy, socket, sys

def _no_network(*a, **k):
    print("NETWORK_ATTEMPT", file=sys.stderr); raise SystemExit(99)
socket.socket.connect = _no_network
socket.socket.connect_ex = _no_network

BLOCKED = ("assignment_backend", "export_assignment", "langgraph",
           "langchain", "langchain_core", "langchain_google_genai",
           "langchain_tavily", "google", "dotenv")

class _Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            print("BLOCKED_IMPORT " + name, file=sys.stderr); raise SystemExit(99)
        return None
sys.meta_path.insert(0, _Block())

runpy.run_path(sys.argv[1], run_name="__main__")
"""


def load_script():
    spec = importlib.util.spec_from_file_location("run_workflow_manually", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class UnsafePathErrorsTests(unittest.TestCase):
    """The path comparison itself (no subprocess)."""

    @classmethod
    def setUpClass(cls):
        cls.m = load_script()
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.safe_db = os.path.join(cls.tmp.name, "chatbot.db")
        cls.safe_out = os.path.join(cls.tmp.name, "output")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def errors(self, db, out):
        return self.m.unsafe_path_errors(str(db), str(out))

    def test_defaults_are_allowed(self):
        self.assertEqual(
            self.errors(MANUAL_RUN_DIR / "chatbot.db", MANUAL_RUN_DIR / "output"), []
        )

    def test_explicit_temp_paths_are_allowed(self):
        self.assertEqual(self.errors(self.safe_db, self.safe_out), [])

    def test_real_db_is_refused(self):
        errs = self.errors(REAL_DB, self.safe_out)
        self.assertEqual(len(errs), 1)
        self.assertIn("ASSIGNMENT_DB_PATH", errs[0])

    def test_real_output_is_refused(self):
        errs = self.errors(self.safe_db, REAL_OUTPUT)
        self.assertEqual(len(errs), 1)
        self.assertIn("ASSIGNMENT_OUTPUT_DIR", errs[0])

    def test_both_real_paths_give_two_errors(self):
        self.assertEqual(len(self.errors(REAL_DB, REAL_OUTPUT)), 2)

    def test_dotdot_spelling_is_resolved(self):
        sneaky_db = f"{PROJECT_ROOT}{os.sep}src{os.sep}..{os.sep}chatbot.db"
        sneaky_out = f"{PROJECT_ROOT}{os.sep}scripts{os.sep}..{os.sep}output"
        self.assertNotEqual(sneaky_db, str(REAL_DB))  # different string...
        self.assertEqual(len(self.errors(sneaky_db, sneaky_out)), 2)  # ...same path

    def test_relative_paths_are_resolved_against_cwd(self):
        old = os.getcwd()
        os.chdir(PROJECT_ROOT)
        try:
            self.assertEqual(len(self.errors("chatbot.db", "output")), 2)
        finally:
            os.chdir(old)

    @unittest.skipUnless(os.name == "nt", "Windows paths are case-insensitive")
    def test_letter_case_is_ignored_on_windows(self):
        self.assertEqual(
            len(self.errors(str(REAL_DB).upper(), str(REAL_OUTPUT).lower())), 2
        )

    def test_folder_inside_real_output_is_refused(self):
        self.assertEqual(len(self.errors(self.safe_db, REAL_OUTPUT / "sub")), 1)
        self.assertEqual(len(self.errors(REAL_OUTPUT / "x.db", self.safe_out)), 1)

    def test_older_src_copies_are_refused(self):
        errs = self.errors(PROJECT_ROOT / "src" / "chatbot.db", PROJECT_ROOT / "src" / "output")
        self.assertEqual(len(errs), 2)


class GuardStopsScriptTests(unittest.TestCase):
    """Running the script for real: it must exit before the backend import."""

    def run_script(self, cwd=PROJECT_ROOT, **env_vars):
        env = {k: v for k, v in os.environ.items() if not k.startswith("ASSIGNMENT_")}
        env.update(GOOGLE_API_KEY="test-dummy", TAVILY_API_KEY="test-dummy")
        env.update({k: str(v) for k, v in env_vars.items()})
        env["LANGSMITH_TRACING"] = "false"
        return subprocess.run(
            [sys.executable, "-B", "-c", WRAPPER, str(SCRIPT)],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def setUp(self):
        self.manual_dir_existed = MANUAL_RUN_DIR.exists()

    def assert_refused(self, proc, *names):
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn("Refusing to run", proc.stderr)
        for name in names:
            self.assertIn(name, proc.stderr)
        self.assertNotIn("BLOCKED_IMPORT", proc.stderr)
        self.assertNotIn("NETWORK_ATTEMPT", proc.stderr)
        self.assertNotIn("Workflow started", proc.stdout)
        if not self.manual_dir_existed:  # exits before creating scripts/manual_run
            self.assertFalse(MANUAL_RUN_DIR.exists())

    def test_real_db_override_exits_before_backend_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = self.run_script(
                ASSIGNMENT_DB_PATH=REAL_DB, ASSIGNMENT_OUTPUT_DIR=Path(tmp) / "out"
            )
        self.assert_refused(proc, "ASSIGNMENT_DB_PATH")

    def test_real_output_override_exits_before_backend_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = self.run_script(
                ASSIGNMENT_DB_PATH=Path(tmp) / "x.db", ASSIGNMENT_OUTPUT_DIR="output"
            )  # relative, resolved against cwd = project root
        self.assert_refused(proc, "ASSIGNMENT_OUTPUT_DIR")


if __name__ == "__main__":
    unittest.main()
