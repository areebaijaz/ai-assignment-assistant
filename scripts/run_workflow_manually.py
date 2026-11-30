"""Manual end-to-end run of the workflow against the LIVE Gemini and Tavily APIs.

Not a unit test: it makes real (billed) API calls using the keys in src/.env.
Steps: start -> request changes -> submit feedback -> approve -> export.

Safety: by default it does NOT use the app's real chatbot.db or output/.
It writes to scripts/manual_run/ instead (gitignored). To point it somewhere
else, set ASSIGNMENT_DB_PATH / ASSIGNMENT_OUTPUT_DIR before running. It
refuses to start if either one resolves to the project's real data.

Run from the project root:
    uv run python scripts/run_workflow_manually.py
"""

import os
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC = PROJECT_ROOT / "src"
MANUAL_RUN_DIR = Path(__file__).resolve().parent / "manual_run"

# The app's real data (root) and the older copies from launches inside src/.
PROTECTED_DB_FILES = (PROJECT_ROOT / "chatbot.db", SRC / "chatbot.db")
PROTECTED_OUTPUT_DIRS = (PROJECT_ROOT / "output", SRC / "output")


def unsafe_path_errors(db_path, output_dir):
    """Errors for paths that resolve to the project's real database/output.

    Compares resolved paths (so relative paths, '..' and, on Windows, letter
    case cannot slip past). A path inside a real output folder also counts.
    """
    errors = []
    for name, value in (
        ("ASSIGNMENT_DB_PATH", db_path),
        ("ASSIGNMENT_OUTPUT_DIR", output_dir),
    ):
        p = Path(value).resolve()
        hits_db = any(p == db.resolve() for db in PROTECTED_DB_FILES)
        hits_output = any(
            p == out.resolve() or p.is_relative_to(out.resolve())
            for out in PROTECTED_OUTPUT_DIRS
        )
        if hits_db or hits_output:
            errors.append(f"{name} resolves to real project data: {p}")
    return errors


def main():
    # Must be set before importing the backend: it resolves both paths
    # at import time. setdefault keeps an explicitly chosen location.
    os.environ.setdefault("ASSIGNMENT_DB_PATH", str(MANUAL_RUN_DIR / "chatbot.db"))
    os.environ.setdefault("ASSIGNMENT_OUTPUT_DIR", str(MANUAL_RUN_DIR / "output"))

    # Refuse before importing the backend (no DB connection, no API calls).
    errors = unsafe_path_errors(
        os.environ["ASSIGNMENT_DB_PATH"], os.environ["ASSIGNMENT_OUTPUT_DIR"]
    )
    if errors:
        sys.exit(
            "Refusing to run: this script must not use the app's real data.\n  "
            + "\n  ".join(errors)
            + "\nUnset these variables to use scripts/manual_run/, "
            "or point them somewhere else."
        )

    MANUAL_RUN_DIR.mkdir(exist_ok=True)
    sys.path.insert(0, str(SRC))
    from assignment_backend import DB_PATH, graph
    from export_assignment import OUTPUT_DIR
    from langgraph.types import Command

    print("Database:", DB_PATH)
    print("Output folder:", OUTPUT_DIR)

    initial_state = {
        "topic": "Impact of Artificial Intelligence in Software Engineering",
        "subject": "Artificial Intelligence",
        "deadline": "2026-11-20",
        "description": "Write an academic assignment with introduction, benefits, challenges, applications and conclusion. Include a methodology section.",
        "max_iterations": 2,
        "validated_error": [],
        "draft": "",
        "research_results": "",
        "evaluation": {},
        "human_feedback": "",
        "iterations": 0,
        "decisions": "",
        "docx_path": "",
        "pdf_path": "",
        "is_valid": False,
        "export_error": None,
    }

    thread_id = str(uuid.uuid4())

    config = {"configurable": {"thread_id": thread_id}}

    print("Workflow started...")

    result = graph.invoke(initial_state, config=config)

    print("\nWorkflow paused or completed!")

    snapshot = graph.get_state(config)

    print("\nCurrent workflow state:")
    print("Draft:", snapshot.values.get("draft", "")[:500])

    print("\nInterrupt information:")
    print(snapshot.tasks)

    print("\nRequesting changes ...")

    result = graph.invoke(Command(resume="request_changes"), config=config)

    snapshot = graph.get_state(config)

    print("\nFeedback interrupt:")
    print(snapshot.tasks)

    print("\nSubmitting human feedback...")

    result = graph.invoke(
        Command(
            resume="Please add more detailed real-world applications of AI in software engineering."
        ),
        config=config,
    )

    snapshot = graph.get_state(config)

    print("\nUpdated draft:")
    print(snapshot.values.get("draft", "")[:1000])

    print("\nNext interrupt:")
    print(snapshot.tasks)

    print("\nApproving updated assignment...")

    result = graph.invoke(Command(resume="approve"), config=config)

    snapshot = graph.get_state(config)

    print("\nFinal workflow state:")
    print("DOCX:", snapshot.values.get("docx_path"))
    print("PDF:", snapshot.values.get("pdf_path"))
    print("Export Error:", snapshot.values.get("export_error"))
    print("Next:", snapshot.next)


if __name__ == "__main__":
    main()
