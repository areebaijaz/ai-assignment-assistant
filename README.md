# AI Assignment Assistant

**Live demo:** https://areeba-assignment-assistant.streamlit.app

An AI-powered academic assignment assistant built with **Python, LangGraph, Gemini, Tavily and Streamlit**.

You describe an assignment. The agent researches the topic on the web, writes a structured draft, evaluates it against your requirements, improves it automatically, and then **waits for your approval**. You can approve it or request specific changes. Once approved, the assignment is exported as a **Word document and a PDF**.

---

## The problem it solves

A single LLM prompt for an assignment usually gives one unchecked answer. It may ignore required sections, invent sources, and leave you no way to steer it.

This project turns assignment writing into a controlled workflow:

- **Research first:** drafts are grounded in real web search results (Tavily), and the prompts forbid inventing references.
- **References written by code, not by the AI:** the model only cites sources as `[S1]`, `[S2]`, …; the References list is built in Python from the exact Tavily titles and URLs, so titles cannot be altered or invented.
- **Built-in quality check:** a separate evaluator checks every draft against the assignment's own requirements.
- **Automatic improvement, with a limit:** failed drafts are revised up to a limit you choose.
- **A human stays in control:** nothing is exported until you approve it, and your requested edits are applied as targeted changes rather than full rewrites.
- **Progress is never lost:** the workflow state is saved to SQLite, so you can refresh the page and continue where you left off.

---

## Key features

- **Assignment form:** topic, subject, deadline (date picker, past dates not allowed), description and requirements, and the maximum number of automatic revision rounds (1–5).
- **Input validation** in both the UI and the workflow. Invalid input stops the workflow before any API call.
- **Web research** with Tavily (5 results per search), used as context for writing and evaluation. The search query is capped at 1,000 characters (Tavily rejects queries over 1,500); the full description is still used for drafting and evaluation.
- **Draft generation** with Google Gemini, following the required sections, word count and citation style.
- **Structured evaluation** on four criteria (topic relevance, follows description, references match sources, methodology covered), with written feedback.
- **References built in code:** search results are numbered as sources `[S1]`, `[S2]`, …. Gemini only cites them in the text; after every draft and revision, Python replaces any References section the model wrote with one built from the cited numbers, using the exact titles and URLs. Grouped citations such as `[S1, S5]` are supported.
- **Automated reference check:** plain Python code (not the AI) also checks the in-text citations and the References list against the sources. Problems it can fix go to the optimizer; anything a person must check is flagged for manual verification and is never rewritten automatically.
- **Automatic optimization loop** that revises failing drafts until they pass or the revision limit is reached.
- **Human-in-the-loop review:** approve the draft, or request changes in your own words.
- **Targeted edits:** your feedback changes only the parts you asked about; everything else stays as it was.
- **SQLite checkpointing** with resume after a browser refresh (`?thread_id=` in the URL).
- **Recovery from failed change requests:** if a change request fails midway (for example a temporary AI service error), the app returns you to the feedback step with the original draft so you can submit again.
- **DOCX and PDF export** with formatting, a "Submission deadline" line, safe and unique file names, and download buttons.
- **Privacy-minded deadline handling:** the deadline is only added to the exported files. It is never sent to Gemini or Tavily.
- **Reliability:** retries for failed web searches and empty AI responses, friendly error messages in the UI, and a DOCX download that still works if PDF generation fails.
- **Optional LangSmith tracing** to see every node, prompt, token count and cost of a run.
- **146 automated tests** that run offline: Gemini and Tavily are mocked, LangSmith tracing is turned off, and all data goes to temporary folders.

---

## Technology stack

| Area | Technology |
|---|---|
| Language | Python 3.12 |
| Agent workflow | [LangGraph](https://github.com/langchain-ai/langgraph) (`StateGraph`, conditional edges, `interrupt`, `RetryPolicy`) |
| LLM | Google Gemini (`gemini-3.1-flash-lite`) via LangChain (`langchain-google-genai`) |
| Web research | Tavily Search (`langchain-tavily`) |
| Structured output | Pydantic schema for the evaluator |
| Persistence | SQLite via `langgraph-checkpoint-sqlite` |
| Export | `python-docx` (Word), `reportlab` (PDF) |
| User interface | Streamlit |
| Configuration | `python-dotenv` |
| Package management | [uv](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`) |
| Testing | `unittest`, Streamlit `AppTest`, `pypdf` (to read the exported PDFs in tests) |

---

## Workflow and architecture

The workflow is a LangGraph `StateGraph`. The diagram below matches the edges of the compiled graph in `src/assignment_backend.py`:

```mermaid
flowchart TD
    START([Start]) --> V[input_validation]
    V -- invalid --> END([End])
    V -- valid --> R[research_node<br/>Tavily search]
    R --> G[generate_draft<br/>Gemini]
    G --> E[evaluate_node<br/>Gemini, structured output]
    E -- "failed and rounds left" --> O[optimize_node<br/>Gemini]
    E -- "passed, limit reached, or only<br/>manual reference checks left" --> H{{human_review_node<br/>interrupt}}
    O -- automatic round --> E
    O -- human feedback round --> EH[evaluate_after_human_edit]
    EH --> H
    H -- request_changes --> F{{get_feedback<br/>interrupt}}
    F --> O
    H -- approved --> X[export_assignment_node<br/>DOCX + PDF]
    X --> END
```

| Node | What it does |
|---|---|
| `input_validation` | Checks that topic, subject, description and deadline are present and that the revision limit is at least 1. Invalid input goes straight to the end. |
| `research_node` | Runs one Tavily search built from subject, topic and description, shortened at a word boundary to 1,000 characters if needed. Results are stored as numbered sources (`S1`, `S2`, …). Tavily failures raise `ResearchError` and are retried (up to 3 attempts). |
| `generate_draft` | Writes the draft with Gemini from the requirements and research findings. It is told to cite sources only as `[S#]` in the text, not to write a References section, and to flag missing evidence. The References list is then added in code (`attach_references`). |
| `evaluate_node` | Scores the draft on four criteria with structured output and gives feedback. The references criterion is decided by the automated reference check. |
| `optimize_node` | Revises the draft. In automatic rounds it fixes the evaluator's issues. In human rounds it applies only your requested changes. The References list is rebuilt in code after every revision. |
| `evaluate_after_human_edit` | Re-evaluates a human-requested edit, then returns directly to your review. |
| `human_review_node` / `get_feedback` | LangGraph `interrupt`s that pause the workflow for your decision and your feedback text. |
| `export_assignment_node` | Exports the approved draft to DOCX and PDF. Export errors are shown in the UI instead of crashing the app. |

### Code layout
- `src/assignment_backend.py`: graph, nodes, routing, checkpointer, and the wrapper functions the UI calls (`start_assignment`, `approve_assignment`, `request_changes`, `submit_human_feedback`, `restore_assignment`).
- `src/export_assignment.py`: converts the Markdown draft to DOCX and PDF.
- `src/app.py`: Streamlit UI with four stages: input, review, feedback, done.

---

## Human-in-the-loop approval and feedback

After evaluation, the workflow **pauses** at `human_review_node`, and the review page shows:

- the draft
- the overall evaluation (*Passed* / *Needs work*), with each of the four criteria and the evaluator's feedback
- how many automatic revision rounds were used, and the word count

You then choose one of two options:

- **Approve:** the workflow resumes and exports the draft.
- **Request changes:** the workflow pauses again at `get_feedback`. You describe the changes, the optimizer applies them as a **targeted edit** (it is told to change only what you asked for), the edited draft is re-evaluated, and you return to the review page. You can request changes as many times as you need.

Nothing is exported until you approve. While the workflow is waiting for feedback, the export step cannot run.

---

## Evaluation and optimization

The evaluator returns a Pydantic `EvaluationSchema`:

| Criterion | Meaning |
|---|---|
| `topic_relevance` | The draft fits the subject, topic and assignment goal |
| `follows_description` | Every explicit requirement is met (length, format, sections). The real word count is passed to the evaluator. |
| `references_ok` | Decided by the automated reference check (code, not the AI): every reference and citation must correspond to a retrieved source. The AI's own opinion is kept separately for transparency. |
| `methodology_ok` | A methodology section is present and adequate *when the assignment requires one* |
| `feedback` | Concrete, per-criterion suggestions |

A draft **passes** only if all four criteria are true. If it fails and automatic rounds remain (`iterations < max_iterations`), `optimize_node` revises it using the evaluator's feedback, and it is evaluated again. When the draft passes or the limit is reached, it goes to human review. If the only problem is references that need manual verification, the draft also goes straight to human review, because the optimizer cannot supply missing evidence. Only automatic rounds count toward the limit; your change requests do not.

---

## Reference verification

### References are built in code

Copying titles and URLs is a job for code, not for a language model. Earlier versions asked Gemini to write the References list, and it sometimes shortened a title or invented one when the search result had none. Now:

1. **Numbered sources:** each Tavily result is stored as `S1`, `S2`, … with its title, URL and text snippet.
2. **The model only cites:** Gemini cites sources in the text as `[S1]`, or several at once as `[S1][S3]` or `[S1, S3]`, and is told not to write a References section.
3. **Code writes the list:** after every draft and every revision, `attach_references` removes any References section the model wrote anyway, finds the cited numbers in order of first use, and adds a bulleted list with the exact title, website and URL of each one. Unknown numbers such as `[S9]` are skipped, never invented.
4. **Sources without a title:** Tavily sometimes returns the page URL as the title. Such a title is treated as missing, so the model sees `(no title)` and the reference is listed by website and URL only.

### The reference check (safety net)

Reference checking is done by plain Python code, so the same draft and sources always give the same result. It checks the in-text citations and, as a safety net, the References list.

- **Each References entry gets one verdict:**

| Verdict | Meaning | Result |
|---|---|---|
| `MATCHED_RETRIEVED_SOURCE` | Source number, URL and exact title all match one retrieved source | Passes |
| `INCOMPLETE_REFERENCE` | Identifies a retrieved source but is missing its number, URL or quoted title | Optimizer fixes it |
| `METADATA_MISMATCH` | The search evidence contradicts it (wrong URL or title, or authors of a work cited inside the source) | Optimizer fixes it |
| `SECONDARY_MENTION` | A work only mentioned inside a source, listed as if it were retrieved | Optimizer cites it as "as cited in [S#]" instead |
| `UNVERIFIABLE` | Not found in the retrieved evidence | Optimizer removes or replaces it |
| `NEEDS_MANUAL_VERIFICATION` | Linked to a source, but the evidence is not enough to confirm it (e.g. a cut-off title or unconfirmed authors) | You check it |
| `POSSIBLE_MENTION` | Only part of it (some names, the year or the title) appears in a source | You check it |

- **In-text citations** are checked too: unknown `[S#]` numbers, sources cited but not listed, and author-year citations that are not in the sources. A missing References section fails when the assignment asks for references.
- **Possible citations** such as "(Smith, 2020)" that cannot be confirmed are flagged for manual verification instead of being ignored. Exact regulation and standard names such as "(GDPR, 2018)" are not treated as citations.
- **Optimizer protection:** the optimizer is told that the automated check is the only authority on references. It keeps matched references unchanged, fixes only the listed problems, and never changes references marked for manual verification.
- **Title tags:** tags such as `[PDF]` or `(PDF)` are removed from both the source title and the reference title before they are compared.
- **Older sessions** saved before this check existed keep their previous behaviour.

"Matched" only means a reference corresponds to the search evidence that was available. It is not an independent check of the full bibliography.

---

## SQLite checkpointing and resume

- Every workflow step is checkpointed to **`chatbot.db`** in the project root with LangGraph's `SqliteSaver`.
- Each assignment is a separate thread. After generation, the thread ID is added to the page URL (`?thread_id=...`).
- **Refreshing the page** restores the review, feedback or done stage of that thread.
- The database and output paths are fixed to the project root, so they don't depend on the folder you launch from. For testing, they can be overridden with `ASSIGNMENT_DB_PATH` and `ASSIGNMENT_OUTPUT_DIR`.

---

## DOCX / PDF export

Approved drafts are saved to the **`output/`** folder in the project root and offered as downloads.

- **Supported Markdown:** headings (`#`, `##`, `###`), bullet lists, numbered lists, **bold**, *italic* and `inline code`.
- **Deadline line:** `Submission deadline: 6 December 2026` (for example) is inserted under the title.
- **File names:** created from the topic with unsafe characters removed. Duplicates get `_1`, `_2`, and so on, so existing files are never overwritten.
- **Checks:** both files are checked after export. If the PDF fails, the Word document is still offered, with a warning.
- **Missing files:** if an exported file is later missing on disk, the done page shows a clear message instead of an error.

---

## Project structure

```
ai-assignment-assistant/
├── src/
│   ├── app.py                    # Streamlit UI
│   ├── assignment_backend.py     # LangGraph workflow + UI wrapper functions
│   ├── export_assignment.py      # DOCX / PDF export
│   └── .env.example              # Template for your API keys
├── tests/                        # 146 offline tests (unittest)
│   ├── test_deadline.py
│   ├── test_feedback_recovery.py
│   ├── test_manual_script.py
│   ├── test_reference_verification.py
│   ├── test_reliability.py
│   └── test_workflow_paths.py
├── scripts/
│   └── run_workflow_manually.py  # Optional live end-to-end run (real API calls)
├── notebooks/
│   ├── README.md
│   └── ai_assignment_backend.ipynb   # Early prototype, kept for reference only
├── pyproject.toml
├── uv.lock
└── .python-version
```

These are created when you run the app and are excluded from Git: `src/.env`, `chatbot.db` (plus SQLite `-wal`/`-shm` files), `output/` and `scripts/manual_run/`.

---

## Installation and setup

**Requirements:** Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/areebaijaz/ai-assignment-assistant.git
cd ai-assignment-assistant
uv sync
```

`uv sync` creates a virtual environment and installs the exact versions from `uv.lock`, including the development tools used by the tests.

### Environment variables

The app needs two API keys:

| Variable | Where to get it |
|---|---|
| `GOOGLE_API_KEY` | [Google AI Studio](https://aistudio.google.com/apikey) |
| `TAVILY_API_KEY` | [Tavily](https://app.tavily.com) |

Copy the template **inside `src/`** and fill in your own keys:

```bash
# macOS / Linux
cp src/.env.example src/.env

# Windows (Command Prompt)
copy src\.env.example src\.env
```

```dotenv
GOOGLE_API_KEY=your-google-api-key-here
TAVILY_API_KEY=your-tavily-api-key-here
```

`src/.env` is listed in `.gitignore`. Never commit real keys.

### Optional: LangSmith tracing

The app works without LangSmith. To trace runs, add these to `src/.env` (see `src/.env.example`) and set `LANGSMITH_TRACING=true`:

| Variable | Meaning |
|---|---|
| `LANGSMITH_TRACING` | `true` to send traces, `false` to turn tracing off |
| `LANGSMITH_ENDPOINT` | LangSmith API URL |
| `LANGSMITH_API_KEY` | Your [LangSmith](https://smith.langchain.com) API key |
| `LANGSMITH_AGENT_ID` / `LANGSMITH_AGENT_ENVIRONMENT` | Where the traces are stored in your LangSmith workspace |

Each run then shows every node, the prompts sent to Gemini, token counts and the cost. In our test runs, one assignment cost about **$0.004–$0.012 in Gemini tokens**, depending on the number of revision rounds (Tavily usage is billed separately).

---

## Running the app

From the project root:

```bash
uv run streamlit run src/app.py
```

Streamlit prints a local URL (by default `http://localhost:8501`). Then:

1. Fill in the assignment details and click **Generate draft**.
2. Review the draft and its evaluation.
3. Click **Request changes** to describe edits, or **Approve** to export.
4. Download the Word document and PDF.

Each run makes real calls to the Gemini and Tavily APIs using your keys.

---

## Running the tests

```bash
uv run python -m unittest discover -s tests -v
```

**146 tests pass** in the latest verified run. The tests are fully offline:

- Gemini and Tavily are replaced with scripted fakes, LangSmith tracing is turned off, and the workflow tests block outbound network connections.
- Every test uses a temporary SQLite database and output folder, so your real `chatbot.db` and `output/` are never touched.
- They run the **real** LangGraph graph (nodes, routing, interrupts, retries) and the **real** Streamlit app through `AppTest`.

They cover:
- input validation
- direct approval
- multi-round feedback
- the optimization loop and its limit
- empty-output retries
- Tavily failures and retries
- the Tavily search-query length limit
- References built in code (order of first use, grouped citations like `[S1, S5]`, sources without a title, unknown numbers)
- reference verification (verdicts, `[PDF]` title tags, in-text and possible citations, routing and optimizer instructions)
- export success and failure paths
- file naming
- deadline handling
- recovery after failed feedback
- resume after refresh
- UI error messages
- the safety guard of the manual script

### Optional: live end-to-end run

```bash
uv run python scripts/run_workflow_manually.py
```

This runs the complete workflow (generate → request changes → feedback → approve → export) against the **real** APIs. It writes only to `scripts/manual_run/` and refuses to run if pointed at the app's real database or output folder.

---

## Known limitations

- The exporter handles common Markdown (headings, lists, bold, italic, inline code). Tables, links, horizontal rules and nested lists are exported as plain text.
- If the first generation fails (for example, the AI service is temporarily overloaded), start the assignment again from the form. The app shows a friendly error but cannot resume that run.
- Temporary Gemini overload errors (HTTP 503) are not retried automatically yet.
- Refreshing the page *while* the first draft is being generated loses that run.
- The reference check only sees Tavily's short text snippets, not full articles, so some references can only be marked for manual verification.
- When Tavily returns no page title, the reference is listed by website and URL only; check the title yourself.
- Citation ranges such as `[S1-S3]` are not recognised; the model is asked to cite each source number.
- Organisation, product and place names followed by a year (e.g. "(Visa, 2023)") are flagged as possible citations for you to check.
- Author-year citations without a year, such as "(Smith, n.d.)", are not checked in the text.
- Drafts are AI-generated starting points. Always review and verify the content and sources before submitting academic work.