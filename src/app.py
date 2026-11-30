"""
Assignment Assistant - Streamlit UI.

Run from the project root:
    streamlit run src/app.py
"""

import html
import logging
from datetime import date, timedelta
from pathlib import Path
from assignment_backend import (
    request_changes,
    start_assignment,
    approve_assignment,
    submit_human_feedback,
    restore_assignment,
)

import streamlit as st

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Assignment Assistant",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------
# STYLE  (flat, neutral, ek hi accent colour)
# ---------------------------------------------------------------
st.markdown(
    """
<style>
:root {
    --bg: #0D1117;
    --panel: #161B22;
    --border: #30363D;
    --text: #E6EDF3;
    --muted: #8B949E;
    --accent: #2F81F7;
    --ok: #3FB950;
    --warn: #D29922;
    --fail: #F85149;
}

.stApp {background: var(--bg);}
header[data-testid="stHeader"] {background: transparent;}
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer {display: none !important;}
[data-testid="stSidebar"], [data-testid="collapsedControl"] {display: none !important;}
.block-container {padding-top: 3rem; padding-bottom: 3rem; max-width: 780px;}

/* ---------- header ---------- */
.brand {display: flex; align-items: center; gap: 16px;}
.mark {
    width: 46px; height: 46px; border-radius: 12px; flex-shrink: 0;
    display: flex; align-items: center; justify-content: center;
    background: rgba(47,129,247,0.12); border: 1px solid rgba(47,129,247,0.40);
}
.eyebrow {
    font-size: 0.7rem; font-weight: 600; letter-spacing: 1.4px; text-transform: uppercase;
    color: var(--accent); margin-bottom: 3px;
}
.app-title {font-size: 1.85rem; font-weight: 700; color: #F0F6FC; letter-spacing: -0.5px; line-height: 1.15;}
.app-sub   {font-size: 0.97rem; color: var(--muted); margin: 14px 0 0 0; line-height: 1.55; max-width: 560px;}
.rule      {border: none; border-top: 1px solid var(--border); margin: 22px 0 22px 0;}

/* ---------- progress ---------- */
.prog-bar {display: flex; gap: 4px; margin-bottom: 8px;}
.prog-seg {flex: 1; height: 4px; border-radius: 2px; background: var(--border);}
.prog-seg.on {background: var(--accent);}
.prog-label {font-size: 0.82rem; color: var(--muted); margin-bottom: 26px;}
.prog-label b {color: var(--text); font-weight: 600;}

/* ---------- section ---------- */
.sec {font-size: 1.05rem; font-weight: 600; color: var(--text); margin: 0 0 12px 0;}

/* ---------- cards ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--panel);
    border: 1px solid var(--border) !important;
    border-radius: 8px;
}

/* ---------- inputs ---------- */
[data-testid="stWidgetLabel"] p {color: var(--text); font-weight: 500; font-size: 0.88rem;}
div[data-baseweb="input"], div[data-baseweb="textarea"], div[data-baseweb="base-input"] {
    background: var(--bg) !important; border-radius: 6px !important;
}
div[data-baseweb="input"], div[data-baseweb="textarea"] {border: 1px solid var(--border) !important;}
div[data-baseweb="input"]:focus-within, div[data-baseweb="textarea"]:focus-within {
    border-color: var(--accent) !important; box-shadow: 0 0 0 1px var(--accent);
}
input, textarea {color: var(--text) !important;}
input::placeholder, textarea::placeholder {color: #6E7681 !important;}

/* ---------- buttons ---------- */
div.stButton > button, div.stDownloadButton > button {
    border-radius: 6px; font-weight: 500; padding: 0.5rem 1.1rem;
    background: var(--panel); color: var(--text); border: 1px solid var(--border);
}
div.stButton > button:hover, div.stDownloadButton > button:hover {
    border-color: var(--muted); color: #FFFFFF;
}
button[kind="primary"], button[data-testid="stBaseButton-primary"] {
    background: var(--accent) !important; color: #FFFFFF !important; border: 1px solid var(--accent) !important;
}
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {filter: brightness(1.1);}

/* ---------- tabs ---------- */
button[data-baseweb="tab"] {font-weight: 500;}
div[data-baseweb="tab-highlight"] {background-color: var(--accent) !important;}

/* ---------- summary row ---------- */
.summary {display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 18px;}
.box {background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 12px 16px;}
.box .k {font-size: 0.75rem; color: var(--muted);}
.box .v {font-size: 1.25rem; font-weight: 600; color: var(--text); margin-top: 2px;}
.box .v.ok {color: var(--ok);} .box .v.warn {color: var(--warn);}

/* ---------- evaluation rows ---------- */
.row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 11px 4px; border-bottom: 1px solid var(--border); color: var(--text); font-size: 0.93rem;
}
.row:last-of-type {border-bottom: none;}
.tag {font-size: 0.75rem; font-weight: 600; padding: 2px 10px; border-radius: 999px;}
.tag.ok   {color: var(--ok);   background: rgba(63,185,80,0.12);}
.tag.fail {color: var(--fail); background: rgba(248,81,73,0.12);}
.note {
    margin-top: 14px; padding: 12px 14px; border: 1px solid var(--border); border-radius: 6px;
    color: var(--text); font-size: 0.9rem; background: var(--bg);
}
.note span {color: var(--muted); display: block; font-size: 0.75rem; margin-bottom: 4px;}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------
# STATE
# ---------------------------------------------------------------
STEPS = ["Validate", "Research", "Draft", "Evaluate", "Optimize", "Review", "Export"]
ACTIVE_STEP = {"input": 0, "review": 5, "feedback": 5, "done": 6}

DEFAULTS = {
    "stage": "input",
    "form": {},
    "draft": "",
    "evaluation": {},
    "iterations": 0,
    "errors": [],
    "thread_id": None,
    "docx_path": "",
    "pdf_path": "",
    "export_error": None,
    "recovery_notice": False,
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


# Restore previous assignment after browser refresh
if "_restored" not in st.session_state:
    thread_id_from_url = st.query_params.get("thread_id")

    if thread_id_from_url:
        restored = restore_assignment(thread_id_from_url)

        if restored:
            values = restored["values"]

            st.session_state.thread_id = thread_id_from_url
            st.session_state.stage = restored["stage"]

            st.session_state.form = {
                "topic": values.get("topic", ""),
                "subject": values.get("subject", ""),
                "deadline": values.get("deadline", ""),
                "description": values.get("description", ""),
                "max_iterations": values.get("max_iterations", 2),
            }

            st.session_state.draft = values.get("draft", "")
            st.session_state.evaluation = values.get("evaluation", {})
            st.session_state.iterations = values.get("iterations", 0)
            st.session_state.errors = values.get("validated_error", [])

            st.session_state.docx_path = values.get("docx_path") or ""
            st.session_state.pdf_path = values.get("pdf_path") or ""
            st.session_state.export_error = values.get("export_error")
            st.session_state.recovery_notice = restored.get("recovered", False)

    st.session_state["_restored"] = True


def reset():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v

    st.query_params.clear()
    st.session_state["_restored"] = True


def validate(form: dict) -> list:
    """Backend ke input_validation node jaisa."""
    errors = []
    if not form["topic"].strip():
        errors.append("Topic is required.")
    if not form["subject"].strip():
        errors.append("Subject is required.")
    if not form["description"].strip():
        errors.append("Description is required.")
    if form["max_iterations"] < 1:
        errors.append("Maximum iterations must be at least 1.")
    return errors


def render_progress(active: int):
    segs = "".join(
        f'<div class="prog-seg {"on" if i <= active else ""}"></div>'
        for i in range(len(STEPS))
    )
    st.markdown(
        f'<div class="prog-bar">{segs}</div>'
        f'<div class="prog-label">Step {active + 1} of {len(STEPS)} &nbsp;·&nbsp; <b>{STEPS[active]}</b></div>',
        unsafe_allow_html=True,
    )


def section(title: str):
    st.markdown(f'<div class="sec">{title}</div>', unsafe_allow_html=True)


def read_export(path):
    """Exported file ke bytes, ya None agar file disk par nahi mili."""
    try:
        with open(path, "rb") as file:
            return file.read()
    except OSError:
        logger.exception("Could not read exported file %s", path)
        return None


# ---------------------------------------------------------------
# HEADER
# ---------------------------------------------------------------
st.markdown(
    '<div class="brand">'
    '<div class="mark">'
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#2F81F7" stroke-width="1.8" '
    'stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/>'
    '<path d="M14 3v5h5"/><path d="M9 13h6"/><path d="M9 17h4"/>'
    "</svg>"
    "</div>"
    "<div>"
    '<div class="eyebrow">Academic writing workflow</div>'
    '<div class="app-title">Assignment Assistant</div>'
    "</div>"
    "</div>"
    '<p class="app-sub">Research-backed drafts that are automatically evaluated, '
    "revised and approved by you before export.</p>"
    '<hr class="rule">',
    unsafe_allow_html=True,
)
render_progress(ACTIVE_STEP[st.session_state.stage])

# ---------------------------------------------------------------
# STAGE 1: INPUT
# ---------------------------------------------------------------
if st.session_state.stage == "input":
    section("Assignment details")

    with st.container(border=True):
        topic = st.text_input(
            "Topic", placeholder="e.g. AI Agents and the Future of Automation"
        )

        c1, c2 = st.columns(2)
        subject = c1.text_input("Subject", placeholder="e.g. Artificial Intelligence")
        deadline = c2.date_input(
            "Deadline", value=date.today() + timedelta(days=7), min_value=date.today()
        )

        description = st.text_area(
            "Description and requirements",
            height=150,
            placeholder="Word count, required sections (e.g. Methodology), citation style, other instructions",
        )

        max_iterations = st.number_input(
            "Maximum revision rounds",
            min_value=1,
            max_value=5,
            value=2,
            step=1,
            help="Evaluator fail ho to optimizer kitni baar draft ko dobara improve kare.",
        )

        for e in st.session_state.errors:
            st.error(e)

        go = st.button("Generate draft", type="primary")

    if go:
        form = {
            "topic": topic,
            "subject": subject,
            "deadline": str(deadline),
            "description": description,
            "max_iterations": int(max_iterations),
        }
        errors = validate(form)
        st.session_state.errors = errors

        if not errors:
            st.session_state.form = form

            try:
                with st.spinner("Generating your assignment..."):
                    state_values, thread_id = start_assignment(form)
                    st.query_params["thread_id"] = thread_id
            except Exception:
                logger.exception("start_assignment failed")
                st.error(
                    "Could not generate the draft because the research or AI service "
                    "failed or timed out. Please try again in a moment."
                )
                st.stop()

            st.session_state.thread_id = thread_id

            if not state_values.get("is_valid", False):
                st.session_state.errors = state_values.get("validated_error", [])

            else:
                st.session_state.draft = state_values.get("draft", "")
                st.session_state.evaluation = state_values.get("evaluation", {})
                st.session_state.iterations = state_values.get("iterations", 0)

                st.session_state.stage = "review"
            # ----------------------------------------------------------------
        st.rerun()

# ---------------------------------------------------------------
# STAGE 2: REVIEW
# ---------------------------------------------------------------
elif st.session_state.stage == "review":
    ev = st.session_state.evaluation
    draft = st.session_state.draft
    passed = all(
        ev[k]
        for k in [
            "topic_relevance",
            "follows_description",
            "references_ok",
            "methodology_ok",
        ]
    )

    st.markdown(
        '<div class="summary">'
        f'<div class="box"><div class="k">Evaluation</div>'
        f'<div class="v {"ok" if passed else "warn"}">{"Passed" if passed else "Needs work"}</div></div>'
        f'<div class="box"><div class="k">Revision rounds</div>'
        f'<div class="v">{st.session_state.iterations} / {st.session_state.form["max_iterations"]}</div></div>'
        f'<div class="box"><div class="k">Word count</div><div class="v">{len(draft.split())}</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    tab_draft, tab_eval = st.tabs(["Draft", "Evaluation"])

    with tab_draft:
        with st.container(border=True):
            st.markdown(draft)

    with tab_eval:
        labels = {
            "topic_relevance": "Topic relevance",
            "follows_description": "Follows description",
            "references_ok": "References match sources",
            "methodology_ok": "Methodology covered",
        }
        rows = ""
        for key, label in labels.items():
            ok = ev[key]
            rows += (
                f'<div class="row"><span>{label}</span>'
                f'<span class="tag {"ok" if ok else "fail"}">{"Pass" if ok else "Fail"}</span></div>'
            )
        with st.container(border=True):
            st.markdown(rows, unsafe_allow_html=True)
            safe_feedback = html.escape(ev.get("feedback", "")).replace("\n", "<br>")

            st.markdown(
                f'<div class="note"><span>Evaluator feedback</span>{safe_feedback}</div>',
                unsafe_allow_html=True,
            )

    st.write("")
    section("Review decision")
    b1, b2, _ = st.columns([1, 1.4, 2])

    if b1.button("Approve", type="primary"):
        try:
            with st.spinner("Approving and exporting assignment..."):
                state_values = approve_assignment(st.session_state.thread_id)
        except Exception:
            logger.exception("approve_assignment failed")
            st.error("Could not approve the assignment. Please try again.")
            st.stop()

        st.session_state.docx_path = state_values.get("docx_path", "")
        st.session_state.pdf_path = state_values.get("pdf_path", "")
        st.session_state.export_error = state_values.get("export_error")

        st.session_state.stage = "done"
        st.rerun()

    if b2.button("Request changes"):
        try:
            with st.spinner("Preparing feedback section..."):
                state_values = request_changes(st.session_state.thread_id)
        except Exception:
            logger.exception("request_changes failed")
            st.error("Could not open the feedback section. Please try again.")
            st.stop()
        st.session_state.stage = "feedback"
        st.rerun()

# ---------------------------------------------------------------
# STAGE 3: FEEDBACK
# ---------------------------------------------------------------
elif st.session_state.stage == "feedback":
    section("Requested changes")
    if st.session_state.recovery_notice:
        st.info("Your last change request didn't finish. Please submit it again.")
    with st.expander("Current draft"):
        st.markdown(st.session_state.draft)

    with st.container(border=True):
        fb = st.text_area(
            "What should be changed?",
            height=130,
            placeholder="e.g. Expand the conclusion and add an example to the introduction.",
        )
        c1, c2, _ = st.columns([1.3, 1, 2.5])
        if c1.button("Apply changes", type="primary"):
            if not fb.strip():
                st.warning("Please write your feedback first.")
            else:
                try:
                    with st.spinner("Submitting feedback and generating new draft..."):
                        state_values = submit_human_feedback(
                            st.session_state.thread_id, fb.strip()
                        )
                except Exception:
                    logger.exception("submit_human_feedback failed")
                    st.error(
                        "Could not apply your changes because the AI service failed "
                        "or timed out. Please try again in a moment."
                    )
                    st.stop()
                st.session_state.draft = state_values.get("draft", "")
                st.session_state.evaluation = state_values.get("evaluation", {})
                st.session_state.iterations = state_values.get("iterations", 0)
                st.session_state.recovery_notice = False

                st.session_state.stage = "review"
                st.rerun()


# ---------------------------------------------------------------
# STAGE 4: DONE
# ---------------------------------------------------------------
elif st.session_state.stage == "done":
    section("Draft approved")

    with st.container(border=True):
        if st.session_state.export_error:
            st.error(st.session_state.export_error)

        elif not st.session_state.docx_path:
            st.error("Export files are not available.")

        else:
            # Read DOCX file
            docx_data = read_export(st.session_state.docx_path)

            # DOCX Download (always shown when DOCX exists)
            if docx_data is None:
                st.error(
                    "The Word document could not be found on disk. "
                    "It may have been moved or deleted."
                )
            else:
                st.download_button(
                    "Download Word Document",
                    data=docx_data,
                    # exporter ne disk par already sanitized naam rakha hai
                    file_name=Path(st.session_state.docx_path).name,
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )

            # PDF is checked independently, so a PDF failure does not hide the DOCX
            if st.session_state.pdf_path:
                # Read PDF file
                pdf_data = read_export(st.session_state.pdf_path)

                # PDF Download
                if pdf_data is None:
                    st.warning(
                        "The PDF could not be found on disk. "
                        "It may have been moved or deleted."
                    )
                else:
                    st.download_button(
                        "Download PDF",
                        data=pdf_data,
                        file_name=Path(st.session_state.pdf_path).name,
                        mime="application/pdf",
                    )
            else:
                st.warning(
                    "PDF could not be generated, but the Word document is still available."
                )

    st.write("")

    if st.button("New assignment"):
        reset()
        st.rerun()
