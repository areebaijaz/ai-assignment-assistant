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
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
import os
from pathlib import Path
from export_assignment import export_assignment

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


def research_node(state: AssignmentState):
    query = f"{state['subject']} {state['topic']} {state['description']}"

    results = search_tool.invoke({"query": query})

    # TavilySearch errors raise nahi karta: API/network error par {"error": e}
    # deta hai, aur "no results" par error message string. Dono ko fail karo
    # taake error text LLM ko research ke taur par na jaye.
    if isinstance(results, str):
        raise ResearchError(f"Tavily search failed: {results}")
    if isinstance(results, dict) and "error" in results:
        raise ResearchError(f"Tavily search failed: {results['error']!r}")

    return {"research_results": str(results)}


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

    result = generate_draft_model.invoke([system_message, human_message]).content

    draft = extract_text(result)
    if not draft.strip():
        raise EmptyModelOutputError("Draft generator returned an empty draft.")

    return {"draft": draft}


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

    result = evaluator_llm.invoke([system_message, human_message])
    if result is None:
        raise EmptyModelOutputError(
            "Evaluator returned no structured output (empty or invalid response from Gemini)."
        )
    # convert in dict
    evaluation = result.model_dump()
    #  store in evaluation dict key "passed"
    # all() tumhari charon conditions ko check karta hai; evaluation["passed"] us check ka final result save karta hai. Abhi yeh code sirf pass/fail calculate kar raha hai, Optimizer ya HITL par routing baad mein conditional edges mein define hogi.
    evaluation["passed"] = all(
        [
            result.topic_relevance,
            result.follows_description,
            result.references_ok,
            result.methodology_ok,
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

    if human_feedback:
        system_message = SystemMessage(content=HUMAN_EDIT_PROMPT)
        feedback_block = (
            f"Human Reviewer Feedback (apply exactly this):\n{human_feedback}"
        )
    else:
        system_message = SystemMessage(content=AUTO_MODE_PROMPT)
        feedback_block = f"Evaluator Feedback:\n{state['evaluation']['feedback']}"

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

{feedback_block}

Return the complete revised draft now.
"""
    )

    response = optimizer_model.invoke([system_message, human_message]).content
    draft = extract_text(response)
    if not draft.strip():
        raise EmptyModelOutputError("Optimizer returned an empty draft.")

    result = {"draft": draft}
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
