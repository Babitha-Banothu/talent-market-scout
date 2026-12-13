import json

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.nodes.analyse import analyse_node
from src.nodes.brief import brief_node
from src.nodes.broaden import broaden_node
from src.nodes.clarify import clarify_node
from src.nodes.fetch import fetch_node
from src.nodes.intake import intake_node
from src.nodes.plan import plan_node
from src.llm import get_chat_model
from src.prompts import CLARIFICATION_PARSE_PROMPT
from src.schemas import AmbiguityCheck, HiringRequest, RemotePreference, Seniority
from src.state import ScoutState


def ambiguity_node(state: ScoutState) -> dict:
    """Parse request details and ambiguity with Gemini structured output."""
    raw_request = state.get("raw_request", "").strip()
    if not raw_request:
        return {"errors": ["Hiring request cannot be empty."]}

    exchanges = state.get("clarifications", [])
    payload = {"raw_request": raw_request, "clarification_exchanges": exchanges}
    errors = []
    try:
        structured = get_chat_model().with_structured_output(
            AmbiguityCheck,
            method="json_schema",
        )
        parsed = structured.invoke([
            ("system", CLARIFICATION_PARSE_PROMPT),
            ("user", json.dumps(payload, ensure_ascii=True)),
        ])
        if not isinstance(parsed, AmbiguityCheck):
            parsed = AmbiguityCheck.model_validate(parsed)
    except Exception as exc:
        errors.append(f"Gemini could not assess request ambiguity: {exc}")
        parsed = AmbiguityCheck(
            is_clear=False,
            reasons=["The request could not be reliably parsed."],
            questions=["What role and location should I search for?"],
        )

    role = (parsed.role or "").strip() or None
    location = (parsed.location or "").strip() or None
    questions = list(parsed.questions)
    missing = []
    if not role:
        missing.append("What specific role or discipline should I search for?")
    if not location:
        missing.append("Which city or region should I search in?")
    if location and not parsed.country_code:
        missing.append(f"Which country is {location} in?")
    for question in missing:
        if question not in questions:
            questions.append(question)

    is_clear = parsed.is_clear and not missing
    if not is_clear and not questions:
        questions = ["What role and location should I search for?"]
    ambiguity = AmbiguityCheck(
        is_clear=is_clear,
        reasons=parsed.reasons or (["The role, location, or country is unresolved."] if not is_clear else []),
        questions=[] if is_clear else list(dict.fromkeys(questions))[:3],
        role=role,
        location=location,
        seniority=parsed.seniority,
        remote_pref=parsed.remote_pref,
        currency=parsed.currency,
        country_code=parsed.country_code,
    )
    if not ambiguity.is_clear and state.get("clarify_rounds", 0) >= 2:
        errors.append("Request remains ambiguous after two clarification rounds; search was not run.")

    request = HiringRequest(
        role=role or "Unspecified role",
        location=location or "Unspecified location",
        seniority=parsed.seniority or Seniority.UNSPECIFIED,
        remote_pref=parsed.remote_pref or RemotePreference.ANY,
        currency=parsed.currency,
        country_code=parsed.country_code,
    )

    return {
        "request": request,
        "ambiguity": ambiguity,
        "errors": errors,
        "run_notes": ["Parsed the hiring request and assessed ambiguity."],
    }


def route_clarification(state: ScoutState) -> str:
    ambiguity = state.get("ambiguity")
    if ambiguity is not None and not ambiguity.is_clear:
        if state.get("clarify_rounds", 0) >= 2:
            return "end"
        return "clarify"
    return "plan"


def route_fetch(state: ScoutState) -> str:
    relevant_count = state.get("relevant_count", 0)
    retry_count = state.get("retry_count", 0)
    if relevant_count < 10 and retry_count < 2:
        return "broaden"
    return "analyse"


def build_graph():
    """Build and compile the Talent Market Scout LangGraph workflow."""
    builder = StateGraph(ScoutState)

    builder.add_node("intake", intake_node)
    builder.add_node("ambiguity", ambiguity_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan", plan_node)
    builder.add_node("fetch", fetch_node)
    builder.add_node("broaden", broaden_node)
    builder.add_node("analyse", analyse_node)
    builder.add_node("brief", brief_node)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "ambiguity")
    builder.add_conditional_edges(
        "ambiguity",
        route_clarification,
        {"clarify": "clarify", "plan": "plan", "end": END},
    )
    builder.add_edge("clarify", "ambiguity")
    builder.add_edge("plan", "fetch")
    builder.add_conditional_edges(
        "fetch",
        route_fetch,
        {"broaden": "broaden", "analyse": "analyse"},
    )
    builder.add_edge("broaden", "fetch")
    builder.add_edge("analyse", "brief")
    builder.add_edge("brief", END)

    return builder.compile(checkpointer=MemorySaver())


create_scout_graph = build_graph
