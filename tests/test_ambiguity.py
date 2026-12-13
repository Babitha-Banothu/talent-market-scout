import src.graph as graph_module
from src.schemas import (
    AmbiguityCheck,
    RemotePreference,
    Seniority,
)


def run_with_structured_result(monkeypatch, parsed, state):
    class StructuredModel:
        def invoke(self, messages):
            return parsed

    class ChatModel:
        def with_structured_output(self, schema, method):
            assert schema is AmbiguityCheck
            assert method == "json_schema"
            return StructuredModel()

    monkeypatch.setattr(graph_module, "get_chat_model", lambda: ChatModel())
    return graph_module.ambiguity_node(state)


def test_clear_request_parses_search_dimensions(monkeypatch):
    result = run_with_structured_result(
        monkeypatch,
        AmbiguityCheck(
            is_clear=True,
            role="Senior Data Analyst",
            location="Bengaluru, India",
            seniority=Seniority.SENIOR,
            remote_pref=RemotePreference.REMOTE,
            currency="inr",
            country_code="in",
        ),
        {"raw_request": "Senior remote Data Analyst in Bengaluru, INR"},
    )
    assert result["ambiguity"].is_clear
    assert result["request"].role == "Senior Data Analyst"
    assert result["request"].location == "Bengaluru, India"
    assert result["request"].seniority == Seniority.SENIOR
    assert result["request"].remote_pref == RemotePreference.REMOTE
    assert result["request"].currency == "INR"
    assert result["request"].country_code == "IN"


def test_ambiguous_request_asks_targeted_questions(monkeypatch):
    result = run_with_structured_result(
        monkeypatch,
        AmbiguityCheck(
            is_clear=False,
            reasons=["The role is broad."],
            questions=["Which engineering discipline?"],
            role="Engineer",
            location="Austin",
        ),
        {"raw_request": "Engineer in Austin"},
    )
    assert not result["ambiguity"].is_clear
    assert "Which engineering discipline?" in result["ambiguity"].questions
    assert "Which country is Austin in?" in result["ambiguity"].questions
    assert 1 <= len(result["ambiguity"].questions) <= 3


def test_vague_answer_does_not_fill_missing_request_fields(monkeypatch):
    result = run_with_structured_result(
        monkeypatch,
        AmbiguityCheck(
            is_clear=False,
            reasons=["The user could not specify the role or location."],
            questions=["What role and location should I search for?"],
        ),
        {
            "raw_request": "Find someone",
            "clarifications": [{
                "questions": ["What role and location should I search for?"],
                "answers": ["not sure"],
            }],
        },
    )
    assert not result["ambiguity"].is_clear
    assert result["request"].role == "Unspecified role"
    assert result["request"].location == "Unspecified location"


def test_state_reducers_accumulate_notes_and_raw_fetch_counts():
    from langgraph.graph import END, START, StateGraph

    from src.state import ScoutState

    builder = StateGraph(ScoutState)
    builder.add_node("fetch", lambda state: {
        "raw_fetched": 2,
        "run_notes": ["Fetch completed."],
    })
    builder.add_node("analyse", lambda state: {
        "raw_fetched": 3,
        "run_notes": ["Analysis completed."],
    })
    builder.add_edge(START, "fetch")
    builder.add_edge("fetch", "analyse")
    builder.add_edge("analyse", END)

    result = builder.compile().invoke({
        "raw_fetched": 4,
        "run_notes": ["Intake completed."],
    })
    assert result["raw_fetched"] == 9
    assert result["run_notes"] == [
        "Intake completed.",
        "Fetch completed.",
        "Analysis completed.",
    ]