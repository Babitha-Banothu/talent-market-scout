import json
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
import src.graph as graph_module
from langgraph.graph import StateGraph, START, END

from src import tools
from src.nodes import brief as brief_module
from src.nodes import fetch as fetch_module
from src.graph import build_graph, route_clarification, route_fetch
from src.schemas import AmbiguityCheck, Seniority


def test_graph_builds_with_checkpointer():
    graph = build_graph()
    assert graph is not None


def test_clear_request_skips_clarification():
    route = route_clarification({
        "ambiguity": AmbiguityCheck(is_clear=True)
    })
    assert route == "plan"


def test_ambiguous_request_routes_to_clarification():
    route = route_clarification({
        "ambiguity": AmbiguityCheck(
            is_clear=False,
            questions=["Which engineering discipline?"],
        )
    })
    assert route == "clarify"


def test_full_graph_interrupt_and_resume(monkeypatch):
    structured_results = iter([
        AmbiguityCheck(
            is_clear=False,
            reasons=["The role needs clarification."],
            questions=["Which engineering discipline?"],
            role="Engineer",
            location="Texas",
            country_code="US",
        ),
        AmbiguityCheck(
            is_clear=True,
            role="Software Engineer",
            location="Texas",
            country_code="US",
        ),
    ])

    class StructuredModel:
        def invoke(self, messages):
            return next(structured_results)

    class ChatModel:
        def with_structured_output(self, schema, method):
            return StructuredModel()

    monkeypatch.setattr(graph_module, "get_chat_model", lambda: ChatModel())
    monkeypatch.setattr(graph_module, "fetch_node", lambda state: {
        "postings": [], "raw_fetched": 0, "relevant_count": 0,
    })
    monkeypatch.setattr(graph_module, "analyse_node", lambda state: {"metrics": None})
    monkeypatch.setattr(graph_module, "brief_node", lambda state: {"brief": None})

    graph = graph_module.build_graph()
    config = {"configurable": {"thread_id": "ambiguous-full-test"}}

    interrupted = graph.invoke(
        {"raw_request": "Find Engineer in Texas"},
        config=config,
    )
    assert "__interrupt__" in interrupted

    resumed = graph.invoke(
        Command(resume=["Software Engineer"]),
        config=config,
    )
    assert "__interrupt__" not in resumed
    assert any(note.startswith("Received hiring request:") for note in resumed["run_notes"])
    assert any(note.startswith("Parsed the hiring request") for note in resumed["run_notes"])


def test_fetch_routes_to_broaden_then_stops_at_retry_limit():
    assert route_fetch({"relevant_count": 2, "retry_count": 0}) == "broaden"
    assert route_fetch({"relevant_count": 2, "retry_count": 1}) == "broaden"
    assert route_fetch({"relevant_count": 2, "retry_count": 2}) == "analyse"
    assert route_fetch({"relevant_count": 10, "retry_count": 0}) == "analyse"


def test_full_workflow_retains_matching_postings_and_search_diagnostics(monkeypatch):
    class StructuredModel:
        def invoke(self, messages):
            return AmbiguityCheck(
                is_clear=True,
                role="Data Analyst",
                location="Austin, Texas",
                country_code="US",
                seniority=Seniority.ENTRY_LEVEL,
            )

    class ChatModel:
        def with_structured_output(self, schema, method):
            return StructuredModel()

    class SearchModel:
        def invoke(self, messages):
            if any(getattr(message, "type", None) == "tool" for message in messages):
                return type("Response", (), {"tool_calls": []})()
            payload = json.loads(messages[1][1])
            role = payload["search_plan"]["title_variants"][0]
            return type("Response", (), {
                "tool_calls": [{
                    "name": "search_jobs",
                    "args": {"role": role, "location": "Austin, Texas"},
                    "id": f"search-{role}",
                }]
            })()

    monkeypatch.setattr(graph_module, "get_chat_model", lambda: ChatModel())
    monkeypatch.setattr(fetch_module, "get_llm", lambda: SearchModel())
    monkeypatch.setattr(brief_module, "get_llm", lambda: (_ for _ in ()).throw(
        ValueError("brief model unavailable"),
    ))
    monkeypatch.setattr(tools, "GREENHOUSE_BOARDS", ["test-board"])
    monkeypatch.setattr(tools, "LEVER_SITES", [])
    monkeypatch.setattr(tools, "fetch_greenhouse_jobs", lambda board: [{
        "id": "job-1",
        "title": "Junior Data Analyst",
        "location": {"name": "Austin, Texas"},
        "created_at": "2026-12-12",
        "content": "Python and SQL",
        "absolute_url": "https://jobs.example.test/job-1",
    }])

    graph = build_graph()
    result = graph.invoke(
        {"raw_request": "Entry-level Data Analyst in Austin, Texas", "max_days_old": 7},
        config={"configurable": {"thread_id": "full-search-diagnostics-test"}},
    )

    assert len(result["postings"]) == 1
    assert result["postings"][0].id == "greenhouse:test-board:job-1"
    assert result["brief"].postings[0].url == "https://jobs.example.test/job-1"
    assert result["brief"].search_request["posted_within_days"] == 7
    assert result["retry_count"] == 2
    assert result["brief"].search_diagnostics.raw_records_fetched == 3
    assert result["brief"].search_diagnostics.unique_matching_postings == 1
    assert result["brief"].search_diagnostics.sources_succeeded == [
        "Greenhouse:test-board",
    ]
