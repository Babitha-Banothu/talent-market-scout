
import json
from types import SimpleNamespace
from langchain_core.messages import ToolMessage

from src.nodes import fetch
from src.nodes.brief import _fallback_brief, render_markdown
from src.schemas import HiringRequest, SearchPlan


def test_fetch_node_normalises_and_deduplicates(monkeypatch):

    def mock_search_jobs(args):
        if args["role"] == "Data Analyst":
            return [
                {
                    "id": "job-1",
                    "title": "Data Analyst",
                    "company": "Company A",
                    "location": "Bangalore",
                    "description": "Analyse data.",
                    "url": "https://example.com/1",
                }
            ]

        return [
            {
                "id": "job-1",
                "title": "Data Analyst",
                "company": "Company A",
                "location": "Bangalore",
                "description": "Analyse data.",
                "url": "https://example.com/1",
            },
            {
                "id": "job-2",
                "title": "Junior Data Analyst",
                "company": "Company B",
                "location": "Bangalore",
                "description": "Build reports.",
                "url": "https://example.com/2",
            },
        ]

    calls = [
        {"name": "search_jobs", "args": {"role": "Data Analyst", "location": "Bangalore"}, "id": "call-1"},
        {"name": "search_jobs", "args": {"role": "Junior Data Analyst", "location": "Bangalore"}, "id": "call-2"},
    ]
    observed_tool_messages = []

    class MockModel:
        def invoke(self, messages):
            tool_messages = [message for message in messages if getattr(message, "type", None) == "tool"]
            if tool_messages:
                observed_tool_messages.extend(tool_messages)
                return SimpleNamespace(tool_calls=[])
            return SimpleNamespace(tool_calls=calls)

    monkeypatch.setattr(
        fetch,
        "search_jobs",
        SimpleNamespace(invoke=mock_search_jobs),
    )
    monkeypatch.setattr(fetch, "get_llm", lambda: MockModel())

    state = {
        "search_plan": SearchPlan(
            title_variants=[
                "Data Analyst",
                "Junior Data Analyst",
                "Entry Level Data Analyst",
            ],
            location="Bangalore",
            country_code="IN",
        )
    }

    result = fetch.fetch_node(state)

    assert len(result["postings"]) == 2
    assert result["raw_fetched"] == 3
    assert result["unique_count"] == 2
    assert result["relevant_count"] == 2
    assert len(observed_tool_messages) == 2
    assert result["postings"][0].id == "job-1"
    assert result["postings"][1].id == "job-2"

def test_posting_date_parser_does_not_infer_missing_dates():
    assert fetch._posting_date(None) is None
    assert fetch._posting_date("not-a-date") is None
    assert fetch._posting_date("2026-04-03T11:00:00Z").isoformat() == "2026-04-03"


def test_unconfigured_lever_warning_is_recorded_once_across_retries(monkeypatch):
    class Model:
        def invoke(self, messages):
            if any(getattr(message, "type", None) == "tool" for message in messages):
                return SimpleNamespace(tool_calls=[])
            return SimpleNamespace(tool_calls=[
                {"name": "search_jobs", "args": {"role": "Data Analyst", "location": "Bangalore"}, "id": "call-search"},
                {"name": "search_jobs", "args": {"role": "Junior Data Analyst", "location": "Bangalore"}, "id": "call-search-duplicate"},
            ])

    warning_feedback = ToolMessage(
        content=json.dumps({
            "results": [],
            "raw_fetched": 8,
            "sources_searched": ["Greenhouse:stripe"],
            "source_errors": [{
                "source": "Lever",
                "status_code": None,
                "error": "Lever sources were not configured.",
            }],
        }),
        tool_call_id="call-search",
    )
    duplicate_warning_feedback = ToolMessage(
        content=warning_feedback.content,
        tool_call_id="call-search-duplicate",
    )
    monkeypatch.setattr(fetch, "get_llm", lambda: Model())
    monkeypatch.setattr(
        fetch,
        "execute_tool_calls",
        lambda *args, **kwargs: [warning_feedback, duplicate_warning_feedback],
    )
    initial_state = {
        "request": HiringRequest(role="Data Analyst", location="Bangalore"),
        "search_plan": SearchPlan(
            title_variants=["Data Analyst", "Junior Data Analyst", "Entry Level Data Analyst"],
            location="Bangalore",
            country_code="IN",
        ),
    }

    first_fetch = fetch.fetch_node(initial_state)
    retry_fetch = fetch.fetch_node({
        **initial_state,
        "errors": first_fetch["errors"],
    })

    assert first_fetch["errors"] == ["Lever failed: Lever sources were not configured."]
    assert retry_fetch["errors"] == []
    assert first_fetch["raw_fetched"] == 16
    assert first_fetch["unique_count"] == 0
    assert first_fetch["relevant_count"] == 0
    assert first_fetch["sources_searched"] == ["Greenhouse:stripe"]

    brief = _fallback_brief({
        "postings": first_fetch["postings"],
        "raw_fetched": first_fetch["raw_fetched"],
        "unique_count": first_fetch["unique_count"],
        "relevant_count": first_fetch["relevant_count"],
        "sources_searched": first_fetch["sources_searched"],
        "errors": first_fetch["errors"],
    })
    json_report = brief.model_dump(mode="json")
    markdown_report = render_markdown(brief)
    warning = "Lever failed: Lever sources were not configured."
    assert json_report["run_notes"]["errors"].count(warning) == 1
    assert markdown_report.count(warning) == 1
    assert json_report["run_notes"]["raw_records_fetched"] == 16
    assert json_report["run_notes"]["unique_postings"] == 0
    assert json_report["run_notes"]["relevant_postings"] == 0
    assert json_report["run_notes"]["data_sources"] == ["Greenhouse:stripe"]
    assert "Greenhouse:stripe" in markdown_report


def test_fetch_node_without_search_plan():

    result = fetch.fetch_node({})

    assert "postings" not in result
    assert len(result["errors"]) == 1
