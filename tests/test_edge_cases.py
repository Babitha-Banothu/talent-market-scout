import json
from types import SimpleNamespace

import httpx

from src import llm, tools
from src.nodes import brief as brief_module
from src.schemas import (
    HiringOutlookRating,
    HiringRequest,
    MarketBrief,
    MarketMetrics,
    Posting,
)


def test_execute_search_jobs_tool_calls(monkeypatch):
    response = type("Response", (), {
        "tool_calls": [{
            "name": "search_jobs",
            "args": {"role": "Data Analyst", "location": "Bangalore"},
            "id": "call-1",
        }]
    })()

    monkeypatch.setattr(
        llm,
        "search_jobs",
        SimpleNamespace(invoke=lambda args: [{"id": "1"}]),
    )
    messages = llm.execute_tool_calls(response)
    assert len(messages) == 1
    assert messages[0].tool_call_id == "call-1"


def test_tool_calls_are_limited_to_two_even_if_caller_requests_more(monkeypatch):
    calls = []

    class MockTool:
        def invoke(self, args):
            calls.append(args)
            return [{"id": str(len(calls))}]

    response = type("Response", (), {"tool_calls": [
        {"name": "search_jobs", "args": {"role": f"Role {index}", "location": "Austin"}, "id": f"call-{index}"}
        for index in range(3)
    ]})()

    messages = llm.execute_tool_calls(response, max_rounds=99, tool=MockTool())
    assert len(calls) == 2
    assert len(messages) == 3
    assert [message.tool_call_id for message in messages] == ["call-0", "call-1", "call-2"]
    assert "Maximum of two" in messages[2].content


def test_tool_calls_deduplicate_normalized_role_and_location(monkeypatch):
    calls = []

    class MockTool:
        def invoke(self, args):
            calls.append(args)
            return [{"id": "same-search"}]

    response = type("Response", (), {"tool_calls": [
        {"name": "search_jobs", "args": {"role": "  Data   Analyst ", "location": "Austin, TX"}, "id": "call-a"},
        {"name": "search_jobs", "args": {"role": "data analyst", "location": " AUSTIN,   tx "}, "id": "call-b"},
    ]})()

    messages = llm.execute_tool_calls(response, tool=MockTool())
    assert len(calls) == 1
    assert len(messages) == 2
    assert messages[0].tool_call_id == "call-a"
    assert messages[1].tool_call_id == "call-b"
    first_result = json.loads(messages[0].content)
    cached_result = json.loads(messages[1].content)
    assert first_result["results"] == cached_result["results"]
    assert first_result["raw_fetched"] == 1
    assert cached_result["raw_fetched"] == 0


def test_tool_calls_enforce_planned_filter_arguments():
    calls = []

    class MockTool:
        def invoke(self, args):
            calls.append(args)
            return []

    response = type("Response", (), {"tool_calls": [
        {
            "name": "search_jobs",
            "args": {
                "role": "Engineer",
                "location": "Austin",
                "max_days_old": 365,
                "remote_preference": "any",
            },
            "id": "call-locked-filters",
        },
    ]})()

    llm.execute_tool_calls(
        response,
        tool=MockTool(),
        fixed_args={"max_days_old": 14, "remote_preference": "remote"},
    )
    assert calls[0]["max_days_old"] == 14
    assert calls[0]["remote_preference"] == "remote"


def test_tool_calls_cannot_bypass_entry_level_plan():
    calls = []

    class MockTool:
        def invoke(self, args):
            calls.append(args)
            return []

    response = type("Response", (), {"tool_calls": [
        {
            "name": "search_jobs",
            "args": {"role": "Senior Data Analyst", "location": "Bangalore"},
            "id": "call-senior-role",
        },
    ]})()

    messages = llm.execute_tool_calls(
        response,
        tool=MockTool(),
        fixed_args={"location": "Bangalore"},
        allowed_roles={"Data Analyst", "Junior Data Analyst", "Entry Level Data Analyst"},
    )
    assert calls == []
    assert "not an allowed title variant" in messages[0].content


def test_invalid_tool_arguments_and_tool_errors_return_tool_messages():
    class FailingTool:
        def invoke(self, args):
            raise RuntimeError("source unavailable")

    response = type("Response", (), {"tool_calls": [
        {"name": "search_jobs", "args": {"role": "   ", "location": "Austin"}, "id": "invalid"},
        {"name": "search_jobs", "args": {"role": "Engineer", "location": "Austin"}, "id": "failure"},
        {"name": "unknown_tool", "args": {}, "id": "unknown"},
    ]})()

    messages = llm.execute_tool_calls(response, tool=FailingTool())
    assert len(messages) == 3
    assert "Invalid search_jobs arguments" in messages[0].content
    assert "source unavailable" in messages[1].content
    assert "Unsupported tool" in messages[2].content


def test_search_jobs_handles_api_error(monkeypatch):
    def fail(board):
        raise httpx.TimeoutException("timeout")

    monkeypatch.setattr(tools, "fetch_greenhouse_jobs", fail)
    monkeypatch.setattr(tools, "fetch_lever_jobs", lambda site: [])
    monkeypatch.setattr(tools, "LEVER_SITES", ["available-empty-board"])

    results = tools.search_jobs.invoke({
        "role": "Data Analyst",
        "location": "Bangalore",
        "max_results": 10,
    })
    assert results == []
    failures = tools.get_search_failures()
    assert failures
    assert failures[0]["source"].startswith("Greenhouse:")


def test_freshness_filter_keeps_unknown_dates_and_excludes_old_known_dates(monkeypatch):
    from datetime import date, timedelta

    old_date = (date.today() - timedelta(days=31)).isoformat()
    fresh_date = (date.today() - timedelta(days=2)).isoformat()

    def greenhouse(board):
        if board != "stripe":
            return []
        return [
            {"id": "old", "title": "Data Analyst", "location": {"name": "Austin"}, "created_at": old_date},
            {"id": "fresh", "title": "Data Analyst", "location": {"name": "Austin"}, "created_at": fresh_date},
            {"id": "unknown", "title": "Data Analyst", "location": {"name": "Austin"}, "updated_at": fresh_date},
        ]

    monkeypatch.setattr(tools, "fetch_greenhouse_jobs", greenhouse)
    monkeypatch.setattr(tools, "fetch_lever_jobs", lambda site: [])
    results = tools.search_jobs.invoke({
        "role": "Data Analyst",
        "location": "Austin",
        "max_days_old": 30,
    })

    assert [result["id"] for result in results] == ["greenhouse:stripe:fresh", "greenhouse:stripe:unknown"]
    assert results[1]["created"] is None


def test_remote_filter_only_excludes_known_non_remote_records(monkeypatch):
    def greenhouse(board):
        if board != "stripe":
            return []
        return [
            {"id": "remote", "title": "Data Analyst", "location": {"name": "Austin"}, "workplace_type": "remote"},
            {"id": "onsite", "title": "Data Analyst", "location": {"name": "Austin"}, "workplace_type": "on_site"},
            {"id": "unknown", "title": "Data Analyst", "location": {"name": "Austin"}},
        ]

    monkeypatch.setattr(tools, "fetch_greenhouse_jobs", greenhouse)
    monkeypatch.setattr(tools, "fetch_lever_jobs", lambda site: [])
    results = tools.search_jobs.invoke({
        "role": "Data Analyst",
        "location": "Austin",
        "remote_preference": "remote",
    })

    assert [result["id"] for result in results] == ["greenhouse:stripe:remote", "greenhouse:stripe:unknown"]


def test_brief_fallback_is_valid_for_empty_results(monkeypatch):
    monkeypatch.setattr(
        brief_module,
        "get_llm",
        lambda: (_ for _ in ()).throw(ValueError("GOOGLE_API_KEY is missing")),
    )
    result = brief_module.brief_node({
        "postings": [],
        "metrics": MarketMetrics(),
        "retry_count": 0,
    })
    assert isinstance(result["brief"], MarketBrief)
    assert result["brief"].run_notes.postings_analysed == 0
    assert result["brief"].outlook.rating == HiringOutlookRating.INSUFFICIENT_EVIDENCE
    assert "insufficient" in result["brief"].summary.casefold()
    assert "market demand" not in result["brief"].summary.casefold()


def test_brief_run_notes_retain_counts_sources_and_errors():
    brief = brief_module._fallback_brief({
        "postings": [Posting(
            id="1", title="Data Analyst", company="Acme",
            location="Bangalore", source="Lever",
        )],
        "raw_fetched": 4,
        "unique_count": 1,
        "relevant_count": 1,
        "errors": ["Greenhouse:stripe failed: timeout"],
    })
    assert brief.run_notes.raw_records_fetched == 4
    assert brief.run_notes.unique_postings == 1
    assert brief.run_notes.relevant_postings == 1
    assert brief.run_notes.data_sources == ["Lever"]
    assert brief.run_notes.errors == ["Greenhouse:stripe failed: timeout"]


def test_markdown_contains_required_sections():
    brief = brief_module._fallback_brief({
        "postings": [Posting(
            id="1", title="Data Analyst", company="Acme",
            location="Bangalore", description="Python SQL",
        )],
        "metrics": MarketMetrics(n_postings=1, n_relevant=1),
        "retry_count": 0,
    })
    markdown = brief_module.render_markdown(brief)
    assert "## Summary" in markdown
    assert "## Evidence-backed insights" in markdown
    assert "## Hiring outlook" in markdown
    assert "## Run notes" in markdown
    assert "Raw records fetched:** Not available" in markdown


def test_markdown_report_contains_actual_request_metrics_and_posting_listings():
    posting = Posting(
        id="job-1",
        title="Data Analyst II",
        company="Acme",
        location="Bengaluru, India",
        created="2026-12-01",
        description="Python and SQL",
        url="https://jobs.example.test/1",
        source="Greenhouse",
    )
    brief = brief_module._fallback_brief({
        "raw_request": "Entry-level Data Analyst in Bangalore, India",
        "request": HiringRequest(
            role="Data Analyst",
            location="Bangalore, India",
            seniority="entry_level",
            country_code="IN",
        ),
        "max_days_old": 15,
        "postings": [posting],
        "unique_count": 1,
        "relevant_count": 1,
        "raw_fetched": 8,
        "sources_searched": ["Greenhouse:board"],
        "search_diagnostics": [{
            "raw_records_fetched": 8,
            "rejected_by_title": 3,
            "rejected_by_location": 2,
            "rejected_by_date": 1,
            "rejected_for_other_reasons": 1,
            "unique_matching_postings": 1,
            "sources_succeeded": ["Greenhouse:board"],
        }],
        "metrics": MarketMetrics(
            n_postings=1,
            n_relevant=1,
            salary_median=95000,
            salary_p25=90000,
            salary_p75=100000,
            salary_currency="INR",
            n_salary_postings=1,
            n_salary_disclosed=1,
            top_skills={"Python": 1, "SQL": 1},
        ),
        "retry_count": 0,
    })

    markdown = brief_module.render_markdown(brief)
    report_json = brief.model_dump(mode="json")

    assert "Bangalore, India" in markdown
    assert "Posted within:** 15 days" in markdown
    assert "Raw records fetched:** 8" in markdown
    assert "Python: observed in 1 postings" in markdown
    assert "**Data Analyst II** — Acme; Bengaluru, India; 2026-12-01; Greenhouse." in markdown
    assert "[Apply](https://jobs.example.test/1)" in markdown
    assert report_json["postings"][0]["id"] == "job-1"
    assert report_json["metrics"]["salary_median"] == 95000
    assert report_json["search_diagnostics"]["rejected_by_title"] == 3


def test_normal_brief_generation_preserves_workflow_diagnostics(monkeypatch):
    posting = Posting(
        id="job-1",
        title="Data Analyst",
        company="Acme",
        location="Austin",
    )
    state = {
        "postings": [posting],
        "unique_count": 1,
        "relevant_count": 1,
        "raw_fetched": 4,
        "search_diagnostics": [{
            "raw_records_fetched": 4,
            "rejected_by_title": 2,
            "unique_matching_postings": 1,
            "relevant_postings": 1,
            "sources_succeeded": ["Greenhouse:board"],
        }],
        "metrics": MarketMetrics(n_postings=1, n_relevant=1),
    }
    generated_brief = brief_module._fallback_brief({"postings": [posting]})
    generated_brief = generated_brief.model_copy(update={"search_diagnostics": None})

    class StructuredBrief:
        def invoke(self, messages):
            return generated_brief

    class Model:
        def with_structured_output(self, schema, method):
            return StructuredBrief()

    monkeypatch.setattr(brief_module, "get_llm", lambda: Model())

    result = brief_module.brief_node(state)["brief"]

    assert result.search_diagnostics is not None
    assert result.search_diagnostics.raw_records_fetched == 4
    assert result.search_diagnostics.rejected_by_title == 2
    assert result.search_diagnostics.unique_matching_postings == 1
