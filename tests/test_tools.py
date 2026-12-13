
import json
from types import SimpleNamespace

import httpx
import pytest

from src import llm
from src import tools
from src.nodes import fetch as fetch_module
from src.nodes import brief as brief_module
from src.schemas import HiringRequest, SearchPlan


def test_search_jobs_filters_and_normalises_results(monkeypatch):

    def mock_greenhouse(board):
        if board != "stripe":
            return []

        return [
            {
                "id": 101,
                "title": "Junior Data Analyst",
                "location": {"name": "Bangalore, India"},
                "content": "Analyse business data.",
                "absolute_url": "https://example.com/job/101",
                "updated_at": "2026-12-01T10:00:00Z",
            },
            {
                "id": 102,
                "title": "Senior Designer",
                "location": {"name": "Bangalore, India"},
                "content": "Design products.",
                "absolute_url": "https://example.com/job/102",
            },
        ]

    def mock_lever(site):
        if site != "palantir":
            return []

        return [
            {
                "id": "lever-201",
                "text": "Data Analyst",
                "categories": {"location": "Bangalore, India"},
                "descriptionPlain": "Analyse datasets.",
                "hostedUrl": "https://example.com/job/201",
            }
        ]

    monkeypatch.setattr(
        tools, "fetch_greenhouse_jobs", mock_greenhouse
    )
    monkeypatch.setattr(
        tools, "fetch_lever_jobs", mock_lever
    )
    monkeypatch.setattr(tools, "LEVER_SITES", ["palantir"])

    results = tools.search_jobs.invoke({
        "role": "Data Analyst",
        "location": "Bangalore",
        "max_results": 10,
    })

    assert len(results) == 2

    assert results[0]["title"] == "Junior Data Analyst"
    assert results[0]["source"] == "Greenhouse"
    assert results[0]["created"] is None

    assert results[1]["title"] == "Data Analyst"
    assert results[1]["source"] == "Lever"

    assert all("url" in job for job in results)


def test_search_jobs_respects_max_results(monkeypatch):

    def mock_greenhouse(board):
        if board != "stripe":
            return []

        return [
            {
                "id": i,
                "title": "Data Analyst",
                "location": {"name": "Bangalore"},
                "content": "Analyse data.",
                "absolute_url": f"https://example.com/{i}",
            }
            for i in range(5)
        ]

    monkeypatch.setattr(
        tools, "fetch_greenhouse_jobs", mock_greenhouse
    )
    monkeypatch.setattr(
        tools, "fetch_lever_jobs", lambda site: []
    )

    results = tools.search_jobs.invoke({
        "role": "Data Analyst",
        "location": "Bangalore",
        "max_results": 2,
    })

    assert len(results) == 2


def test_search_stats_count_source_rows_before_role_and_location_filters(monkeypatch):
    monkeypatch.setattr(tools, "GREENHOUSE_BOARDS", ["board"])
    monkeypatch.setattr(tools, "LEVER_SITES", ["lever-board"])
    monkeypatch.setattr(tools, "fetch_greenhouse_jobs", lambda board: [
        {"id": "match", "title": "Data Analyst", "location": {"name": "Bangalore"}},
        {"id": "wrong-role", "title": "Product Designer", "location": {"name": "Bangalore"}},
        {"id": "wrong-location", "title": "Data Analyst", "location": {"name": "Toronto"}},
    ])
    monkeypatch.setattr(tools, "fetch_lever_jobs", lambda site: [
        {"id": "irrelevant", "text": "Engineer", "categories": {"location": "Bangalore"}},
    ])

    results = tools.search_jobs.invoke({
        "role": "Data Analyst",
        "location": "Bangalore",
    })

    assert len(results) == 1
    assert results[0]["id"] == "greenhouse:board:match"
    assert tools.get_search_stats() == {
        "raw_fetched": 4,
        "rejected_by_title": 2,
        "rejected_by_location": 1,
        "rejected_by_date": 0,
        "rejected_for_other_reasons": 0,
        "duplicate_records": 0,
        "undated_records_retained": 1,
        "unique_matching_postings": 1,
        "sources_searched": ["Greenhouse:board", "Lever:lever-board"],
        "sources_succeeded": ["Greenhouse:board", "Lever:lever-board"],
        "sources_failed": [],
    }


def test_location_matching_handles_city_aliases_and_separate_country_components(monkeypatch):
    monkeypatch.setattr(tools, "GREENHOUSE_BOARDS", ["board"])
    monkeypatch.setattr(tools, "LEVER_SITES", ["lever-board"])
    monkeypatch.setattr(tools, "fetch_greenhouse_jobs", lambda board: [
        {
            "id": "alias-city",
            "title": "Data Analyst",
            "location": {"name": "Bengaluru, Karnataka"},
        },
        {
            "id": "country-only",
            "title": "Data Analyst",
            "location": {"name": "India"},
        },
        {
            "id": "other-city",
            "title": "Data Analyst",
            "location": {"name": "Hyderabad, India"},
        },
        {
            "id": "wrong-country",
            "title": "Data Analyst",
            "location": {"name": "Bengaluru, United States"},
        },
    ])
    monkeypatch.setattr(tools, "fetch_lever_jobs", lambda site: [])

    results = tools.search_jobs.invoke({
        "role": "Data Analyst",
        "location": "Bangalore, India",
    })

    assert [posting["id"] for posting in results] == [
        "greenhouse:board:alias-city",
    ]
    assert tools.get_search_stats()["rejected_by_location"] == 3


def test_title_matching_supports_adjacent_variants_without_matching_other_roles(monkeypatch):
    monkeypatch.setattr(tools, "GREENHOUSE_BOARDS", ["board"])
    monkeypatch.setattr(tools, "LEVER_SITES", ["lever-board"])
    monkeypatch.setattr(tools, "fetch_greenhouse_jobs", lambda board: [
        {
            "id": "variant",
            "title": "Business Data Analyst II",
            "location": {"name": "Bangalore"},
        },
        {
            "id": "unrelated",
            "title": "Product Analyst",
            "location": {"name": "Bangalore"},
        },
        {
            "id": "senior",
            "title": "Senior Data Analyst",
            "location": {"name": "Bangalore"},
        },
    ])
    monkeypatch.setattr(tools, "fetch_lever_jobs", lambda site: [])

    results = tools.search_jobs.invoke({
        "role": "Data Analyst Associate",
        "location": "Bangalore",
        "seniority": "entry_level",
    })

    assert [posting["id"] for posting in results] == [
        "greenhouse:board:variant",
    ]
    assert tools.get_search_stats()["rejected_by_title"] == 2


def test_search_diagnostics_count_each_rejection_category_and_source_status(monkeypatch):
    from datetime import date, timedelta

    monkeypatch.setattr(tools, "GREENHOUSE_BOARDS", ["board"])
    monkeypatch.setattr(tools, "LEVER_SITES", [])
    monkeypatch.setattr(tools, "fetch_greenhouse_jobs", lambda board: [
        {"id": "valid", "title": "Data Analyst", "location": {"name": "Austin"}, "created_at": date.today().isoformat()},
        {"id": "wrong-title", "title": "Product Designer", "location": {"name": "Austin"}},
        {"id": "wrong-location", "title": "Data Analyst", "location": {"name": "Toronto"}},
        {"id": "old", "title": "Data Analyst", "location": {"name": "Austin"}, "created_at": (date.today() - timedelta(days=31)).isoformat()},
        {"id": "wrong-workplace", "title": "Data Analyst", "location": {"name": "Austin"}, "workplace_type": "onsite"},
    ])

    results = tools.search_jobs.invoke({
        "role": "Data Analyst",
        "location": "Austin",
        "max_days_old": 30,
        "remote_preference": "remote",
    })
    diagnostics = tools.get_search_stats()

    assert len(results) == 1
    assert diagnostics["raw_fetched"] == 5
    assert diagnostics["rejected_by_title"] == 1
    assert diagnostics["rejected_by_location"] == 1
    assert diagnostics["rejected_by_date"] == 1
    assert diagnostics["rejected_for_other_reasons"] == 1
    assert diagnostics["unique_matching_postings"] == 1
    assert diagnostics["sources_succeeded"] == ["Greenhouse:board"]
    assert diagnostics["sources_failed"] == ["Lever (not configured)"]


def test_invalid_lever_board_404_raises_unavailable_error(monkeypatch):
    request = httpx.Request("GET", "https://api.lever.co/v0/postings/not-a-board")
    response = httpx.Response(404, request=request)
    not_found = httpx.HTTPStatusError("404 Not Found", request=request, response=response)

    monkeypatch.setattr(tools, "GREENHOUSE_BOARDS", [])
    monkeypatch.setattr(tools, "LEVER_SITES", ["not-a-board"])
    monkeypatch.setattr(tools, "fetch_lever_jobs", lambda site: (_ for _ in ()).throw(not_found))

    with pytest.raises(tools.SearchSourcesUnavailableError, match="HTTP 404"):
        tools.search_jobs.invoke({
            "role": "Data Analyst",
            "location": "Bangalore",
        })

    failures = tools.get_search_failures()
    assert failures == [{
        "source": "Lever:not-a-board",
        "status_code": 404,
        "error": "Employer board identifier not found (HTTP 404).",
    }]

    model_response = type("ModelResponse", (), {"tool_calls": [{
        "name": "search_jobs",
        "args": {"role": "Data Analyst", "location": "Bangalore"},
        "id": "call-all-unavailable",
    }]})()
    feedback = json.loads(llm.execute_tool_calls(model_response)[0].content)
    assert feedback["source_errors"] == failures
    assert "All configured job sources are unavailable" in feedback["error"]


def test_partial_results_keep_unavailable_lever_board_error(monkeypatch):
    request = httpx.Request("GET", "https://api.lever.co/v0/postings/invalid")
    response = httpx.Response(404, request=request)
    not_found = httpx.HTTPStatusError("404 Not Found", request=request, response=response)

    monkeypatch.setattr(tools, "GREENHOUSE_BOARDS", ["available-board"])
    monkeypatch.setattr(tools, "LEVER_SITES", ["invalid"])
    monkeypatch.setattr(tools, "fetch_greenhouse_jobs", lambda board: [])
    monkeypatch.setattr(tools, "fetch_lever_jobs", lambda site: (_ for _ in ()).throw(not_found))

    response = type("ModelResponse", (), {"tool_calls": [{
        "name": "search_jobs",
        "args": {"role": "Data Analyst", "location": "Bangalore"},
        "id": "call-partial",
    }]})()
    messages = llm.execute_tool_calls(response)
    payload = json.loads(messages[0].content)

    assert payload["results"] == []
    assert payload["source_errors"] == [{
        "source": "Lever:invalid",
        "status_code": 404,
        "error": "Employer board identifier not found (HTTP 404).",
    }]


def test_empty_lever_configuration_is_reported(monkeypatch):
    monkeypatch.setattr(tools, "GREENHOUSE_BOARDS", ["available-board"])
    monkeypatch.setattr(tools, "LEVER_SITES", [])
    monkeypatch.setattr(tools, "fetch_greenhouse_jobs", lambda board: [])

    results = tools.search_jobs.invoke({
        "role": "Data Analyst",
        "location": "Bangalore",
    })

    assert results == []
    assert tools.get_search_failures() == [{
        "source": "Lever",
        "status_code": None,
        "error": "Lever sources were not configured.",
    }]


def test_successful_lever_board_returns_normalized_postings(monkeypatch):
    monkeypatch.setattr(tools, "GREENHOUSE_BOARDS", [])
    monkeypatch.setattr(tools, "LEVER_SITES", ["working-board"])
    monkeypatch.setattr(tools, "fetch_lever_jobs", lambda site: [{
        "id": "lever-job-1",
        "text": "Data Analyst",
        "categories": {"location": "Bangalore, India"},
        "descriptionPlain": "Analyze data.",
        "hostedUrl": "https://example.com/lever-job-1",
    }])

    results = tools.search_jobs.invoke({
        "role": "Data Analyst",
        "location": "Bangalore",
    })

    assert results == [{
        "id": "lever:working-board:lever-job-1",
        "title": "Data Analyst",
        "company": "working-board",
        "location": "Bangalore, India",
        "description": "Analyze data.",
        "url": "https://example.com/lever-job-1",
        "created": None,
        "salary_min": None,
        "salary_max": None,
        "salary_period": None,
        "currency": None,
        "source": "Lever",
    }]
    assert tools.get_search_failures() == []


def test_one_lever_404_does_not_stop_later_boards(monkeypatch):
    request = httpx.Request("GET", "https://api.lever.co/v0/postings/missing")
    response = httpx.Response(404, request=request)
    not_found = httpx.HTTPStatusError("404 Not Found", request=request, response=response)
    searched = []

    def fetch_site(site):
        searched.append(site)
        if site == "missing":
            raise not_found
        return [{
            "id": "job-2",
            "text": "Data Analyst",
            "categories": {"location": "Bangalore, India"},
        }]

    monkeypatch.setattr(tools, "GREENHOUSE_BOARDS", [])
    monkeypatch.setattr(tools, "LEVER_SITES", ["missing", "working"])
    monkeypatch.setattr(tools, "fetch_lever_jobs", fetch_site)

    results = tools.search_jobs.invoke({
        "role": "Data Analyst",
        "location": "Bangalore",
    })

    assert searched == ["missing", "working"]
    assert [result["id"] for result in results] == ["lever:working:job-2"]
    assert tools.get_search_failures()[0]["source"] == "Lever:missing"
    assert tools.get_search_failures()[0]["status_code"] == 404


def test_non_http_board_failure_does_not_stop_other_lever_sites(monkeypatch):
    searched = []

    def fetch_site(site):
        searched.append(site)
        if site == "malformed":
            raise ValueError("invalid JSON payload")
        return []

    monkeypatch.setattr(tools, "GREENHOUSE_BOARDS", [])
    monkeypatch.setattr(tools, "LEVER_SITES", ["malformed", "available-empty"])
    monkeypatch.setattr(tools, "fetch_lever_jobs", fetch_site)

    assert tools.search_jobs.invoke({
        "role": "Data Analyst",
        "location": "Bangalore",
    }) == []
    assert searched == ["malformed", "available-empty"]
    assert tools.get_search_failures() == [{
        "source": "Lever:malformed",
        "status_code": None,
        "error": "invalid JSON payload",
    }]


def test_lever_error_is_visible_in_final_brief(monkeypatch):
    request = httpx.Request("GET", "https://api.lever.co/v0/postings/missing")
    response = httpx.Response(404, request=request)
    not_found = httpx.HTTPStatusError("404 Not Found", request=request, response=response)
    monkeypatch.setattr(tools, "GREENHOUSE_BOARDS", [])
    monkeypatch.setattr(tools, "LEVER_SITES", ["missing"])
    monkeypatch.setattr(tools, "fetch_lever_jobs", lambda site: (_ for _ in ()).throw(not_found))

    class Model:
        def invoke(self, messages):
            if any(getattr(message, "type", None) == "tool" for message in messages):
                return SimpleNamespace(tool_calls=[])
            return SimpleNamespace(tool_calls=[{
                "name": "search_jobs",
                "args": {"role": "Data Analyst", "location": "Bangalore"},
                "id": "call-report-error",
            }])

    monkeypatch.setattr(fetch_module, "get_llm", lambda: Model())
    fetch_result = fetch_module.fetch_node({
        "request": HiringRequest(role="Data Analyst", location="Bangalore"),
        "search_plan": SearchPlan(
            title_variants=["Data Analyst", "Junior Data Analyst", "Entry Level Data Analyst"],
            location="Bangalore",
            country_code="IN",
        ),
    })
    brief = brief_module._fallback_brief({
        "postings": fetch_result["postings"],
        "errors": fetch_result["errors"],
    })
    markdown = brief_module.render_markdown(brief)

    assert any("Lever:missing" in error and "HTTP 404" in error for error in brief.run_notes.errors)
    assert "Lever:missing" in markdown
    assert "HTTP 404" in markdown
