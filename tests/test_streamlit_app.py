from pathlib import Path
from types import SimpleNamespace

from langgraph.types import Command
from streamlit.testing.v1 import AppTest

from src import streamlit_app
from src.nodes.brief import _fallback_brief
from src.schemas import MarketMetrics, Posting, SearchDiagnostics
from src.streamlit_app import (
    _build_raw_request,
    _interrupt_questions,
    _no_results_explanation,
    _safe_backend_error,
)


def test_build_raw_request_includes_form_details_without_inventing_backend_fields():
    request = _build_raw_request(
        "Data Analyst",
        "Bangalore, India",
        "Entry level",
        "Fintech and SQL experience",
    )

    assert "Entry level Data Analyst" in request
    assert "Bangalore, India" in request
    assert "Fintech and SQL experience" in request


def test_interrupt_questions_use_questions_from_langgraph_interrupt():
    result = {
        "__interrupt__": (
            SimpleNamespace(value={
                "message": "Need more detail",
                "questions": ["Which engineering discipline?"],
            }),
        )
    }

    assert _interrupt_questions(result) == ["Which engineering discipline?"]


def test_backend_error_messages_do_not_expose_raw_details_or_secrets():
    message = _safe_backend_error([
        "Greenhouse:board failed: request contained sensitive detail",
    ])

    assert message is not None
    assert "partial" in message
    assert "sensitive detail" not in message


def test_google_configuration_error_is_explained_without_showing_key_value():
    message = _safe_backend_error([
        "GOOGLE_API_KEY is missing. Add it to your .env file.",
    ])

    assert message is not None
    assert "Missing API configuration" in message
    assert "Add GOOGLE_API_KEY" in message


def test_empty_search_message_explains_the_dominant_rejection_reasons():
    message = _no_results_explanation(SearchDiagnostics(
        raw_records_fetched=7890,
        rejected_by_title=5300,
        rejected_by_location=2500,
        rejected_by_date=90,
    ))

    assert "5,300 were rejected by job title" in message
    assert "2,500 were rejected by location" in message
    assert "configured sources" in message


def test_missing_diagnostics_have_a_safe_no_results_message():
    assert _no_results_explanation(None) == (
        "Search diagnostics are not available for this run."
    )


def test_streamlit_resumes_graph_interrupt_on_the_same_thread(monkeypatch):
    class StubGraph:
        def __init__(self):
            self.calls = []

        def invoke(self, action, config):
            self.calls.append((action, config))
            if isinstance(action, dict):
                return {
                    "__interrupt__": (
                        SimpleNamespace(value={
                            "questions": ["Which engineering discipline?"],
                        }),
                    ),
                }
            posting = Posting(
                id="job-1",
                title="Software Engineer",
                company="Acme",
                location="Austin, Texas",
                created="2026-12-12",
                url="https://jobs.example.test/job-1",
                source="Greenhouse",
            )
            return {
                "brief": _fallback_brief({
                    "postings": [posting],
                    "unique_count": 1,
                    "relevant_count": 1,
                    "metrics": MarketMetrics(n_postings=1, n_relevant=1),
                }),
                "metrics": MarketMetrics(n_postings=1, n_relevant=1),
                "postings": [posting],
            }

    graph = StubGraph()
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key-not-used")
    monkeypatch.setattr(streamlit_app, "_get_graph", lambda: graph)

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=10)
    app.text_input(key="job_role").set_value("Engineer")
    app.text_input(key="job_location").set_value("Austin, Texas")
    app.button[0].click().run(timeout=10)

    assert app.session_state["workflow_status"] == "interrupted"
    assert "Which engineering discipline?" in [
        item.label for item in app.text_input
    ]

    app.text_input(key="clarification_answer_0").set_value("Software Engineer")
    app.button[1].click().run(timeout=10)

    assert not app.exception
    assert app.session_state["workflow_status"] == "complete"
    assert len(graph.calls) == 2
    assert graph.calls[0][1] == graph.calls[1][1]
    assert isinstance(graph.calls[1][0], Command)
    assert len(app.dataframe) == 1
