
from pydantic import ValidationError

from src.schemas import (
    HiringRequest,
    AmbiguityCheck,
    HiringOutlook,
    HiringOutlookRating,
    Insight,
    MarketBrief,
    Recommendations,
    RunNotes,
    SalaryBand,
    SearchDiagnostics,
    SearchPlan,
    Seniority,
)


def test_hiring_request_validation():
    request = HiringRequest(
        role="Data Analyst",
        location="Bangalore",
        seniority="entry_level",
        currency="inr",
    )

    assert request.role == "Data Analyst"
    assert request.currency == "INR"


def test_invalid_hiring_request():
    try:
        HiringRequest(role="A", location="Bangalore")
        assert False, "Invalid role should fail"
    except ValidationError:
        pass


def test_ambiguous_request():
    result = AmbiguityCheck(
        is_clear=False,
        reasons=["Engineer is too broad"],
        questions=["Which engineering discipline?"],
    )

    assert result.is_clear is False
    assert len(result.questions) == 1


def test_clear_request():
    result = AmbiguityCheck(is_clear=True)

    assert result.is_clear is True
    assert result.questions == []


def test_search_plan():
    plan = SearchPlan(
        title_variants=[
            "Data Analyst",
            "Junior Data Analyst",
            "Business Data Analyst",
        ],
        location="Bangalore",
        country_code="IN",
    )

    assert len(plan.title_variants) == 3
    assert plan.country_code == "IN"


def _market_brief_data():
    return {
        "summary": "A brief summary.",
        "insights": [Insight(
            statement="One posting mentions SQL.",
            confidence="Low",
            n_postings=1,
            evidence_basis="Collected posting text.",
        )],
        "recommendations": Recommendations(
            job_title="Data Analyst",
            salary_band=SalaryBand(currency="INR"),
        ),
        "outlook": HiringOutlook(
            rating=HiringOutlookRating.INSUFFICIENT_EVIDENCE,
            reason="Insufficient posting evidence.",
        ),
        "run_notes": RunNotes(),
    }


def test_market_brief_accepts_missing_optional_search_diagnostics():
    brief = MarketBrief.model_validate(_market_brief_data())

    assert brief.search_diagnostics is None
    assert brief.model_dump(mode="json")["search_diagnostics"] is None


def test_market_brief_validates_populated_search_diagnostics():
    data = _market_brief_data()
    data["search_diagnostics"] = {
        "raw_records_fetched": 10,
        "rejected_by_title": 4,
        "rejected_by_location": 2,
        "rejected_by_date": 1,
        "rejected_for_other_reasons": 1,
        "unique_matching_postings": 2,
        "relevant_postings": 2,
        "sources_succeeded": ["Greenhouse:board"],
        "sources_failed": ["Lever (not configured)"],
    }

    brief = MarketBrief.model_validate(data)

    assert brief.search_diagnostics is not None
    assert brief.search_diagnostics.raw_records_fetched == 10
    assert brief.search_diagnostics.unique_matching_postings == 2
    assert brief.search_diagnostics.sources_succeeded == ["Greenhouse:board"]
