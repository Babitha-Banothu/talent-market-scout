
from pydantic import ValidationError

from src.schemas import (
    HiringRequest,
    AmbiguityCheck,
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
