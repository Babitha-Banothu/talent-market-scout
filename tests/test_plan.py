from src.nodes.plan import plan_node
from src.schemas import HiringRequest


def test_plan_node_india():

    state = {
        "request": HiringRequest(
            role="Data Analyst",
            location="Bangalore, India",
            seniority="entry_level",
        )
    }

    result = plan_node(state)

    plan = result["search_plan"]

    assert plan.country_code == "IN"
    assert plan.location == "Bangalore, India"
    assert len(plan.title_variants) == 3
    assert "Junior Data Analyst" in plan.title_variants
    assert "Entry Level Data Analyst" in plan.title_variants
    assert not any(
        level in title.casefold()
        for title in plan.title_variants
        for level in ("senior", "lead", "principal")
    )
    assert plan.target_postings == 100


def test_plan_node_missing_request():

    result = plan_node({})

    assert "search_plan" not in result
    assert len(result["errors"]) == 1


def test_plan_node_explicit_country_code():

    state = {
        "request": HiringRequest(
            role="Software Engineer",
            location="Austin, Texas",
            country_code="US",
        )
    }

    result = plan_node(state)

    assert result["search_plan"].country_code == "US"


def test_plan_node_uses_requested_posting_window():
    state = {
        "request": HiringRequest(
            role="Software Engineer",
            location="Austin, Texas",
            country_code="US",
        ),
        "max_days_old": 7,
    }

    result = plan_node(state)

    assert result["search_plan"].max_days_old == 7