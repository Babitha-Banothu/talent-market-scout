from src.nodes.broaden import broaden_node
from src.schemas import HiringRequest, SearchPlan


def test_both_broadening_retries_change_search_plan_without_repeated_titles():
    initial = SearchPlan(
        title_variants=["Data Analyst", "Junior Data Analyst", "Entry Level Data Analyst"],
        location="Bangalore",
        country_code="IN",
    )
    state = {
        "request": HiringRequest(
            role="Data Analyst",
            location="Bangalore",
            country_code="IN",
        ),
        "search_plan": initial,
        "retry_count": 0,
    }

    first = broaden_node(state)
    first_plan = first["search_plan"]
    assert first["retry_count"] == 1
    assert set(first_plan.title_variants).isdisjoint(initial.title_variants)
    assert "adjacent professional" in first_plan.notes[-1]

    second = broaden_node({
        **state,
        "search_plan": first_plan,
        "retry_count": first["retry_count"],
    })
    second_plan = second["search_plan"]
    assert second["retry_count"] == 2
    assert set(second_plan.title_variants).isdisjoint(initial.title_variants)
    assert set(second_plan.title_variants).isdisjoint(first_plan.title_variants)
    assert "adjacent specialist" in second_plan.notes[-1]


def test_entry_level_retries_never_escalate_seniority():
    request = HiringRequest(
        role="Data Analyst",
        location="Bangalore",
        country_code="IN",
        seniority="entry_level",
    )
    initial = SearchPlan(
        title_variants=["Data Analyst", "Junior Data Analyst", "Entry Level Data Analyst"],
        location="Bangalore",
        country_code="IN",
    )
    state = {"request": request, "search_plan": initial, "retry_count": 0}

    first = broaden_node(state)
    second = broaden_node({
        **state,
        "search_plan": first["search_plan"],
        "retry_count": first["retry_count"],
        "broadened_variants": first["broadened_variants"],
    })
    all_variants = first["search_plan"].title_variants + second["search_plan"].title_variants
    assert set(first["search_plan"].title_variants).isdisjoint(initial.title_variants)
    assert set(first["search_plan"].title_variants).isdisjoint(second["search_plan"].title_variants)
    assert all(
        not any(level in variant.casefold() for level in ("senior", "lead", "principal"))
        for variant in all_variants
    )


def test_broaden_node_refuses_a_third_retry():
    result = broaden_node({"retry_count": 2})
    assert "search_plan" not in result
    assert "Maximum search retries reached" in result["run_notes"][0]


def test_broadening_uses_searchable_role_variations_not_placeholder_terms():
    request = HiringRequest(
        role="Analyst",
        location="Austin",
        country_code="US",
    )
    initial = SearchPlan(
        title_variants=["Analyst", "Analyst Associate", "Analyst Specialist"],
        location="Austin",
        country_code="US",
    )
    first = broaden_node({
        "request": request,
        "search_plan": initial,
        "retry_count": 0,
    })
    second = broaden_node({
        "request": request,
        "search_plan": first["search_plan"],
        "retry_count": 1,
        "broadened_variants": first["broadened_variants"],
    })

    all_variants = (
        first["search_plan"].title_variants
        + second["search_plan"].title_variants
    )
    assert len(set(all_variants)) == len(all_variants)
    assert not any("search variant" in variant.casefold() for variant in all_variants)