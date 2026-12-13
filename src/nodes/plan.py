from src.schemas import SearchPlan, HiringRequest, Seniority
from src.state import ScoutState


COUNTRY_CODES = {
    "india": "IN",
    "united states": "US",
    "usa": "US",
    "united kingdom": "GB",
    "uk": "GB",
    "canada": "CA",
    "australia": "AU",
}


def plan_node(state: ScoutState) -> dict:
    """Create a structured job search plan from the hiring request."""

    request = state.get("request")

    if request is None:
        return {
            "errors": ["Cannot create search plan without a validated hiring request."]
        }

    location = request.location.strip()
    country_code = request.country_code

    if not country_code:
        country_code = next(
            (
                code
                for country, code in COUNTRY_CODES.items()
                if country in location.lower()
            ),
            None,
        )

    if not country_code:
        return {
            "errors": [
                f"Could not determine country code for location: {location}"
            ]
        }

    role = request.role.strip()
    max_days_old = state.get("max_days_old", 30)
    if request.seniority in {Seniority.ENTRY_LEVEL, Seniority.JUNIOR}:
        title_variants = [role, f"Junior {role}", f"Entry Level {role}"]
    elif request.seniority == Seniority.INTERN:
        title_variants = [role, f"Intern {role}", f"Graduate {role}"]
    elif request.seniority == Seniority.SENIOR:
        title_variants = [role, f"Senior {role}", f"Staff {role}"]
    elif request.seniority == Seniority.LEAD:
        title_variants = [role, f"Lead {role}", f"Principal {role}"]
    elif request.seniority == Seniority.MID_LEVEL:
        title_variants = [role, f"Mid-Level {role}", f"Experienced {role}"]
    else:
        title_variants = [role, f"{role} Associate", f"{role} Specialist"]
    title_variants = list(dict.fromkeys(title_variants))

    search_plan = SearchPlan(
        title_variants=title_variants,
        location=location,
        country_code=country_code,
        max_days_old=max_days_old,
        target_postings=100,
        notes=[
            "Search exact role title and common entry-level variations.",
            f"Include dated postings no older than {max_days_old} days; retain postings with no reliable posting date.",
        ],
    )

    return {
        "search_plan": search_plan,
        "run_notes": [
            f"Created search plan for {role} in {location}."
        ],
    }