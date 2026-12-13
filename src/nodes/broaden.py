from src.schemas import SearchPlan, Seniority
from src.state import ScoutState


def broaden_node(state: ScoutState) -> dict:
    """Broaden title variants once and increment the retry counter."""
    plan = state.get("search_plan")
    retry_count = state.get("retry_count", 0)

    if retry_count >= 2:
        return {"run_notes": ["Maximum search retries reached; continuing with available postings."]}

    if plan is None:
        return {"errors": ["Cannot broaden a search without a search plan."]}

    request = state.get("request")
    request_role = request.role if request else plan.title_variants[0]
    seniority = request.seniority if request else Seniority.UNSPECIFIED
    entry_level = seniority in {
        Seniority.INTERN,
        Seniority.ENTRY_LEVEL,
        Seniority.JUNIOR,
    }
    if seniority == Seniority.INTERN and retry_count == 0:
        variants = [
            f"Early Career {request_role}",
            f"Co-op {request_role}",
            f"Apprentice {request_role}",
        ]
        strategy = "internship and early-career title variants"
    elif seniority == Seniority.INTERN:
        variants = [
            f"Intern {request_role} Specialist",
            f"Graduate {request_role} Specialist",
            f"Early Career {request_role} Specialist",
        ]
        strategy = "internship-adjacent specialist title variants"
    elif entry_level and retry_count == 0:
        variants = [
            f"Graduate {request_role}",
            f"Early Career {request_role}",
            f"Associate {request_role}",
        ]
        strategy = "entry-level and graduate title variants"
    elif entry_level:
        variants = [
            f"Graduate {request_role} Specialist",
            f"Early Career {request_role} Specialist",
            f"Junior {request_role} Specialist",
        ]
        strategy = "entry-level adjacent specialist title variants"
    elif seniority == Seniority.SENIOR and retry_count == 0:
        variants = [
            f"Principal {request_role}",
            f"Senior {request_role} II",
            f"Staff {request_role} II",
        ]
        strategy = "seniority and level variants"
    elif seniority == Seniority.LEAD and retry_count == 0:
        variants = [
            f"Director {request_role}",
            f"Head of {request_role}",
            f"Vice President {request_role}",
        ]
        strategy = "leadership title variants"
    elif seniority == Seniority.SENIOR:
        variants = [
            f"Senior {request_role} Specialist",
            f"Staff {request_role} Specialist",
            f"Principal {request_role} Specialist",
        ]
        strategy = "senior specialist title variants"
    elif seniority == Seniority.LEAD:
        variants = [
            f"Lead {request_role} Specialist",
            f"Principal {request_role} Specialist",
            f"Head of {request_role} Specialist",
        ]
        strategy = "leadership specialist title variants"
    elif seniority == Seniority.MID_LEVEL and retry_count == 0:
        variants = [
            f"Intermediate {request_role}",
            f"Professional {request_role}",
            f"Mid-Career {request_role}",
        ]
        strategy = "mid-level title variants"
    elif seniority == Seniority.MID_LEVEL:
        variants = [
            f"Intermediate {request_role} Specialist",
            f"Mid-Level {request_role} Specialist",
            f"Experienced {request_role} Specialist",
        ]
        strategy = "mid-level specialist title variants"
    elif retry_count == 0:
        variants = [
            f"{request_role} Associate",
            f"{request_role} Specialist",
            f"{request_role} Consultant",
        ]
        strategy = "adjacent professional title variants"
    else:
        variants = [
            f"{request_role} Coordinator",
            f"{request_role} Operations Specialist",
            f"{request_role} Reporting Specialist",
        ]
        strategy = "adjacent specialist title variants"

    prior_variants = {
        variant.casefold()
        for variant in plan.title_variants + state.get("broadened_variants", [])
    }
    variants = list(dict.fromkeys(
        variant for variant in variants if variant.casefold() not in prior_variants
    ))
    if len(variants) < 3:
        useful_variants = (
            f"{request_role} Specialist",
            f"{request_role} Associate",
            f"{request_role} Consultant",
            f"Junior {request_role}",
            f"Graduate {request_role}",
            " ".join(reversed(request_role.split())),
        )
        for variant in useful_variants:
            if variant.casefold() in prior_variants or variant.casefold() in {
                item.casefold() for item in variants
            }:
                continue
            variants.append(variant)
            if len(variants) == 3:
                break
    broadened = SearchPlan(
        title_variants=variants,
        location=plan.location,
        country_code=plan.country_code,
        max_days_old=plan.max_days_old,
        target_postings=min(plan.target_postings, 100),
        notes=plan.notes + [f"Retry {retry_count + 1} uses {strategy} after insufficient relevant postings."],
    )

    return {
        "search_plan": broadened,
        "retry_count": retry_count + 1,
        "broadened_variants": variants,
        "broaden_log": [f"Broadened search retry {retry_count + 1}: {strategy}."],
        "run_notes": [f"Broadened search (retry {retry_count + 1}/2)."],
    }
