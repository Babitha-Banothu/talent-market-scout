import json

from pydantic import ValidationError

from src.confidence import confidence_for_count
from src.llm import get_llm
from src.prompts import MARKET_BRIEF_SYSTEM, MARKET_BRIEF_USER_TEMPLATE
from src.schemas import (
    HiringOutlook,
    HiringOutlookRating,
    Insight,
    MarketBrief,
    Recommendations,
    RunNotes,
    SearchDiagnostics,
    SalaryBand,
)
from src.state import ScoutState


def _salary_band(state: ScoutState) -> SalaryBand:
    metrics = state.get("metrics")
    currency = metrics.salary_currency if metrics and metrics.salary_currency else "Not disclosed"

    if metrics and metrics.salary_p25 is not None and metrics.salary_p75 is not None:
        return SalaryBand(
            low=round(metrics.salary_p25, 2),
            high=round(metrics.salary_p75, 2),
            currency=currency,
            period="annual",
        )
    return SalaryBand(low=None, high=None, currency=currency, period="annual")


def _fallback_brief(state: ScoutState) -> MarketBrief:
    metrics = state.get("metrics")
    request = state.get("request")
    postings = state.get("postings", [])
    n = len(postings)

    if n == 0:
        summary = "No matching public postings were found in the configured employer boards. The available evidence is insufficient for a market-level conclusion."
    elif n < 5:
        summary = f"Only {n} unique relevant postings were available. This is a narrow evidence base and should not be treated as comprehensive market coverage."
    else:
        summary = f"The search found {n} unique relevant postings across the configured public boards. The evidence reflects limited board coverage, not the full market."

    insights = []
    if n:
        insights.append(Insight(
            statement=f"The collected evidence contains {n} unique relevant postings.",
            confidence=confidence_for_count(n),
            n_postings=n,
            evidence_basis="Unique normalized postings after deduplication.",
        ))
    if metrics:
        if metrics.top_skills:
            top_skill = next(iter(metrics.top_skills))
            count = metrics.top_skills[top_skill]
            insights.append(Insight(
                statement=f"{top_skill} is the most frequently observed skill, appearing in {count} postings.",
                confidence=confidence_for_count(count),
                n_postings=count,
                evidence_basis="Deterministic keyword extraction with alias merging.",
            ))
        if metrics.n_salary_disclosed:
            insights.append(Insight(
                statement=f"Salary was disclosed in {metrics.n_salary_disclosed} postings; {metrics.n_salary_postings} compatible records in {metrics.salary_currency or 'one currency'} informed the salary statistics.",
                confidence=confidence_for_count(metrics.n_salary_disclosed),
                n_postings=metrics.n_salary_disclosed,
                evidence_basis="Disclosure counts include partial ranges; salary statistics use compatible range midpoints annualized in one currency.",
            ))

    rating = HiringOutlookRating.INSUFFICIENT_EVIDENCE
    reason = "Observed public postings do not support a conclusion about overall market hiring outlook."

    clarifications = state.get("clarifications", [])
    questions = []
    answers = []
    for item in clarifications:
        questions.extend(item.get("questions", []))
        values = item.get("answers", [])
        if isinstance(values, list):
            answers.extend(str(value) for value in values)

    diagnostic_entries = state.get("search_diagnostics") or []
    diagnostic_totals = {
        "raw_records_fetched": None,
        "rejected_by_title": None,
        "rejected_by_location": None,
        "rejected_by_date": None,
        "rejected_for_other_reasons": None,
        "duplicate_records": None,
        "undated_records_retained": None,
    }
    sources_searched = set(state.get("sources_searched") or [])
    sources_succeeded = set()
    sources_failed = set()
    for entry in diagnostic_entries:
        if entry is None:
            continue
        values = entry.model_dump() if isinstance(entry, SearchDiagnostics) else entry
        if not isinstance(values, dict):
            continue
        for field in diagnostic_totals:
            value = values.get(field)
            if value is not None:
                diagnostic_totals[field] = (
                    diagnostic_totals[field] or 0
                ) + int(value)
        sources_searched.update(values.get("sources_searched") or [])
        sources_succeeded.update(values.get("sources_succeeded") or [])
        sources_failed.update(values.get("sources_failed") or [])

    if "raw_fetched" in state:
        diagnostic_totals["raw_records_fetched"] = state["raw_fetched"]
    diagnostics_available = bool(diagnostic_entries) or any(
        field in state for field in ("raw_fetched", "sources_searched")
    )
    diagnostics = SearchDiagnostics(
        **diagnostic_totals,
        unique_matching_postings=(
            state["unique_count"] if "unique_count" in state
            else n if "postings" in state
            else None
        ),
        relevant_postings=(
            state["relevant_count"] if "relevant_count" in state
            else n if "postings" in state
            else None
        ),
        sources_searched=sorted(sources_searched) if sources_searched or "sources_searched" in state else None,
        sources_succeeded=sorted(sources_succeeded) if sources_succeeded else None,
        sources_failed=sorted(sources_failed) if sources_failed else None,
    ) if diagnostics_available else None
    search_plan = state.get("search_plan")
    search_request = {
        "raw_request": state.get("raw_request", ""),
        "role": request.role if request else None,
        "location": request.location if request else None,
        "seniority": request.seniority.value if request else None,
        "remote_preference": request.remote_pref.value if request else None,
        "country_code": request.country_code if request else None,
        "posted_within_days": search_plan.max_days_old if search_plan else state.get("max_days_old", 30),
    }

    return MarketBrief(
        summary=summary,
        insights=insights,
        recommendations=Recommendations(
            job_title=request.role if request else "Unspecified role",
            salary_band=_salary_band(state),
            lead_skills=list((metrics.top_skills if metrics else {}).keys())[:5],
        ),
        outlook=HiringOutlook(rating=rating, reason=reason),
        run_notes=RunNotes(
            questions_asked=questions,
            answers_given=answers,
            postings_analysed=n,
            raw_records_fetched=state.get("raw_fetched", 0),
            unique_postings=state.get("unique_count", n),
            relevant_postings=state.get("relevant_count", n),
            retries=min(state.get("retry_count", 0), 2),
            assumptions=[
                "Coverage is limited to the configured Greenhouse and Lever employer boards.",
                "Missing, incompatible, or unverifiable salary data was excluded.",
                "Salary statistics use salary-range midpoints, annualized and grouped by currency without conversion.",
            ],
            data_sources=sorted(set(state.get("sources_searched", []))) or sorted({
                posting.source for posting in postings if posting.source
            }),
            errors=list(state.get("errors", [])),
        ),
        search_request=search_request,
        metrics=metrics,
        postings=postings,
        search_diagnostics=diagnostics,
    )


def render_markdown(brief: MarketBrief) -> str:
    insights = "\n".join(
        f"- **{item.confidence.value}** ({item.n_postings} postings): {item.statement} _Basis: {item.evidence_basis}_"
        for item in brief.insights
    ) or "- No evidence-backed insights could be generated."

    band = brief.recommendations.salary_band
    salary = "Not disclosed"
    if band.low is not None and band.high is not None:
        salary = f"{band.currency} {band.low:,.2f}-{band.high:,.2f} {band.period}"

    questions = "\n".join(f"- {item}" for item in brief.run_notes.questions_asked) or "- None"
    answers = "\n".join(f"- {item}" for item in brief.run_notes.answers_given) or "- None"
    assumptions = "\n".join(f"- {item}" for item in brief.run_notes.assumptions) or "- None"
    request = getattr(brief, "search_request", None) or {}
    metrics = brief.metrics
    diagnostics = getattr(brief, "search_diagnostics", None)
    if isinstance(diagnostics, dict):
        diagnostics = SearchDiagnostics.model_validate(diagnostics)
    diagnostics = diagnostics or SearchDiagnostics()
    diagnostics_available = getattr(brief, "search_diagnostics", None) is not None

    def diagnostic_value(field: str) -> str:
        value = getattr(diagnostics, field, None) if diagnostics_available else None
        return f"{value:,}" if isinstance(value, int) else "Not available"
    request_lines = [
        f"- **Role:** {request.get('role') or 'Not specified'}",
        f"- **Location:** {request.get('location') or 'Not specified'}",
        f"- **Experience:** {request.get('seniority') or 'Not specified'}",
        f"- **Workplace:** {request.get('remote_preference') or 'Any'}",
        f"- **Country code:** {request.get('country_code') or 'Not specified'}",
        f"- **Posted within:** {request.get('posted_within_days', 'Not specified')} days",
        f"- **Original request:** {request.get('raw_request') or 'Not recorded'}",
    ]

    if metrics and metrics.salary_median is not None:
        salary_statistics = (
            f"- **Median annual salary:** {metrics.salary_currency} {metrics.salary_median:,.2f}\n"
            f"- **25th-75th percentile:** "
            f"{metrics.salary_currency} {metrics.salary_p25:,.2f} - "
            f"{metrics.salary_currency} {metrics.salary_p75:,.2f}\n"
            f"- **Compatible salary postings:** {metrics.n_salary_postings}\n"
            f"- **Salary disclosures:** {metrics.n_salary_disclosed}"
        )
    else:
        disclosed = metrics.n_salary_disclosed if metrics else 0
        salary_statistics = (
            f"- **Salary statistics:** Not available\n"
            f"- **Salary disclosures:** {disclosed}"
        )

    required_skills = (
        "\n".join(
            f"- {skill}: observed in {count} postings"
            for skill, count in metrics.top_skills.items()
        )
        if metrics and metrics.top_skills
        else "- No commonly required skills were identified."
    )
    successful_sources = ", ".join(diagnostics.sources_succeeded or []) or "Not available"
    failed_sources = ", ".join(diagnostics.sources_failed or []) or "Not available"
    searched_sources = ", ".join(diagnostics.sources_searched or []) or "Not available"
    metric_coverage = (
        f"- **Dated matching postings:** {metrics.n_dated}\n"
        f"- **Dated postings from the last 14 days:** {metrics.pct_recent_14d}%\n"
        f"- **Dated postings from the last 30 days:** {metrics.pct_recent_30d}%\n"
        f"- **Top employers in collected postings:** "
        + (
            ", ".join(
                f"{name} ({count})"
                for name, count in metrics.top_employers.items()
            )
            if metrics.top_employers else "Not reported"
        )
    ) if metrics else "- Market metrics were not available."
    listing_lines = []
    for posting in brief.postings:
        application = f" [Apply]({posting.url})" if posting.url else " Application URL not provided."
        posted = posting.created.isoformat() if posting.created else "Date not reported"
        listing_lines.append(
            f"- **{posting.title}** — {posting.company}; {posting.location}; "
            f"{posted}; {posting.source or 'Source not reported'}.{application}"
        )
    listings = "\n".join(listing_lines) or (
        "No matching postings were retained from the configured sources."
    )
    errors = (
        "\n".join(f"- {error}" for error in brief.run_notes.errors)
        if brief.run_notes.errors
        else "- None"
    )

    return f"""# Talent Market Brief

## Search request details
{chr(10).join(request_lines)}

## Summary — market snapshot
{brief.summary}

## Total postings and source coverage
- **Raw records fetched:** {diagnostic_value('raw_records_fetched')}
- **Rejected by title:** {diagnostic_value('rejected_by_title')}
- **Rejected by location:** {diagnostic_value('rejected_by_location')}
- **Rejected by date:** {diagnostic_value('rejected_by_date')}
- **Rejected for other reasons:** {diagnostic_value('rejected_for_other_reasons')}
- **Duplicate records:** {diagnostic_value('duplicate_records')}
- **Undated records retained:** {diagnostic_value('undated_records_retained')}
- **Unique postings:** {diagnostic_value('unique_matching_postings')}
- **Relevant postings:** {diagnostic_value('relevant_postings')}
- **Relevant postings:** {brief.run_notes.relevant_postings}
- **Sources searched:** {searched_sources}
- **Sources succeeded:** {successful_sources}
- **Sources failed or not configured:** {failed_sources}
{metric_coverage}

## Evidence-backed insights
{insights}

## Salary statistics
{salary_statistics}

## Required skills
{required_skills}

## Recommendations
- **Suggested job title:** {brief.recommendations.job_title}
- **Recommended salary band:** {salary}
- **Top skills:** {', '.join(brief.recommendations.lead_skills) or 'Not determined'}

## Hiring outlook
**{brief.outlook.rating.value}** — {brief.outlook.reason}

## Matching job listings
{listings}

## Run notes
- **Postings analysed:** {brief.run_notes.postings_analysed}
- **Raw records fetched:** {brief.run_notes.raw_records_fetched}
- **Unique postings:** {brief.run_notes.unique_postings}
- **Relevant postings:** {brief.run_notes.relevant_postings}
- **Retries:** {brief.run_notes.retries}
- **Data sources:** {', '.join(brief.run_notes.data_sources) or 'Not reported'}

### Clarification questions
{questions}

### Answers
{answers}

### Assumptions
{assumptions}

### Limitations and source errors
{errors}
"""


def brief_node(state: ScoutState) -> dict:
    fallback = _fallback_brief(state)
    if not fallback.run_notes.unique_postings:
        return {
            "brief": fallback,
            "run_notes": ["Generated a deterministic brief because no relevant postings were found."],
        }

    try:
        metrics = state.get("metrics")
        evidence = {
            "request": state.get("request").model_dump(mode="json") if state.get("request") else None,
            "metrics": metrics.model_dump(mode="json") if metrics else None,
            "run_notes": state.get("run_notes", []),
            "retries": state.get("retry_count", 0),
            "clarifications": state.get("clarifications", []),
        }
        llm = get_llm()
        structured = llm.with_structured_output(MarketBrief, method="json_mode")
        generated = structured.invoke([
            ("system", MARKET_BRIEF_SYSTEM),
            ("user", MARKET_BRIEF_USER_TEMPLATE.format(evidence=json.dumps(evidence, indent=2))),
        ])
        brief = generated if isinstance(generated, MarketBrief) else MarketBrief.model_validate(generated)
        recommendations = brief.recommendations.model_copy(update={
            "salary_band": fallback.recommendations.salary_band,
        })
        brief = brief.model_copy(update={
            "recommendations": recommendations,
            "outlook": fallback.outlook,
            "run_notes": fallback.run_notes,
            "search_request": fallback.search_request,
            "metrics": fallback.metrics,
            "postings": fallback.postings,
            "search_diagnostics": fallback.search_diagnostics,
        })
    except Exception:
        brief = fallback

    return {
        "brief": brief,
        "run_notes": ["Generated a validated structured market brief."],
    }
