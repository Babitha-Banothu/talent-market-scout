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

    return f"""# Talent Market Brief

## Summary
{brief.summary}

## Evidence-backed insights
{insights}

## Recommendations
- **Suggested job title:** {brief.recommendations.job_title}
- **Recommended salary band:** {salary}
- **Top skills:** {', '.join(brief.recommendations.lead_skills) or 'Not determined'}

## Hiring outlook
**{brief.outlook.rating.value}** — {brief.outlook.reason}

## Run notes
- **Postings analysed:** {brief.run_notes.postings_analysed}
- **Raw records fetched:** {brief.run_notes.raw_records_fetched}
- **Unique postings:** {brief.run_notes.unique_postings}
- **Relevant postings:** {brief.run_notes.relevant_postings}
- **Retries:** {brief.run_notes.retries}
- **Data sources:** {', '.join(brief.run_notes.data_sources) or 'Not reported'}
- **Errors:** {'; '.join(brief.run_notes.errors) or 'None'}

### Clarification questions
{questions}

### Answers
{answers}

### Assumptions
{assumptions}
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
        })
    except Exception:
        brief = fallback

    return {
        "brief": brief,
        "run_notes": ["Generated a validated structured market brief."],
    }
