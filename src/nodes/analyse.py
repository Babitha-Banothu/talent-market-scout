from collections import Counter
from datetime import date, timedelta

from src.salary import salary_metrics
from src.schemas import BatchResult, MarketMetrics, Posting
from src.skills import extract_skills
from src.state import ScoutState


def analyse_node(state: ScoutState) -> dict:
    """Analyze postings in batches of at most 100 and merge deterministic counts."""
    postings = state.get("postings", [])
    unique: dict[str, Posting] = {posting.id: posting for posting in postings}
    postings = list(unique.values())

    batch_results = []
    skill_counts: Counter[str] = Counter()

    for start in range(0, len(postings), 100):
        batch = postings[start:start + 100]
        skill_mentions = {}
        relevant_ids = []

        for posting in batch:
            relevant_ids.append(posting.id)
            skills = extract_skills(posting)
            for skill in skills:
                skill_mentions.setdefault(skill, []).append(posting.id)

        skill_counts.update({
            skill: len(set(ids))
            for skill, ids in skill_mentions.items()
        })
        batch_results.append(BatchResult(
            skill_mentions=skill_mentions,
            relevant_ids=relevant_ids,
            irrelevant_ids=[],
        ))

    today = date.today()
    dated_postings = [posting for posting in postings if posting.created]
    recent_14 = sum(
        1 for posting in postings
        if posting.created and posting.created >= today - timedelta(days=14)
    )
    recent_30 = sum(
        1 for posting in postings
        if posting.created and posting.created >= today - timedelta(days=30)
    )

    employer_counts = Counter(posting.company for posting in postings if posting.company)
    top_employers = dict(employer_counts.most_common(10))
    salary = salary_metrics(postings)

    top_skills = dict(sorted(
        skill_counts.items(),
        key=lambda item: (-item[1], item[0].lower()),
    )[:10])

    n = len(postings)
    metrics = MarketMetrics(
        n_postings=n,
        n_relevant=n,
        n_dated=len(dated_postings),
        pct_recent_14d=round(recent_14 * 100.0 / len(dated_postings), 1) if dated_postings else 0.0,
        pct_recent_30d=round(recent_30 * 100.0 / len(dated_postings), 1) if dated_postings else 0.0,
        top_employers=top_employers,
        disclosure_rate=round(salary["disclosure_rate"] * 100.0, 1),
        n_salary_disclosed=salary["n_salary_disclosed"],
        n_salary_compatible=salary["n_salary_compatible"],
        salary_median=salary["salary_median"],
        salary_p25=salary["salary_p25"],
        salary_p75=salary["salary_p75"],
        n_salary_postings=salary["n_salary_postings"],
        salary_currency=salary["currency"],
        top_skills=top_skills,
    )

    return {
        "postings": postings,
        "unique_count": n,
        "batch_results": batch_results,
        "metrics": metrics,
        "relevant_count": n,
        "run_notes": [f"Analyzed {n} unique postings in {max(1, (n + 99) // 100)} batch(es)."],
    }
