from src.nodes.analyse import analyse_node
from src.salary import normalize_salary, percentile, salary_metrics
from src.schemas import Posting
from src.skills import extract_skills, count_skills


def posting(posting_id: str, **kwargs) -> Posting:
    data = {
        "id": posting_id,
        "title": "Data Analyst",
        "company": "Acme",
        "location": "Bangalore",
        "description": "Python, SQL, PostgreSQL and Tableau.",
    }
    data.update(kwargs)
    return Posting(**data)


def test_salary_period_normalization():
    result = normalize_salary(posting(
        "1", salary_min=50000, salary_max=60000,
        salary_period="annual", currency="USD",
    ))
    assert result == (50000.0, 60000.0, "USD", "annual")


def test_salary_statistics_annualize_and_never_mix_currencies():
    metrics = salary_metrics([
        posting("hourly-usd", salary_min=20, salary_max=30, salary_period="hourly", currency="USD"),
        posting("annual-usd", salary_min=50000, salary_max=60000, salary_period="annual", currency="USD"),
        posting("annual-eur", salary_min=90000, salary_max=110000, salary_period="annual", currency="EUR"),
        posting("partial-gbp", salary_min=40000, currency="GBP"),
    ])
    assert metrics["currency"] == "USD"
    assert metrics["n_salary_disclosed"] == 4
    assert metrics["n_salary_compatible"] == 3
    assert metrics["n_salary_postings"] == 2
    assert metrics["salary_median"] == 53500.0
    assert metrics["disclosure_rate"] == 1.0


def test_salary_period_must_be_known_and_predicted_values_are_excluded():
    assert normalize_salary(posting(
        "unknown-period", salary_min=50000, salary_max=60000, currency="USD",
    )) is None
    assert normalize_salary(posting(
        "predicted", salary_min=50000, salary_max=60000,
        salary_period="annual", currency="USD", salary_predicted=True,
    )) is None


def test_missing_salary_and_percentiles():
    metrics = salary_metrics([posting("1")])
    assert metrics["salary_median"] is None
    assert metrics["n_salary_postings"] == 0
    assert percentile([10, 20, 30], 0.25) == 15.0


def test_unknown_posting_dates_stay_unknown_and_are_not_recent():
    result = analyse_node({"postings": [posting("undated")]})
    assert result["metrics"].n_dated == 0
    assert result["metrics"].pct_recent_14d == 0.0
    assert result["metrics"].pct_recent_30d == 0.0


def test_skill_aliases_count_once_per_posting():
    post = posting("1", description="Postgres and PostgreSQL, SQL, Python.")
    skills = extract_skills(post)
    assert "PostgreSQL" in skills
    assert len(skills.intersection({"PostgreSQL"})) == 1
    counts = count_skills([post, post])
    assert counts["PostgreSQL"] == 1


def test_analyse_batches_more_than_200_postings():
    postings = [posting(str(i), description="Python SQL") for i in range(205)]
    result = analyse_node({"postings": postings})
    assert result["metrics"].n_postings == 205
    assert len(result["batch_results"]) == 3
    assert result["metrics"].top_skills["Python"] == 205
