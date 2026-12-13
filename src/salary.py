from statistics import median
from typing import Iterable, Optional

from src.schemas import Posting


ANNUAL_FACTORS = {
    "hour": 2080.0,
    "hourly": 2080.0,
    "week": 52.0,
    "weekly": 52.0,
    "month": 12.0,
    "monthly": 12.0,
    "year": 1.0,
    "yearly": 1.0,
    "annual": 1.0,
}


def normalize_salary(posting: Posting) -> Optional[tuple[float, float, str, str]]:
    """Normalize a disclosed salary pair to annual terms without currency conversion."""
    if posting.salary_predicted or posting.salary_min is None or posting.salary_max is None:
        return None

    period = (posting.salary_period or "").lower().strip()
    factor = ANNUAL_FACTORS.get(period)
    currency = (posting.currency or "").upper().strip()

    if factor is None or not currency:
        return None

    low = float(posting.salary_min) * factor
    high = float(posting.salary_max) * factor
    if low < 0 or high < low:
        return None

    return low, high, currency, "annual"


def percentile(values: list[float], fraction: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def salary_metrics(postings: Iterable[Posting]) -> dict:
    postings = list(postings)
    grouped: dict[str, list[tuple[float, float]]] = {}
    disclosed = sum(
        1 for posting in postings
        if not posting.salary_predicted
        and (posting.salary_min is not None or posting.salary_max is not None)
    )

    for posting in postings:
        normalized = normalize_salary(posting)
        if normalized:
            low, high, currency, _ = normalized
            grouped.setdefault(currency, []).append((low, high))

    compatible = sum(len(pairs) for pairs in grouped.values())
    if not grouped:
        return {
            "disclosure_rate": disclosed / max(1, len(postings)),
            "n_salary_disclosed": disclosed,
            "n_salary_compatible": compatible,
            "salary_median": None,
            "salary_p25": None,
            "salary_p75": None,
            "n_salary_postings": 0,
            "currency": None,
        }

    currency = min(grouped, key=lambda code: (-len(grouped[code]), code))
    pairs = grouped[currency]
    mids = [(low + high) / 2 for low, high in pairs]

    return {
        "disclosure_rate": disclosed / max(1, len(postings)),
        "n_salary_disclosed": disclosed,
        "n_salary_compatible": compatible,
        "salary_median": median(mids),
        "salary_p25": percentile(mids, 0.25),
        "salary_p75": percentile(mids, 0.75),
        "n_salary_postings": len(pairs),
        "currency": currency,
    }
