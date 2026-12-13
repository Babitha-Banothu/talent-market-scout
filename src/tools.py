
import os
from datetime import date, datetime, timezone
from threading import local

import httpx
from langchain_core.tools import tool


GREENHOUSE_BOARDS = [
    board.strip()
    for board in os.getenv(
        "GREENHOUSE_BOARDS",
        "stripe,airbnb,datadog",
    ).split(",")
    if board.strip()
]

LEVER_SITES = [
    site.strip()
    for site in os.getenv("LEVER_SITES", "").split(",")
    if site.strip()
]

_SEARCH_FAILURES = local()
_SEARCH_STATS = local()


class SearchSourcesUnavailableError(RuntimeError):
    def __init__(self, source_errors: list[dict], message: str = "All configured job sources are unavailable"):
        self.source_errors = source_errors
        details = "; ".join(
            f"{item['source']}: HTTP {item['status_code']} {item['error']}"
            if item.get("status_code")
            else f"{item['source']}: {item['error']}"
            for item in source_errors
        )
        super().__init__(f"{message}: {details}")


def _failure_record(source: str, exc: Exception) -> dict:
    response = getattr(exc, "response", None)
    status_code = response.status_code if response is not None else None
    error = "Employer board identifier not found (HTTP 404)." if status_code == 404 else str(exc)
    return {"source": source, "status_code": status_code, "error": error}


def clear_search_failures() -> None:
    _SEARCH_FAILURES.items = []


def get_search_failures() -> list[dict]:
    return list(getattr(_SEARCH_FAILURES, "items", []))


def clear_search_stats() -> None:
    _SEARCH_STATS.value = None


def get_search_stats() -> dict | None:
    stats = getattr(_SEARCH_STATS, "value", None)
    return dict(stats) if stats is not None else None


def fetch_greenhouse_jobs(board: str) -> list[dict]:
    """Fetch public jobs from one Greenhouse employer board."""

    url = f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs"

    response = httpx.get(
        url,
        params={"content": "true"},
        timeout=20,
    )
    response.raise_for_status()

    return response.json().get("jobs", [])


def fetch_lever_jobs(site: str) -> list[dict]:
    """Fetch public jobs from one Lever employer board."""

    url = f"https://api.lever.co/v0/postings/{site}"

    response = httpx.get(
        url,
        params={"mode": "json"},
        timeout=20,
    )
    response.raise_for_status()

    return response.json()


def _source_date(value) -> date | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        timestamp = value / 1000 if value > 100_000_000_000 else value
        try:
            return datetime.fromtimestamp(timestamp, timezone.utc).date()
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str):
        try:
            return date.fromisoformat(value[:10])
        except ValueError:
            return None
    return None


def _matches_freshness(created, max_days_old: int) -> bool:
    posting_date = _source_date(created)
    return posting_date is None or (date.today() - posting_date).days <= max_days_old


def _remote_classification(location: str, workplace_type=None) -> str | None:
    value = str(workplace_type or "").strip().casefold().replace("_", "-")
    if not value:
        normalized_location = location.strip().casefold()
        if normalized_location == "remote" or normalized_location.startswith("remote -"):
            return "remote"
        return None

    if value in {"remote", "fully-remote", "distributed"}:
        return "remote"
    if value in {"hybrid", "flexible-hybrid"}:
        return "hybrid"
    if value in {"onsite", "on-site", "office", "in-office"}:
        return "onsite"
    return None


def _matches_remote(location: str, workplace_type, preference: str) -> bool:
    if preference == "any":
        return True
    classification = _remote_classification(location, workplace_type)
    return classification is None or classification == preference


@tool
def search_jobs(
    role: str,
    location: str,
    max_results: int = 50,
    max_days_old: int = 30,
    remote_preference: str = "any",
) -> list[dict]:
    """
    Search public Greenhouse and Lever employer job boards.
    Filters by creation date only when a reliable date is supplied; records
    with unknown dates are retained. Remote filtering uses only explicit
    workplace labels. Neither source provides complete, reliable remote
    classifications, so records with unknown workplace type are retained.
    Returns matching titles, companies, locations, descriptions, and URLs.
    """

    results = []
    seen = set()
    clear_search_failures()
    failures = _SEARCH_FAILURES.items
    successful_sources = 0
    stats = {"raw_fetched": 0, "sources_searched": []}
    _SEARCH_STATS.value = stats
    if not LEVER_SITES:
        failures.append({
            "source": "Lever",
            "status_code": None,
            "error": "Lever sources were not configured.",
        })

    for board in GREENHOUSE_BOARDS:
        stats["sources_searched"].append(f"Greenhouse:{board}")
        try:
            jobs = fetch_greenhouse_jobs(board)
            if not isinstance(jobs, list):
                raise TypeError("Greenhouse response did not contain a jobs list.")
            successful_sources += 1
            stats["raw_fetched"] += len(jobs)

            for job in jobs:
                title = job.get("title", "")
                job_location = (
                    job.get("location") or {}
                ).get("name", "")
                created = job.get("opened_at") or job.get("created_at")
                workplace_type = job.get("workplace_type") or job.get("workplaceType")

                if role.lower() not in title.lower():
                    continue

                if location.lower() not in job_location.lower():
                    continue
                if not _matches_freshness(created, max_days_old):
                    continue
                if not _matches_remote(job_location, workplace_type, remote_preference):
                    continue

                job_id = f"greenhouse:{board}:{job.get('id')}"

                if job_id in seen:
                    continue

                seen.add(job_id)

                results.append({
                    "id": job_id,
                    "title": title,
                    "company": board,
                    "location": job_location,
                    "description": job.get("content", ""),
                    "url": job.get("absolute_url"),
                    "created": created,
                    "salary_min": job.get("salary_min"),
                    "salary_max": job.get("salary_max"),
                    "salary_period": job.get("salary_period") or job.get("compensation_unit"),
                    "currency": job.get("salary_currency") or job.get("currency"),
                    "source": "Greenhouse",
                })

        except Exception as exc:
            failures.append(_failure_record(f"Greenhouse:{board}", exc))
            continue

    for site in LEVER_SITES:
        stats["sources_searched"].append(f"Lever:{site}")
        try:
            jobs = fetch_lever_jobs(site)
            if not isinstance(jobs, list):
                raise TypeError("Lever response did not contain a postings list.")
            successful_sources += 1
            stats["raw_fetched"] += len(jobs)

            for job in jobs:
                title = job.get("text", "")
                categories = job.get("categories") or {}
                job_location = categories.get("location", "")
                created = job.get("createdAt") or job.get("created_at")
                workplace_type = (
                    categories.get("workplaceType")
                    or categories.get("workplace_type")
                    or job.get("workplaceType")
                    or job.get("workplace_type")
                )

                if role.lower() not in title.lower():
                    continue

                if location.lower() not in job_location.lower():
                    continue
                if not _matches_freshness(created, max_days_old):
                    continue
                if not _matches_remote(job_location, workplace_type, remote_preference):
                    continue

                job_id = f"lever:{site}:{job.get('id')}"

                if job_id in seen:
                    continue

                seen.add(job_id)

                results.append({
                    "id": job_id,
                    "title": title,
                    "company": site,
                    "location": job_location,
                    "description": job.get("descriptionPlain", ""),
                    "url": job.get("hostedUrl"),
                    "created": created,
                    "salary_min": (job.get("salaryRange") or {}).get("min") if isinstance(job.get("salaryRange"), dict) else None,
                    "salary_max": (job.get("salaryRange") or {}).get("max") if isinstance(job.get("salaryRange"), dict) else None,
                    "salary_period": (job.get("salaryRange") or {}).get("interval") if isinstance(job.get("salaryRange"), dict) else None,
                    "currency": (job.get("salaryRange") or {}).get("currency") if isinstance(job.get("salaryRange"), dict) else None,
                    "source": "Lever",
                })

        except Exception as exc:
            failures.append(_failure_record(f"Lever:{site}", exc))
            continue

    if successful_sources == 0:
        if not failures:
            failures.append({
                "source": "configuration",
                "status_code": None,
                "error": "No Greenhouse or Lever employer boards are configured.",
            })
        message = (
            "No employer boards are configured"
            if not GREENHOUSE_BOARDS and not LEVER_SITES
            else "All configured job sources are unavailable"
        )
        raise SearchSourcesUnavailableError(failures, message=message)

    return results[:max_results]
