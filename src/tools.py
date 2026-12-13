
import os
import re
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

_LOCATION_ALIASES = {
    "bangalore": "bengaluru",
    "bengaluru": "bengaluru",
    "bombay": "mumbai",
    "mumbai": "mumbai",
    "madras": "chennai",
    "chennai": "chennai",
    "calcutta": "kolkata",
    "kolkata": "kolkata",
    "gurgaon": "gurugram",
    "gurugram": "gurugram",
    "usa": "united states",
    "us": "united states",
    "united states of america": "united states",
    "uk": "united kingdom",
    "great britain": "united kingdom",
    "uae": "united arab emirates",
}
_COUNTRIES = {
    "india",
    "united states",
    "united kingdom",
    "canada",
    "australia",
    "united arab emirates",
    "singapore",
    "germany",
    "france",
    "ireland",
    "netherlands",
    "new zealand",
}

_TITLE_EXPANSION_WORDS = {
    "associate", "specialist", "consultant", "coordinator",
    "operations", "reporting", "graduate", "early", "career",
    "apprentice", "coop", "co-op", "ii", "iii",
}
_SENIOR_TITLE_MARKERS = {
    "senior", "staff", "principal", "lead", "director", "head", "chief",
    "vp", "vice", "president",
}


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
    return {
        **stats,
        "sources_searched": list(stats["sources_searched"]),
        "sources_succeeded": list(stats["sources_succeeded"]),
        "sources_failed": list(stats["sources_failed"]),
    } if stats is not None else None


def _words(value: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", value.casefold().replace("&", " and "))


def _location_parts(value: str) -> list[str]:
    parts = re.split(r"\s*(?:,|;|\||/|\s-\s)\s*", value.strip())
    parts = [part.strip() for part in parts if part.strip()]
    if len(parts) != 1:
        return parts

    words = _words(parts[0])
    canonical_countries = sorted(_COUNTRIES, key=len, reverse=True)
    country_aliases = sorted(
        (
            alias for alias, canonical in _LOCATION_ALIASES.items()
            if canonical in _COUNTRIES and alias != canonical
        ),
        key=len,
        reverse=True,
    )
    for country in [*canonical_countries, *country_aliases]:
        country_words = _words(country)
        if len(words) > len(country_words) and words[-len(country_words):] == country_words:
            return [" ".join(words[:-len(country_words)]), country]
    return parts


def _canonical_location_part(value: str) -> str:
    words = _words(value)
    normalized = " ".join(words)
    return _LOCATION_ALIASES.get(normalized, normalized)


def _location_parts_match(requested: str, actual: str) -> bool:
    requested_words = _words(requested)
    actual_words = _words(actual)
    if not requested_words or not actual_words:
        return False

    requested_canonical = _canonical_location_part(requested)
    actual_canonical = _canonical_location_part(actual)
    if requested_canonical == actual_canonical:
        return True

    # Allow a city-only source label to match a city plus a country or region.
    return (
        len(requested_words) >= 2
        and all(word in actual_words for word in requested_words)
    )


def _matches_location(requested: str, actual: str) -> bool:
    if not requested.strip() or not actual.strip():
        return False

    requested_parts = _location_parts(requested)
    actual_parts = _location_parts(actual)
    requested_countries = {
        _canonical_location_part(part)
        for part in requested_parts
        if _canonical_location_part(part) in _COUNTRIES
    }
    actual_countries = {
        _canonical_location_part(part)
        for part in actual_parts
        if _canonical_location_part(part) in _COUNTRIES
    }
    if requested_countries and actual_countries and requested_countries.isdisjoint(actual_countries):
        return False

    requested_regions = [
        part for part in requested_parts
        if _canonical_location_part(part) not in _COUNTRIES
    ]
    parts_to_match = requested_regions or requested_parts
    if any(
        _location_parts_match(requested_part, actual_part)
        for requested_part in parts_to_match
        for actual_part in actual_parts
    ):
        return True

    requested_words = _words(requested)
    actual_words = _words(actual)
    return bool(requested_words) and all(word in actual_words for word in requested_words)


def _matches_title(role: str, title: str) -> bool:
    role_words = _words(role)
    title_words = _words(title)
    if not role_words or not title_words:
        return False
    if len(role_words) > len(title_words):
        return False

    # Exact phrase matches preserve requested seniority and role qualifiers.
    if any(
        title_words[index:index + len(role_words)] == role_words
        for index in range(len(title_words) - len(role_words) + 1)
    ):
        return True

    # Search expansions may append adjacent-level wording; match the core role
    # in any word order without treating a different discipline as equivalent.
    core_words = [word for word in role_words if word not in _TITLE_EXPANSION_WORDS]
    return bool(core_words) and all(word in title_words for word in core_words)


def _matches_seniority(title: str, seniority: str) -> bool:
    title_words = set(_words(title))
    if seniority == "intern":
        return bool(
            title_words.intersection({
                "intern", "internship", "apprentice", "apprenticeship",
                "graduate", "coop",
            })
            or {"early", "career"}.issubset(title_words)
        )
    if seniority not in {"entry_level", "junior"}:
        return True
    return not title_words.intersection(_SENIOR_TITLE_MARKERS)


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
    if posting_date is None:
        return True
    age = (date.today() - posting_date).days
    return 0 <= age <= max_days_old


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
    seniority: str = "unspecified",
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
    stats = {
        "raw_fetched": 0,
        "rejected_by_title": 0,
        "rejected_by_location": 0,
        "rejected_by_date": 0,
        "rejected_for_other_reasons": 0,
        "duplicate_records": 0,
        "undated_records_retained": 0,
        "unique_matching_postings": 0,
        "sources_searched": [],
        "sources_succeeded": [],
        "sources_failed": [],
    }
    _SEARCH_STATS.value = stats
    if not LEVER_SITES:
        failures.append({
            "source": "Lever",
            "status_code": None,
            "error": "Lever sources were not configured.",
        })
        stats["sources_failed"].append("Lever (not configured)")

    for board in GREENHOUSE_BOARDS:
        stats["sources_searched"].append(f"Greenhouse:{board}")
        try:
            jobs = fetch_greenhouse_jobs(board)
            if not isinstance(jobs, list):
                raise TypeError("Greenhouse response did not contain a jobs list.")
            successful_sources += 1
            stats["raw_fetched"] += len(jobs)
            stats["sources_succeeded"].append(f"Greenhouse:{board}")

            for job in jobs:
                if not isinstance(job, dict):
                    stats["rejected_for_other_reasons"] += 1
                    continue
                title = job.get("title", "")
                job_location = (
                    job.get("location") or {}
                ).get("name", "")
                created = job.get("opened_at") or job.get("created_at")
                workplace_type = job.get("workplace_type") or job.get("workplaceType")

                if not _matches_title(role, title) or not _matches_seniority(title, seniority):
                    stats["rejected_by_title"] += 1
                    continue

                if not _matches_location(location, job_location):
                    stats["rejected_by_location"] += 1
                    continue
                if not _matches_freshness(created, max_days_old):
                    stats["rejected_by_date"] += 1
                    continue
                if not _matches_remote(job_location, workplace_type, remote_preference):
                    stats["rejected_for_other_reasons"] += 1
                    continue
                if job.get("id") is None:
                    stats["rejected_for_other_reasons"] += 1
                    continue
                if _source_date(created) is None:
                    stats["undated_records_retained"] += 1

                job_id = f"greenhouse:{board}:{job.get('id')}"

                if job_id in seen:
                    stats["duplicate_records"] += 1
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
            stats["sources_failed"].append(f"Greenhouse:{board}")
            continue

    for site in LEVER_SITES:
        stats["sources_searched"].append(f"Lever:{site}")
        try:
            jobs = fetch_lever_jobs(site)
            if not isinstance(jobs, list):
                raise TypeError("Lever response did not contain a postings list.")
            successful_sources += 1
            stats["raw_fetched"] += len(jobs)
            stats["sources_succeeded"].append(f"Lever:{site}")

            for job in jobs:
                if not isinstance(job, dict):
                    stats["rejected_for_other_reasons"] += 1
                    continue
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

                if not _matches_title(role, title) or not _matches_seniority(title, seniority):
                    stats["rejected_by_title"] += 1
                    continue

                if not _matches_location(location, job_location):
                    stats["rejected_by_location"] += 1
                    continue
                if not _matches_freshness(created, max_days_old):
                    stats["rejected_by_date"] += 1
                    continue
                if not _matches_remote(job_location, workplace_type, remote_preference):
                    stats["rejected_for_other_reasons"] += 1
                    continue
                if job.get("id") is None:
                    stats["rejected_for_other_reasons"] += 1
                    continue
                if _source_date(created) is None:
                    stats["undated_records_retained"] += 1

                job_id = f"lever:{site}:{job.get('id')}"

                if job_id in seen:
                    stats["duplicate_records"] += 1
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
            stats["sources_failed"].append(f"Lever:{site}")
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

    results = results[:max_results]
    stats["unique_matching_postings"] = len(results)
    return results
