
from datetime import date, datetime, timezone
import json

from src.llm import execute_tool_calls, get_llm
from src.schemas import Posting, SearchDiagnostics
from src.state import ScoutState
from src.tools import search_jobs


SEARCH_SYSTEM_PROMPT = """You are searching public employer job boards for a hiring request.
Use the search_jobs tool only when a planned title/location query could help.
Choose queries from the supplied title variants, do not repeat a query, and
never claim that no results means no market demand. Search at most two queries
per model turn. After receiving tool results, decide whether another planned
query is useful; otherwise finish without another tool call.
"""


def _posting_date(value) -> date | None:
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


def fetch_node(state: ScoutState) -> dict:
    """Let Gemini select job searches, execute its calls, and normalize results."""

    search_plan = state.get("search_plan")

    if search_plan is None:
        return {
            "errors": ["Cannot fetch jobs without a search plan."]
        }

    all_postings = list(state.get("postings", []))
    seen_ids = {posting.id for posting in all_postings}
    errors = []
    reported_errors = set(state.get("errors", []))
    raw_results = []
    raw_fetched = 0
    sources_searched = set()
    diagnostics = {
        "raw_records_fetched": None,
        "rejected_by_title": None,
        "rejected_by_location": None,
        "rejected_by_date": None,
        "rejected_for_other_reasons": None,
        "duplicate_records": None,
        "undated_records_retained": None,
        "sources_searched": set(),
        "sources_succeeded": set(),
        "sources_failed": set(),
    }

    def record_error(message: str) -> None:
        if message not in reported_errors:
            errors.append(message)
            reported_errors.add(message)

    messages = [
        ("system", SEARCH_SYSTEM_PROMPT),
        ("user", json.dumps({
            "request": state.get("request").model_dump(mode="json") if state.get("request") else None,
            "search_plan": search_plan.model_dump(mode="json"),
            "previously_collected_posting_ids": sorted(seen_ids),
        })),
    ]
    request = state.get("request")
    default_args = {
        "max_results": search_plan.target_postings,
    }
    fixed_args = {
        "location": search_plan.location,
        "max_days_old": search_plan.max_days_old,
        "remote_preference": request.remote_pref.value if request else "any",
        "seniority": request.seniority.value if request else "unspecified",
    }
    executed_queries = {}

    try:
        model = get_llm()
        for _ in range(3):
            response = model.invoke(messages)
            tool_calls = getattr(response, "tool_calls", [])
            if not tool_calls:
                break

            tool_messages = execute_tool_calls(
                response,
                tool=search_jobs,
                seen_calls=executed_queries,
                default_args=default_args,
                fixed_args=fixed_args,
                allowed_roles=set(search_plan.title_variants),
            )
            messages.extend([response, *tool_messages])
            for tool_message in tool_messages:
                try:
                    result = json.loads(tool_message.content)
                except (TypeError, json.JSONDecodeError):
                    errors.append("Could not decode search tool output.")
                    continue

                if isinstance(result, dict):
                    raw_fetched += int(result.get("raw_fetched", 0) or 0)
                    sources_searched.update(result.get("sources_searched", []))
                    tool_diagnostics = result.get("diagnostics")
                    if isinstance(tool_diagnostics, dict):
                        diagnostic_fields = {
                            "raw_fetched": "raw_records_fetched",
                            "rejected_by_title": "rejected_by_title",
                            "rejected_by_location": "rejected_by_location",
                            "rejected_by_date": "rejected_by_date",
                            "rejected_for_other_reasons": "rejected_for_other_reasons",
                            "duplicate_records": "duplicate_records",
                            "undated_records_retained": "undated_records_retained",
                        }
                        for source_field, target_field in diagnostic_fields.items():
                            value = tool_diagnostics.get(source_field)
                            if value is not None:
                                current = diagnostics[target_field]
                                diagnostics[target_field] = (current or 0) + int(value)
                        for field in ("sources_searched", "sources_succeeded", "sources_failed"):
                            diagnostics[field].update(tool_diagnostics.get(field) or [])
                    if result.get("error"):
                        record_error(str(result["error"]))
                    for item in result.get("source_errors", []):
                        record_error(
                            f"{item.get('source', 'Unknown source')} failed: {item.get('error', 'unknown error')}"
                        )
                    result = result.get("results", [])
                if isinstance(result, list):
                    raw_results.extend(item for item in result if isinstance(item, dict))
                elif isinstance(result, dict) and result.get("error"):
                    errors.append(f"Search tool failed: {result['error']}")
    except Exception as exc:
        record_error(f"Gemini search workflow failed: {exc}")

    duplicate_count = 0
    before_count = len(all_postings)
    for job in raw_results:
        job_id = job.get("id")
        if not job_id:
            diagnostics["rejected_for_other_reasons"] = (
                diagnostics["rejected_for_other_reasons"] or 0
            ) + 1
            continue
        if str(job_id) in seen_ids:
            duplicate_count += 1
            continue

        created = _posting_date(job.get("created"))

        posting = Posting(
            id=str(job_id),
            title=job.get("title", "Unknown"),
            company=job.get("company", "Unknown"),
            location=job.get("location", "Unknown"),
            created=created,
            salary_min=job.get("salary_min"),
            salary_max=job.get("salary_max"),
            salary_period=job.get("salary_period"),
            currency=job.get("currency"),
            salary_predicted=bool(job.get("salary_predicted", False)),
            description=job.get("description", ""),
            url=job.get("url"),
            source=job.get("source"),
        )

        seen_ids.add(str(job_id))
        all_postings.append(posting)

    diagnostics["duplicate_records"] = (
        (diagnostics["duplicate_records"] or 0) + duplicate_count
        if diagnostics["duplicate_records"] is not None or duplicate_count
        else None
    )
    delta_postings = len(all_postings) - before_count
    has_diagnostic_data = any(
        value is not None
        for field, value in diagnostics.items()
        if field not in {"sources_searched", "sources_succeeded", "sources_failed"}
    ) or any(
        diagnostics[field]
        for field in ("sources_searched", "sources_succeeded", "sources_failed")
    )
    search_diagnostics = SearchDiagnostics(
        raw_records_fetched=diagnostics["raw_records_fetched"],
        rejected_by_title=diagnostics["rejected_by_title"],
        rejected_by_location=diagnostics["rejected_by_location"],
        rejected_by_date=diagnostics["rejected_by_date"],
        rejected_for_other_reasons=diagnostics["rejected_for_other_reasons"],
        duplicate_records=diagnostics["duplicate_records"],
        undated_records_retained=diagnostics["undated_records_retained"],
        unique_matching_postings=delta_postings if has_diagnostic_data else None,
        relevant_postings=delta_postings if has_diagnostic_data else None,
        sources_searched=sorted(diagnostics["sources_searched"]) or None,
        sources_succeeded=sorted(diagnostics["sources_succeeded"]) or None,
        sources_failed=sorted(diagnostics["sources_failed"]) or None,
    ) if has_diagnostic_data else None

    return {
        "postings": all_postings,
        "raw_fetched": raw_fetched,
        "sources_searched": sorted(sources_searched),
        "search_diagnostics": [search_diagnostics] if search_diagnostics else [],
        "unique_count": len(all_postings),
        "relevant_count": len(all_postings),
        "errors": errors,
        "run_notes": [
            f"Fetched {len(raw_results)} raw records and retained {len(all_postings)} unique postings.",
            "Sources: " + (", ".join(sorted({str(job.get("source")) for job in raw_results if job.get("source")})) or "not reported by source"),
            *(
                [
                    "Search diagnostics: "
                    f"{search_diagnostics.rejected_by_title if search_diagnostics.rejected_by_title is not None else 'Not available'} rejected by title, "
                    f"{search_diagnostics.rejected_by_location if search_diagnostics.rejected_by_location is not None else 'Not available'} by location, "
                    f"{search_diagnostics.rejected_by_date if search_diagnostics.rejected_by_date is not None else 'Not available'} by date, and "
                    f"{search_diagnostics.rejected_for_other_reasons if search_diagnostics.rejected_for_other_reasons is not None else 'Not available'} for other reasons."
                ]
                if search_diagnostics else []
            ),
        ],
    }
