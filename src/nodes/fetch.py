
from datetime import date, datetime, timezone
import json

from src.llm import execute_tool_calls, get_llm
from src.schemas import Posting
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

    for job in raw_results:
        job_id = job.get("id")
        if not job_id or str(job_id) in seen_ids:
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

    return {
        "postings": all_postings,
        "raw_fetched": raw_fetched,
        "sources_searched": sorted(sources_searched),
        "unique_count": len(all_postings),
        "relevant_count": len(all_postings),
        "errors": errors,
        "run_notes": [
            f"Fetched {len(raw_results)} raw records and retained {len(all_postings)} unique postings.",
            "Sources: " + (", ".join(sorted({str(job.get("source")) for job in raw_results if job.get("source")})) or "not reported by source"),
        ],
    }
