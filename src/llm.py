
import json
import os
import re
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.tools import (
    clear_search_failures,
    clear_search_stats,
    get_search_failures,
    get_search_stats,
    search_jobs,
)

load_dotenv()


class SearchJobsCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str = Field(min_length=1)
    location: str = Field(min_length=1)
    max_results: int = Field(default=50, ge=1, le=1000)
    max_days_old: int = Field(default=30, ge=1, le=365)
    remote_preference: Literal["remote", "hybrid", "onsite", "any"] = "any"
    seniority: Literal[
        "intern", "entry_level", "junior", "mid_level",
        "senior", "lead", "unspecified",
    ] = "unspecified"

    @field_validator("role", "location")
    @classmethod
    def normalize_text(cls, value: str) -> str:
        normalized = re.sub(r"\s+", " ", value).strip()
        if not normalized:
            raise ValueError("must not be empty")
        return normalized


def get_chat_model():
    """Create the unbound Gemini chat model."""
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing. Add it to your .env file."
        )

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
        google_api_key=api_key,
    )

    return llm


def get_llm():
    """Create the Gemini model with the job-search tool bound."""
    return get_chat_model().bind_tools([search_jobs])


def _query_key(args: SearchJobsCall) -> tuple[str, str]:
    return args.role.casefold(), args.location.casefold()


def execute_tool_calls(
    model_response,
    max_rounds: int = 2,
    tool=None,
    seen_calls: dict | None = None,
    default_args: dict | None = None,
    fixed_args: dict | None = None,
    allowed_roles: set[str] | None = None,
) -> list:
    """Execute at most two unique, validated searches and answer every tool call."""
    tool_messages = []
    tool = tool or search_jobs
    seen_calls = seen_calls if seen_calls is not None else {}
    try:
        execution_limit = max(0, min(int(max_rounds), 2))
    except (TypeError, ValueError):
        execution_limit = 2
    executions = 0

    for index, call in enumerate(getattr(model_response, "tool_calls", [])):
        if not isinstance(call, dict):
            tool_messages.append(ToolMessage(
                content=json.dumps({"error": "Invalid tool call: expected an object."}),
                tool_call_id=f"search_jobs-{index}",
            ))
            continue
        call_id = str(call.get("id") or f"search_jobs-{index}")
        name = call.get("name")
        if name != "search_jobs":
            result = {"error": f"Unsupported tool: {name}"}
        else:
            try:
                raw_args = call.get("args")
                if not isinstance(raw_args, dict):
                    raise ValueError("Tool arguments must be an object.")
                merged_args = {**(default_args or {}), **raw_args}
                validated = SearchJobsCall.model_validate(merged_args)
                if fixed_args:
                    validated = SearchJobsCall.model_validate({
                        **validated.model_dump(),
                        **fixed_args,
                    })
                if allowed_roles is not None:
                    normalized_allowed = {
                        re.sub(r"\s+", " ", role).strip().casefold()
                        for role in allowed_roles
                    }
                    if validated.role.casefold() not in normalized_allowed:
                        raise ValueError("Role is not an allowed title variant in the active search plan.")
                key = _query_key(validated)
                if key in seen_calls:
                    result = {
                        **seen_calls[key],
                        "raw_fetched": 0,
                        "diagnostics": {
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
                        },
                    }
                elif executions >= execution_limit:
                    result = {
                        "error": "Maximum of two search_jobs executions per model turn reached.",
                        "raw_fetched": 0,
                    }
                else:
                    executions += 1
                    try:
                        clear_search_failures()
                        clear_search_stats()
                        output = tool.invoke(validated.model_dump())
                        stats = get_search_stats()
                        result = {
                            "results": output,
                            "source_errors": get_search_failures(),
                            "raw_fetched": (
                                stats["raw_fetched"]
                                if stats is not None
                                else len(output) if isinstance(output, list) else 0
                            ),
                            "sources_searched": stats["sources_searched"] if stats is not None else [],
                            "diagnostics": stats,
                        }
                    except Exception as exc:
                        stats = get_search_stats()
                        result = {
                            "error": f"search_jobs failed: {exc}",
                            "source_errors": getattr(exc, "source_errors", []),
                            "raw_fetched": stats["raw_fetched"] if stats is not None else 0,
                            "sources_searched": stats["sources_searched"] if stats is not None else [],
                            "diagnostics": stats,
                        }
                    seen_calls[key] = result
            except Exception as exc:
                result = {
                    "error": f"Invalid search_jobs arguments: {exc}",
                    "source_errors": [],
                    "raw_fetched": 0,
                    "sources_searched": [],
                    "diagnostics": None,
                }

        tool_messages.append(ToolMessage(
            content=json.dumps(result, default=str),
            tool_call_id=call_id,
        ))

    return tool_messages
