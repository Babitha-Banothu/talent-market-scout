import operator
from typing import Annotated, Optional, TypedDict

from langgraph.graph import MessagesState

from src.schemas import (
    HiringRequest,
    AmbiguityCheck,
    SearchPlan,
    Posting,
    BatchResult,
    MarketMetrics,
    MarketBrief,
    SearchDiagnostics,
)


class ScoutState(TypedDict, total=False):
    # 1. User input
    raw_request: str
    request: Optional[HiringRequest]

    # 2. Clarification
    ambiguity: Optional[AmbiguityCheck]
    clarify_rounds: int
    clarifications: list[dict]

    # 3. Search planning
    search_plan: Optional[SearchPlan]
    plan_approved: bool
    max_days_old: int

    # 4. Job collection
    postings: list[Posting]
    raw_fetched: Annotated[int, operator.add]
    sources_searched: Annotated[list[str], operator.add]
    search_diagnostics: Annotated[list[SearchDiagnostics], operator.add]
    unique_count: int
    relevant_count: int
    retry_count: int
    broaden_log: Annotated[list[str], operator.add]
    broadened_variants: Annotated[list[str], operator.add]

    # 5. Analysis
    batch_results: Annotated[list[BatchResult], operator.add]
    metrics: Optional[MarketMetrics]

    # 6. Final output
    brief: Optional[MarketBrief]

    # 7. Execution tracking
    errors: Annotated[list[str], operator.add]
    run_notes: Annotated[list[str], operator.add]