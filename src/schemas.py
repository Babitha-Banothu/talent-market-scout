
from datetime import date
from enum import Enum
from typing import Any, Optional

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    field_validator,
    model_validator,
)


class Seniority(str, Enum):
    INTERN = "intern"
    ENTRY_LEVEL = "entry_level"
    JUNIOR = "junior"
    MID_LEVEL = "mid_level"
    SENIOR = "senior"
    LEAD = "lead"
    UNSPECIFIED = "unspecified"


class RemotePreference(str, Enum):
    REMOTE = "remote"
    HYBRID = "hybrid"
    ONSITE = "onsite"
    ANY = "any"


class HiringRequest(BaseModel):
    """Validated user request for talent market research."""

    model_config = ConfigDict(str_strip_whitespace=True)

    role: str = Field(min_length=2, max_length=150)
    location: str = Field(min_length=2, max_length=150)
    seniority: Seniority = Seniority.UNSPECIFIED
    remote_pref: RemotePreference = RemotePreference.ANY
    currency: Optional[str] = Field(default=None, max_length=3)
    country_code: Optional[str] = Field(default=None, max_length=2)

    @field_validator("currency", "country_code")
    @classmethod
    def normalise_codes(cls, value):
        return value.upper() if value else value


class AmbiguityCheck(BaseModel):
    """Structured result from the request clarity checker."""

    is_clear: bool
    reasons: list[str] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list, max_length=3)
    role: Optional[str] = None
    location: Optional[str] = None
    seniority: Optional[Seniority] = None
    remote_pref: Optional[RemotePreference] = None
    currency: Optional[str] = Field(default=None, max_length=3)
    country_code: Optional[str] = Field(default=None, max_length=2)

    @field_validator("questions")
    @classmethod
    def validate_questions(cls, questions):
        if len(questions) != len(set(questions)):
            raise ValueError("Clarification questions must be unique")
        return questions

    @field_validator("currency", "country_code")
    @classmethod
    def normalise_codes(cls, value):
        return value.upper() if value else value

    @model_validator(mode="after")
    def validate_clarity(self):
        if self.is_clear and self.questions:
            raise ValueError("A clear request cannot contain questions")

        if not self.is_clear and not self.questions:
            raise ValueError("An ambiguous request must contain questions")

        return self

class SearchPlan(BaseModel):
    """Validated search strategy before fetching jobs."""

    title_variants: list[str] = Field(min_length=3, max_length=6)
    location: str
    country_code: str = Field(min_length=2, max_length=2)
    max_days_old: int = Field(default=30, ge=1, le=365)
    target_postings: int = Field(default=100, ge=1, le=1000)
    notes: list[str] = Field(default_factory=list)


class Posting(BaseModel):
    """Normalised job posting."""

    id: str
    title: str
    company: str
    location: str
    created: Optional[date] = None

    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_period: Optional[str] = None
    currency: Optional[str] = None
    salary_predicted: bool = False

    description: str = ""
    url: Optional[str] = None
    source: Optional[str] = None


class QA(BaseModel):
    question: str
    answer: str


class BatchResult(BaseModel):
    """Results from one analysis batch."""

    skill_mentions: dict[str, list[str]] = Field(default_factory=dict)
    relevant_ids: list[str] = Field(default_factory=list)
    irrelevant_ids: list[str] = Field(default_factory=list)


class InsightConfidence(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class Insight(BaseModel):
    statement: str
    confidence: InsightConfidence
    n_postings: int = Field(ge=0)
    evidence_basis: str


class SalaryBand(BaseModel):
    low: Optional[float] = None
    high: Optional[float] = None
    currency: str
    period: str = "annual"


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand
    lead_skills: list[str] = Field(default_factory=list)


class HiringOutlookRating(str, Enum):
    FAVOURABLE = "Favourable"
    COMPETITIVE = "Competitive"
    HARD_TO_FILL = "Hard to fill"
    INSUFFICIENT_EVIDENCE = "Insufficient evidence"


class HiringOutlook(BaseModel):
    rating: HiringOutlookRating
    reason: str


class RunNotes(BaseModel):
    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    postings_analysed: int = Field(default=0, ge=0)
    raw_records_fetched: int = Field(default=0, ge=0)
    unique_postings: int = Field(default=0, ge=0)
    relevant_postings: int = Field(default=0, ge=0)
    retries: int = Field(default=0, ge=0, le=2)
    assumptions: list[str] = Field(default_factory=list)
    data_sources: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class MarketMetrics(BaseModel):
    n_postings: int = 0
    n_relevant: int = 0
    n_dated: int = 0
    pct_recent_14d: float = 0.0
    pct_recent_30d: float = 0.0

    top_employers: dict[str, int] = Field(default_factory=dict)

    disclosure_rate: float = 0.0
    n_salary_disclosed: int = 0
    n_salary_compatible: int = 0
    salary_median: Optional[float] = None
    salary_p25: Optional[float] = None
    salary_p75: Optional[float] = None
    n_salary_postings: int = 0
    salary_currency: Optional[str] = None

    top_skills: dict[str, int] = Field(default_factory=dict)


class SearchDiagnostics(BaseModel):
    raw_records_fetched: Optional[int] = None
    rejected_by_title: Optional[int] = None
    rejected_by_location: Optional[int] = None
    rejected_by_date: Optional[int] = None
    rejected_for_other_reasons: Optional[int] = None
    duplicate_records: Optional[int] = None
    undated_records_retained: Optional[int] = None
    unique_matching_postings: Optional[int] = None
    relevant_postings: Optional[int] = None
    sources_searched: Optional[list[str]] = None
    sources_succeeded: Optional[list[str]] = None
    sources_failed: Optional[list[str]] = None


class MarketBrief(BaseModel):
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    outlook: HiringOutlook
    run_notes: RunNotes
    search_request: dict[str, Any] = Field(default_factory=dict)
    metrics: Optional[MarketMetrics] = None
    postings: list[Posting] = Field(default_factory=list)
    search_diagnostics: Optional[SearchDiagnostics] = None
