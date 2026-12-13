import json
import os
import uuid
from html import escape

import streamlit as st
from langgraph.types import Command

from src.graph import build_graph
from src.nodes.brief import render_markdown
from src.schemas import MarketBrief, SearchDiagnostics


EXPERIENCE_LEVELS = (
    "Any experience",
    "Intern",
    "Entry level",
    "Junior",
    "Mid-level",
    "Senior",
    "Lead",
)
POSTED_WITHIN_DAYS = (7, 15, 30, 60)


@st.cache_resource(show_spinner=False)
def _get_graph():
    return build_graph()


def _build_raw_request(
    role: str,
    location: str,
    experience_level: str,
    additional_requirements: str = "",
) -> str:
    experience = (
        f"{experience_level} "
        if experience_level != "Any experience"
        else ""
    )
    request = f"Find {experience}{role.strip()} jobs in {location.strip()}."
    if additional_requirements.strip():
        request += f" Additional requirements: {additional_requirements.strip()}."
    return request


def _interrupt_questions(result: dict) -> list[str]:
    questions = []
    for interrupt in result.get("__interrupt__", []):
        value = getattr(interrupt, "value", None)
        if isinstance(value, dict):
            questions.extend(
                item for item in value.get("questions", [])
                if isinstance(item, str) and item.strip()
            )
    return questions


def _safe_backend_error(errors: list[str]) -> str | None:
    joined = " ".join(errors).casefold()
    if "google_api_key" in joined:
        return "Missing API configuration. Add GOOGLE_API_KEY to your local .env file and restart the app."
    if "no employer boards are configured" in joined:
        return "No job sources are configured. Configure Greenhouse or Lever boards in your local environment."
    if errors:
        return "One or more configured job sources or AI services reported an error. Results may be partial; check your local configuration and source availability."
    return None


def _safe_execution_error(error: Exception) -> str:
    if "google_api_key" in str(error).casefold():
        return "Missing API configuration. Add GOOGLE_API_KEY to your local .env file and restart the app."
    return (
        "The research workflow could not be completed. Check the local API "
        "configuration and application logs, then try again."
    )


def _execute_workflow(graph, action, config: dict) -> None:
    st.session_state["workflow_status"] = "running"
    st.session_state["workflow_error"] = None
    status = None

    try:
        with st.status("Running the market research workflow...", expanded=False) as status:
            with st.spinner("Searching configured job sources and analyzing results..."):
                result = graph.invoke(action, config=config)

            questions = _interrupt_questions(result)
            if "__interrupt__" in result:
                if not questions:
                    st.session_state["workflow_status"] = "error"
                    st.session_state["workflow_error"] = (
                        "The workflow paused but did not provide a clarification question. "
                        "Start a new search or check the application logs."
                    )
                    status.update(label="Workflow paused unexpectedly", state="error")
                    return

                st.session_state["pending_questions"] = questions
                st.session_state["workflow_status"] = "interrupted"
                status.update(label="Clarification needed", state="complete")
                return

            if result.get("brief") is None:
                ambiguity = result.get("ambiguity")
                if ambiguity is not None and not ambiguity.is_clear:
                    st.session_state["workflow_error"] = (
                        "The request remained unclear after two clarification rounds. "
                        "Start a new search with a specific role and location."
                    )
                else:
                    st.session_state["workflow_error"] = (
                        "The workflow finished without a market brief. Check the "
                        "application logs for details."
                    )
                st.session_state["workflow_status"] = "error"
                status.update(label="No market brief was generated", state="error")
                return

            st.session_state["workflow_result"] = result
            st.session_state["pending_questions"] = []
            st.session_state["workflow_status"] = "complete"
            status.update(label="Research complete", state="complete")
    except Exception as error:
        st.session_state["workflow_status"] = "error"
        st.session_state["workflow_error"] = _safe_execution_error(error)
        if status is not None:
            status.update(label="Workflow failed", state="error")


def _format_salary(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}"


def _no_results_explanation(diagnostics=None) -> str:
    if diagnostics is None:
        return "Search diagnostics are not available for this run."

    raw_fetched = getattr(diagnostics, "raw_records_fetched", None)
    if raw_fetched == 0:
        if getattr(diagnostics, "sources_failed", None):
            return (
                "The configured job sources did not return records. Review the "
                "source status below and confirm that at least one source is configured and reachable."
            )
        return "The configured sources returned no records for the executed search queries."

    rejected = [
        ("job title", getattr(diagnostics, "rejected_by_title", None)),
        ("location", getattr(diagnostics, "rejected_by_location", None)),
        ("posting date", getattr(diagnostics, "rejected_by_date", None)),
        ("other search filters", getattr(diagnostics, "rejected_for_other_reasons", None)),
    ]
    reasons = [
        f"{count:,} were rejected by {label}"
        for label, count in rejected
        if isinstance(count, int) and count
    ]
    if reasons:
        return (
            "No postings matched all selected filters in the configured sources. "
            + "; ".join(reasons)
            + "."
        )
    if raw_fetched is None:
        return "The sources returned no retained postings. Search diagnostics are not available."
    return "The sources returned records, but none were retained as unique matches after matching and deduplication."


def _render_results(result: dict) -> None:
    brief = result["brief"]
    notes = brief.run_notes
    metrics = result.get("metrics")
    diagnostics = getattr(brief, "search_diagnostics", None)
    if isinstance(diagnostics, dict):
        diagnostics = SearchDiagnostics.model_validate(diagnostics)

    st.markdown(
        '<div class="section-heading"><span class="section-kicker">YOUR RESULTS</span>'
        "<h2>Market overview</h2></div>",
        unsafe_allow_html=True,
    )
    if notes.relevant_postings == 0:
        st.info(
            _no_results_explanation(diagnostics)
            + " This does not mean there are no matching jobs across the market."
        )
    else:
        st.write(brief.summary)

    raw_count, unique_count, relevant_count = st.columns(3)
    raw_count.metric("Collected postings", f"{notes.raw_records_fetched:,}")
    unique_count.metric("Unique postings", f"{notes.unique_postings:,}")
    relevant_count.metric("Relevant postings", f"{notes.relevant_postings:,}")

    left_panel, right_panel = st.columns([1.05, 0.95], gap="medium")
    salary_band = brief.recommendations.salary_band
    with left_panel:
        st.markdown(
            '<div class="section-heading"><span class="section-kicker">COMPENSATION</span>'
            "<h3>Salary insights</h3></div>",
            unsafe_allow_html=True,
        )
        if metrics and metrics.salary_median is not None:
            currency = metrics.salary_currency or salary_band.currency
            st.metric(
                "Median annual salary",
                _format_salary(metrics.salary_median, currency),
                help=f"Based on {metrics.n_salary_postings} compatible postings",
            )
            st.caption(
                f"25th percentile: "
                f"{_format_salary(metrics.salary_p25, currency) if metrics.salary_p25 is not None else 'Not available'}"
                f"  ·  75th percentile: "
                f"{_format_salary(metrics.salary_p75, currency) if metrics.salary_p75 is not None else 'Not available'}"
            )
            st.caption(
                f"Salary disclosed in {metrics.n_salary_disclosed} postings. "
                "Annualized values; currencies are not converted."
            )
        else:
            disclosed = metrics.n_salary_disclosed if metrics else 0
            st.markdown(
                '<div class="quiet-card">No compatible salary statistics available.'
                f"<br><span>Salary disclosed in {disclosed} collected postings.</span></div>",
                unsafe_allow_html=True,
            )

    with right_panel:
        st.markdown(
            '<div class="section-heading"><span class="section-kicker">IN-DEMAND</span>'
            "<h3>Popular skills</h3></div>",
            unsafe_allow_html=True,
        )
        top_skills = metrics.top_skills if metrics else {}
        if top_skills:
            skill_tags = "".join(
                '<span class="skill-tag">'
                f"{escape(skill)}<b>{count}</b></span>"
                for skill, count in top_skills.items()
            )
            st.markdown(
                f'<div class="skill-list">{skill_tags}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="quiet-card">No commonly required skills were identified '
                "in the collected postings.</div>",
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div class="section-heading"><span class="section-kicker">ANALYSIS</span>'
        "<h2>Market analysis &amp; recommendations</h2></div>",
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.markdown(f"**Market snapshot**  \n{brief.summary}")
        if brief.insights:
            for insight in brief.insights:
                st.markdown(
                    f'<div class="insight-card"><span class="insight-meta">'
                    f"{escape(insight.confidence.value)} confidence"
                    f" &nbsp;·&nbsp; {insight.n_postings} postings</span><br>"
                    f"{escape(insight.statement)}<br>"
                    f'<span class="insight-evidence">{escape(insight.evidence_basis)}</span></div>',
                    unsafe_allow_html=True,
                )
        st.markdown(
            f'<div class="outlook-row"><span>Hiring outlook</span>'
            f"<strong>{escape(brief.outlook.rating.value)}</strong></div>",
            unsafe_allow_html=True,
        )
        st.write(brief.outlook.reason)
        if brief.recommendations.lead_skills:
            st.markdown(
                "**Recommended lead skills:** "
                + ", ".join(brief.recommendations.lead_skills)
            )

    postings = result.get("postings", [])
    if postings:
        st.markdown(
            '<div class="section-heading"><span class="section-kicker">LIVE SOURCES</span>'
            "<h3>Collected postings</h3></div>",
            unsafe_allow_html=True,
        )
        rows = [
            {
                "Title": posting.title,
                "Company": posting.company,
                "Location": posting.location,
                "Posted": posting.created.isoformat() if posting.created else "Unknown",
                "Source": posting.source or "Not reported",
                "Application": posting.url or "",
            }
            for posting in postings
        ]
        st.dataframe(
            rows,
            hide_index=True,
            width="stretch",
            column_config={
                "Application": st.column_config.LinkColumn(
                    "Application",
                    display_text="Open posting",
                ),
            },
        )

    safe_error = _safe_backend_error(notes.errors)
    if safe_error:
        st.warning(safe_error)

    with st.expander("Sources & methodology"):
        def display_count(field: str) -> str:
            value = getattr(diagnostics, field, None) if diagnostics else None
            return f"{value:,}" if isinstance(value, int) else "Not available"

        def display_sources(field: str) -> str:
            values = getattr(diagnostics, field, None) if diagnostics else None
            return ", ".join(values) if values else "Not available"

        st.markdown("\n".join([
            f"- **Raw records fetched:** {display_count('raw_records_fetched')}",
            f"- **Rejected by title:** {display_count('rejected_by_title')}",
            f"- **Rejected by location:** {display_count('rejected_by_location')}",
            f"- **Rejected by date:** {display_count('rejected_by_date')}",
            f"- **Other rejected records:** {display_count('rejected_for_other_reasons')}",
            f"- **Duplicate records:** {display_count('duplicate_records')}",
            f"- **Undated records retained:** {display_count('undated_records_retained')}",
            f"- **Unique postings:** {display_count('unique_matching_postings')}",
            f"- **Relevant postings:** {display_count('relevant_postings')}",
            f"- **Sources searched:** {display_sources('sources_searched')}",
            f"- **Sources succeeded:** {display_sources('sources_succeeded')}",
            f"- **Sources failed or not configured:** {display_sources('sources_failed')}",
        ]))
        st.caption(
            "Rejection counts are summed across title queries and retry searches, "
            "so a source record evaluated by more than one query may be counted more than once. "
            "Records without a reliable posting date are retained and shown separately."
        )
        for assumption in notes.assumptions:
            st.markdown(f"- {assumption}")

    st.markdown(
        '<div class="section-heading report-heading">'
        '<span class="section-kicker">TAKE IT WITH YOU</span>'
        "<h3>Download your report</h3>"
        "<p>Export the evidence and analysis from this search.</p></div>",
        unsafe_allow_html=True,
    )
    safe_errors = [safe_error] if safe_error else []
    export_brief = brief.model_copy(update={
        "run_notes": notes.model_copy(update={"errors": safe_errors}),
    })
    report_json = json.dumps(export_brief.model_dump(mode="json"), indent=2)
    report_markdown = render_markdown(export_brief)
    json_button, markdown_button = st.columns(2)
    json_button.download_button(
        "↓  Download JSON",
        data=report_json,
        file_name="talent_market_report.json",
        mime="application/json",
        use_container_width=True,
    )
    markdown_button.download_button(
        "↓  Download Markdown",
        data=report_markdown,
        file_name="talent_market_report.md",
        mime="text/markdown",
        use_container_width=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Talent Market Scout",
        page_icon="🟠",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        :root {
            color-scheme: light;
            --ink: #292720;
            --muted: #716e65;
            --accent: #d96120;
            --accent-deep: #b94b15;
            --paper: #f5f2eb;
            --surface: #fffefa;
            --line: #e8e2d7;
            --soft: #f4f0e8;
        }
        .stApp { background: var(--paper); color: var(--ink); }
        .stApp, .stApp p, .stApp label, .stApp span, .stApp li { color: var(--ink); }
        .block-container {
            max-width: 1080px; padding: 1.35rem 2rem 3.5rem;
        }
        [data-testid="stHeader"] { background: transparent; }
        h1, h2, h3, h4 {
            color: var(--ink); letter-spacing: -0.035em; font-weight: 680;
        }
        h1 { font-size: clamp(2.15rem, 5vw, 3.25rem); line-height: 1.08; }
        h2 { font-size: 1.55rem; margin: 0; }
        h3 { font-size: 1.2rem; margin: 0; }
        .topnav {
            display: flex; align-items: center; justify-content: space-between;
            padding: .8rem 0 1.1rem; margin-bottom: 2.15rem;
            border-bottom: 1px solid var(--line);
        }
        .brand { display: flex; align-items: center; gap: .75rem; }
        .brand-mark {
            display: grid; place-items: center; width: 40px; height: 40px;
            border-radius: 12px; background: var(--accent); color: white !important;
            font-size: 1.15rem; font-weight: 750;
        }
        .brand-name { font-size: 1rem; font-weight: 720; line-height: 1.2; }
        .brand-caption { color: var(--muted) !important; font-size: .73rem; margin-top: .15rem; }
        .agent-pill {
            display: inline-flex; align-items: center; gap: .5rem;
            border: 1px solid var(--line); background: rgba(255,254,250,.8);
            border-radius: 99px; padding: .45rem .75rem;
            color: #58564f !important; font-size: .78rem; font-weight: 620;
        }
        .agent-dot {
            width: 8px; height: 8px; border-radius: 50%;
            background: #82916a; display: inline-block;
        }
        .agent-pill.busy .agent-dot { background: var(--accent); }
        .agent-pill.alert .agent-dot { background: #b85b3e; }
        .hero { padding: .45rem 0 1.85rem; max-width: 710px; }
        .hero-eyebrow, .section-kicker {
            color: var(--accent) !important; font-size: .68rem;
            font-weight: 760; letter-spacing: .13em;
        }
        .hero-eyebrow { margin-bottom: .85rem; }
        .hero-copy {
            color: var(--muted) !important; font-size: 1.02rem;
            line-height: 1.65; max-width: 640px; margin-top: .75rem;
        }
        .section-heading { margin: 1.2rem 0 .85rem; }
        .section-heading .section-kicker { display: block; margin-bottom: .35rem; }
        .section-heading p { color: var(--muted) !important; margin: .35rem 0 0; }
        .search-title { margin-bottom: .7rem; }
        [data-testid="stForm"] {
            background: var(--surface); border: 1px solid var(--line);
            border-radius: 16px; padding: 1.2rem 1.35rem 1rem;
            box-shadow: 0 8px 26px rgba(62, 49, 28, .035);
        }
        [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label,
        .stTextInput label, .stTextArea label, .stSelectbox label {
            color: #38362f !important; font-size: .83rem !important;
            font-weight: 640 !important;
        }
        [data-testid="stTextInput"] input,
        [data-testid="stTextArea"] textarea,
        [data-testid="stSelectbox"] [data-baseweb="select"] > div {
            background: #fff !important; color: #26241f !important;
            border-color: #d8d1c5 !important; border-radius: 9px !important;
        }
        [data-testid="stTextInput"] input::placeholder,
        [data-testid="stTextArea"] textarea::placeholder {
            color: #8a867c !important; opacity: 1;
        }
        [data-testid="stTextInput"] input:focus,
        [data-testid="stTextArea"] textarea:focus {
            border-color: var(--accent) !important;
            box-shadow: 0 0 0 1px var(--accent) !important;
        }
        [data-testid="stSelectbox"] [data-baseweb="select"] * {
            color: #26241f !important;
        }
        div.stFormSubmitButton > button[kind="primary"] {
            background: var(--accent); border: 1px solid var(--accent);
            color: #fff; border-radius: 9px; font-size: .92rem;
            font-weight: 700; min-height: 2.8rem; transition: background .15s ease;
        }
        div.stFormSubmitButton > button[kind="primary"]:hover {
            background: var(--accent-deep); border-color: var(--accent-deep); color: #fff;
        }
        .stButton > button, [data-testid="stDownloadButton"] > button {
            border-radius: 9px; font-weight: 650;
        }
        [data-testid="stDownloadButton"] > button {
            background: var(--surface); border: 1px solid #d8d1c5;
            color: #38362f; min-height: 2.75rem;
        }
        [data-testid="stDownloadButton"] > button:hover {
            border-color: var(--accent); color: var(--accent-deep);
        }
        [data-testid="stMetric"] {
            background: var(--surface); border: 1px solid var(--line);
            border-radius: 13px; padding: 1.05rem 1.15rem;
            box-shadow: 0 4px 14px rgba(62, 49, 28, .025);
        }
        [data-testid="stMetricLabel"] p {
            color: var(--muted) !important; font-size: .78rem; font-weight: 600;
        }
        [data-testid="stMetricValue"] {
            color: var(--ink) !important; font-size: 1.8rem;
            font-weight: 720; letter-spacing: -.04em;
        }
        [data-testid="stMetric"]:nth-child(1) [data-testid="stMetricValue"] {
            color: var(--accent-deep) !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--surface); border-color: var(--line) !important;
            border-radius: 14px; padding: .35rem .85rem;
        }
        .skill-list { display: flex; flex-wrap: wrap; gap: .55rem; }
        .skill-tag {
            display: inline-flex; align-items: center; gap: .7rem;
            padding: .55rem .72rem; border-radius: 9px;
            background: var(--surface); border: 1px solid var(--line);
            color: #403d35 !important; font-size: .83rem; font-weight: 620;
        }
        .skill-tag b {
            display: inline-grid; place-items: center; min-width: 1.45rem;
            height: 1.45rem; border-radius: 6px; padding: 0 .25rem;
            color: var(--accent-deep) !important; background: #f8e9dc; font-size: .7rem;
        }
        .quiet-card {
            border: 1px dashed #d9d2c6; border-radius: 12px;
            padding: 1rem; background: rgba(255,254,250,.65);
            color: #56534a !important; line-height: 1.5;
        }
        .quiet-card span { color: var(--muted) !important; font-size: .8rem; }
        .insight-card {
            margin: .65rem 0; padding: .8rem .9rem;
            border-left: 3px solid #e9a06c; border-radius: 0 9px 9px 0;
            background: #f8f5ee; line-height: 1.5;
        }
        .insight-meta { color: var(--accent-deep) !important; font-size: .73rem; font-weight: 700; }
        .insight-evidence { color: var(--muted) !important; font-size: .75rem; }
        .outlook-row {
            display: flex; justify-content: space-between; gap: 1rem;
            padding: .8rem 0 .15rem; align-items: center;
        }
        .outlook-row span { color: var(--muted) !important; font-size: .85rem; }
        .outlook-row strong { color: var(--accent-deep) !important; }
        .report-heading { margin-top: 2rem; }
        [data-testid="stAlert"] { border-radius: 11px; }
        [data-testid="stAlert"],
        [data-testid="stAlert"] > div,
        [data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
            background: #352b23 !important;
            color: #fff !important;
            border-color: #352b23 !important;
        }
        [data-testid="stAlert"] *,
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] span,
        [data-testid="stAlert"] a,
        [data-testid="stAlert"] li {
            color: #fff !important;
        }
        [data-testid="stAlert"] a { text-decoration: underline !important; }
        [data-testid="stAlert"] svg {
            color: #fff !important; fill: #fff !important; stroke: #fff !important;
        }
        [data-testid="stExpander"] {
            background: rgba(255,254,250,.7); border: 1px solid var(--line);
            border-radius: 11px;
        }
        [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 11px; }
        .stCaption, [data-testid="stCaptionContainer"] { color: var(--muted) !important; }
        @media (max-width: 700px) {
            .block-container { padding: .8rem 1rem 2rem; }
            .topnav { margin-bottom: 1.45rem; }
            .brand-caption { display: none; }
            .hero { padding: .15rem 0 1.25rem; }
            [data-testid="stForm"] { padding: .95rem .85rem .75rem; }
            [data-testid="stMetric"] { padding: .8rem; }
            [data-testid="stMetricValue"] { font-size: 1.45rem; }
            .agent-pill { font-size: .7rem; padding: .4rem .6rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    defaults = {
        "workflow_status": "idle",
        "workflow_error": None,
        "workflow_result": None,
        "workflow_config": None,
        "pending_questions": [],
        "workflow_status": "idle",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    status = st.session_state["workflow_status"]
    status_label = {
        "running": "Agent working",
        "interrupted": "Your input needed",
        "complete": "Research complete",
        "error": "Action needed",
    }.get(status, "Agent ready")
    status_class = (
        "busy" if status == "running"
        else "alert" if status in {"interrupted", "error"}
        else ""
    )
    st.markdown(
        f'<div class="topnav"><div class="brand">'
        f'<div class="brand-mark">T</div><div><div class="brand-name">'
        f"Talent Market Scout</div><div class=\"brand-caption\">AI-powered market intelligence</div>"
        f'</div></div><div class="agent-pill {status_class}">'
        f'<span class="agent-dot"></span>{escape(status_label)}</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="hero"><div class="hero-eyebrow">TALENT MARKET INTELLIGENCE</div>'
        "<h1>Explore the job market.</h1>"
        '<p class="hero-copy">Discover real hiring signals, compensation trends, and '
        "in-demand skills from configured public job sources — all in one research brief.</p></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="search-title"><div class="section-kicker">START A SEARCH</div>'
        "<h3>What would you like to explore?</h3></div>",
        unsafe_allow_html=True,
    )

    with st.form("job_search_form"):
        first_row = st.columns(2)
        role = first_row[0].text_input(
            "Job Role",
            placeholder="e.g. Data Analyst",
            key="job_role",
        )
        location = first_row[1].text_input(
            "Location",
            placeholder="e.g. Bangalore, India",
            key="job_location",
        )

        second_row = st.columns(2)
        experience = second_row[0].selectbox("Experience Level", EXPERIENCE_LEVELS)
        posted_within = second_row[1].selectbox(
            "Posted Within",
            POSTED_WITHIN_DAYS,
            format_func=lambda days: f"{days} days",
        )
        requirements = st.text_area(
            "Additional Requirements (optional)",
            placeholder="e.g. Fintech experience, hybrid roles, or specific tools",
            height=90,
        )
        submitted = st.form_submit_button(
            "Find Jobs",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        if (
            len(role.strip()) < 2
            or len(location.strip()) < 2
            or len(role.strip()) > 150
            or len(location.strip()) > 150
        ):
            st.session_state["workflow_status"] = "error"
            st.session_state["workflow_error"] = (
                "Enter a job role and location between 2 and 150 characters each."
            )
            st.session_state["workflow_result"] = None
        elif not os.environ.get("GOOGLE_API_KEY", "").strip():
            st.session_state["workflow_status"] = "error"
            st.session_state["workflow_error"] = (
                "Missing API configuration. Add GOOGLE_API_KEY to your local .env file and restart the app."
            )
            st.session_state["workflow_result"] = None
        else:
            st.session_state["workflow_result"] = None
            st.session_state["pending_questions"] = []
            for key in list(st.session_state.keys()):
                if key.startswith("clarification_answer_"):
                    del st.session_state[key]
            config = {
                "configurable": {"thread_id": f"talent-market-scout-{uuid.uuid4().hex}"}
            }
            st.session_state["workflow_config"] = config
            raw_request = _build_raw_request(
                role,
                location,
                experience,
                requirements,
            )
            _execute_workflow(
                _get_graph(),
                {"raw_request": raw_request, "max_days_old": posted_within},
                config,
            )

    if st.session_state["workflow_error"]:
        st.error(st.session_state["workflow_error"])

    if st.session_state["workflow_status"] == "interrupted":
        st.markdown(
            '<div class="section-heading"><span class="section-kicker">AGENT CHECK-IN</span>'
            "<h3>A little more context</h3>"
            "<p>The research agent needs your input before it can continue.</p></div>",
            unsafe_allow_html=True,
        )
        with st.form("clarification_form"):
            answers = [
                st.text_input(question, key=f"clarification_answer_{index}")
                for index, question in enumerate(st.session_state["pending_questions"])
            ]
            answer_submitted = st.form_submit_button(
                "Continue",
                type="primary",
                use_container_width=True,
            )
        if answer_submitted:
            if any(not answer.strip() for answer in answers):
                st.warning("Please answer each clarification question before continuing.")
            else:
                config = st.session_state["workflow_config"]
                _execute_workflow(
                    _get_graph(),
                    Command(resume=[answer.strip() for answer in answers]),
                    config,
                )
                if st.session_state["workflow_error"]:
                    st.error(st.session_state["workflow_error"])

    if st.session_state["workflow_status"] == "complete":
        st.markdown('<div class="results-space"></div>', unsafe_allow_html=True)
        stored = st.session_state["workflow_result"]
        stored_brief = stored.get("brief") if stored else None
        # Streamlit keeps old objects in session_state across code reloads. A brief
        # built by an older MarketBrief class lacks newer fields -> AttributeError.
        if stored_brief is None or "search_request" not in vars(stored_brief) and not hasattr(stored_brief, "search_request"):
            st.session_state["workflow_result"] = None
            st.session_state["workflow_status"] = "idle"
            st.warning("Code changed since the last search, so the old result was cleared. Please run the search again.")
        else:
            _render_results(stored)


if __name__ == "__main__":
    main()