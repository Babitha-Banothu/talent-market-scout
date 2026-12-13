# Talent Market Scout

Talent Market Scout is a Python agent that researches hiring demand from public Greenhouse and Lever employer job boards. It uses LangGraph for a stateful workflow, LangChain tool calling for public job searches, Gemini for analysis/structured output, and Pydantic v2 for validated state and briefs.

## Architecture

The workflow is:

```text
START -> intake -> ambiguity -> clarify (optional, resumes through ambiguity) -> plan -> fetch
      -> broaden (up to 2 retries) -> fetch -> analyse -> brief -> END
```

- `intake` captures and validates the raw request.
- `ambiguity` uses Gemini structured output to parse role, location, seniority, remote preference, currency, and country code, then identifies missing search details.
- `clarify` uses LangGraph `interrupt()` and resumes with `Command(resume=...)` on the same thread; resumed answers are parsed again and vague answers remain unresolved.
- `plan` creates title variants and a location/country plan.
- `fetch` lets Gemini choose when to call the `search_jobs` tool, returns tool results to the model, and enforces at most two executions per model turn. Normalized duplicate role/location calls are served from the current run's cache.
- `broaden` uses two distinct, non-repeating title strategies, preserves the requested seniority, and can retry at most twice. Entry-level searches never widen to Senior, Lead, or Principal titles.
- `analyse` batches postings, merges skill counts, and calculates supported market metrics.
- `brief` generates a Pydantic-validated JSON brief and readable Markdown, with deterministic fallback output.
- Run notes preserve raw fetched records, unique and relevant postings, data-source attribution, and API errors.
- Job titles are matched on their normalized role terms, while location components handle common city aliases (for example Bangalore/Bengaluru) without allowing a country-only match to expand a city search. Search diagnostics report rejection counts and source coverage across title queries and retries; records evaluated by multiple queries may be counted more than once.
- JSON and Markdown reports include the actual retained postings, request details, analysis metrics, and search diagnostics.
- **Raw fetched** counts rows received from board feeds before role/location filtering; **unique** counts normalized posting IDs after de-duplication; **relevant** counts unique postings that pass the configured search filters. Zero relevant results describe these configured sources and filters only, not overall market demand.
- `max_days_old` is applied when a source supplies a parseable creation/opening date; dates in the future are rejected. `updated_at` is not treated as a posting date, and records with unknown dates are retained and counted separately in diagnostics.
- Remote preferences filter only explicit source workplace labels or an unambiguous remote location label. Unknown workplace types are retained; neither source provides sufficiently complete remote metadata for comprehensive filtering.

## Installation

Python 3.11 is recommended.

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Environment configuration

Copy the example environment file, then replace the placeholder with your Gemini API key:

```bash
cp .env.example .env
```

Edit `.env` and set `GOOGLE_API_KEY`. Keep the quotes optional unless the value contains spaces. The example includes the application defaults for `GREENHOUSE_BOARDS`; `LEVER_SITES` is empty by default and can be set to verified, comma-separated board identifiers if needed.

```dotenv
GOOGLE_API_KEY=your-google-api-key
GREENHOUSE_BOARDS=stripe,airbnb,datadog
LEVER_SITES=
```

Lever sites are opt-in and default to an empty list. The previously configured Netflix, Atlassian, and Cloudflare identifiers returned HTTP 404 and were removed. An empty Lever configuration is recorded as not configured; unavailable board errors are reported without stopping other searches. Board availability can change, and configured sources do not represent comprehensive market coverage.

## Run

```bash
python cli.py "Find entry-level Data Analysts in Bangalore"
python cli.py "Engineer in Texas" --output output/talent_brief
```

For an ambiguous request, the CLI prints the clarification questions and resumes with the user's answers.

Run the Streamlit dashboard from the project root:

```bash
python3.11 -m streamlit run app.py
```

The dashboard uses the same LangGraph workflow and resumes backend clarification interrupts on the same thread. It reads `GOOGLE_API_KEY` and source-board configuration from the local environment or `.env` file; it does not display credential values.

Run tests:

```bash
pytest tests/ -v
```

## Graph workflow

The graph uses `MemorySaver` so the same `thread_id` preserves state across interrupt and resume calls. Gemini structured output assesses role, location, country, seniority, remote preference, and currency; unresolved requests are clarified and re-assessed after resume. Fetch routing continues to broadening while relevant postings are fewer than 10 and retries remain. At two retries, the graph continues with available postings and records the limitation.

## Known limitations

- Greenhouse and Lever coverage is limited to configured employer boards.
- Public APIs can change, time out, or rate-limit requests.
- Freshness filtering is unavailable for records without a reliable creation/opening date; unknown dates are kept rather than guessed. Remote filtering is partial because board feeds do not consistently expose workplace type.
- Salary statistics use salary-range midpoints. Values are annualized only when the source period is known and summarized within one currency; currencies are never converted because no verified live exchange-rate source is used.
- Salary disclosure counts include records that may not have a complete compatible range. Salary statistics include only complete, non-predicted ranges with known currency and period.
- Posting recency depends on dates supplied by each public source.
- No LLM-generated claim should be interpreted as comprehensive labor-market data.
