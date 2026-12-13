# Architecture and State Design

The agent is implemented as a typed LangGraph `StateGraph` using `ScoutState`. State is partitioned into the raw request, validated hiring request, ambiguity assessment, clarification answers, search plan, postings, analysis batches/metrics, and final brief. Graph writes use list accumulation for errors, batches, broadened variants, and run notes where retries could add multiple updates.

## Human-in-the-loop

Gemini structured output parses role, location, country, seniority, remote preference, and currency, and identifies missing or materially ambiguous search details. When needed, `clarify_node` calls LangGraph `interrupt()` with one to three questions. `MemorySaver` retains execution state under a thread ID. The client resumes the exact graph with `Command(resume=...)`; the request is re-assessed with the answer before planning. Vague answers remain unresolved rather than becoming inferred facts.

Vague answers such as “not sure” are treated as unresolved assumptions and do not create unsupported facts.

## Search and retry behavior

The plan node builds title variants, a country code, and a 30-day freshness window. Gemini chooses whether to request `search_jobs`; Python validates calls, executes no more than two per model response, suppresses duplicate normalized role/location calls, restricts roles to active plan variants, and returns a `ToolMessage` for every call. The tool searches configured public Greenhouse and Lever boards, normalizes source records into `Posting`, and deduplicates by source/job ID. Creation/opening timestamps are used for freshness only when parseable; `updated_at` is not substituted, and unknown dates are retained. Remote filtering uses only explicit workplace labels, retaining records whose workplace type is unknown. If fewer than 10 relevant postings are collected, seniority-aware strategies broaden titles without repeating earlier variants. Entry-level requests never widen to Senior, Lead, or Principal roles. The workflow permits one initial fetch and at most two retry fetches.

## Market analysis

Analysis deduplicates posting IDs again, then processes up to 100 postings per batch. Skill extraction uses case-insensitive known terms and canonical aliases such as PostgreSQL/Postgres and AWS/Amazon Web Services. A skill is counted once for each posting.

Salary statistics use complete, non-predicted ranges with a known minimum, maximum, period, and currency. Compatible records are normalized to annual estimates for monthly, weekly, and hourly periods. No exchange-rate conversion is fabricated: values with incompatible currencies are separated and never combined. Median and quartile calculations use the midpoint of disclosed ranges. Disclosure counts are separate from compatible salary-statistic records.

## Brief generation

The agent first constructs deterministic fallback evidence and then asks Gemini for Pydantic-validated `MarketBrief` output. Parsing failures or missing credentials fall back to the deterministic brief. Insights include sample count, confidence, and evidence basis. The CLI or caller can render the same validated model as Markdown.

## Failure modes

- Empty or malformed public API responses: ignored or reported in run errors.
- Timeout, HTTP error, and rate limit: per-source failures are skipped and represented in run notes/errors.
- Missing creation date: freshness cannot be checked, so the record is retained with an unknown date. Missing workplace classification: remote preference cannot be confirmed, so the record is retained.
- Missing salary fields: excluded from salary statistics.
- Ambiguous or vague clarification: assumptions remain explicit.
- Malformed LLM output: Pydantic validation and deterministic fallback prevent invalid final output.
- Large result sets: postings are deduplicated and analyzed in 100-item batches.

## Limitations

Coverage is limited to configured Greenhouse boards and optional Lever boards. Lever defaults to no configured sites; the previous Netflix, Atlassian, and Cloudflare identifiers returned HTTP 404 and were removed. An unset Lever configuration is reported as not configured, and one unavailable employer board does not stop the remaining searches. This is not a comprehensive representation of a labor market, and board availability can change. Public APIs may omit salary, reliable creation dates, or workplace classifications; freshness and remote filters are therefore partial. Gemini availability and credentials and employer-board network access are external dependencies. Exchange-rate conversion is intentionally excluded because the project does not use a verified live conversion source.

## Future improvements

Potential improvements include additional public sources, verified currency conversion with source timestamps, source-specific remote/freshness metadata, richer relevance ranking, and source-level confidence metadata. A persistent checkpointer can replace `MemorySaver` for production sessions.
