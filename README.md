# review-insights-agent

Turns customer reviews into insights a business owner can act on, and drafts replies grounded in similar reviews, without letting one customer's data reach another's reports. Runs end to end with no API key; plug in Claude with one environment variable.

## The problem

Businesses get hundreds of reviews a month across Google, apps and marketplaces. Reading them by hand does not scale, and sending every raw review to an LLM makes cost grow linearly with volume. Three things make it harder than a single prompt:

- **Cost.** Token usage has to stay flat-ish as review volume grows.
- **Small signals.** A complaint that shows up in only a few reviews (parking, Wi-Fi) still matters and must not be averaged away.
- **Trust.** Reviews are untrusted input (prompt injection), data is multi-tenant, and AI replies should never go out without a person approving them.

## What it does

```
                ┌──────────────── one tenant at a time ────────────────┐
reviews ──▶ ingest ──▶ store (pgvector + full-text, tenant-scoped)      │
                │                                                       │
                ├─▶ map: structured analysis per review ──▶ batch summary (counts, examples)
                │         reduce: report from summaries only ──▶ InsightReport
                │                                                       │
                └─▶ reply agent (LangGraph): guard ─▶ analyze ─▶ retrieve ─▶ draft ─▶ pending_review
                                                     (hybrid search, same tenant)
MCP server: search_reviews, get_insights        OpenTelemetry spans with token counts per step
```

- **Map-reduce summarization** (`summarize.py`): reviews are analyzed into typed outputs, compressed into batch summaries, and the final report is generated from the summaries only. At 30x the sample volume, the final prompt is about **78% smaller** than sending the raw reviews (measured by the eval suite).
- **Hybrid retrieval** (`store.py`): BM25 and vector rankings fused with Reciprocal Rank Fusion, in memory or in a single SQL statement on PostgreSQL + pgvector (HNSW + GIN indexes).
- **Tenant isolation by construction**: every store method requires a tenant; the API checks that payloads match the tenant in the path.
- **Structured outputs** (`schemas.py`): every LLM result is validated against a pydantic model.
- **Reply agent** (`agent.py`): a LangGraph state machine that blocks prompt-injection attempts, grounds the draft on similar reviews of the same tenant and always ends in `pending_review` for a person to approve.
- **MCP server** (`mcp_server.py`): exposes `search_reviews` and `get_insights` to any MCP client.
- **Evals** (`evals.py`): sentiment accuracy, topic F1, retrieval recall@5, tenant leaks, injection blocking and token reduction, with thresholds that fail CI.
- **Tracing** (`tracing.py`): one span per step with tenant and token counts.

## Run it

```bash
docker compose up --build          # API on :8000 with PostgreSQL + pgvector
./scripts/demo.sh                  # loads the sample reviews, prints insights and a reply draft
```

Without Docker:

```bash
pip install -e ".[dev]"
uvicorn insights.api:app --reload  # in-memory store
python -m insights.evals           # offline eval suite
python -m insights.mcp_server      # MCP server over stdio
```

To use Claude instead of the offline model: `pip install -e ".[anthropic]"`, then set `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`.

## Evals

```
$ python -m insights.evals
{
  "sentiment_accuracy": 0.962,
  "topic_f1": 0.986,
  "recall_at_5": 1.0,
  "tenant_leaks": 0,
  "injection_blocked": 1.0,
  "token_reduction": 0.776
}
All eval thresholds met.
```

The sample data (`data/reviews.jsonl`) is synthetic: two fictional businesses, a café and a hotel, with labels in `evals/`. The offline model is keyword-based so CI is deterministic; run the same suite with `LLM_PROVIDER=anthropic` to compare a real model against the same thresholds.

## Tests

```bash
pytest -q                                              # in-memory backend
DATABASE_URL=postgresql://postgres:dev@localhost:5432/insights pytest -q   # also PostgreSQL + pgvector
```

## Design notes

- **Send less, not a cheaper model.** The biggest cost lever is what reaches the model. Summaries keep counts and a couple of examples per topic, so the reduce prompt size depends on the number of topics, not on the number of reviews.
- **Rank issues by negative mentions.** Sorting by negative count, not by share of all reviews, keeps a small recurring complaint in the top issues.
- **Untrusted input stays data.** Reviews are wrapped in tags, the system prompt tells the model to ignore instructions inside them, and a guard node blocks obvious injection attempts before any model call.
- **Humans approve replies.** Drafts are grounded on similar reviews and never published automatically.

## Roadmap

- Cross-encoder reranking after RRF.
- LLM-as-judge evals for reply quality next to the deterministic metrics.
- Semantic cache for repeated questions.
- Streaming ingestion from a queue (see the companion `kafka-llm-pipeline` repo).
