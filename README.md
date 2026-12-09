# review-insights-agent

[![ci](https://github.com/Heinric/review-insights-agent/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Heinric/review-insights-agent/actions/workflows/ci.yml) [![security](https://github.com/Heinric/review-insights-agent/actions/workflows/security.yml/badge.svg?branch=main)](https://github.com/Heinric/review-insights-agent/actions/workflows/security.yml) [![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/Heinric/review-insights-agent/badge)](https://scorecard.dev/viewer/?uri=github.com/Heinric/review-insights-agent)

I built this to study RAG, agents and LLM cost in a problem that is common for small businesses: too many customer reviews and no time to read them.

It reads the reviews of each business (tenant), shows what customers complain about most and drafts replies based on similar reviews. One business never sees the data of another, and no reply is sent without a person approving it. It runs without an API key; with `LLM_PROVIDER=anthropic` it uses Claude.

## The problem

A business can get hundreds of reviews a month from Google, apps and marketplaces. Reading them one by one doesn't work, and sending every review to the model gets expensive as the volume grows. Besides cost, I wanted to deal with three things:

- **Cost.** The number of tokens should not grow at the same pace as the number of reviews.
- **Small complaints.** If only a few people mention parking or Wi-Fi, it still needs to show up in the report.
- **Trust.** A review can contain a prompt injection, the data is multi-tenant and the reply needs human approval.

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
- **Tenant isolation by construction**: every route needs the tenant's own API key (`X-API-Key`), every store method requires a tenant, and the API checks that payloads match the tenant in the path. Keys are compared as SHA-256 digests in constant time; a key from another tenant gets the same 401 as a wrong key, and with no keys configured every tenant route is closed.
- **Structured outputs** (`schemas.py`): every LLM result is validated against a pydantic model.
- **Reply agent** (`agent.py`): a LangGraph state machine that blocks prompt-injection attempts (also hidden with full-width or invisible characters), grounds the draft on similar reviews of the same tenant and always ends in `pending_review` for a person to approve.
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
export TENANT_API_KEYS="cafe-aurora:<a long random key>,hotel-mar:<another key>"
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

## Quality and security pipeline

Every change goes `dev` → `homolog` → `main` through pull requests, and the same checks run on each step (details in [CONTRIBUTING.md](CONTRIBUTING.md)):

- **Code standards:** ruff lint and format, tests with at least 85% coverage. The tests run against a real PostgreSQL + pgvector service, and the evals fail the build on regression.
- **Secrets:** gitleaks on the whole git history, plus GitHub secret scanning with push protection.
- **SAST:** CodeQL (`security-extended`) and Semgrep with rules pinned to a commit; high severity findings fail the build, everything else goes to the Security tab.
- **Dependencies (SCA):** pip-audit, Dependabot alerts and updates, and dependency review on pull requests, which also blocks GPL/AGPL licenses.
- **Containers:** hadolint, an SBOM per image (Syft, SPDX) and Grype, which fails on high or critical vulnerabilities that have a fix. Images run as a non-root user.
- **Supply chain:** every GitHub Action pinned to a commit SHA, read-only workflow tokens by default, OpenSSF Scorecard every week.
- **Before the commit:** the same checks with pre-commit (`pip install pre-commit && pre-commit install`).

How to report a vulnerability: [SECURITY.md](SECURITY.md).

## Decisions

- To reduce cost I focused on what is sent to the model, not on using a cheaper model. The batch summaries keep only counts and a few examples per topic, so the final prompt depends on the number of topics and not on the number of reviews.
- Issues are ranked by the number of negative mentions, not by the share of all reviews. This way a complaint that appears a few times still shows up.
- Reviews are treated as data: they go inside tags, the system prompt tells the model to ignore instructions in them, and a guard step blocks clear injection attempts before any call to the model.
- Replies are drafts based on similar reviews. Nothing is published without a person approving it.

## Roadmap

- Cross-encoder reranking after RRF.
- LLM-as-judge evals for reply quality next to the deterministic metrics.
- Semantic cache for repeated questions.
- Streaming ingestion from a queue (see the companion `kafka-llm-pipeline` repo).
