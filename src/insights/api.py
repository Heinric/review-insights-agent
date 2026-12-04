"""HTTP API (FastAPI).

Every route is scoped by tenant in the path. The store never accepts a query
without a tenant, so one customer's data cannot leak into another's report.
"""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException, Query

from .agent import draft_reply
from .llm import get_llm
from .schemas import InsightReport, ReplyDraft, Review
from .store import InMemoryStore, PgVectorStore, ReviewStore
from .summarize import summarize


def make_store() -> ReviewStore:
    dsn = os.getenv("DATABASE_URL")
    return PgVectorStore(dsn) if dsn else InMemoryStore()


def create_app(store: ReviewStore | None = None) -> FastAPI:
    app = FastAPI(title="Review Insights Agent", version="0.1.0")
    app.state.store = store or make_store()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/tenants/{tenant_id}/reviews")
    def ingest(tenant_id: str, reviews: list[Review]) -> dict[str, int]:
        if any(r.tenant_id != tenant_id for r in reviews):
            raise HTTPException(400, "every review must belong to the tenant in the path")
        app.state.store.add(reviews)
        return {"ingested": len(reviews)}

    @app.post("/tenants/{tenant_id}/insights", response_model=InsightReport)
    def insights(tenant_id: str) -> InsightReport:
        reviews = app.state.store.all(tenant_id)
        if not reviews:
            raise HTTPException(404, "no reviews for this tenant")
        return summarize(get_llm(), tenant_id, reviews)

    @app.post("/tenants/{tenant_id}/reviews/{review_id}/reply", response_model=ReplyDraft)
    def reply(tenant_id: str, review_id: str) -> ReplyDraft:
        review = next((r for r in app.state.store.all(tenant_id) if r.id == review_id), None)
        if review is None:
            raise HTTPException(404, "review not found for this tenant")
        return draft_reply(get_llm(), app.state.store, review)

    @app.get("/tenants/{tenant_id}/search")
    def search(tenant_id: str, q: str = Query(min_length=1, max_length=500),
               k: int = Query(5, ge=1, le=50)) -> list[Review]:
        return app.state.store.search(tenant_id, q, k)

    return app


app = create_app()
