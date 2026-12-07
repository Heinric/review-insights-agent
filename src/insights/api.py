"""HTTP API (FastAPI).

Every route is scoped by tenant in the path and needs that tenant's API key
(`X-API-Key`). The store never accepts a query without a tenant, so one
customer's data cannot leak into another's report.
"""

import os
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Query

from .agent import draft_reply
from .auth import TenantKeys
from .llm import get_llm
from .schemas import InsightReport, ReplyDraft, Review
from .store import InMemoryStore, PgVectorStore, ReviewStore
from .summarize import summarize


def make_store() -> ReviewStore:
    dsn = os.getenv("DATABASE_URL")
    return PgVectorStore(dsn) if dsn else InMemoryStore()


MAX_BATCH = 1000


def create_app(store: ReviewStore | None = None, keys: TenantKeys | None = None) -> FastAPI:
    app = FastAPI(title="Review Insights Agent", version="0.2.0")
    app.state.store = store or make_store()
    tenant_keys = keys or TenantKeys.from_env()

    def tenant(tenant_id: str, x_api_key: Annotated[str | None, Header()] = None) -> str:
        if not tenant_keys.allows(tenant_id, x_api_key):
            # Same answer for a wrong key and for another tenant's key, so tenants cannot be probed.
            raise HTTPException(401, "invalid API key for this tenant", headers={"WWW-Authenticate": "ApiKey"})
        return tenant_id

    Tenant = Annotated[str, Depends(tenant)]

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/tenants/{tenant_id}/reviews")
    def ingest(tenant_id: Tenant, reviews: list[Review]) -> dict[str, int]:
        if len(reviews) > MAX_BATCH:
            raise HTTPException(413, f"send at most {MAX_BATCH} reviews per request")
        if any(r.tenant_id != tenant_id for r in reviews):
            raise HTTPException(400, "every review must belong to the tenant in the path")
        app.state.store.add(reviews)
        return {"ingested": len(reviews)}

    @app.post("/tenants/{tenant_id}/insights", response_model=InsightReport)
    def insights(tenant_id: Tenant) -> InsightReport:
        reviews = app.state.store.all(tenant_id)
        if not reviews:
            raise HTTPException(404, "no reviews for this tenant")
        return summarize(get_llm(), tenant_id, reviews)

    @app.post("/tenants/{tenant_id}/reviews/{review_id}/reply", response_model=ReplyDraft)
    def reply(tenant_id: Tenant, review_id: str) -> ReplyDraft:
        review = app.state.store.get(tenant_id, review_id)
        if review is None:
            raise HTTPException(404, "review not found for this tenant")
        return draft_reply(get_llm(), app.state.store, review)

    @app.get("/tenants/{tenant_id}/search")
    def search(tenant_id: Tenant, q: str = Query(min_length=1, max_length=500),
               k: int = Query(5, ge=1, le=50)) -> list[Review]:
        return app.state.store.search(tenant_id, q, k)

    return app


app = create_app()
