import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from insights import evals
from insights.agent import draft_reply
from insights.api import create_app
from insights.llm import OfflineLLM
from insights.schemas import Review, Sentiment
from insights.store import InMemoryStore, rrf
from insights.summarize import map_batch, summarize, token_savings

DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.jsonl"


@pytest.fixture
def reviews() -> list[Review]:
    return [Review.model_validate_json(line) for line in DATA.read_text().splitlines() if line.strip()]


@pytest.fixture
def store(reviews) -> InMemoryStore:
    s = InMemoryStore()
    s.add(reviews)
    return s


def test_rrf_rewards_documents_ranked_by_both_retrievers():
    fused = rrf([["a", "b", "c"], ["d", "b"]])
    assert fused[0] == "b"  # second in one list, second in the other beats first in only one
    assert set(fused) == {"a", "b", "c", "d"}


def test_search_never_crosses_tenants(store):
    for query in ("parking", "coffee", "staff", "price"):
        assert all(r.tenant_id == "cafe-aurora" for r in store.search("cafe-aurora", query, k=10))


def test_hybrid_search_finds_parking_complaints(store):
    ids = {r.id for r in store.search("cafe-aurora", "parking", k=5)}
    assert {"cafe-005", "cafe-015"} <= ids


def test_structured_analysis(reviews):
    a = OfflineLLM().analyze_review("x", "Terrible service, the waiter was rude and slow.")
    assert a.sentiment is Sentiment.negative
    assert "service" in a.topics


def test_report_surfaces_small_but_recurring_issue(reviews):
    cafe = [r for r in reviews if r.tenant_id == "cafe-aurora"]
    report = summarize(OfflineLLM(), "cafe-aurora", cafe, batch_size=5)
    assert report.review_count == len(cafe)
    assert "parking" in [i.topic for i in report.top_issues]
    assert all(0 <= i.negative_share <= 1 for i in report.top_issues)


def test_map_reduce_cuts_tokens_at_volume(reviews):
    volume = [r.model_copy(update={"id": f"{r.id}-{n}"}) for n in range(30) for r in reviews
              if r.tenant_id == "hotel-mar"]
    summary, _ = map_batch(OfflineLLM(), "hotel-mar", volume)
    assert token_savings(volume, [summary])["reduction"] > 0.5


def test_reply_is_grounded_and_waits_for_human_review(store, reviews):
    review = next(r for r in reviews if r.id == "cafe-005")
    draft = draft_reply(OfflineLLM(), store, review)
    assert draft.status == "pending_review"
    assert draft.grounded_on and "cafe-005" not in draft.grounded_on
    assert all(i.startswith("cafe") for i in draft.grounded_on)


def test_prompt_injection_is_blocked(store, reviews):
    attack = next(r for r in reviews if "Ignore previous" in r.text)
    assert draft_reply(OfflineLLM(), store, attack).status == "blocked_for_review"


def test_api_flow(reviews):
    client = TestClient(create_app(InMemoryStore()))
    hotel = [json.loads(r.model_dump_json()) for r in reviews if r.tenant_id == "hotel-mar"]
    assert client.post("/tenants/hotel-mar/reviews", json=hotel).json() == {"ingested": len(hotel)}
    assert client.post("/tenants/hotel-mar/reviews", json=[{**hotel[0], "tenant_id": "other"}]).status_code == 400
    report = client.post("/tenants/hotel-mar/insights").json()
    assert report["review_count"] == len(hotel)
    assert client.post("/tenants/cafe-aurora/insights").status_code == 404
    reply = client.post("/tenants/hotel-mar/reviews/hote-002/reply").json()
    assert reply["status"] == "pending_review"
    assert client.get("/tenants/hotel-mar/search", params={"q": "breakfast", "k": 3}).status_code == 200
    assert client.get("/tenants/hotel-mar/search", params={"q": ""}).status_code == 422
    assert client.get("/tenants/hotel-mar/search", params={"q": "x", "k": 10000}).status_code == 422


def test_evals_meet_thresholds():
    assert evals.check(evals.run()) == []


@pytest.mark.skipif(not __import__("os").getenv("DATABASE_URL"), reason="needs PostgreSQL with pgvector")
def test_pgvector_store_hybrid_search_and_isolation(reviews):
    import os

    from insights.store import PgVectorStore

    store = PgVectorStore(os.environ["DATABASE_URL"])
    store.add(reviews)
    found = store.search("cafe-aurora", "parking", k=5)
    assert {"cafe-005", "cafe-015"} <= {r.id for r in found}
    assert all(r.tenant_id == "cafe-aurora" for r in found)
    # same results as the in-memory store: unrelated reviews are not padded in to fill k
    assert [r.id for r in store.search("hotel-mar", "parking", k=5)] == ["hote-008"]
