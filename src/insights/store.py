"""Review storage with tenant-isolated hybrid search.

Two backends share one interface:
- `InMemoryStore` for tests and local runs.
- `PgVectorStore` for PostgreSQL + pgvector (docker compose).

Search is hybrid: keyword (BM25) and vector (cosine) rankings are fused with
Reciprocal Rank Fusion. The tenant filter is a required argument, so a query
can never read another tenant's reviews by accident.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol

from .llm import HashingEmbedder
from .schemas import Review

RRF_K = 60
MIN_SIMILARITY = 0.0  # vector hits must share some signal with the query; zero-similarity rows are noise


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[str]:
    """Reciprocal Rank Fusion: score = sum(1 / (k + rank))."""
    scores: Counter[str] = Counter()
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return [doc_id for doc_id, _ in scores.most_common()]


class ReviewStore(Protocol):
    def add(self, reviews: list[Review]) -> None: ...
    def all(self, tenant_id: str) -> list[Review]: ...
    def get(self, tenant_id: str, review_id: str) -> Review | None: ...
    def search(self, tenant_id: str, query: str, k: int = 5) -> list[Review]: ...


class InMemoryStore:
    def __init__(self, embedder: HashingEmbedder | None = None) -> None:
        self.embedder = embedder or HashingEmbedder()
        self._rows: dict[str, list[tuple[Review, list[float]]]] = {}

    def add(self, reviews: list[Review]) -> None:
        for r in reviews:
            rows = self._rows.setdefault(r.tenant_id, [])
            rows[:] = [row for row in rows if row[0].id != r.id]
            rows.append((r, self.embedder.embed(r.text)))

    def all(self, tenant_id: str) -> list[Review]:
        return [r for r, _ in self._rows.get(tenant_id, [])]

    def get(self, tenant_id: str, review_id: str) -> Review | None:
        return next((r for r, _ in self._rows.get(tenant_id, []) if r.id == review_id), None)

    def _bm25(self, rows: list[tuple[Review, list[float]]], query: str, k1: float = 1.5, b: float = 0.75) -> list[str]:
        docs = [_tokens(r.text) for r, _ in rows]
        if not docs:
            return []
        avg = sum(map(len, docs)) / len(docs)
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        scores = []
        for (r, _), d in zip(rows, docs):
            tf = Counter(d)
            s = 0.0
            for t in set(_tokens(query)):
                if t not in tf:
                    continue
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg))
            if s > 0:
                scores.append((s, r.id))
        return [i for _, i in sorted(scores, reverse=True)]

    def _vector(self, rows: list[tuple[Review, list[float]]], query: str) -> list[str]:
        q = self.embedder.embed(query)
        scored = [(sum(a * b for a, b in zip(q, v)), r.id) for r, v in rows]
        return [i for s, i in sorted(scored, reverse=True) if s > MIN_SIMILARITY]

    def search(self, tenant_id: str, query: str, k: int = 5) -> list[Review]:
        rows = self._rows.get(tenant_id, [])
        by_id = {r.id: r for r, _ in rows}
        fused = rrf([self._bm25(rows, query), self._vector(rows, query)])
        return [by_id[i] for i in fused[:k]]


class PgVectorStore:
    """PostgreSQL + pgvector. Hybrid search in one SQL statement (vector + full-text, fused by RRF)."""

    SCHEMA = """
    CREATE EXTENSION IF NOT EXISTS vector;
    CREATE TABLE IF NOT EXISTS reviews (
        tenant_id text NOT NULL,
        id text NOT NULL,
        source text NOT NULL,
        rating int,
        text text NOT NULL,
        embedding vector({dim}) NOT NULL,
        tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
        PRIMARY KEY (tenant_id, id)
    );
    CREATE INDEX IF NOT EXISTS reviews_tsv_idx ON reviews USING gin (tsv);
    CREATE INDEX IF NOT EXISTS reviews_emb_idx ON reviews USING hnsw (embedding vector_cosine_ops);
    """

    HYBRID = """
    WITH vec AS (
        SELECT id, row_number() OVER (ORDER BY embedding <=> %(q)s::vector) AS rk
        FROM reviews WHERE tenant_id = %(t)s AND embedding <=> %(q)s::vector < %(max_dist)s
        ORDER BY embedding <=> %(q)s::vector LIMIT 50
    ), kw AS (
        SELECT id, row_number() OVER (ORDER BY ts_rank(tsv, plainto_tsquery('english', %(text)s)) DESC) AS rk
        FROM reviews WHERE tenant_id = %(t)s AND tsv @@ plainto_tsquery('english', %(text)s) ORDER BY rk LIMIT 50
    )
    SELECT r.id, r.source, r.rating, r.text
    FROM (SELECT id, sum(1.0 / (%(k)s + rk)) AS score FROM (SELECT * FROM vec UNION ALL SELECT * FROM kw) u GROUP BY id) f
    JOIN reviews r ON r.id = f.id AND r.tenant_id = %(t)s
    ORDER BY f.score DESC LIMIT %(limit)s
    """

    def __init__(self, dsn: str, embedder: HashingEmbedder | None = None) -> None:
        import psycopg
        from psycopg import sql

        self.embedder = embedder or HashingEmbedder()
        self.conn = psycopg.connect(dsn, autocommit=True)
        # DDL cannot take bind parameters; psycopg.sql renders the dimension as a literal, never as raw text.
        # nosemgrep: python.sqlalchemy.security.sqlalchemy-execute-raw-query -- psycopg.sql composition, not raw text
        self.conn.execute(sql.SQL(self.SCHEMA).format(dim=sql.Literal(int(self.embedder.dim))))

    def add(self, reviews: list[Review]) -> None:
        with self.conn.cursor() as cur:
            for r in reviews:
                cur.execute(
                    "INSERT INTO reviews (tenant_id, id, source, rating, text, embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s::vector) ON CONFLICT (tenant_id, id) DO UPDATE "
                    "SET source = EXCLUDED.source, text = EXCLUDED.text, rating = EXCLUDED.rating, "
                    "embedding = EXCLUDED.embedding",
                    (r.tenant_id, r.id, r.source, r.rating, r.text, str(self.embedder.embed(r.text))),
                )

    def all(self, tenant_id: str) -> list[Review]:
        rows = self.conn.execute(
            "SELECT id, source, rating, text FROM reviews WHERE tenant_id = %s ORDER BY id", (tenant_id,)
        ).fetchall()
        return [Review(id=i, tenant_id=tenant_id, source=s, rating=rt, text=t) for i, s, rt, t in rows]

    def get(self, tenant_id: str, review_id: str) -> Review | None:
        row = self.conn.execute(
            "SELECT id, source, rating, text FROM reviews WHERE tenant_id = %s AND id = %s", (tenant_id, review_id)
        ).fetchone()
        return Review(id=row[0], tenant_id=tenant_id, source=row[1], rating=row[2], text=row[3]) if row else None

    def search(self, tenant_id: str, query: str, k: int = 5) -> list[Review]:
        params = {
            "q": str(self.embedder.embed(query)),
            "t": tenant_id,
            "text": query,
            "k": RRF_K,
            "limit": k,
            "max_dist": 1 - MIN_SIMILARITY,
        }
        rows = self.conn.execute(self.HYBRID, params).fetchall()
        return [Review(id=i, tenant_id=tenant_id, source=s, rating=rt, text=t) for i, s, rt, t in rows]
