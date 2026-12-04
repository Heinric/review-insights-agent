"""Typed contracts shared by the pipeline, the API and the LLM layer.

Every LLM call returns one of these models (structured outputs), so a bad
completion fails validation instead of leaking malformed data downstream.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class Sentiment(str, Enum):
    positive = "positive"
    neutral = "neutral"
    negative = "negative"


class Review(BaseModel):
    id: str
    tenant_id: str
    source: str = "manual"
    rating: int | None = Field(default=None, ge=1, le=5)
    text: str = Field(min_length=1, max_length=5000)


class ReviewAnalysis(BaseModel):
    """Map step output: one per review."""

    review_id: str
    sentiment: Sentiment
    topics: list[str] = Field(default_factory=list)
    praise: list[str] = Field(default_factory=list)
    complaints: list[str] = Field(default_factory=list)


class BatchSummary(BaseModel):
    """Map step output for a batch: a compact view of many reviews."""

    tenant_id: str
    review_count: int
    sentiment_counts: dict[Sentiment, int]
    topic_counts: dict[str, int]
    complaint_examples: dict[str, list[str]] = Field(default_factory=dict)


class TopicInsight(BaseModel):
    topic: str
    mentions: int
    negative_share: float = Field(ge=0, le=1)
    suggestion: str


class InsightReport(BaseModel):
    """Reduce step output: what a business owner reads."""

    tenant_id: str
    review_count: int
    sentiment_counts: dict[Sentiment, int]
    top_issues: list[TopicInsight]
    highlights: list[str]
    tokens_used: int = 0


class ReplyDraft(BaseModel):
    tenant_id: str
    review_id: str
    reply: str
    grounded_on: list[str] = Field(description="ids of similar reviews used as context")
    status: str = "pending_review"
