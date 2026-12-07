"""Map-reduce summarization: the main lever on LLM cost.

Sending every raw review to the model makes token cost grow linearly with
volume. Instead:

1. map: analyze reviews and compress each batch into a `BatchSummary`
   (counts per sentiment and topic, plus a few complaint examples);
2. reduce: merge batch summaries and ask for the final `InsightReport`
   using only the compact summaries.

`token_savings` compares what the reduce prompt costs against sending the raw
reviews, so the trade-off is measured, not guessed.
"""

from __future__ import annotations

import json
from collections import Counter

from .llm import LLM, estimate_tokens
from .schemas import BatchSummary, InsightReport, Review, ReviewAnalysis, Sentiment, TopicInsight

SUGGESTIONS = {
    "parking": "Partner with a nearby garage or show parking directions on the booking page.",
    "service": "Review staffing at peak hours and run a short customer-service refresher.",
    "price": "Make the value clearer (combos, portion sizes) or revisit pricing on the top complaints.",
    "food": "Check consistency of the dishes most mentioned in complaints.",
    "cleanliness": "Add a cleaning checklist for bathrooms and common areas during busy hours.",
    "wait_time": "Measure wait time at peak hours and add capacity where the queue forms.",
    "wifi": "Upgrade the network or publish the Wi-Fi details clearly.",
    "location": "Improve signage and the directions shared with customers.",
}


def map_batch(llm: LLM, tenant_id: str, reviews: list[Review]) -> tuple[BatchSummary, list[ReviewAnalysis]]:
    analyses = [llm.analyze_review(r.id, r.text) for r in reviews]
    sentiments = Counter(a.sentiment for a in analyses)
    topics = Counter(t for a in analyses for t in a.topics)
    examples: dict[str, list[str]] = {}
    for a in analyses:
        if a.sentiment is Sentiment.negative:
            for t in a.topics:
                examples.setdefault(t, [])
                if len(examples[t]) < 2 and a.complaints:
                    examples[t].append(a.complaints[0][:160])
    summary = BatchSummary(
        tenant_id=tenant_id,
        review_count=len(reviews),
        sentiment_counts={s: sentiments.get(s, 0) for s in Sentiment},
        topic_counts=dict(topics),
        complaint_examples=examples,
    )
    return summary, analyses


def reduce_summaries(
    llm: LLM, tenant_id: str, summaries: list[BatchSummary], analyses: list[ReviewAnalysis], top_n: int = 3
) -> InsightReport:
    total = sum(s.review_count for s in summaries)
    sentiments = Counter()
    topics: Counter[str] = Counter()
    for s in summaries:
        sentiments.update(s.sentiment_counts)
        topics.update(s.topic_counts)
    negative_by_topic = Counter(t for a in analyses if a.sentiment is Sentiment.negative for t in a.topics)

    # Rank by negative mentions: a small but recurring complaint still surfaces.
    ranked = sorted(topics, key=lambda t: (negative_by_topic[t], topics[t]), reverse=True)
    issues = [
        TopicInsight(
            topic=t,
            mentions=topics[t],
            negative_share=round(negative_by_topic[t] / topics[t], 2),
            suggestion=SUGGESTIONS.get(t, "Investigate the complaints on this topic."),
        )
        for t in ranked
        if negative_by_topic[t] > 0
    ][:top_n]
    highlights = [p for a in analyses if a.sentiment is Sentiment.positive for p in a.praise][:3]
    draft = InsightReport(
        tenant_id=tenant_id,
        review_count=total,
        sentiment_counts={s: sentiments.get(s, 0) for s in Sentiment},
        top_issues=issues,
        highlights=highlights,
    )

    # The reduce prompt carries only the compact summaries, never the raw reviews.
    prompt = (
        "Write the insight report for the business owner from these batch summaries.\n<<DATA>>"
        + draft.model_dump_json()
    )
    report = llm.complete(prompt, InsightReport)
    report.tokens_used = getattr(llm, "tokens_used", 0)
    return report


def summarize(llm: LLM, tenant_id: str, reviews: list[Review], batch_size: int = 20) -> InsightReport:
    summaries, analyses = [], []
    for i in range(0, len(reviews), batch_size):
        s, a = map_batch(llm, tenant_id, reviews[i : i + batch_size])
        summaries.append(s)
        analyses.extend(a)
    return reduce_summaries(llm, tenant_id, summaries, analyses)


def token_savings(reviews: list[Review], summaries: list[BatchSummary]) -> dict[str, float]:
    """Tokens the final (largest) prompt would cost with raw reviews vs. with batch summaries."""
    raw = sum(estimate_tokens(r.text) for r in reviews)
    compact = sum(estimate_tokens(json.dumps(s.model_dump(mode="json"))) for s in summaries)
    return {"raw_tokens": raw, "summary_tokens": compact, "reduction": round(1 - compact / raw, 3) if raw else 0.0}
