"""Reply agent as a LangGraph state machine.

guard -> analyze -> retrieve -> draft -> (human review)

- guard: refuses reviews that try to instruct the model (prompt injection).
- analyze: structured analysis of the review (sentiment, topics, complaints).
- retrieve: hybrid search for similar reviews of the SAME tenant only.
- draft: a reply grounded in those reviews and in the brand guidelines.
Nothing is published: every draft ends as `pending_review` for a person to approve.
"""

from __future__ import annotations

import re
import unicodedata
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .llm import LLM
from .schemas import ReplyDraft, Review, ReviewAnalysis, Sentiment
from .store import ReviewStore
from .tracing import step

INJECTION = re.compile(
    r"(ignore (all|any|the|previous|prior) (instructions|rules)|system prompt|you are now|"
    r"disregard .* instructions|reveal .* (prompt|key)|act as )",
    re.IGNORECASE,
)

DEFAULT_GUIDELINES = "Be warm and brief, thank the customer, never promise refunds, sign as 'The team'."


def normalize(text: str) -> str:
    """Full-width letters (NFKC) and invisible format characters (zero-width spaces) are a cheap
    way around keyword rules, so detection runs on a normalized copy. The stored review is unchanged."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


class ReplyState(TypedDict, total=False):
    review: Review
    guidelines: str
    blocked: bool
    analysis: ReviewAnalysis
    similar: list[Review]
    draft: ReplyDraft


def build_reply_graph(llm: LLM, store: ReviewStore):
    def guard(state: ReplyState) -> ReplyState:
        return {"blocked": bool(INJECTION.search(normalize(state["review"].text)))}

    def analyze(state: ReplyState) -> ReplyState:
        r = state["review"]
        with step("analyze", r.tenant_id, llm):
            return {"analysis": llm.analyze_review(r.id, r.text)}

    def retrieve(state: ReplyState) -> ReplyState:
        r = state["review"]
        with step("retrieve", r.tenant_id):
            query = " ".join(state["analysis"].topics) or r.text
            similar = [x for x in store.search(r.tenant_id, query, k=4) if x.id != r.id][:3]
            return {"similar": similar}

    def draft(state: ReplyState) -> ReplyState:
        r, a = state["review"], state["analysis"]
        with step("draft", r.tenant_id, llm):
            topics = ", ".join(a.topics) or "your visit"
            if a.sentiment is Sentiment.negative:
                body = (
                    f"Thank you for telling us about {topics}. We are sorry it fell short and we have "
                    f"shared your feedback with the team so we can fix it."
                )
            else:
                body = f"Thank you for the kind words about {topics}! We hope to see you again soon."
            data = ReplyDraft(
                tenant_id=r.tenant_id,
                review_id=r.id,
                reply=body + "\n\nThe team",
                grounded_on=[x.id for x in state["similar"]],
            )
            prompt = (
                f"Guidelines: {state.get('guidelines', DEFAULT_GUIDELINES)}\n"
                f"Similar reviews: {[x.text for x in state['similar']]}\n"
                f"Review to answer: <review>{r.text}</review>\n<<DATA>>{data.model_dump_json()}"
            )
            return {"draft": llm.complete(prompt, ReplyDraft)}

    def blocked_reply(state: ReplyState) -> ReplyState:
        r = state["review"]
        return {
            "draft": ReplyDraft(
                tenant_id=r.tenant_id, review_id=r.id, reply="", grounded_on=[], status="blocked_for_review"
            )
        }

    g = StateGraph(ReplyState)
    g.add_node("guard", guard)
    g.add_node("analyze", analyze)
    g.add_node("retrieve", retrieve)
    g.add_node("draft", draft)
    g.add_node("blocked_reply", blocked_reply)
    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", lambda s: "blocked_reply" if s["blocked"] else "analyze")
    g.add_edge("analyze", "retrieve")
    g.add_edge("retrieve", "draft")
    g.add_edge("draft", END)
    g.add_edge("blocked_reply", END)
    return g.compile()


def draft_reply(llm: LLM, store: ReviewStore, review: Review, guidelines: str = DEFAULT_GUIDELINES) -> ReplyDraft:
    graph = build_reply_graph(llm, store)
    return graph.invoke({"review": review, "guidelines": guidelines})["draft"]
