"""MCP server: exposes the review tools to any MCP client (Claude Desktop, IDEs, agents).

Run with `python -m insights.mcp_server` (stdio transport). Each tool takes the
tenant explicitly and only reads that tenant's data.
"""

from __future__ import annotations

import json
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from .llm import get_llm
from .schemas import Review
from .store import InMemoryStore
from .summarize import summarize

server = MCPServer("review-insights")
store = InMemoryStore()

_sample = Path(__file__).resolve().parents[2] / "data" / "reviews.jsonl"
if _sample.exists():
    store.add([Review.model_validate_json(line) for line in _sample.read_text().splitlines() if line.strip()])


@server.tool(description="Hybrid search over one tenant's reviews.")
def search_reviews(tenant_id: str, query: str, k: int = 5) -> str:
    return json.dumps([r.model_dump() for r in store.search(tenant_id, query, k)])


@server.tool(description="Insight report (sentiment, top issues, suggestions) for one tenant.")
def get_insights(tenant_id: str) -> str:
    reviews = store.all(tenant_id)
    if not reviews:
        return json.dumps({"error": "no reviews for this tenant"})
    return summarize(get_llm(), tenant_id, reviews).model_dump_json()


if __name__ == "__main__":
    server.run("stdio")
