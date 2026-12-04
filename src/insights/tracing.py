"""OpenTelemetry tracing for each agent step, with token counts on the spans.

Spans go to the console when `OTEL_CONSOLE=1`; point an OTLP exporter at
Jaeger, Langfuse or another backend in production.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

_provider = TracerProvider()
if os.getenv("OTEL_CONSOLE") == "1":
    _provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
trace.set_tracer_provider(_provider)
tracer = trace.get_tracer("review-insights-agent")


@contextmanager
def step(name: str, tenant_id: str, llm: object | None = None) -> Iterator[trace.Span]:
    before = getattr(llm, "tokens_used", 0)
    with tracer.start_as_current_span(name) as span:
        span.set_attribute("tenant.id", tenant_id)
        yield span
        span.set_attribute("llm.tokens", getattr(llm, "tokens_used", 0) - before)
