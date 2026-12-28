FROM python:3.15-slim
# Security updates for the Debian packages of the base image (OpenSSL, for example) that the
# upstream tag has not picked up yet. Grype fails the build on high or critical ones with a fix.
# The upgrade is deliberate, so Semgrep's avoid-apt-get-upgrade is suppressed on this line.
# nosemgrep: dockerfile.best-practice.avoid-apt-get-upgrade
RUN apt-get update \
 && apt-get upgrade -y --no-install-recommends \
 && apt-get clean \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
COPY evals ./evals
RUN pip install --no-cache-dir ".[anthropic]" \
 && useradd --system --uid 10001 --no-create-home app
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
CMD ["uvicorn", "insights.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-server-header"]
