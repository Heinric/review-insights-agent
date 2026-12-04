FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
COPY evals ./evals
RUN pip install --no-cache-dir ".[anthropic]"
ENV PYTHONPATH=/app/src
EXPOSE 8000
CMD ["uvicorn", "insights.api:app", "--host", "0.0.0.0", "--port", "8000"]
