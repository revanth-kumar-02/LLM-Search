FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN groupadd --system appuser && useradd --system --gid appuser appuser

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY main.py ./

RUN pip install --no-cache-dir . \
    && mkdir -p /srv/data/llm-search \
    && chown -R appuser:appuser /app /srv/data/llm-search

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=3)"

CMD ["python", "main.py", "--host", "0.0.0.0", "--port", "8000"]
