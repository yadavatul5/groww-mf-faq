# Render / single-process production image for the facts-only MF FAQ.
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    FASTEMBED_CACHE_PATH=/app/.fastembed_cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY app ./app
COPY data/sources.yaml ./data/sources.yaml
COPY data/facts.parquet data/chunks.parquet data/corpus.meta.json ./data/
COPY data/chroma_db ./data/chroma_db

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir . \
    && mkdir -p "${FASTEMBED_CACHE_PATH}" \
    && python -c "from app.corpus.embed import FastEmbedEmbedder; FastEmbedEmbedder('BAAI/bge-small-en-v1.5')"

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
