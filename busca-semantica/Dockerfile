FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface \
    PYTHONIOENCODING=utf-8 \
    ANONYMIZED_TELEMETRY=FALSE

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml /app/pyproject.toml
COPY comum /app/comum
COPY busca-semantica/requirements.txt /app/busca-semantica/requirements.txt

# Mesma roda de CPU do rag-vault. O Chroma persiste em disco e não precisa de GPU.
RUN pip install --upgrade pip setuptools wheel \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -e /app \
    && pip install -r /app/busca-semantica/requirements.txt

COPY busca-semantica /app/busca-semantica

WORKDIR /app/busca-semantica

EXPOSE 8002

CMD ["uvicorn", "busca_semantica.api:app", "--host", "0.0.0.0", "--port", "8002"]
