FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface \
    PYTHONIOENCODING=utf-8

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml /app/pyproject.toml
COPY comum /app/comum
COPY rag-vault/requirements.txt /app/rag-vault/requirements.txt

# Roda de CPU de propósito. O índice padrão do PyTorch em amd64 puxa
# bibliotecas de GPU, e estes serviços de índice rodam sem CUDA.
# O índice cpu publica linux/aarch64 e linux/x86_64.
RUN pip install --upgrade pip setuptools wheel \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -e /app \
    && pip install -r /app/rag-vault/requirements.txt

COPY rag-vault /app/rag-vault

WORKDIR /app/rag-vault

EXPOSE 8000

CMD ["uvicorn", "rag_vault.api:app", "--host", "0.0.0.0", "--port", "8000"]
