FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONIOENCODING=utf-8

WORKDIR /app

COPY pyproject.toml /app/pyproject.toml
COPY comum /app/comum
COPY agente-web/requirements.txt /app/agente-web/requirements.txt

RUN pip install --upgrade pip setuptools wheel \
    && pip install -e /app \
    && pip install -r /app/agente-web/requirements.txt

COPY agente-web /app/agente-web

WORKDIR /app/agente-web

EXPOSE 8001

CMD ["uvicorn", "agente_web.api:app", "--host", "0.0.0.0", "--port", "8001"]
