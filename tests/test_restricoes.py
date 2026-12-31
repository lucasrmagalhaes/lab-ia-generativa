"""Trava as restrições do laboratório: sem travessão e sem SDK da OpenAI."""

import re
from pathlib import Path

PROIBIDO = "\u2014"
RAIZ = Path(__file__).resolve().parents[1]
IGNORAR = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache"}
EXTENSOES = {
    ".py",
    ".md",
    ".yml",
    ".yaml",
    ".txt",
    ".toml",
    ".csv",
    ".ipynb",
    ".example",
    ".json",
    ".gitignore",
    ".dockerignore",
}


def test_repositorio_sem_travessao():
    ofensores = []
    for caminho in RAIZ.rglob("*"):
        if not caminho.is_file():
            continue
        if any(parte in IGNORAR for parte in caminho.parts):
            continue
        if caminho.suffix.lower() not in EXTENSOES and caminho.name not in {".env.example", ".gitignore", ".dockerignore"}:
            continue
        try:
            texto = caminho.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if PROIBIDO in texto:
            ofensores.append(str(caminho.relative_to(RAIZ)))
    assert ofensores == []


TERMOS_PESSOAIS = (
    "github_pat_",
    "ghp_",
    "agente-secretaria-gemini",
)


def test_arvore_sem_ponteiro_pessoal():
    ofensores = []
    este_arquivo = Path(__file__).resolve()
    for caminho in RAIZ.rglob("*"):
        if not caminho.is_file():
            continue
        if caminho.resolve() == este_arquivo:
            continue
        if any(parte in IGNORAR for parte in caminho.parts):
            continue
        if caminho.suffix.lower() not in EXTENSOES and caminho.name not in {".env.example", ".gitignore", ".dockerignore"}:
            continue
        try:
            texto = caminho.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        baixado = texto.lower()
        for termo in TERMOS_PESSOAIS:
            if termo in baixado:
                ofensores.append(f"{caminho.relative_to(RAIZ)}:{termo}")
    assert ofensores == []


def test_nao_importa_openai():
    ofensores = []
    for caminho in RAIZ.rglob("*.py"):
        if any(parte in IGNORAR for parte in caminho.parts):
            continue
        texto = caminho.read_text(encoding="utf-8")
        if re.search(r"(?m)^\s*(import openai\b|from openai\b)", texto):
            ofensores.append(str(caminho.relative_to(RAIZ)))
    assert ofensores == []


def test_compose_declara_os_servicos():
    texto = (RAIZ / "docker-compose.yml").read_text(encoding="utf-8")
    for nome in ("qdrant", "rag-vault-api", "rag-vault-ui", "agente-web", "busca-semantica"):
        assert nome in texto
    assert "openai" not in texto.lower()


def test_compose_repassa_as_variaveis_do_env_de_exemplo():
    """Variável no .env que o Compose não usa engana: a pessoa muda e nada acontece."""

    exemplo = (RAIZ / ".env.example").read_text(encoding="utf-8")
    compose = (RAIZ / "docker-compose.yml").read_text(encoding="utf-8")
    faltam = [v for v in re.findall(r"(?m)^([A-Z_]+)=", exemplo) if "${" + v + ":-" not in compose]
    assert faltam == []
