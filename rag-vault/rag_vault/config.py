"""Configuração lida do ambiente. Nada de segredo fica no código."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _flag(nome: str, padrao: bool = False) -> bool:
    valor = os.getenv(nome)
    if valor is None:
        return padrao
    return valor.strip().lower() in {"1", "true", "sim", "yes", "on"}


@dataclass(frozen=True)
class Config:
    vault_caminho: Path
    vault_repo: str
    vault_token: str | None
    vault_clonar: bool
    qdrant_url: str
    qdrant_colecao: str
    embedding_modelo: str
    tamanho_trecho: int = 800
    sobreposicao: int = 120
    k_padrao: int = 4


def carregar_config() -> Config:
    token = (os.getenv("VAULT_TOKEN") or "").strip() or None
    return Config(
        vault_caminho=Path(os.getenv("VAULT_CAMINHO", "dados/vault")),
        vault_repo=os.getenv("VAULT_REPO", ""),
        vault_token=token,
        vault_clonar=_flag("VAULT_CLONAR", False),
        qdrant_url=os.getenv("QDRANT_URL", "http://127.0.0.1:6333"),
        qdrant_colecao=os.getenv("QDRANT_COLECAO", "notas_exemplo"),
        embedding_modelo=os.getenv(
            "EMBEDDING_MODELO",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        ),
        tamanho_trecho=int(os.getenv("RAG_TAMANHO_TRECHO", "800")),
        sobreposicao=int(os.getenv("RAG_SOBREPOSICAO", "120")),
        k_padrao=int(os.getenv("RAG_K", "4")),
    )
