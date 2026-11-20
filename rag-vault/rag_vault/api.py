"""API HTTP do corpus. A interface Streamlit e qualquer cliente HTTP falam com estes caminhos."""

from __future__ import annotations

import logging
import os

from fastapi import Body, FastAPI, HTTPException
from pydantic import BaseModel, Field

from comum.embeddings import criar_embeddings
from comum.provedor import ProvedorErro, criar_provedor
from comum.vault import VaultErro

from rag_vault.armazen import ArmazenErro, ArmazenQdrant
from rag_vault.config import carregar_config
from rag_vault.servico import ServicoRAG, ValorInvalido

logger = logging.getLogger("rag_vault")


class PedidoIndexar(BaseModel):
    forcar: bool = False


class PedidoPergunta(BaseModel):
    pergunta: str = Field(min_length=2, max_length=2000)
    k: int = Field(default=4, ge=1, le=10)


def montar_servico_padrao() -> ServicoRAG:
    config = carregar_config()
    return ServicoRAG(
        armazen=ArmazenQdrant(config.qdrant_url, config.qdrant_colecao),
        embeddings=criar_embeddings(),
        provedor=criar_provedor(),
        config=config,
    )


def criar_aplicacao(servico: ServicoRAG | None = None) -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    aplicacao = FastAPI(
        title="Pergunte ao meu vault",
        description=(
            "Indexa notas Markdown e responde com citação do arquivo. "
            "Se a resposta não estiver no corpus, a API recusa em vez de inventar."
        ),
        version="0.1.0",
    )
    aplicacao.state.servico = servico

    def obter() -> ServicoRAG:
        if aplicacao.state.servico is None:
            aplicacao.state.servico = montar_servico_padrao()
        return aplicacao.state.servico

    @aplicacao.get("/saude")
    def saude() -> dict:
        return {
            "status": "ok",
            "servico": "rag-vault",
            "provedor": os.getenv("LLM_PROVEDOR", "gemini"),
        }

    @aplicacao.post("/indexar")
    def indexar(pedido: PedidoIndexar | None = Body(default=None)) -> dict:
        forcar = bool(pedido.forcar) if pedido else False
        try:
            return obter().indexar(forcar=forcar)
        except VaultErro as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ArmazenErro as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ProvedorErro as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @aplicacao.post("/perguntar")
    def perguntar(pedido: PedidoPergunta) -> dict:
        try:
            return obter().perguntar(pedido.pergunta, k=pedido.k)
        except ValorInvalido as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except VaultErro as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ArmazenErro as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ProvedorErro as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return aplicacao


app = criar_aplicacao()
