"""Endpoint de notas relacionadas. Não chama LLM."""

from __future__ import annotations

import logging

from fastapi import Body, FastAPI, HTTPException
from pydantic import BaseModel, Field

from comum.vault import VaultErro

from busca_semantica.indice import NotaAusente, ServicoBusca, ValorInvalido, montar_servico_padrao

logger = logging.getLogger("busca_semantica")


class PedidoIndexar(BaseModel):
    forcar: bool = False


class PedidoRelacionadas(BaseModel):
    caminho: str = Field(min_length=1, max_length=500)
    k: int = Field(default=5, ge=1, le=20)
    lambda_mmr: float = Field(default=0.5, ge=0, le=1)


def criar_aplicacao(servico: ServicoBusca | None = None) -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    aplicacao = FastAPI(
        title="Busca semântica do vault",
        description=(
            "Sugere notas relacionadas e wikilinks com Chroma e MMR. "
            "Não usa LLM e não gasta cota de API."
        ),
        version="0.1.0",
    )
    aplicacao.state.servico = servico

    def obter() -> ServicoBusca:
        if aplicacao.state.servico is None:
            aplicacao.state.servico = montar_servico_padrao()
        return aplicacao.state.servico

    @aplicacao.get("/saude")
    def saude() -> dict:
        return {"status": "ok", "servico": "busca-semantica", "llm": False}

    @aplicacao.post("/indexar")
    def indexar(pedido: PedidoIndexar | None = Body(default=None)) -> dict:
        forcar = bool(pedido.forcar) if pedido else False
        try:
            return obter().indexar(forcar=forcar)
        except VaultErro as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @aplicacao.post("/relacionadas")
    def relacionadas(pedido: PedidoRelacionadas) -> dict:
        try:
            return obter().relacionadas(pedido.caminho, k=pedido.k, lambda_mult=pedido.lambda_mmr)
        except NotaAusente as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValorInvalido as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return aplicacao


app = criar_aplicacao()
