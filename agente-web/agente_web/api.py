"""Endpoint de pesquisa. POST /pesquisar com o tema em JSON."""

from __future__ import annotations

import logging
import os

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from comum import observabilidade as obs
from comum.provedor import ProvedorErro, criar_provedor

from agente_web.agente import PRAZO_PADRAO, AgenteErro, ValorInvalido, pesquisar_tema
from agente_web.busca import buscar_ddgs
from agente_web.seguranca import resolver_dns

logger = logging.getLogger("agente_web")


class PedidoPesquisa(BaseModel):
    tema: str = Field(min_length=3, max_length=500)
    max_passos: int = Field(default=4, ge=1, le=8)


def montar_pesquisa_padrao():
    provedor = criar_provedor()
    prazo = float(os.getenv("AGENTE_PRAZO_SEGUNDOS") or PRAZO_PADRAO)

    def pesquisar(tema: str, max_passos: int = 4) -> dict:
        return pesquisar_tema(
            tema, provedor, buscar_ddgs, max_passos=max_passos, prazo=prazo, resolver=resolver_dns
        )

    return pesquisar


def criar_aplicacao(pesquisar=None) -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    aplicacao = FastAPI(
        title="Agente web",
        description=(
            "Pesquisa um tema com LangChain e busca na web e devolve um resumo em português. "
            "Qualquer cliente HTTP pode chamar. O provedor sai das variáveis de ambiente."
        ),
        version="0.1.0",
    )
    aplicacao.state.pesquisar = pesquisar

    def obter():
        if aplicacao.state.pesquisar is None:
            aplicacao.state.pesquisar = montar_pesquisa_padrao()
        return aplicacao.state.pesquisar

    @aplicacao.get("/saude")
    def saude() -> dict:
        return {
            "status": "ok",
            "servico": "agente-web",
            "provedor": os.getenv("LLM_PROVEDOR", "gemini"),
        }

    @aplicacao.post("/pesquisar")
    def pesquisar_rota(pedido: PedidoPesquisa, response: Response) -> dict:
        try:
            with obs.trace("POST /pesquisar", "http") as raiz:
                if raiz.trace_id:
                    response.headers["X-Trace-Id"] = raiz.trace_id
                return obter()(pedido.tema, pedido.max_passos)
        except ValorInvalido as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ProvedorErro as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except AgenteErro as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    return aplicacao


app = criar_aplicacao()
