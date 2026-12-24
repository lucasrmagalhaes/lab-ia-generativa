"""Agente ReAct do LangChain com uma ferramenta de busca.

As palavras Action, Action Input, Observation e Final Answer ficam em inglês
porque o interpretador do LangChain procura esses marcadores. O resumo pedido
ao modelo, e o texto que a API devolve, são em português.
"""

from __future__ import annotations

from typing import Any, Optional

from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.llms import LLM
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import Tool
from pydantic import ConfigDict

from comum import observabilidade as obs

from agente_web.busca import formatar_resultados, normalizar_item

MODELO_PROMPT = """Responda em português do Brasil. Você pesquisa um tema na web e escreve um resumo curto com as fontes.
Você tem acesso às seguintes ferramentas:

{tools}

Use exatamente este formato:

Question: a pergunta recebida
Thought: o que você vai fazer
Action: a ação, que deve ser uma de [{tool_names}]
Action Input: a consulta para a ferramenta
Observation: o resultado da ferramenta
Thought: já tenho material suficiente
Final Answer: o resumo em português, citando as URLs usadas

Regras:
- Chame a ferramenta de busca antes do resumo.
- Não invente URLs. Use apenas as URLs recebidas em Observation.
- Se a busca vier vazia, diga que não encontrou fontes.
- O resumo final fica depois de Final Answer.

Begin!

Question: {input}
Thought:{agent_scratchpad}"""


class ValorInvalido(ValueError):
    """Tema curto demais ou pedido impossível."""


class AgenteErro(RuntimeError):
    """O ciclo do agente não chegou a um resumo."""


class LLMAdaptado(LLM):
    """Encaixa o provedor gratuito no contrato de LLM do LangChain."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    provedor: Any

    @property
    def _llm_type(self) -> str:
        return "provedor-gratuito"

    def _call(
        self,
        prompt: str,
        stop: Optional[list[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        with obs.span("agente.passo_llm", "geracao", provedor=getattr(self.provedor, "nome", None)):
            texto = self.provedor.gerar(prompt)
        return _aplicar_paradas(texto, stop)


class ColetorBusca:
    """Guarda as fontes que a ferramenta devolveu, para a resposta da API."""

    def __init__(self, buscador) -> None:
        self.buscador = buscador
        self.fontes: list[dict] = []
        self.chamadas = 0

    def __call__(self, consulta: str) -> str:
        consulta = (consulta or "").strip().strip('"').strip("'")
        self.chamadas += 1
        with obs.span("ferramenta.buscar_web", "ferramenta", consulta=obs.resumo_texto(consulta)) as span:
            try:
                resultados = self.buscador(consulta) or []
            except Exception as exc:
                span.falhar(exc)
                return f"A busca falhou: {exc}"
            normalizados = [normalizar_item(item) for item in resultados]
            # A URL pode carregar a consulta: hash, salvo com OBS_CONTEUDO=1.
            span.definir(
                n_resultados=len(normalizados),
                urls=obs.identificadores([item["url"] for item in normalizados]),
            )
            self.fontes.extend(normalizados)
            return formatar_resultados(normalizados)


def pesquisar_tema(tema: str, provedor, buscador, max_passos: int = 4) -> dict:
    with obs.trace("agente.pesquisar", "requisicao", servico="agente-web", max_passos=max_passos) as raiz:
        raiz.definir(entrada=obs.resumo_texto(tema))
        saida = _pesquisar(tema, provedor, buscador, max_passos, raiz)
        raiz.definir(n_fontes=len(saida["fontes"]), saida=obs.resumo_texto(saida["resumo"]))
        return saida


def _pesquisar(tema: str, provedor, buscador, max_passos: int, raiz) -> dict:
    tema = (tema or "").strip()
    if len(tema) < 3:
        raise ValorInvalido("Descreva o tema com pelo menos 3 caracteres.")
    if max_passos < 1 or max_passos > 8:
        raise ValorInvalido("max_passos precisa estar entre 1 e 8.")
    coletor = ColetorBusca(buscador)
    ferramenta = Tool(
        name="buscar_web",
        func=coletor,
        description=(
            "Busca páginas na web pública com o DuckDuckGo. "
            "A entrada é uma consulta curta em português. "
            "A saída traz título, URL e um trecho de cada resultado."
        ),
    )
    prompt = PromptTemplate.from_template(MODELO_PROMPT)
    agente = create_react_agent(LLMAdaptado(provedor=provedor), [ferramenta], prompt)
    executor = AgentExecutor(
        agent=agente,
        tools=[ferramenta],
        max_iterations=max_passos,
        handle_parsing_errors="Formato inválido. Use Action: buscar_web ou Final Answer: o resumo.",
        return_intermediate_steps=False,
        verbose=False,
    )
    try:
        saida = executor.invoke({"input": tema})
    except Exception as exc:
        raise AgenteErro(f"O agente não concluiu a pesquisa. Detalhe: {exc}") from exc
    finally:
        raiz.definir(chamadas_busca=coletor.chamadas)
    resumo = (saida.get("output") or "").strip()
    if "Agent stopped" in resumo or "iteration limit" in resumo.lower():
        raiz.definir(parou_no_limite=True)
        resumo = (
            "A pesquisa parou antes de concluir. "
            "Tente um tema mais específico ou aumente max_passos."
        )
    if not resumo:
        resumo = "A pesquisa não produziu um resumo."
    return {"tema": tema, "resumo": resumo, "fontes": coletor.fontes}


def _aplicar_paradas(texto: str, stop: list[str] | None) -> str:
    if not stop:
        return texto
    corte = len(texto)
    for marca in stop:
        if marca and marca in texto:
            corte = min(corte, texto.find(marca))
    return texto[:corte]
