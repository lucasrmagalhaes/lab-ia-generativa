"""Busca na web pela biblioteca `ddgs`. A função de rede fica isolada para o teste injetar outra."""

from __future__ import annotations

from agente_web.seguranca import limpar_texto

MAX_RESULTADOS = 5
LIMITE_TITULO = 200
LIMITE_TRECHO = 1000


def formatar_resultados(resultados: list[dict]) -> str:
    if not resultados:
        return "Nenhum resultado na busca."
    blocos = []
    for indice, item in enumerate(resultados, start=1):
        titulo = item.get("titulo") or "sem título"
        url = item.get("url") or ""
        trecho = item.get("trecho") or ""
        blocos.append(f"{indice}. {titulo}\n{url}\n{trecho}".strip())
    return "\n\n".join(blocos)


def normalizar_item(item: dict) -> dict:
    return {
        "titulo": limpar_texto(item.get("titulo") or item.get("title"), LIMITE_TITULO) or "sem título",
        "url": str(item.get("url") or item.get("href") or "").strip(),
        "trecho": limpar_texto(item.get("trecho") or item.get("body"), LIMITE_TRECHO),
    }


def buscar_ddgs(consulta: str, max_resultados: int = MAX_RESULTADOS) -> list[dict]:
    """Consulta a web pela biblioteca gratuita `ddgs`, sem chave.

    A `ddgs` escolhe os buscadores sozinha (Wikipédia, DuckDuckGo, Yahoo e outros).
    A região `br-pt` pede resultados em português do Brasil.
    """

    consulta = (consulta or "").strip().strip('"').strip("'")[:200]
    if not consulta:
        return []
    ddgs_cls = _carregar_ddgs()
    with ddgs_cls() as cliente:
        bruto = cliente.text(consulta, max_results=max_resultados, region="br-pt")
    return [normalizar_item(item) for item in list(bruto or [])]


def _carregar_ddgs():
    try:
        from ddgs import DDGS

        return DDGS
    except ImportError:
        from duckduckgo_search import DDGS

        return DDGS
