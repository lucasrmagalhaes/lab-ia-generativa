"""Busca DuckDuckGo. A função de rede fica isolada para o teste injetar outra."""

from __future__ import annotations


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
        "titulo": item.get("titulo") or item.get("title") or "sem título",
        "url": item.get("url") or item.get("href") or "",
        "trecho": item.get("trecho") or item.get("body") or "",
    }


def buscar_duckduckgo(consulta: str, max_resultados: int = 5) -> list[dict]:
    """Consulta o DuckDuckGo pela biblioteca gratuita `ddgs`.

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
