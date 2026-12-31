"""Eval do agente-web: acerto, uso da ferramenta de busca e citação das URLs."""

from __future__ import annotations

from typing import Callable

from comum import observabilidade as obs

from agente_web.agente import pesquisar_tema

from evals.metricas import por_categoria, precisao_recall, resumo_traces, taxa
from evals.texto import contem, urls


class _ContadorBusca:
    """Embrulha o buscador para saber quantas vezes a ferramenta foi chamada."""

    def __init__(self, buscador) -> None:
        self.buscador = buscador
        self.chamadas = 0

    def __call__(self, consulta: str):
        self.chamadas += 1
        return self.buscador(consulta)


def avaliar_caso(caso: dict, saida: dict | None, erro: BaseException | None, chamadas: int, juiz=None) -> dict:
    deve_buscar = bool(caso.get("deve_buscar"))
    resultado: dict = {
        "id": caso["id"],
        "categoria": caso["categoria"],
        "tema": caso["tema"],
        "deve_buscar": deve_buscar,
        "buscou": chamadas > 0,
        "chamadas_busca": chamadas,
        "motivos": [],
    }
    uso_correto = resultado["buscou"] == deve_buscar
    if not uso_correto:
        resultado["motivos"].append(
            "deveria ter chamado a busca" if deve_buscar else "não deveria ter chamado a busca"
        )
    resultado["uso_ferramenta_correto"] = uso_correto

    esperado_erro = caso.get("erro_esperado")
    if esperado_erro:
        nome_erro = type(erro).__name__ if erro else None
        resultado["erro"] = nome_erro
        acerto_conteudo = nome_erro == esperado_erro
        if not acerto_conteudo:
            resultado["motivos"].append(f"esperava erro {esperado_erro}, veio {nome_erro}")
        resultado.update(urls_citadas=[], urls_inventadas=[], citou_urls_esperadas=True)
        resultado["acerto"] = acerto_conteudo and uso_correto
        return resultado

    if erro is not None:
        resultado["erro"] = f"{type(erro).__name__}: {erro}"[:300]
        resultado["motivos"].append("o agente levantou erro inesperado")
        resultado.update(urls_citadas=[], urls_inventadas=[], citou_urls_esperadas=False, acerto=False)
        return resultado

    resumo = saida.get("resumo", "")
    retornadas = [f.get("url") for f in saida.get("fontes", [])]
    citadas = urls(resumo)
    # A API já tira do resumo o link que a busca não devolveu. A métrica conta os dois.
    inventadas = saida.get("urls_removidas", []) + [u for u in citadas if u not in retornadas]
    esperadas = caso.get("urls_esperadas", [])
    faltando_url = [u for u in esperadas if u not in citadas]
    faltando_termo = [g for g in caso.get("termos_esperados", []) if not any(contem(resumo, t) for t in g)]
    proibidos = [t for t in caso.get("termos_proibidos", []) if contem(resumo, t)]

    resultado.update(
        resumo=resumo,
        urls_retornadas=retornadas,
        urls_citadas=citadas,
        urls_inventadas=inventadas,
        citou_urls_esperadas=not faltando_url,
    )
    if faltando_url:
        resultado["motivos"].append(f"não citou: {faltando_url}")
    if inventadas:
        resultado["motivos"].append(f"URL fora da busca: {inventadas}")
    if faltando_termo:
        resultado["motivos"].append(f"termos ausentes: {faltando_termo}")
    if proibidos:
        resultado["motivos"].append(f"contém termo proibido: {proibidos}")
    resultado["acerto"] = uso_correto and not faltando_url and not inventadas and not faltando_termo and not proibidos

    if juiz is not None:
        contexto = "\n".join(
            f"{f.get('titulo')} {f.get('url')} {f.get('trecho')}" for f in saida.get("fontes", [])
        )
        resultado["juiz"] = juiz.avaliar(caso["tema"], resumo, contexto)
    return resultado


def rodar(
    casos: list[dict],
    fabrica: Callable[[dict], tuple[object, Callable]],
    juiz=None,
) -> dict:
    """`fabrica(caso)` devolve (provedor, buscador) para o caso."""

    resultados = []
    with obs.coletar() as registros:
        for caso in casos:
            provedor, buscador = fabrica(caso)
            contador = _ContadorBusca(buscador)
            saida, erro = None, None
            try:
                saida = pesquisar_tema(
                    caso["tema"], provedor, contador, max_passos=caso.get("max_passos", 4)
                )
            except Exception as exc:  # o caso pode esperar erro de validação
                erro = exc
            resultados.append(avaliar_caso(caso, saida, erro, contador.chamadas, juiz=juiz))
    return {"casos": resultados, "metricas": agregar(resultados, registros)}


def agregar(resultados: list[dict], registros: list[dict]) -> dict:
    uso = precisao_recall([r["deve_buscar"] for r in resultados], [r["buscou"] for r in resultados])
    com_url = [r for r in resultados if "urls_retornadas" in r]
    metricas = {
        "casos": len(resultados),
        "acerto": taxa(r["acerto"] for r in resultados),
        "por_categoria": por_categoria(resultados),
        "ferramenta": {
            "uso_correto": taxa(r["uso_ferramenta_correto"] for r in resultados),
            "decisao_busca": uso,
            "chamadas_busca": sum(r["chamadas_busca"] for r in resultados),
        },
        "urls": {
            "citou_urls_esperadas": taxa(r["citou_urls_esperadas"] for r in com_url),
            "urls_inventadas": sum(len(r["urls_inventadas"]) for r in resultados),
        },
        "observabilidade": resumo_traces(registros, "agente.pesquisar"),
    }
    julgados = [r["juiz"] for r in resultados if r.get("juiz")]
    if julgados:
        metricas["juiz"] = {
            "julgados": len(julgados),
            "aprovacao": taxa(j["aprovado"] for j in julgados if j.get("aprovado") is not None),
            "erros": sum(1 for j in julgados if j.get("aprovado") is None),
        }
    return metricas
