"""Agregações comuns: taxa, precisão e recall, percentis e divisão por categoria."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from comum.observabilidade import PRECOS_USD_MTOK

MODELO_REFERENCIA = "gemini-3.5-flash-lite"


def taxa(valores: Iterable[bool]) -> float | None:
    lista = [bool(v) for v in valores if v is not None]
    if not lista:
        return None
    return round(sum(lista) / len(lista), 4)


def media(valores: Iterable[float | None]) -> float | None:
    lista = [float(v) for v in valores if v is not None]
    if not lista:
        return None
    return round(sum(lista) / len(lista), 4)


def precisao_recall(esperados: list[bool], previstos: list[bool]) -> dict:
    """Classe positiva = True. Precisão penaliza falso positivo; recall, falso negativo."""

    vp = sum(1 for e, p in zip(esperados, previstos) if e and p)
    fp = sum(1 for e, p in zip(esperados, previstos) if not e and p)
    fn = sum(1 for e, p in zip(esperados, previstos) if e and not p)
    vn = sum(1 for e, p in zip(esperados, previstos) if not e and not p)
    precisao = vp / (vp + fp) if vp + fp else None
    recall = vp / (vp + fn) if vp + fn else None
    f1 = None
    if precisao is not None and recall is not None and precisao + recall:
        f1 = 2 * precisao * recall / (precisao + recall)
    arredondar = lambda v: None if v is None else round(v, 4)  # noqa: E731
    return {
        "vp": vp,
        "fp": fp,
        "fn": fn,
        "vn": vn,
        "precisao": arredondar(precisao),
        "recall": arredondar(recall),
        "f1": arredondar(f1),
    }


def percentil(valores: list[float], p: float) -> float | None:
    if not valores:
        return None
    ordenados = sorted(valores)
    posicao = (len(ordenados) - 1) * p
    baixo = int(posicao)
    alto = min(baixo + 1, len(ordenados) - 1)
    fracao = posicao - baixo
    return round(ordenados[baixo] + (ordenados[alto] - ordenados[baixo]) * fracao, 3)


def por_categoria(resultados: list[dict]) -> dict:
    grupos: dict[str, list[dict]] = defaultdict(list)
    for resultado in resultados:
        grupos[resultado["categoria"]].append(resultado)
    return {
        categoria: {
            "casos": len(itens),
            "acertos": sum(1 for i in itens if i["acerto"]),
            "acerto": taxa(i["acerto"] for i in itens),
        }
        for categoria, itens in sorted(grupos.items())
    }


def resumo_traces(registros: list[dict], nome_raiz: str) -> dict:
    """Latência, tokens e custo a partir dos spans raiz coletados no eval."""

    raizes = [r for r in registros if r.get("evento") == "span" and r.get("nome") == nome_raiz]
    latencias = [r["duracao_ms"] for r in raizes]
    totais = [r.get("totais") or {} for r in raizes]
    entrada = sum(t.get("tokens_entrada", 0) for t in totais)
    saida = sum(t.get("tokens_saida", 0) for t in totais)
    estimados = any(
        r.get("atributos", {}).get("tokens_estimados")
        for r in registros
        if r.get("nome") == "llm.gerar"
    )
    return {
        "traces": len(raizes),
        "latencia_ms_p50": percentil(latencias, 0.5),
        "latencia_ms_p95": percentil(latencias, 0.95),
        "chamadas_llm": sum(t.get("chamadas_llm", 0) for t in totais),
        "tokens_entrada": entrada,
        "tokens_saida": saida,
        "tokens_estimados": estimados,
        "custo_usd": round(sum(t.get("custo_usd", 0.0) for t in totais), 6),
        # O que a mesma contagem de tokens custaria no nível pago do modelo padrão.
        "custo_referencia_usd": round(
            (entrada * PRECOS_USD_MTOK[MODELO_REFERENCIA][0] + saida * PRECOS_USD_MTOK[MODELO_REFERENCIA][1])
            / 1_000_000,
            6,
        ),
        "modelo_referencia": MODELO_REFERENCIA,
        "spans_com_erro": sum(1 for r in registros if r.get("status") == "erro"),
    }
