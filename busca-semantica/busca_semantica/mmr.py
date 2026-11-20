"""Maximal Marginal Relevance.

Equilibra o que parece com a nota de origem e o que ainda não foi escolhido.
Com lambda 1 a ordem é a da similaridade pura. Com lambda menor, uma nota
quase duplicada perde espaço para outra que cobre um assunto diferente.
"""

from __future__ import annotations

from comum.embeddings import similaridade_cosseno


def selecionar_mmr(consulta: list[float], candidatos: list, k: int, lambda_mult: float = 0.5) -> list:
    """`candidatos` são objetos com atributo `vetor`. A ordem de saída é a do MMR."""

    if k <= 0 or not candidatos:
        return []
    if not 0 <= lambda_mult <= 1:
        raise ValueError("lambda_mult precisa estar entre 0 e 1.")
    restantes = list(candidatos)
    escolhidos: list = []
    while restantes and len(escolhidos) < k:
        melhor = None
        melhor_nota = None
        for item in restantes:
            proximidade = similaridade_cosseno(consulta, item.vetor)
            if not escolhidos:
                redundancia = 0.0
            else:
                redundancia = max(
                    similaridade_cosseno(item.vetor, escolhido.vetor) for escolhido in escolhidos
                )
            nota = lambda_mult * proximidade - (1 - lambda_mult) * redundancia
            if melhor_nota is None or nota > melhor_nota:
                melhor = item
                melhor_nota = nota
        escolhidos.append(melhor)
        restantes.remove(melhor)
    return escolhidos
