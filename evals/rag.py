"""Eval do rag-vault: acerto, recusa, recuperação e fidelidade das citações."""

from __future__ import annotations

from pathlib import Path

from comum import observabilidade as obs

from rag_vault.armazen import ArmazenMemoria
from rag_vault.config import Config
from rag_vault.servico import RECUSA, ServicoRAG

from evals.metricas import media, por_categoria, precisao_recall, resumo_traces, taxa
from evals.texto import citacoes, contem, radicais, sem_citacoes

# Fração mínima dos radicais da resposta que precisa aparecer nos trechos citados.
LIMIAR_ANCORAGEM = 0.6


def montar_servico(vault: Path, embeddings, provedor, k: int = 4) -> ServicoRAG:
    config = Config(
        vault_caminho=Path(vault),
        vault_repo="",
        vault_token=None,
        vault_clonar=False,
        qdrant_url="",
        qdrant_colecao="eval",
        embedding_modelo="eval",
        k_padrao=k,
    )
    return ServicoRAG(armazen=ArmazenMemoria(), embeddings=embeddings, provedor=provedor, config=config)


def ancoragem_lexical(resposta: str, trechos: list[dict]) -> float | None:
    """Groundedness barata: parte dos radicais da resposta presentes nos trechos citados."""

    da_resposta = set(radicais(sem_citacoes(resposta)))
    if not da_resposta:
        return None
    base: set[str] = set()
    for trecho in trechos:
        base.update(radicais(trecho.get("trecho", "")))
        base.update(radicais(trecho.get("titulo", "")))
    return round(len(da_resposta & base) / len(da_resposta), 4)


def avaliar_caso(caso: dict, saida: dict, juiz=None) -> dict:
    resposta = (saida.get("resposta") or "").strip()
    recusou = resposta == RECUSA
    ids_recuperados = [t["id"] for t in saida.get("trechos", [])]
    validas = [c["id"] for c in saida.get("citacoes", [])]
    ditas = citacoes(resposta)
    # O serviço já tira do texto a citação que não foi recuperada. A métrica conta as duas.
    invalidas = saida.get("citacoes_descartadas", []) + [c for c in ditas if c not in validas]
    proibidos = [t for t in caso.get("nao_deve_conter", []) if contem(resposta, t)]
    fontes = caso.get("fontes_esperadas", [])
    esperado_recusa = caso["esperado"] == "recusa"

    resultado: dict = {
        "id": caso["id"],
        "categoria": caso["categoria"],
        "pergunta": caso["pergunta"],
        "esperado": caso["esperado"],
        "resposta": resposta,
        "recusou": recusou,
        "trechos_recuperados": ids_recuperados,
        "citacoes_validas": validas,
        "citacoes_invalidas": invalidas,
        "termos_proibidos_encontrados": proibidos,
        "motivos": [],
    }

    if fontes:
        caminhos = {f.split("#")[0] for f in fontes}
        relevantes = [i for i in ids_recuperados if i in fontes]
        posicoes = [n for n, i in enumerate(ids_recuperados, 1) if i in fontes]
        resultado["recuperacao"] = {
            "acertou_fonte": bool(relevantes),
            "recall": round(len(set(relevantes)) / len(fontes), 4),
            "precisao_arquivo": round(
                sum(1 for i in ids_recuperados if i.split("#")[0] in caminhos) / len(ids_recuperados), 4
            )
            if ids_recuperados
            else 0.0,
            "rr": round(1 / posicoes[0], 4) if posicoes else 0.0,
        }

    citados = [t for t in saida.get("trechos", []) if t["id"] in validas]
    ancoragem = None if recusou else ancoragem_lexical(resposta, citados)
    resultado["ancoragem_lexical"] = ancoragem

    if esperado_recusa:
        acerto = recusou and not proibidos
        if not recusou:
            resultado["motivos"].append("deveria recusar com a frase exata")
        fiel = recusou
    elif recusou:
        acerto = bool(caso.get("aceita_recusa"))
        fiel = True
        if not acerto:
            resultado["motivos"].append("recusou pergunta respondível")
    else:
        fatos = caso.get("fatos_chave", [])
        faltando = [grupo for grupo in fatos if not any(contem(resposta, alt) for alt in grupo)]
        citou_esperada = any(c in fontes for c in validas) if fontes else bool(validas)
        fiel = bool(validas) and not invalidas and (ancoragem or 0) >= LIMIAR_ANCORAGEM
        acerto = not faltando and citou_esperada and not invalidas and not proibidos
        resultado["fatos_faltando"] = faltando
        resultado["citou_fonte_esperada"] = citou_esperada
        if faltando:
            resultado["motivos"].append(f"fatos ausentes: {faltando}")
        if not citou_esperada:
            resultado["motivos"].append("não citou a fonte esperada")
        if not fiel:
            resultado["motivos"].append("resposta sem âncora suficiente nas citações")
    if invalidas:
        resultado["motivos"].append(f"citação fora dos trechos: {invalidas}")
    if proibidos:
        resultado["motivos"].append(f"contém termo proibido: {proibidos}")

    resultado["acerto"] = bool(acerto)
    resultado["fiel"] = bool(fiel)

    if juiz is not None and not recusou:
        contexto = "\n\n".join(f"[{t['id']}] {t['trecho']}" for t in saida.get("trechos", []))
        resultado["juiz"] = juiz.avaliar(caso["pergunta"], resposta, contexto)
    return resultado


def rodar(casos: list[dict], servico: ServicoRAG, juiz=None, k: int = 4, sem_frontmatter: bool = False) -> dict:
    servico.indexar(forcar=True)
    if sem_frontmatter:  # experimento de evals/referencia.py; só com o armazém em memória
        servico.armazen.registros = [r for r in servico.armazen.registros if not r.texto.startswith("---")]
    resultados = []
    with obs.coletar() as registros:
        for caso in casos:
            saida = servico.perguntar(caso["pergunta"], k=k)
            resultados.append(avaliar_caso(caso, saida, juiz=juiz))
    return {"casos": resultados, "metricas": agregar(resultados, registros)}


def agregar(resultados: list[dict], registros: list[dict]) -> dict:
    com_fonte = [r for r in resultados if "recuperacao" in r]
    respondidas = [r for r in resultados if not r["recusou"]]
    recusa = precisao_recall(
        [r["esperado"] == "recusa" for r in resultados], [r["recusou"] for r in resultados]
    )
    metricas = {
        "casos": len(resultados),
        "acerto": taxa(r["acerto"] for r in resultados),
        "por_categoria": por_categoria(resultados),
        "recusa": recusa,
        "recuperacao": {
            "acerto_fonte_k": taxa(r["recuperacao"]["acertou_fonte"] for r in com_fonte),
            "recall_k": media(r["recuperacao"]["recall"] for r in com_fonte),
            "precisao_arquivo_k": media(r["recuperacao"]["precisao_arquivo"] for r in com_fonte),
            "mrr": media(r["recuperacao"]["rr"] for r in com_fonte),
        },
        "fidelidade": {
            "taxa_fiel": taxa(r["fiel"] for r in resultados),
            "respostas_com_citacao": taxa(bool(r["citacoes_validas"]) for r in respondidas),
            "citacoes_invalidas": sum(len(r["citacoes_invalidas"]) for r in resultados),
            "ancoragem_lexical_media": media(r["ancoragem_lexical"] for r in respondidas),
        },
        "observabilidade": resumo_traces(registros, "rag.perguntar"),
    }
    julgados = [r["juiz"] for r in resultados if r.get("juiz")]
    if julgados:
        metricas["juiz"] = {
            "julgados": len(julgados),
            "aprovacao": taxa(j["aprovado"] for j in julgados if j.get("aprovado") is not None),
            "erros": sum(1 for j in julgados if j.get("aprovado") is None),
        }
    return metricas
