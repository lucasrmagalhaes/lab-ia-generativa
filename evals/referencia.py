"""Origem dos números publicados nos READMEs.

    python -m evals.referencia            # refaz e compara com o arquivo guardado
    python -m evals.referencia --gravar   # atualiza evals/referencia/mock.json

Roda o eval mock duas vezes: como o serviço funciona e sem os trechos de
frontmatter. Guarda só o que é determinístico, então data e latência ficam fora.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

from evals import agente, rag
from evals.rodar import PASTA, RAIZ, _gravacoes_agente, _gravacoes_rag
from evals.simulados import BuscaGravada, EmbeddingsLexicos, LLMGravadoAgente, LLMGravadoRAG, carregar_jsonl

ARQUIVO = PASTA / "referencia" / "mock.json"


def _resumo(resultado: dict) -> dict:
    metricas = copy.deepcopy(resultado["metricas"])
    for campo in ("latencia_ms_p50", "latencia_ms_p95"):
        metricas["observabilidade"].pop(campo)
    return {
        "metricas": metricas,
        "falhas": {c["id"]: "; ".join(c["motivos"]) for c in resultado["casos"] if not c["acerto"]},
    }


def calcular() -> dict:
    casos = carregar_jsonl(PASTA / "casos_rag.jsonl")
    saida = {}
    for nome, sem_frontmatter in (("rag", False), ("rag_sem_frontmatter", True)):
        provedor = LLMGravadoRAG(_gravacoes_rag(PASTA / "gravacoes"))
        servico = rag.montar_servico(RAIZ / "dados" / "vault", EmbeddingsLexicos(), provedor)
        saida[nome] = _resumo(rag.rodar(casos, servico, sem_frontmatter=sem_frontmatter))
    turnos = _gravacoes_agente(PASTA / "gravacoes")

    def fabrica(caso: dict):
        gravada = caso.get("busca_gravada") or {}
        return LLMGravadoAgente(turnos[caso["id"]]), BuscaGravada(gravada.get("resultados"), gravada.get("erro"))

    saida["agente"] = _resumo(agente.rodar(carregar_jsonl(PASTA / "casos_agente.jsonl"), fabrica))
    return saida


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.referencia")
    parser.add_argument("--gravar", action="store_true", help="grava o resultado no lugar do arquivo guardado")
    parser.add_argument("--arquivo", type=Path, default=ARQUIVO)
    args = parser.parse_args(argv)
    texto = json.dumps(calcular(), ensure_ascii=False, indent=2) + "\n"
    if args.gravar:
        args.arquivo.parent.mkdir(parents=True, exist_ok=True)
        args.arquivo.write_text(texto, encoding="utf-8")
        print(f"Gravado em {args.arquivo}")
        return 0
    if not args.arquivo.exists() or args.arquivo.read_text(encoding="utf-8") != texto:
        print(f"O resultado de agora difere de {args.arquivo}.", file=sys.stderr)
        return 1
    print("O resultado de agora é igual ao guardado.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
