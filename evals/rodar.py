"""Linha de comando do eval.

    python -m evals                      # mock, determinístico, sem rede (o do CI)
    python -m evals --apps rag           # só o RAG
    python -m evals --modo real          # LLM do LLM_PROVEDOR, busca gravada
    python -m evals --modo real --juiz   # e juiz LLM com nota de 0 a 5

O modo real só roda quando pedido com `--modo real`. O mock não lê chave
nenhuma e não baixa modelo.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from evals import RAIZ, agente, rag, relatorio
from evals.simulados import (
    BuscaGravada,
    EmbeddingsLexicos,
    LLMGravadoAgente,
    LLMGravadoRAG,
    carregar_jsonl,
)

PASTA = Path(__file__).resolve().parent


def _argumentos(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m evals", description=__doc__.split("\n\n")[0])
    parser.add_argument("--modo", choices=["mock", "real"], default="mock")
    parser.add_argument("--apps", default="rag,agente", help="rag, agente ou os dois separados por vírgula")
    parser.add_argument("--casos-rag", type=Path, default=PASTA / "casos_rag.jsonl")
    parser.add_argument("--casos-agente", type=Path, default=PASTA / "casos_agente.jsonl")
    parser.add_argument("--gravacoes", type=Path, default=PASTA / "gravacoes")
    parser.add_argument("--limites", type=Path, default=PASTA / "limites.json")
    parser.add_argument("--vault", type=Path, default=RAIZ / "dados" / "vault")
    parser.add_argument("--saida", type=Path, default=PASTA / "resultados")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--juiz", action="store_true", help="juiz LLM (só no modo real)")
    parser.add_argument("--busca", choices=["gravada", "real"], default="gravada", help="busca do agente no modo real")
    parser.add_argument("--sem-piso", action="store_true", help="não falha abaixo do piso (só relata)")
    parser.add_argument("--sem-historico", action="store_true", help="não acrescenta ao historico.jsonl")
    return parser.parse_args(argv)


def _gravacoes_rag(pasta: Path) -> dict[str, str]:
    return {item["pergunta"]: item["resposta"] for item in carregar_jsonl(pasta / "rag.jsonl")}


def _gravacoes_agente(pasta: Path) -> dict[str, list[str]]:
    return {item["id"]: item["turnos"] for item in carregar_jsonl(pasta / "agente.jsonl")}


def executar(args: argparse.Namespace) -> dict:
    apps = [a.strip() for a in args.apps.split(",") if a.strip()]
    if args.juiz and args.modo != "real":
        raise SystemExit("--juiz só existe no modo real.")
    provedor_real = juiz = None
    if args.modo == "real":
        from comum.provedor import criar_provedor

        provedor_real = criar_provedor()
        if args.juiz:
            from evals.juiz import JuizLLM

            juiz = JuizLLM(provedor_real)

    saida: dict = {
        "modo": args.modo,
        "quando": relatorio.agora(),
        "provedor": getattr(provedor_real, "nome", "gravado") + (
            f"/{getattr(provedor_real, 'modelo', '')}" if provedor_real else ""
        ),
        "apps": {},
    }

    if "rag" in apps:
        casos = carregar_jsonl(args.casos_rag)
        if args.modo == "mock":
            embeddings, provedor = EmbeddingsLexicos(), LLMGravadoRAG(_gravacoes_rag(args.gravacoes))
        else:
            from comum.embeddings import criar_embeddings

            embeddings, provedor = criar_embeddings(), provedor_real
        servico = rag.montar_servico(args.vault, embeddings, provedor, k=args.k)
        saida["apps"]["rag"] = rag.rodar(casos, servico, juiz=juiz, k=args.k)

    if "agente" in apps:
        casos = carregar_jsonl(args.casos_agente)
        turnos = _gravacoes_agente(args.gravacoes)

        def fabrica(caso: dict):
            gravada = caso.get("busca_gravada") or {}
            if args.modo == "real" and args.busca == "real":
                from agente_web.busca import buscar_duckduckgo

                buscador = buscar_duckduckgo
            else:
                buscador = BuscaGravada(gravada.get("resultados"), gravada.get("erro"))
            provedor = provedor_real if args.modo == "real" else LLMGravadoAgente(turnos.get(caso["id"], []))
            return provedor, buscador

        saida["apps"]["agente"] = agente.rodar(casos, fabrica, juiz=juiz)
    return saida


def main(argv: list[str] | None = None) -> int:
    args = _argumentos(argv)
    # O eval coleta os spans em memória. Fora isso, não polui o stderr do CI.
    # Restaura o ambiente no fim, para não vazar para quem chamou (os testes).
    obs_antes = os.environ.get("OBS_ATIVA")
    os.environ.setdefault("OBS_ATIVA", "0")
    try:
        dados = executar(args)
    finally:
        if obs_antes is None:
            os.environ.pop("OBS_ATIVA", None)

    todos_limites = json.loads(args.limites.read_text(encoding="utf-8"))
    limites = todos_limites.get(args.modo, {})
    dados["limites"] = limites
    dados["alertas"] = relatorio.verificar_limites(dados, limites)
    dados["avisos"] = relatorio.avisos_falhas_conhecidas(dados, limites)
    dados["aprovado"] = not dados["alertas"]

    args.saida.mkdir(parents=True, exist_ok=True)
    historico = args.saida / "historico.jsonl"
    anterior = relatorio.ultimo_do_historico(historico, args.modo)
    (args.saida / f"relatorio-{args.modo}.json").write_text(
        json.dumps(dados, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    texto = relatorio.markdown(dados, anterior)
    (args.saida / f"relatorio-{args.modo}.md").write_text(texto, encoding="utf-8")
    if not args.sem_historico:
        with historico.open("a", encoding="utf-8") as arquivo:
            arquivo.write(json.dumps(relatorio.linha_historico(dados), ensure_ascii=False) + "\n")

    print(texto)
    print(f"Relatórios em {args.saida}/relatorio-{args.modo}.json e .md")
    if dados["alertas"] and not args.sem_piso:
        print(f"ALERTA: {len(dados['alertas'])} item(ns) abaixo do piso.", file=sys.stderr)
        return 1
    return 0
