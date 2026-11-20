"""Linha de comando: indexar o vault ou sugerir wikilinks de uma nota."""

from __future__ import annotations

import argparse
import sys

from busca_semantica.indice import NotaAusente, ValorInvalido, montar_servico_padrao


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Busca semântica no vault, com MMR e wikilinks. Não usa LLM."
    )
    sub = parser.add_subparsers(dest="comando", required=True)
    indice = sub.add_parser("indexar", help="Lê as notas e atualiza o Chroma")
    indice.add_argument("--forcar", action="store_true", help="Regrava todas as notas")
    relacionadas = sub.add_parser("relacionadas", help="Sugere wikilinks para uma nota")
    relacionadas.add_argument("caminho", help="Caminho relativo da nota, com ou sem .md")
    relacionadas.add_argument("--k", type=int, default=5)
    relacionadas.add_argument("--lambda-mmr", type=float, default=0.5, dest="lambda_mmr")
    args = parser.parse_args(argv)
    servico = montar_servico_padrao()
    if args.comando == "indexar":
        relatorio = servico.indexar(forcar=args.forcar)
        print(f"Notas: {relatorio['notas']}")
        print(f"Incluídas: {relatorio['incluidas']}")
        print(f"Inalteradas: {relatorio['inalteradas']}")
        print(f"Removidas: {relatorio['removidas']}")
        print(f"Total no índice: {relatorio['total']}")
        return 0
    try:
        resultado = servico.relacionadas(args.caminho, k=args.k, lambda_mult=args.lambda_mmr)
    except (NotaAusente, ValorInvalido) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"Nota: {resultado['caminho']}")
    if not resultado["relacionadas"]:
        print("Nenhuma nota relacionada.")
        return 0
    print("Wikilinks candidatos:")
    for item in resultado["relacionadas"]:
        print(f"- {item['wikilink']}  ({item['caminho']}, similaridade {item['similaridade']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
