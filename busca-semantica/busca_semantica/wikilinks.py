"""Monta um [[wikilink]] no estilo Obsidian a partir do caminho da nota."""

from __future__ import annotations


def stem_repetidos(caminhos: list[str]) -> set[str]:
    contagem: dict[str, int] = {}
    for caminho in caminhos:
        contagem[stem_de(caminho)] = contagem.get(stem_de(caminho), 0) + 1
    return {stem for stem, vezes in contagem.items() if vezes > 1}


def montar_wikilink(caminho: str, repetidos: set[str]) -> str:
    """Usa o nome do arquivo quando ele é único. Se houver outro igual, usa o caminho.

    O Obsidian resolve `[[dom-casmurro]]` pelo nome da nota. Dois arquivos com o
    mesmo nome exigem `[[literatura/dom-casmurro]]`.
    """

    relativo = _sem_extensao(caminho)
    nome = stem_de(caminho)
    if nome in repetidos:
        return f"[[{relativo}]]"
    return f"[[{nome}]]"


def stem_de(caminho: str) -> str:
    return _sem_extensao(caminho).split("/")[-1]


def _sem_extensao(caminho: str) -> str:
    limpo = caminho.strip().replace("\\", "/")
    if limpo.endswith(".md"):
        limpo = limpo[: -3]
    return limpo
