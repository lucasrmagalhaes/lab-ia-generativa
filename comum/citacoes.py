"""Citação no formato [caminho#indice]. Uma regra só, para o serviço e para o eval."""

from __future__ import annotations

import re

# O caminho pode ter espaço, como é comum em notas do Obsidian.
_COLCHETE = re.compile(r"\[([^\[\]\n]*\.md#\d+)\s*\]")
_ITEM = re.compile(r"\s*(.+?\.md#\d+)\s*(?:[,;]|$)")


def extrair_citacoes(texto: str | None) -> list[str]:
    """IDs citados, na ordem e sem repetição. Aceita mais de um por colchete."""

    achados = [item for grupo in _COLCHETE.findall(texto or "") for item in _ITEM.findall(grupo)]
    return list(dict.fromkeys(achados))


def remover_citacoes(texto: str, ids: set[str] | None = None) -> str:
    """Tira do texto as citações em `ids`. Sem `ids`, tira todas."""

    def trocar(achado: re.Match[str]) -> str:
        ficam = [item for item in _ITEM.findall(achado.group(2)) if ids is not None and item not in ids]
        return f"{achado.group(1)}[{', '.join(ficam)}]" if ficam else ""

    return re.sub(r"([ \t]*)" + _COLCHETE.pattern, trocar, texto)
