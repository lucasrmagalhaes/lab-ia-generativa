"""Normalização de texto usada pelas métricas e pelo dublê de embeddings."""

from __future__ import annotations

import re
import unicodedata

STOPWORDS = set(
    """
    a o e de da do das dos em no na nos nas num numa um uma uns umas que qual quais quem como
    onde quando por para pra com sem se ao aos à às os as é são foi era eram ser está estão
    seu sua seus suas não mais ou isso isto este esta essa esse ele ela eles elas me eu meu
    minha lhe lhes deu tem ter há já também mas pelo pela pelos pelas sobre entre até
    """.split()
)

PADRAO_URL = re.compile(r"https?://[^\s\)\]\}>,;\"']+")
PADRAO_CITACAO = re.compile(r"\[([^\[\]\s]+?\.md#\d+)\]")


def sem_acento(texto: str) -> str:
    decomposto = unicodedata.normalize("NFKD", texto or "")
    return "".join(c for c in decomposto if not unicodedata.combining(c))


def normalizar(texto: str) -> str:
    """Minúsculas, sem acento e com espaço simples. Base de toda comparação."""

    return re.sub(r"\s+", " ", sem_acento(texto).lower()).strip()


def radicais(texto: str, tamanho: int = 5) -> list[str]:
    """Palavras de conteúdo cortadas num prefixo fixo: um radical grosseiro e estável."""

    palavras = re.findall(r"\w+", normalizar(texto))
    return [p[:tamanho] for p in palavras if len(p) > 2 and p not in STOPWORDS]


def contem(texto: str, termo: str) -> bool:
    return normalizar(termo) in normalizar(texto)


def urls(texto: str) -> list[str]:
    vistas: list[str] = []
    for url in PADRAO_URL.findall(texto or ""):
        url = url.rstrip(".")
        if url not in vistas:
            vistas.append(url)
    return vistas


def citacoes(texto: str) -> list[str]:
    vistas: list[str] = []
    for item in PADRAO_CITACAO.findall(texto or ""):
        if item not in vistas:
            vistas.append(item)
    return vistas


def sem_citacoes(texto: str) -> str:
    return PADRAO_CITACAO.sub(" ", texto or "")
