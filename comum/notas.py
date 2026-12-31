"""Leitura e fatiamento das notas Markdown do vault."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

IGNORAR_DIRETORIOS = {".git", ".obsidian", ".trash", "node_modules", ".venv"}
LIMITE_BYTES_PADRAO = 1_000_000


@dataclass(frozen=True)
class Nota:
    caminho: str
    titulo: str
    texto: str
    hash: str


@dataclass(frozen=True)
class Trecho:
    caminho: str
    titulo: str
    indice: int
    texto: str
    hash_arquivo: str

    @property
    def citacao(self) -> str:
        return f"{self.caminho}#{self.indice}"


@dataclass(frozen=True)
class Plano:
    """O que a reindexação incremental precisa gravar, apagar ou ignorar."""

    incluir: tuple[str, ...]
    remover: tuple[str, ...]
    manter: tuple[str, ...]


def hash_texto(texto: str) -> str:
    normalizado = texto.replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(normalizado.encode("utf-8")).hexdigest()


def listar_notas(raiz: Path, limite_bytes: int = LIMITE_BYTES_PADRAO) -> list[Nota]:
    """Lista arquivos .md relativos à raiz, em ordem estável.

    Pastas de ferramenta (`.git`, `.obsidian`) e arquivos grandes demais ficam
    de fora. O corpus de exemplo é texto curto. Um arquivo grande demais não entra no índice.
    """

    raiz = Path(raiz)
    if not raiz.exists():
        return []
    notas: list[Nota] = []
    for caminho in sorted(raiz.rglob("*.md")):
        if not caminho.is_file():
            continue
        relativo = caminho.relative_to(raiz)
        if any(parte in IGNORAR_DIRETORIOS or parte.startswith(".") for parte in relativo.parts):
            continue
        if caminho.stat().st_size > limite_bytes:
            continue
        # utf-8-sig descarta o BOM do Windows. NFC junta letra e acento, para o corte não separar os dois.
        bruto = unicodedata.normalize("NFC", caminho.read_text(encoding="utf-8-sig", errors="replace"))
        texto = bruto.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not texto:
            continue
        posix = relativo.as_posix()
        notas.append(
            Nota(
                caminho=posix,
                titulo=extrair_titulo(texto, posix),
                texto=texto,
                hash=hash_texto(texto),
            )
        )
    return notas


def extrair_titulo(texto: str, caminho: str) -> str:
    resto = texto
    if texto.startswith("---"):
        fim = texto.find("\n---", 3)
        if fim != -1:
            bloco = texto[3:fim]
            resto = texto[fim + 4 :]
            for linha in bloco.splitlines():
                if linha.lower().startswith("title:"):
                    valor = linha.split(":", 1)[1].strip().strip('"').strip("'")
                    if valor:
                        return valor
    for linha in resto.splitlines():
        if linha.startswith("# "):
            return linha[2:].strip() or Path(caminho).stem
    return Path(caminho).stem.replace("-", " ")


def dividir_em_trechos(nota: Nota, tamanho: int = 800, sobreposicao: int = 120) -> list[Trecho]:
    """Corta a nota por título e, se a seção ainda for longa, por janela."""

    if tamanho < 80:
        raise ValueError("tamanho do trecho precisa ser pelo menos 80 caracteres")
    if sobreposicao < 0 or sobreposicao >= tamanho:
        raise ValueError("sobreposicao precisa ser menor que o tamanho do trecho")
    trechos: list[Trecho] = []
    for secao in _secoes(nota.texto):
        titulo = _titulo_secao(secao, nota.titulo)
        for pedaco in _janelas(secao, tamanho, sobreposicao):
            trechos.append(
                Trecho(
                    caminho=nota.caminho,
                    titulo=titulo,
                    indice=len(trechos),
                    texto=pedaco,
                    hash_arquivo=nota.hash,
                )
            )
    return trechos


def planejar_atualizacao(anteriores: dict[str, str], atuais: dict[str, str]) -> Plano:
    """Compara hashes de arquivo. O que não mudou não volta para o banco."""

    incluir = tuple(sorted(caminho for caminho, hash_atual in atuais.items() if anteriores.get(caminho) != hash_atual))
    remover = tuple(sorted(caminho for caminho in anteriores if caminho not in atuais))
    manter = tuple(sorted(caminho for caminho, hash_atual in atuais.items() if anteriores.get(caminho) == hash_atual))
    return Plano(incluir=incluir, remover=remover, manter=manter)


def _secoes(texto: str) -> list[str]:
    linhas = texto.split("\n")
    grupos: list[list[str]] = []
    atual: list[str] = []
    for linha in linhas:
        if re.match(r"^#{1,3} ", linha) and atual and any(item.strip() for item in atual):
            grupos.append(atual)
            atual = [linha]
        else:
            atual.append(linha)
    if atual and any(item.strip() for item in atual):
        grupos.append(atual)
    secoes = ["\n".join(grupo).strip() for grupo in grupos]
    secoes = [secao for secao in secoes if secao]
    return secoes or ([texto.strip()] if texto.strip() else [])


def _titulo_secao(secao: str, padrao: str) -> str:
    primeira = secao.splitlines()[0] if secao else ""
    if primeira.startswith("#"):
        titulo = primeira.lstrip("#").strip()
        return titulo or padrao
    return padrao


def _janelas(texto: str, tamanho: int, sobreposicao: int) -> list[str]:
    if len(texto) <= tamanho:
        return [texto]
    pedacos: list[str] = []
    inicio = 0
    while inicio < len(texto):
        fim = min(len(texto), inicio + tamanho)
        if fim < len(texto):
            quebra = texto.rfind("\n", inicio + tamanho // 2, fim)
            if quebra != -1:
                fim = quebra
        pedaco = texto[inicio:fim].strip()
        if pedaco:
            pedacos.append(pedaco)
        if fim >= len(texto):
            break
        proximo = fim - sobreposicao
        if proximo <= inicio:
            proximo = fim
        inicio = proximo
    return pedacos
