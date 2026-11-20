"""Embeddings locais, sem API paga.

O modelo padrão é o paraphrase-multilingual-MiniLM-L12-v2: 384 dimensões,
português incluso, e roda em CPU. Os serviços de índice não pedem GPU.

`EmbeddingsDeterministicos` existe para os testes. Ele não baixa nada e aproxima
notas que compartilham as mesmas palavras, o bastante para exercitar busca e MMR.
"""

from __future__ import annotations

import hashlib
import math
import os
import re


def similaridade_cosseno(esquerda: list[float], direita: list[float]) -> float:
    if not esquerda or not direita or len(esquerda) != len(direita):
        return 0.0
    produto = sum(a * b for a, b in zip(esquerda, direita))
    norma_esquerda = math.sqrt(sum(a * a for a in esquerda))
    norma_direita = math.sqrt(sum(b * b for b in direita))
    if norma_esquerda == 0 or norma_direita == 0:
        return 0.0
    return produto / (norma_esquerda * norma_direita)


class EmbeddingsLocais:
    """sentence-transformers carregado só na primeira codificação."""

    def __init__(self, modelo: str | None = None) -> None:
        self.modelo_nome = modelo or os.getenv(
            "EMBEDDING_MODELO",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
        self.dimensao = 384
        self._modelo = None

    def codificar(self, textos: list[str]) -> list[list[float]]:
        if not textos:
            return []
        if self._modelo is None:
            from sentence_transformers import SentenceTransformer

            self._modelo = SentenceTransformer(self.modelo_nome)
            self.dimensao = int(self._modelo.get_sentence_embedding_dimension())
        vetores = self._modelo.encode(
            textos,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        lista = [vetor.tolist() for vetor in vetores]
        if lista:
            self.dimensao = len(lista[0])
        return lista


class EmbeddingsDeterministicos:
    """Vetores estáveis a partir do hash das palavras. Só para teste."""

    def __init__(self, dimensao: int = 32) -> None:
        self.dimensao = dimensao

    def codificar(self, textos: list[str]) -> list[list[float]]:
        return [_vetor_de_texto(texto, self.dimensao) for texto in textos]


def criar_embeddings(provedor: str | None = None):
    """`local` baixa o modelo na primeira uso. `falso` não baixa nada."""

    escolhido = (provedor or os.getenv("EMBEDDINGS_PROVEDOR") or "local").strip().lower()
    if escolhido == "falso":
        return EmbeddingsDeterministicos()
    if escolhido == "local":
        return EmbeddingsLocais()
    raise ValueError(
        f"EMBEDDINGS_PROVEDOR desconhecido: {escolhido}. Use local ou falso."
    )


def _vetor_de_texto(texto: str, dimensao: int) -> list[float]:
    vetor = [0.0] * dimensao
    tokens = re.findall(r"\w+", texto.lower(), flags=re.UNICODE)
    if not tokens:
        vetor[0] = 1.0
        return vetor
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        indice = int.from_bytes(digest[:4], "little") % dimensao
        sinal = 1.0 if digest[4] % 2 == 0 else -1.0
        vetor[indice] += sinal
    norma = math.sqrt(sum(valor * valor for valor in vetor)) or 1.0
    return [valor / norma for valor in vetor]
