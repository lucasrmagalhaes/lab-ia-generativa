"""Armazenamento dos trechos. Qdrant em produção, memória nos testes.

O cliente do Qdrant só é importado quando a classe de produção é usada.
Os testes sobem o `ArmazenMemoria` e não precisam do servidor.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from comum.embeddings import similaridade_cosseno


class ArmazenErro(RuntimeError):
    """O banco vetorial não pôde atender a operação."""


@dataclass
class Registro:
    id: str
    caminho: str
    titulo: str
    indice: int
    texto: str
    hash_arquivo: str
    vetor: list[float]

    @property
    def citacao(self) -> str:
        return f"{self.caminho}#{self.indice}"


def montar_ponto(registro: Registro) -> dict:
    return {
        "id": registro.id,
        "vector": registro.vetor,
        "payload": {
            "caminho": registro.caminho,
            "titulo": registro.titulo,
            "indice": registro.indice,
            "texto": registro.texto,
            "hash_arquivo": registro.hash_arquivo,
            "citacao": registro.citacao,
        },
    }


class ArmazenMemoria:
    """Busca por cosseno em lista. Serve aos testes e a um ensaio minúsculo."""

    def __init__(self) -> None:
        self.registros: list[Registro] = []

    def hashes(self) -> dict[str, str]:
        return {registro.caminho: registro.hash_arquivo for registro in self.registros}

    def remover_caminhos(self, caminhos: set[str]) -> int:
        if not caminhos:
            return 0
        antes = len(self.registros)
        self.registros = [registro for registro in self.registros if registro.caminho not in caminhos]
        return antes - len(self.registros)

    def adicionar(self, registros: list[Registro]) -> None:
        self.registros.extend(registros)

    def buscar(self, vetor: list[float], k: int) -> list[Registro]:
        ordenados = sorted(
            self.registros,
            # Empate sai por caminho e índice, e não pela ordem em que a nota entrou.
            key=lambda registro: (-similaridade_cosseno(vetor, registro.vetor), registro.caminho, registro.indice),
        )
        return ordenados[:k]

    def contar(self) -> int:
        return len(self.registros)

    def limpar(self) -> None:
        self.registros.clear()


class ArmazenQdrant:
    """Coleção de trechos no Qdrant. A coleção nasce na primeira gravação."""

    def __init__(self, url: str, colecao: str, tentativas: int = 8, espera: float = 1.5) -> None:
        self.url = url
        self.colecao = colecao
        self.tentativas = tentativas
        self.espera = espera
        self._instancia = None
        self._dimensao: int | None = None

    def hashes(self) -> dict[str, str]:
        cliente = self._cliente()
        if not cliente.collection_exists(self.colecao):
            return {}
        estado: dict[str, str] = {}
        offset = None
        while True:
            pontos, offset = cliente.scroll(
                collection_name=self.colecao,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for ponto in pontos:
                payload = ponto.payload or {}
                caminho = payload.get("caminho")
                hash_arquivo = payload.get("hash_arquivo")
                if caminho and hash_arquivo:
                    estado[caminho] = hash_arquivo
            if offset is None:
                break
        return estado

    def remover_caminhos(self, caminhos: set[str]) -> int:
        if not caminhos:
            return 0
        cliente = self._cliente()
        if not cliente.collection_exists(self.colecao):
            return 0
        from qdrant_client.models import FieldCondition, Filter, MatchAny

        antes = int(cliente.count(collection_name=self.colecao).count)
        lista = sorted(caminhos)
        for inicio in range(0, len(lista), 128):
            lote = lista[inicio : inicio + 128]
            cliente.delete(
                collection_name=self.colecao,
                points_selector=Filter(
                    must=[FieldCondition(key="caminho", match=MatchAny(any=lote))]
                ),
            )
        depois = int(cliente.count(collection_name=self.colecao).count)
        return antes - depois

    def adicionar(self, registros: list[Registro]) -> None:
        if not registros:
            return
        from qdrant_client.models import PointStruct

        dimensao = len(registros[0].vetor)
        self._garantir_colecao(dimensao)
        pontos = [PointStruct(**montar_ponto(registro)) for registro in registros]
        self._cliente().upsert(collection_name=self.colecao, points=pontos)

    def buscar(self, vetor: list[float], k: int) -> list[Registro]:
        cliente = self._cliente()
        if not cliente.collection_exists(self.colecao):
            return []
        resposta = cliente.query_points(
            collection_name=self.colecao,
            query=vetor,
            limit=k,
            with_payload=True,
        )
        registros = []
        for ponto in resposta.points:
            payload = ponto.payload or {}
            registros.append(
                Registro(
                    id=str(ponto.id),
                    caminho=payload.get("caminho", ""),
                    titulo=payload.get("titulo", ""),
                    indice=int(payload.get("indice", 0)),
                    texto=payload.get("texto", ""),
                    hash_arquivo=payload.get("hash_arquivo", ""),
                    vetor=[],
                )
            )
        return registros

    def contar(self) -> int:
        cliente = self._cliente()
        if not cliente.collection_exists(self.colecao):
            return 0
        return int(cliente.count(collection_name=self.colecao).count)

    def limpar(self) -> None:
        cliente = self._cliente()
        if cliente.collection_exists(self.colecao):
            cliente.delete_collection(self.colecao)
        self._dimensao = None

    def _garantir_colecao(self, dimensao: int) -> None:
        from qdrant_client.models import Distance, VectorParams

        cliente = self._cliente()
        if cliente.collection_exists(self.colecao):
            info = cliente.get_collection(self.colecao)
            vetores = info.config.params.vectors
            tamanho = vetores.size if hasattr(vetores, "size") else next(iter(vetores.values())).size
            if tamanho != dimensao:
                raise ArmazenErro(
                    f"A coleção {self.colecao} tem vetores de {tamanho} dimensões, "
                    f"mas o modelo atual gera {dimensao}. Apague o volume do Qdrant "
                    "ou troque QDRANT_COLECAO."
                )
            return
        cliente.create_collection(
            collection_name=self.colecao,
            vectors_config=VectorParams(size=dimensao, distance=Distance.COSINE),
        )
        self._dimensao = dimensao

    def _cliente(self):
        if self._instancia is not None:
            return self._instancia
        from qdrant_client import QdrantClient

        ultimo: Exception | None = None
        for tentativa in range(self.tentativas):
            try:
                cliente = QdrantClient(url=self.url, timeout=10)
                cliente.get_collections()
                self._instancia = cliente
                return cliente
            except Exception as exc:  # conexão recusada enquanto o container sobe
                ultimo = exc
                if tentativa < self.tentativas - 1:
                    time.sleep(self.espera)
        raise ArmazenErro(f"Qdrant indisponível em {self.url}: {ultimo}")
