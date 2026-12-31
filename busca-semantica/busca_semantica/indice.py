"""Índice de uma nota por vetor, persistido no Chroma."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from comum.embeddings import criar_embeddings, similaridade_cosseno
from comum.notas import Nota, listar_notas, planejar_atualizacao
from comum.vault import VaultErro, garantir_vault

from busca_semantica.mmr import selecionar_mmr
from busca_semantica.wikilinks import montar_wikilink, stem_repetidos


class NotaAusente(LookupError):
    """A nota pedida ainda não está no índice."""


class ValorInvalido(ValueError):
    """Caminho ou parâmetro rejeitado."""


@dataclass
class NotaVetor:
    caminho: str
    titulo: str
    hash_arquivo: str
    vetor: list[float]


def texto_para_embedding(nota: Nota) -> str:
    corpo = nota.texto.strip()
    if len(corpo) > 6000:
        corpo = corpo[:6000]
    return f"{nota.titulo}\n{corpo}"


def normalizar_caminho_nota(caminho: str) -> str:
    limpo = (caminho or "").strip().replace("\\", "/")
    if not limpo:
        raise ValorInvalido("Informe o caminho da nota.")
    if limpo.startswith("/"):
        raise ValorInvalido("Use o caminho relativo da nota dentro do vault.")
    partes = [parte for parte in limpo.split("/") if parte not in ("", ".")]
    if any(parte == ".." for parte in partes):
        raise ValorInvalido("Caminho inválido.")
    if not partes[-1].endswith(".md"):
        partes[-1] = partes[-1] + ".md"
    return "/".join(partes)


class ArmazenChroma:
    def __init__(self, caminho: str, colecao: str = "notas_vault") -> None:
        self.caminho = caminho
        self.colecao_nome = colecao
        self._cliente = None
        self._colecao = None

    def hashes(self) -> dict[str, str]:
        return {nota.caminho: nota.hash_arquivo for nota in self._ler(com_vetor=False)}

    def adicionar(self, notas: list[NotaVetor]) -> None:
        if not notas:
            return
        colecao = self._aberta()
        colecao.upsert(
            ids=[nota.caminho for nota in notas],
            documents=[nota.titulo for nota in notas],
            embeddings=[nota.vetor for nota in notas],
            metadatas=[
                {
                    "caminho": nota.caminho,
                    "titulo": nota.titulo,
                    "hash_arquivo": nota.hash_arquivo,
                }
                for nota in notas
            ],
        )

    def remover_caminhos(self, caminhos: set[str]) -> int:
        if not caminhos:
            return 0
        colecao = self._aberta()
        existentes = set(self.hashes())
        ids = sorted(caminhos & existentes)
        if ids:
            colecao.delete(ids=ids)
        return len(ids)

    def limpar(self) -> None:
        cliente = self._cliente_aberto()
        try:
            cliente.delete_collection(self.colecao_nome)
        except Exception:
            pass
        self._colecao = None

    def obter(self, caminho: str) -> NotaVetor | None:
        achados = [nota for nota in self.listar() if nota.caminho == caminho]
        return achados[0] if achados else None

    def listar(self) -> list[NotaVetor]:
        return self._ler(com_vetor=True)

    def contar(self) -> int:
        return self._aberta().count()

    def _ler(self, com_vetor: bool) -> list[NotaVetor]:
        colecao = self._aberta()
        if colecao.count() == 0:
            return []
        include = ["metadatas", "embeddings"] if com_vetor else ["metadatas"]
        bruto = colecao.get(include=include)
        ids = bruto.get("ids") or []
        metadados = bruto.get("metadatas") or []
        embeddings = bruto.get("embeddings") if com_vetor else None
        notas = []
        for indice, identificador in enumerate(ids):
            meta = metadados[indice] or {}
            vetor = _como_lista(embeddings[indice]) if embeddings is not None else []
            notas.append(
                NotaVetor(
                    caminho=meta.get("caminho") or identificador,
                    titulo=meta.get("titulo") or "",
                    hash_arquivo=meta.get("hash_arquivo") or "",
                    vetor=vetor,
                )
            )
        return notas

    def _aberta(self):
        if self._colecao is None:
            cliente = self._cliente_aberto()
            self._colecao = cliente.get_or_create_collection(
                name=self.colecao_nome,
                metadata={"hnsw:space": "cosine"},
            )
        return self._colecao

    def _cliente_aberto(self):
        if self._cliente is None:
            import chromadb
            from chromadb.config import Settings

            Path(self.caminho).mkdir(parents=True, exist_ok=True)
            self._cliente = chromadb.PersistentClient(
                path=self.caminho,
                settings=Settings(anonymized_telemetry=False),
            )
        return self._cliente


class ServicoBusca:
    def __init__(self, armazen: ArmazenChroma, embeddings, vault_caminho: Path, repo: str, token: str | None, clonar: bool) -> None:
        self.armazen = armazen
        self.embeddings = embeddings
        self.vault_caminho = Path(vault_caminho)
        self.repo = repo
        self.token = token
        self.clonar = clonar

    def indexar(self, forcar: bool = False) -> dict:
        try:
            garantir_vault(self.vault_caminho, repo=self.repo, token=self.token, clonar=self.clonar)
        except VaultErro:
            raise
        notas = listar_notas(self.vault_caminho)
        atuais = {nota.caminho: nota.hash for nota in notas}
        if forcar:
            self.armazen.limpar()
            anteriores: dict[str, str] = {}
        else:
            anteriores = self.armazen.hashes()
        plano = planejar_atualizacao(anteriores, atuais)
        caminhos_remover = set(plano.remover) | set(plano.incluir)
        removidas = self.armazen.remover_caminhos(caminhos_remover) if caminhos_remover else 0
        por_caminho = {nota.caminho: nota for nota in notas}
        escolhidas = [por_caminho[caminho] for caminho in plano.incluir]
        if escolhidas:
            vetores = self.embeddings.codificar([texto_para_embedding(nota) for nota in escolhidas])
            self.armazen.adicionar(
                [
                    NotaVetor(
                        caminho=nota.caminho,
                        titulo=nota.titulo,
                        hash_arquivo=nota.hash,
                        vetor=vetor,
                    )
                    for nota, vetor in zip(escolhidas, vetores)
                ]
            )
        return {
            "notas": len(notas),
            "incluidas": len(plano.incluir),
            "inalteradas": len(plano.manter),
            "removidas": len(plano.remover),
            "registros_removidos": removidas,
            "total": self.armazen.contar(),
            "caminho": str(self.vault_caminho),
        }

    def relacionadas(self, caminho: str, k: int = 5, lambda_mult: float = 0.5) -> dict:
        if k < 1 or k > 20:
            raise ValorInvalido("k precisa estar entre 1 e 20.")
        if not 0 <= lambda_mult <= 1:
            raise ValorInvalido("lambda_mmr precisa estar entre 0 e 1.")
        caminho = normalizar_caminho_nota(caminho)
        origem = self.armazen.obter(caminho)
        if origem is None:
            raise NotaAusente(f"A nota {caminho} não está no índice. Rode a indexação.")
        candidatos = [nota for nota in self.armazen.listar() if nota.caminho != caminho and nota.vetor]
        # O MMR fica com o primeiro em caso de empate. O Chroma lista na ordem de gravação.
        candidatos.sort(key=lambda nota: nota.caminho)
        escolhidos = selecionar_mmr(origem.vetor, candidatos, k=k, lambda_mult=lambda_mult)
        repetidos = stem_repetidos([origem.caminho] + [item.caminho for item in self.armazen.listar()])
        relacionadas = []
        for item in escolhidos:
            relacionadas.append(
                {
                    "caminho": item.caminho,
                    "titulo": item.titulo,
                    "similaridade": round(similaridade_cosseno(origem.vetor, item.vetor), 4),
                    "wikilink": montar_wikilink(item.caminho, repetidos),
                }
            )
        return {
            "caminho": origem.caminho,
            "titulo": origem.titulo,
            "relacionadas": relacionadas,
        }


def montar_servico_padrao() -> ServicoBusca:
    token = (os.getenv("VAULT_TOKEN") or "").strip() or None
    clonar = (os.getenv("VAULT_CLONAR") or "").strip().lower() in {"1", "true", "sim", "yes", "on"}
    return ServicoBusca(
        armazen=ArmazenChroma(
            os.getenv("CHROMA_CAMINHO", "dados/chroma"),
            os.getenv("CHROMA_COLECAO", "notas_exemplo"),
        ),
        embeddings=criar_embeddings(),
        vault_caminho=Path(os.getenv("VAULT_CAMINHO", "dados/vault")),
        repo=os.getenv("VAULT_REPO", ""),
        token=token,
        clonar=clonar,
    )


def _como_lista(bruto) -> list[float]:
    if bruto is None:
        return []
    if hasattr(bruto, "tolist"):
        bruto = bruto.tolist()
    return [float(valor) for valor in bruto]
