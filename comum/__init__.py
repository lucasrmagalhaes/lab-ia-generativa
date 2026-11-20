"""Peças compartilhadas pelos projetos do laboratório.

O pacote entrega o provedor de LLM gratuito, os embeddings locais e a leitura
das notas Markdown. Nenhum serviço pago entra aqui.
"""

from comum.embeddings import EmbeddingsDeterministicos, EmbeddingsLocais, similaridade_cosseno
from comum.notas import Nota, Plano, Trecho, dividir_em_trechos, listar_notas, planejar_atualizacao
from comum.provedor import ProvedorErro, ProvedorFalso, ProvedorLLM, criar_provedor
from comum.vault import VaultErro, garantir_vault

__all__ = [
    "EmbeddingsDeterministicos",
    "EmbeddingsLocais",
    "Nota",
    "Plano",
    "ProvedorErro",
    "ProvedorFalso",
    "ProvedorLLM",
    "Trecho",
    "VaultErro",
    "criar_provedor",
    "dividir_em_trechos",
    "garantir_vault",
    "listar_notas",
    "planejar_atualizacao",
    "similaridade_cosseno",
]
