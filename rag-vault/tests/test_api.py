from pathlib import Path

from fastapi.testclient import TestClient

from comum.embeddings import EmbeddingsDeterministicos
from comum.provedor import ProvedorFalso

from rag_vault.api import criar_aplicacao
from rag_vault.armazen import ArmazenMemoria
from rag_vault.config import Config
from rag_vault.servico import RECUSA, ServicoRAG


def _cliente(tmp_path: Path, provedor) -> TestClient:
    servico = ServicoRAG(
        armazen=ArmazenMemoria(),
        embeddings=EmbeddingsDeterministicos(),
        provedor=provedor,
        config=Config(
            vault_caminho=tmp_path,
            vault_repo="",
            vault_token=None,
            vault_clonar=False,
            qdrant_url="http://127.0.0.1:9",
            qdrant_colecao="teste",
            embedding_modelo="falso",
        ),
    )
    return TestClient(criar_aplicacao(servico))


def test_saude_nao_exige_qdrant_nem_chave():
    cliente = TestClient(criar_aplicacao())
    resposta = cliente.get("/saude")
    assert resposta.status_code == 200
    assert resposta.json()["servico"] == "rag-vault"


def test_fluxos_de_indexar_e_perguntar(tmp_path: Path):
    (tmp_path / "notas").mkdir()
    (tmp_path / "notas" / "ideia.md").write_text(
        "# Ideia\n\nO corpus de exemplo fica na pasta dados/vault.",
        encoding="utf-8",
    )
    provedor = ProvedorFalso(
        lambda prompt, sistema: "O corpus fica em dados/vault [notas/ideia.md#0]."
    )
    cliente = _cliente(tmp_path, provedor)
    indice = cliente.post("/indexar", json={})
    assert indice.status_code == 200
    corpo = indice.json()
    assert corpo["notas"] == 1
    de_novo = cliente.post("/indexar", json={"forcar": False})
    assert de_novo.json()["inalteradas"] == 1
    pergunta = cliente.post("/perguntar", json={"pergunta": "Onde fica o vault?"})
    assert pergunta.status_code == 200
    assert "[notas/ideia.md#0]" in pergunta.json()["resposta"]
    assert pergunta.json()["citacoes"][0]["caminho"] == "notas/ideia.md"


def test_pergunta_curta_e_rejeitada(tmp_path: Path):
    cliente = _cliente(tmp_path, ProvedorFalso("x"))
    resposta = cliente.post("/perguntar", json={"pergunta": "a"})
    assert resposta.status_code == 422


def test_indice_vazio_recusa(tmp_path: Path):
    cliente = _cliente(tmp_path, ProvedorFalso("não chame"))
    resposta = cliente.post("/perguntar", json={"pergunta": "tem algo aqui?"})
    assert resposta.status_code == 200
    assert resposta.json()["resposta"] == RECUSA
