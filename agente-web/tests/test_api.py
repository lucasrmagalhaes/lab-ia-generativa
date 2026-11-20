import pytest
from fastapi.testclient import TestClient

from agente_web.api import criar_aplicacao


def test_saude():
    cliente = TestClient(criar_aplicacao(lambda tema, max_passos=4: {}))
    assert cliente.get("/saude").json()["servico"] == "agente-web"


def test_pesquisar_com_funcao_injetada():
    def pesquisar(tema: str, max_passos: int = 4):
        return {
            "tema": tema,
            "resumo": f"Resumo sobre {tema}",
            "fontes": [{"titulo": "Fonte", "url": "https://exemplo.test", "trecho": "ok"}],
        }

    cliente = TestClient(criar_aplicacao(pesquisar))
    resposta = cliente.post("/pesquisar", json={"tema": "modelos pequenos"})
    assert resposta.status_code == 200
    corpo = resposta.json()
    assert "modelos pequenos" in corpo["resumo"]
    assert corpo["fontes"][0]["url"].startswith("https://")


def test_tema_vazio_rejeitado():
    cliente = TestClient(criar_aplicacao(lambda tema, max_passos=4: {}))
    assert cliente.post("/pesquisar", json={"tema": "ab"}).status_code == 422


def test_sem_chave_responde_503(monkeypatch):
    monkeypatch.setenv("LLM_PROVEDOR", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    cliente = TestClient(criar_aplicacao())
    resposta = cliente.post("/pesquisar", json={"tema": "energia solar"})
    assert resposta.status_code == 503
    assert "GEMINI_API_KEY" in resposta.json()["detail"]
