from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


def test_interface_em_portugues(monkeypatch):
    monkeypatch.setenv("RAG_API_URL", "http://127.0.0.1:9")
    caminho = Path(__file__).resolve().parents[1] / "frontend" / "app.py"
    aplicativo = AppTest.from_file(str(caminho), default_timeout=20)
    aplicativo.run()
    assert not aplicativo.exception
    titulos = [elemento.value for elemento in aplicativo.title]
    assert any("Pergunte ao meu vault" in str(valor) for valor in titulos)
    textos = " ".join(str(elemento.value) for elemento in aplicativo.caption)
    assert "vault" in textos.lower()
    botoes = [elemento.label for elemento in aplicativo.button]
    assert "Indexar notas" in botoes
    assert "Perguntar" in botoes
    for botao in aplicativo.button:
        if botao.label == "Indexar notas":
            botao.click()
    aplicativo.run()
    assert not aplicativo.exception
    erros = " ".join(str(elemento.value) for elemento in aplicativo.error)
    assert "Não foi possível indexar" in erros
