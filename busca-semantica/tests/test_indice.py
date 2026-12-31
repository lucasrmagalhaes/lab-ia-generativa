from pathlib import Path

from fastapi.testclient import TestClient

from comum.embeddings import EmbeddingsDeterministicos

from busca_semantica.api import criar_aplicacao
from busca_semantica.indice import ArmazenChroma, ServicoBusca


def _servico(tmp_path: Path) -> ServicoBusca:
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "receitas").mkdir()
    (vault / "receitas" / "pao.md").write_text(
        "# Pão de queijo\n\nReceita de pão de queijo mineiro com polvilho.",
        encoding="utf-8",
    )
    (vault / "receitas" / "cafe.md").write_text(
        "# Café\n\nPão de queijo combina com café passado na hora.",
        encoding="utf-8",
    )
    (vault / "trabalho.md").write_text(
        "# Orçamento\n\nReunião de orçamento do trabalho na segunda.",
        encoding="utf-8",
    )
    return ServicoBusca(
        armazen=ArmazenChroma(str(tmp_path / "chroma"), "teste"),
        embeddings=EmbeddingsDeterministicos(),
        vault_caminho=vault,
        repo="",
        token=None,
        clonar=False,
    )


def test_relacionadas_exclui_a_propria_nota_e_sugere_wikilink(tmp_path: Path):
    servico = _servico(tmp_path)
    primeiro = servico.indexar()
    assert primeiro["incluidas"] == 3
    segundo = servico.indexar()
    assert segundo["incluidas"] == 0
    assert segundo["inalteradas"] == 3
    resultado = servico.relacionadas("receitas/pao.md", k=2, lambda_mult=0.7)
    caminhos = [item["caminho"] for item in resultado["relacionadas"]]
    assert "receitas/pao.md" not in caminhos
    assert "receitas/cafe.md" in caminhos
    assert resultado["relacionadas"][0]["wikilink"].startswith("[[")
    assert resultado["relacionadas"][0]["wikilink"].endswith("]]")


def test_api_de_relacionadas(tmp_path: Path):
    servico = _servico(tmp_path)
    cliente = TestClient(criar_aplicacao(servico))
    assert cliente.get("/saude").json()["llm"] is False
    assert cliente.post("/indexar", json={}).status_code == 200
    resposta = cliente.post("/relacionadas", json={"caminho": "receitas/pao", "k": 2})
    assert resposta.status_code == 200
    assert resposta.json()["relacionadas"]
    ausente = cliente.post("/relacionadas", json={"caminho": "nao-existe.md"})
    assert ausente.status_code == 404


def test_empate_nao_depende_da_ordem_de_indexacao(tmp_path: Path):
    """Nota que entrou depois no índice não pode mudar a sugestão de quem empatou."""

    servico = _servico(tmp_path)
    modelo = "# Modelo\n\nReceita de pão de queijo mineiro com polvilho."
    (servico.vault_caminho / "z.md").write_text(modelo, encoding="utf-8")
    servico.indexar()
    (servico.vault_caminho / "b.md").write_text(modelo, encoding="utf-8")
    servico.indexar()
    incremental = servico.relacionadas("receitas/pao.md", k=1)["relacionadas"]
    servico.indexar(forcar=True)
    do_zero = servico.relacionadas("receitas/pao.md", k=1)["relacionadas"]
    assert incremental == do_zero
    assert incremental[0]["caminho"] == "b.md"
