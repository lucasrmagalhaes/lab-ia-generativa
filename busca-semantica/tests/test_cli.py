from pathlib import Path

from busca_semantica.cli import main


def test_cli_indexa_e_sugere(tmp_path: Path, monkeypatch, capsys):
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "alfa.md").write_text("# Alfa\n\nnota sobre rag e citacao de arquivo", encoding="utf-8")
    (vault / "beta.md").write_text("# Beta\n\ncitacao de arquivo e wikilink de rag", encoding="utf-8")
    monkeypatch.setenv("VAULT_CAMINHO", str(vault))
    monkeypatch.setenv("CHROMA_CAMINHO", str(tmp_path / "chroma"))
    monkeypatch.setenv("CHROMA_COLECAO", "cli")
    monkeypatch.setenv("EMBEDDINGS_PROVEDOR", "falso")
    monkeypatch.setenv("VAULT_CLONAR", "false")
    assert main(["indexar"]) == 0
    saida = capsys.readouterr().out
    assert "Notas: 2" in saida
    assert main(["relacionadas", "alfa"]) == 0
    texto = capsys.readouterr().out
    assert "[[beta]]" in texto
