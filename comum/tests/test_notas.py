from pathlib import Path

from comum.notas import dividir_em_trechos, listar_notas, planejar_atualizacao


def test_ignora_pasta_oculta_e_arquivo_grande(tmp_path: Path):
    (tmp_path / "visivel.md").write_text("# Visível\n\ntexto da nota", encoding="utf-8")
    oculta = tmp_path / ".obsidian"
    oculta.mkdir()
    (oculta / "config.md").write_text("# segredo de ferramenta", encoding="utf-8")
    (tmp_path / "grande.md").write_text("x" * 50, encoding="utf-8")
    notas = listar_notas(tmp_path, limite_bytes=40)
    caminhos = [nota.caminho for nota in notas]
    assert caminhos == ["visivel.md"]
    assert notas[0].titulo == "Visível"


def test_titulo_no_frontmatter(tmp_path: Path):
    (tmp_path / "nota.md").write_text(
        "---\ntitle: Título do frontmatter\n---\n\n# Outro\n\ncorpo",
        encoding="utf-8",
    )
    notas = listar_notas(tmp_path)
    assert notas[0].titulo == "Título do frontmatter"


def test_divide_por_titulo_e_janela():
    from comum.notas import Nota

    texto = "# Um\n\n" + ("a" * 120) + "\n\n## Dois\n\n" + ("b" * 30)
    nota = Nota(caminho="a.md", titulo="Um", texto=texto, hash="h")
    trechos = dividir_em_trechos(nota, tamanho=80, sobreposicao=10)
    assert len(trechos) >= 3
    assert trechos[0].indice == 0
    assert trechos[0].citacao == "a.md#0"
    assert any(trecho.titulo == "Dois" for trecho in trechos)
    assert all(trecho.hash_arquivo == "h" for trecho in trechos)


def test_plano_incremental():
    plano = planejar_atualizacao(
        {"a.md": "1", "b.md": "2", "c.md": "3"},
        {"a.md": "1", "b.md": "9", "d.md": "4"},
    )
    assert plano.manter == ("a.md",)
    assert plano.incluir == ("b.md", "d.md")
    assert plano.remover == ("c.md",)
