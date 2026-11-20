from busca_semantica.indice import normalizar_caminho_nota
from busca_semantica.wikilinks import montar_wikilink, stem_repetidos


def test_wikilink_usa_o_nome_quando_e_unico():
    repetidos = stem_repetidos(["literatura/dom-casmurro.md", "tecnica/citacao.md"])
    assert montar_wikilink("literatura/dom-casmurro.md", repetidos) == "[[dom-casmurro]]"


def test_wikilink_usa_caminho_quando_o_nome_repete():
    repetidos = stem_repetidos(["a/nota.md", "b/nota.md"])
    assert montar_wikilink("a/nota.md", repetidos) == "[[a/nota]]"
    assert montar_wikilink("b/nota.md", repetidos) == "[[b/nota]]"


def test_normaliza_caminho_e_recusa_travessia():
    assert normalizar_caminho_nota("literatura/dom-casmurro") == "literatura/dom-casmurro.md"
    from busca_semantica.indice import ValorInvalido
    import pytest

    with pytest.raises(ValorInvalido):
        normalizar_caminho_nota("../segredo.md")
    with pytest.raises(ValorInvalido):
        normalizar_caminho_nota("/etc/passwd.md")
