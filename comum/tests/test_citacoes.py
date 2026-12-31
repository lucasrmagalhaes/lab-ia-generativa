from comum.citacoes import extrair_citacoes, remover_citacoes


def test_nome_de_arquivo_com_espaco_e_citacao_dupla():
    assert extrair_citacoes("Fato [Minhas notas/ideia boa.md#0].") == ["Minhas notas/ideia boa.md#0"]
    assert extrair_citacoes("Fato [a.md#0, b.md#12] e [a.md#0].") == ["a.md#0", "b.md#12"]
    assert extrair_citacoes("Fato [nota, parte 2.md#1; b.md#0].") == ["nota, parte 2.md#1", "b.md#0"]


def test_wikilink_e_link_comum_nao_sao_citacao():
    assert extrair_citacoes("Veja [[citacao]], [x](a.md) e [caminho#indice].") == []


def test_remove_so_as_citacoes_pedidas():
    texto = "Um [a.md#0]. Dois [falsa.md#9]. Três [a.md#0, falsa.md#9]."
    assert remover_citacoes(texto, {"falsa.md#9"}) == "Um [a.md#0]. Dois. Três [a.md#0]."
