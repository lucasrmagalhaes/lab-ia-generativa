from agente_web.busca import formatar_resultados, normalizar_item


def test_formata_resultados_com_url():
    texto = formatar_resultados(
        [normalizar_item({"title": "Fonte", "href": "https://exemplo.test/a", "body": "trecho"})]
    )
    assert "Fonte" in texto
    assert "https://exemplo.test/a" in texto
    assert formatar_resultados([]) == "Nenhum resultado na busca."
