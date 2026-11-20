from comum.embeddings import EmbeddingsDeterministicos, similaridade_cosseno


def test_embeddings_falsos_aproximam_textos_parecidos():
    modelo = EmbeddingsDeterministicos()
    solar, solar_2, bolo = modelo.codificar(
        [
            "energia solar no telhado da casa",
            "instalação de energia solar",
            "receita de bolo de cenoura",
        ]
    )
    assert len(solar) == modelo.dimensao
    assert similaridade_cosseno(solar, solar_2) > similaridade_cosseno(solar, bolo)


def test_mesmo_texto_gera_o_mesmo_vetor():
    modelo = EmbeddingsDeterministicos()
    primeiro, segundo = modelo.codificar(["nota estável", "nota estável"])
    assert primeiro == segundo
