from agente_web.agente import pesquisar_tema


class Roteiro:
    def __init__(self) -> None:
        self.chamadas = []

    def gerar(self, prompt, sistema=None, temperatura=0.2):
        self.chamadas.append(prompt)
        if "https://" in prompt or "Nenhum resultado" in prompt:
            return (
                "as fontes já chegaram\n"
                "Final Answer: Resumo de teste baseado apenas nas fontes encontradas."
            )
        return "preciso buscar na web\nAction: buscar_web\nAction Input: tema de teste"


def test_agente_busca_e_resume_sem_rede():
    consultas = []

    def buscador(consulta: str):
        consultas.append(consulta)
        return [
            {
                "titulo": "Página de exemplo",
                "url": "https://exemplo.test/artigo",
                "trecho": "Um artigo curto sobre o tema.",
            }
        ]

    roteiro = Roteiro()
    saida = pesquisar_tema("energia solar no RS", roteiro, buscador, max_passos=4)
    assert consultas == ["tema de teste"]
    assert "Resumo de teste" in saida["resumo"]
    assert saida["fontes"][0]["url"] == "https://exemplo.test/artigo"
    assert saida["tema"] == "energia solar no RS"


def test_tema_curto_nao_dispara_busca():
    def buscador(consulta: str):
        raise AssertionError("não deveria buscar")

    from agente_web.agente import ValorInvalido
    import pytest

    with pytest.raises(ValorInvalido):
        pesquisar_tema("oi", Roteiro(), buscador)
