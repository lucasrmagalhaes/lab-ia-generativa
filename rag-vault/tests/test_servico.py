from pathlib import Path

from comum.embeddings import EmbeddingsDeterministicos
from comum.provedor import ProvedorFalso

from rag_vault.armazen import ArmazenMemoria, Registro, montar_ponto
from rag_vault.config import Config
from rag_vault.servico import RECUSA, ServicoRAG, casar_citacoes, montar_mensagens


def _config(tmp_path: Path) -> Config:
    return Config(
        vault_caminho=tmp_path,
        vault_repo="https://example.com/corpus-exemplo.git",
        vault_token=None,
        vault_clonar=False,
        qdrant_url="http://127.0.0.1:6333",
        qdrant_colecao="teste",
        embedding_modelo="falso",
    )


def _servico(tmp_path: Path, provedor) -> ServicoRAG:
    return ServicoRAG(
        armazen=ArmazenMemoria(),
        embeddings=EmbeddingsDeterministicos(),
        provedor=provedor,
        config=_config(tmp_path),
    )


def test_ponto_guarda_caminho_e_citacao():
    registro = Registro(
        id="1",
        caminho="notas/ideia.md",
        titulo="Ideia",
        indice=2,
        texto="texto",
        hash_arquivo="abc",
        vetor=[0.1, 0.2],
    )
    ponto = montar_ponto(registro)
    assert ponto["payload"]["caminho"] == "notas/ideia.md"
    assert ponto["payload"]["citacao"] == "notas/ideia.md#2"
    assert ponto["vector"] == [0.1, 0.2]


def test_prompt_recusa_inventar():
    registro = Registro("1", "a.md", "A", 0, "conteúdo", "h", [0.1])
    sistema, usuario = montar_mensagens("Qual é o CNPJ?", [registro])
    assert RECUSA in sistema
    assert "Não invente" in sistema
    assert "conhecimento externo" in sistema
    assert "[a.md#0]" in usuario


def test_citacao_inventada_nao_entra_na_lista():
    registro = Registro("1", "notas/real.md", "Real", 0, "fato", "h", [])
    citacoes = casar_citacoes(
        "Inventei [notas/fantasia.md#0] e usei [notas/real.md#0].",
        [registro],
    )
    assert [item["caminho"] for item in citacoes] == ["notas/real.md"]


def test_sem_notas_nao_chama_o_modelo(tmp_path: Path):
    provedor = ProvedorFalso("não deveria")
    saida = _servico(tmp_path, provedor).perguntar("Qual é o CNPJ da empresa?")
    assert saida["resposta"] == RECUSA
    assert provedor.chamadas == []
    assert saida["citacoes"] == []


def test_resposta_cita_o_caminho(tmp_path: Path):
    (tmp_path / "curso.md").write_text(
        "# Curso\n\nO laboratório usa RAG nas notas do corpus de exemplo.",
        encoding="utf-8",
    )
    (tmp_path / "bolo.md").write_text(
        "# Bolo\n\nReceita de bolo de cenoura com cobertura de chocolate.",
        encoding="utf-8",
    )

    def responder(prompt, sistema):
        assert RECUSA in (sistema or "")
        assert "Não invente" in (sistema or "")
        return "O laboratório usa RAG nas notas do corpus [curso.md#0]."

    servico = _servico(tmp_path, ProvedorFalso(responder))
    relatorio = servico.indexar()
    assert relatorio["notas"] == 2
    saida = servico.perguntar("O que o laboratório usa nas notas?")
    assert "[curso.md#0]" in saida["resposta"]
    assert saida["citacoes"][0]["caminho"] == "curso.md"
    assert saida["trechos"]


def test_reindexacao_incremental(tmp_path: Path):
    (tmp_path / "a.md").write_text("# A\n\ntexto alpha solar", encoding="utf-8")
    (tmp_path / "b.md").write_text("# B\n\ntexto beta bolo", encoding="utf-8")
    servico = _servico(tmp_path, ProvedorFalso("ok"))
    primeiro = servico.indexar()
    assert primeiro["incluidas"] == 2
    segundo = servico.indexar()
    assert segundo["incluidas"] == 0
    assert segundo["inalteradas"] == 2
    assert segundo["trechos_gravados"] == 0
    (tmp_path / "b.md").write_text("# B\n\ntexto beta bolo alterado", encoding="utf-8")
    terceiro = servico.indexar()
    assert terceiro["incluidas"] == 1
    assert terceiro["inalteradas"] == 1
    de_b = [registro for registro in servico.armazen.registros if registro.caminho == "b.md"]
    assert de_b
    assert all("alterado" in registro.texto for registro in de_b)
    (tmp_path / "b.md").unlink()
    quarto = servico.indexar()
    assert quarto["removidas"] == 1
    assert all(registro.caminho != "b.md" for registro in servico.armazen.registros)


def test_vault_de_exemplo_indexa():
    raiz = Path(__file__).resolve().parents[2] / "dados" / "vault"
    servico = _servico(raiz, ProvedorFalso("ok"))
    # O config aponta para raiz, mas _servico recria o config com tmp. Ajusta o caminho.
    servico.config = Config(
        vault_caminho=raiz,
        vault_repo="",
        vault_token=None,
        vault_clonar=False,
        qdrant_url="http://127.0.0.1:9",
        qdrant_colecao="exemplo",
        embedding_modelo="falso",
    )
    relatorio = servico.indexar()
    assert relatorio["notas"] >= 4
