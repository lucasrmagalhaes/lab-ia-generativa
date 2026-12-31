import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from comum import observabilidade as obs
from comum.embeddings import EmbeddingsDeterministicos
from comum.provedor import ProvedorFalso, ProvedorGemini

from agente_web.agente import pesquisar_tema
from rag_vault.api import criar_aplicacao
from rag_vault.armazen import ArmazenMemoria
from rag_vault.config import Config
from rag_vault.servico import ServicoRAG

CHAVE_FALSA = "AIza" + "X" * 35


def _servico(tmp_path: Path, provedor) -> ServicoRAG:
    return ServicoRAG(
        armazen=ArmazenMemoria(),
        embeddings=EmbeddingsDeterministicos(),
        provedor=provedor,
        config=Config(
            vault_caminho=tmp_path,
            vault_repo="",
            vault_token=None,
            vault_clonar=False,
            qdrant_url="http://127.0.0.1:9",
            qdrant_colecao="teste",
            embedding_modelo="falso",
        ),
    )


def _por_nome(registros):
    return {r["nome"]: r for r in registros if r["evento"] == "span"}


def test_spans_aninhados_no_mesmo_trace():
    with obs.coletar() as registros:
        with obs.trace("raiz", "requisicao") as raiz:
            with obs.span("filho", "recuperacao") as filho:
                filho.definir(n=2)
    spans = _por_nome(registros)
    assert spans["filho"]["trace_id"] == spans["raiz"]["trace_id"] == raiz.trace_id
    assert spans["filho"]["parent_span_id"] == spans["raiz"]["span_id"]
    assert spans["raiz"]["parent_span_id"] is None
    assert spans["filho"]["atributos"]["n"] == 2
    assert len(raiz.trace_id) == 32


def test_erro_marca_status_e_propaga():
    with obs.coletar() as registros:
        with pytest.raises(ValueError):
            with obs.trace("raiz"):
                raise ValueError("quebrou")
    assert registros[0]["status"] == "erro"
    assert "quebrou" in registros[0]["erro"]


def test_desligado_nao_grava_arquivo(tmp_path, monkeypatch):
    arquivo = tmp_path / "obs.jsonl"
    monkeypatch.setenv("OBS_ATIVA", "0")
    monkeypatch.setenv("OBS_ARQUIVO", str(arquivo))
    with obs.trace("raiz") as raiz:
        raiz.definir(x=1)
    assert raiz is obs.SPAN_NULO
    assert not arquivo.exists()


def test_arquivo_jsonl_e_conteudo_oculto_por_padrao(tmp_path, monkeypatch):
    arquivo = tmp_path / "obs.jsonl"
    monkeypatch.setenv("OBS_ARQUIVO", str(arquivo))
    monkeypatch.delenv("OBS_CONTEUDO", raising=False)
    with obs.trace("raiz") as raiz:
        raiz.definir(entrada=obs.resumo_texto("pergunta sigilosa"))
    linha = json.loads(arquivo.read_text(encoding="utf-8").strip())
    assert linha["atributos"]["entrada"]["chars"] == len("pergunta sigilosa")
    assert "texto" not in linha["atributos"]["entrada"]
    assert "sigilosa" not in arquivo.read_text(encoding="utf-8")


def test_conteudo_ligado_mascara_segredo(monkeypatch):
    monkeypatch.setenv("OBS_CONTEUDO", "1")
    resumo = obs.resumo_texto(f"minha chave {CHAVE_FALSA} e api_key=abc123 e fulano@exemplo.test")
    assert CHAVE_FALSA not in resumo["texto"]
    assert "abc123" not in resumo["texto"]
    assert "fulano@exemplo.test" not in resumo["texto"]
    assert "[MASCARADO]" in resumo["texto"]


def test_gemini_registra_usage_metadata_e_custo_sem_vazar_chave():
    def responder(pedido: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "oi"}]}}],
                "usageMetadata": {
                    "promptTokenCount": 1000,
                    "candidatesTokenCount": 200,
                    "thoughtsTokenCount": 50,
                    "totalTokenCount": 1250,
                },
            },
        )

    cliente = httpx.Client(transport=httpx.MockTransport(responder))
    provedor = ProvedorGemini(api_key=CHAVE_FALSA, modelo="gemini-3.5-flash-lite", cliente=cliente)
    with obs.coletar() as registros:
        with obs.trace("raiz") as raiz:
            assert provedor.gerar("pergunta") == "oi"
    geracao = _por_nome(registros)["llm.gerar"]["atributos"]
    assert geracao["tokens_entrada"] == 1000
    assert geracao["tokens_saida"] == 250
    assert geracao["tokens_estimados"] is False
    # 1000 * 0,30 + 250 * 2,50 por milhão
    assert geracao["custo_usd"] == pytest.approx(0.000925)
    assert raiz.totais["chamadas_llm"] == 1
    assert CHAVE_FALSA not in json.dumps(registros)


def test_falso_estima_tokens():
    with obs.coletar() as registros:
        ProvedorFalso("abcdefgh").gerar("1234")
    atributos = registros[0]["atributos"]
    assert atributos["tokens_estimados"] is True
    assert atributos["tokens_saida"] == 2
    assert atributos["custo_usd"] == 0


def test_rag_gera_spans_de_recuperacao_e_geracao(tmp_path: Path):
    (tmp_path / "a.md").write_text("# A\n\nO laboratório usa RAG.", encoding="utf-8")
    servico = _servico(tmp_path, ProvedorFalso("O laboratório usa RAG [a.md#0] [b.md#9]."))
    servico.indexar()
    with obs.coletar() as registros:
        servico.perguntar("O que o laboratório usa?")
    spans = _por_nome(registros)
    for nome in ("rag.perguntar", "rag.recuperacao", "rag.embedding_pergunta", "rag.geracao", "llm.gerar"):
        assert nome in spans
    assert spans["llm.gerar"]["parent_span_id"] == spans["rag.geracao"]["span_id"]
    raiz = spans["rag.perguntar"]
    assert raiz["atributos"]["citacoes_fora_dos_trechos"] == 1
    assert raiz["atributos"]["recusou"] is False
    assert raiz["totais"]["chamadas_llm"] == 1
    # Caminho de nota é dado do usuário: no padrão só o hash vai para o trace.
    assert spans["rag.recuperacao"]["atributos"]["ids"] == obs.identificadores(["a.md#0"])
    assert "a.md" not in json.dumps(registros)


def test_ids_e_urls_em_claro_so_com_conteudo(monkeypatch):
    assert obs.identificadores(["Pessoal/saude.md#0"])[0] != "Pessoal/saude.md#0"
    monkeypatch.setenv("OBS_CONTEUDO", "1")
    assert obs.identificadores(["Pessoal/saude.md#0"]) == ["Pessoal/saude.md#0"]


def test_falha_da_telemetria_nao_derruba_a_geracao(monkeypatch):
    def quebrar(registro):
        raise TypeError("serializador quebrado")

    monkeypatch.setattr(obs, "_emitir_sem_proteger", quebrar)
    with obs.trace("raiz"):
        assert ProvedorFalso("ok").gerar("p") == "ok"


def test_usage_metadata_estranho_nao_derruba_o_gemini():
    def responder(pedido: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "oi"}]}}],
                "usageMetadata": {"promptTokenCount": "muitos"},
            },
        )

    cliente = httpx.Client(transport=httpx.MockTransport(responder))
    provedor = ProvedorGemini(api_key=CHAVE_FALSA, modelo="gemini-3.5-flash-lite", cliente=cliente)
    with obs.coletar() as registros:
        assert provedor.gerar("pergunta") == "oi"
    assert registros[0]["status"] == "ok"
    assert registros[0]["atributos"]["uso_indisponivel"] is True


def test_api_devolve_trace_id(tmp_path: Path):
    (tmp_path / "a.md").write_text("# A\n\nTexto.", encoding="utf-8")
    cliente = TestClient(criar_aplicacao(_servico(tmp_path, ProvedorFalso("Texto [a.md#0]."))))
    cliente.post("/indexar", json={})
    with obs.coletar() as registros:
        resposta = cliente.post("/perguntar", json={"pergunta": "Texto?"})
    assert resposta.status_code == 200
    trace_id = resposta.headers["X-Trace-Id"]
    assert {r["trace_id"] for r in registros} == {trace_id}


def test_agente_aninha_ferramenta_e_conta_buscas():
    class Roteiro:
        nome = "roteiro"

        def gerar(self, prompt, sistema=None, temperatura=0.2):
            if "https://" in prompt:
                return "ok\nFinal Answer: Resumo com https://exemplo.test/a"
            return "buscar\nAction: buscar_web\nAction Input: tema"

    def buscador(consulta):
        return [{"titulo": "A", "url": "https://exemplo.test/a", "trecho": "t"}]

    with obs.coletar() as registros:
        pesquisar_tema("tema de teste", Roteiro(), buscador)
    spans = _por_nome(registros)
    raiz = spans["agente.pesquisar"]
    assert spans["ferramenta.buscar_web"]["trace_id"] == raiz["trace_id"]
    assert spans["ferramenta.buscar_web"]["atributos"]["urls"] == obs.identificadores(["https://exemplo.test/a"])
    assert raiz["atributos"]["chamadas_busca"] == 1
    passos = [r for r in registros if r["nome"] == "agente.passo_llm"]
    assert len(passos) == 2
    assert all(p["trace_id"] == raiz["trace_id"] for p in passos)


def test_alerta_de_latencia(monkeypatch):
    monkeypatch.setenv("OBS_LIMITE_LATENCIA_MS", "0")
    with obs.coletar() as registros:
        with obs.trace("lento"):
            pass
    assert registros[-1]["evento"] == "alerta"
