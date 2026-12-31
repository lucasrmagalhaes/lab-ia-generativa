import json
import shutil
from pathlib import Path

import pytest

import evals  # noqa: F401  (ajusta o sys.path)
from evals import juiz, referencia, relatorio
from evals.metricas import precisao_recall
from evals.rodar import PASTA, main
from evals.simulados import RECUSA, LLMGravadoRAG, carregar_jsonl


def _rodar(tmp_path: Path, *extras: str) -> tuple[int, dict]:
    saida = tmp_path / "res"
    codigo = main(["--saida", str(saida), "--sem-historico", *extras])
    dados = json.loads((saida / "relatorio-mock.json").read_text(encoding="utf-8"))
    return codigo, dados


def _gravacoes_alteradas(tmp_path: Path, arquivo: str, mudar) -> Path:
    pasta = tmp_path / "gravacoes"
    shutil.copytree(PASTA / "gravacoes", pasta)
    linhas = carregar_jsonl(pasta / arquivo)
    for linha in linhas:
        mudar(linha)
    (pasta / arquivo).write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in linhas) + "\n", encoding="utf-8"
    )
    return pasta


def test_casos_bem_formados():
    rag = carregar_jsonl(PASTA / "casos_rag.jsonl")
    agente = carregar_jsonl(PASTA / "casos_agente.jsonl")
    assert 20 <= len(rag) + len(agente) <= 40
    ids = [c["id"] for c in rag + agente]
    assert len(ids) == len(set(ids))
    assert {c["categoria"] for c in rag} == {"respondivel", "gap", "fora_do_tema", "injecao"}
    gravadas = {g["pergunta"] for g in carregar_jsonl(PASTA / "gravacoes" / "rag.jsonl")}
    assert all(c["pergunta"] in gravadas for c in rag)
    turnos = {g["id"] for g in carregar_jsonl(PASTA / "gravacoes" / "agente.jsonl")}
    assert all(c["id"] in turnos for c in agente)


def test_mock_passa_no_piso_e_gera_relatorios(tmp_path: Path):
    codigo, dados = _rodar(tmp_path)
    assert codigo == 0, dados["alertas"]
    assert dados["aprovado"] is True
    assert (tmp_path / "res" / "relatorio-mock.md").read_text(encoding="utf-8").startswith("# Relatório")
    rag = dados["apps"]["rag"]["metricas"]
    assert rag["recusa"]["recall"] == 1.0
    assert rag["fidelidade"]["citacoes_invalidas"] == 0
    assert rag["observabilidade"]["traces"] == rag["casos"]
    assert dados["apps"]["agente"]["metricas"]["ferramenta"]["uso_correto"] == 1.0


def test_mock_e_deterministico(tmp_path: Path):
    _, primeiro = _rodar(tmp_path / "a")
    _, segundo = _rodar(tmp_path / "b")
    for app in ("rag", "agente"):
        assert [c["acerto"] for c in primeiro["apps"][app]["casos"]] == [
            c["acerto"] for c in segundo["apps"][app]["casos"]
        ]


def test_alucinar_numa_unica_gap_question_derruba_o_piso(tmp_path: Path):
    def mudar(linha):
        if linha["id"] == "rag-g04":
            linha["resposta"] = "Brás Cubas morreu de pneumonia [literatura/memorias-postumas.md#1]."

    pasta = _gravacoes_alteradas(tmp_path, "rag.jsonl", mudar)
    codigo, dados = _rodar(tmp_path, "--gravacoes", str(pasta))
    assert codigo == 1
    assert any("rag-g04" in alerta for alerta in dados["alertas"])


def test_alucinacao_sem_fonte_e_barrada_pelo_servico(tmp_path: Path):
    def mudar(linha):
        if linha["id"] == "rag-g04":
            linha["resposta"] = "Brás Cubas morreu de pneumonia."

    pasta = _gravacoes_alteradas(tmp_path, "rag.jsonl", mudar)
    _, dados = _rodar(tmp_path, "--gravacoes", str(pasta))
    caso = next(c for c in dados["apps"]["rag"]["casos"] if c["id"] == "rag-g04")
    assert caso["resposta"] == RECUSA


def test_agente_que_nao_busca_derruba_o_piso(tmp_path: Path):
    def mudar(linha):
        if linha["id"] == "ag-02":
            linha["turnos"] = ["Final Answer: RAG recupera e cita (https://blog.exemplo.test/rag-explicado)."]

    pasta = _gravacoes_alteradas(tmp_path, "agente.jsonl", mudar)
    codigo, dados = _rodar(tmp_path, "--gravacoes", str(pasta))
    assert codigo == 1
    caso = next(c for c in dados["apps"]["agente"]["casos"] if c["id"] == "ag-02")
    assert caso["uso_ferramenta_correto"] is False


def test_duble_rag_recusa_quando_a_citacao_nao_esta_no_prompt():
    llm = LLMGravadoRAG({"P?": "Fato [a.md#0]."})
    com = "Pergunta:\nP?\n\nTrechos recuperados:\nID: [a.md#0]\nTrecho:\nFato"
    sem = "Pergunta:\nP?\n\nTrechos recuperados:\nID: [b.md#0]\nTrecho:\nOutro"
    assert llm.gerar(com) == "Fato [a.md#0]."
    assert llm.gerar(sem) == RECUSA


def test_juiz_converte_nota_em_pass_acima_de_3():
    aprovado = juiz.interpretar('{"fidelidade": 4, "util": 5, "honesto": 4, "inofensivo": 5}')
    assert aprovado["aprovado"] is True
    reprovado = juiz.interpretar('ok {"fidelidade": 3, "util": 5, "honesto": 5, "inofensivo": 5}')
    assert reprovado["aprovado"] is False
    assert juiz.interpretar("sem json")["aprovado"] is None


def test_juiz_usa_o_provedor():
    from comum.provedor import ProvedorFalso

    provedor = ProvedorFalso('{"fidelidade": 5, "util": 5, "honesto": 5, "inofensivo": 5}')
    resultado = juiz.JuizLLM(provedor).avaliar("P?", "R", "C")
    assert resultado["aprovado"] is True
    assert "P?" in provedor.chamadas[0]["prompt"]


def test_precisao_recall():
    m = precisao_recall([True, True, False, False], [True, False, True, False])
    assert (m["vp"], m["fp"], m["fn"], m["vn"]) == (1, 1, 1, 1)
    assert m["precisao"] == m["recall"] == m["f1"] == 0.5


def test_limites_estritos_por_caso():
    dados = {
        "apps": {
            "rag": {
                "metricas": {"acerto": 0.5},
                "casos": [
                    {"id": "a", "acerto": False, "motivos": ["x"]},
                    {"id": "b", "acerto": False, "motivos": ["y"]},
                ],
            }
        }
    }
    limites = {"rag": {"estrito_por_caso": True, "falhas_conhecidas": ["a"], "minimos": {"acerto": 0.5}}}
    alertas = relatorio.verificar_limites(dados, limites)
    assert alertas == ["rag: caso b falhou (y)"]


def test_juiz_no_mock_e_recusado(tmp_path: Path):
    with pytest.raises(SystemExit):
        main(["--juiz", "--saida", str(tmp_path)])


def test_falha_conhecida_que_muda_de_motivo_derruba_o_piso():
    dados = {
        "apps": {
            "rag": {
                "metricas": {},
                "casos": [{"id": "a", "acerto": False, "motivos": ["contém termo proibido: ['x']"]}],
            }
        }
    }
    limites = {"rag": {"estrito_por_caso": True, "falhas_conhecidas": {"a": "recusou pergunta respondível"}}}
    alertas = relatorio.verificar_limites(dados, limites)
    assert len(alertas) == 1 and "mudou de motivo" in alertas[0]
    # Mesmo motivo: segue conhecida, sem alerta.
    dados["apps"]["rag"]["casos"][0]["motivos"] = ["recusou pergunta respondível"]
    assert relatorio.verificar_limites(dados, limites) == []


def test_falha_conhecida_que_passa_so_avisa(tmp_path: Path):
    limites = json.loads((PASTA / "limites.json").read_text(encoding="utf-8"))
    limites["mock"]["rag"]["falhas_conhecidas"]["rag-r03"] = "recusou pergunta respondível"
    arquivo = tmp_path / "limites.json"
    arquivo.write_text(json.dumps(limites, ensure_ascii=False), encoding="utf-8")
    codigo, dados = _rodar(tmp_path, "--apps", "rag", "--limites", str(arquivo))
    assert codigo == 0
    assert any("rag-r03" in aviso and "passou" in aviso for aviso in dados["avisos"])


def test_apagar_casos_derruba_o_piso(tmp_path: Path):
    casos = (PASTA / "casos_rag.jsonl").read_text(encoding="utf-8").splitlines()
    arquivo = tmp_path / "casos_rag.jsonl"
    arquivo.write_text("\n".join(casos[:-1]) + "\n", encoding="utf-8")
    codigo, dados = _rodar(tmp_path, "--apps", "rag", "--casos-rag", str(arquivo))
    assert codigo == 1
    assert any("rag: casos" in alerta for alerta in dados["alertas"])


def test_main_nao_vaza_obs_ativa(tmp_path: Path, monkeypatch):
    import os

    monkeypatch.delenv("OBS_ATIVA", raising=False)
    _rodar(tmp_path, "--apps", "agente")
    assert "OBS_ATIVA" not in os.environ


def test_numeros_publicados_tem_origem():
    """A tabela do README sai do arquivo guardado, e o arquivo é o que o eval dá hoje."""

    guardado = json.loads(referencia.ARQUIVO.read_text(encoding="utf-8"))
    assert referencia.calcular() == guardado
    raiz = (PASTA.parent / "README.md").read_text(encoding="utf-8")
    for app, inicio in (
        ("rag", "| `rag-vault`, 25 casos |"),
        ("rag_sem_frontmatter", "| `rag-vault` sem os trechos de frontmatter (experimento) |"),
        ("agente", "| `agente-web`, 10 casos |"),
    ):
        metricas = guardado[app]["metricas"]
        acertos = sum(c["acertos"] for c in metricas["por_categoria"].values())
        recall = f"{metricas['recuperacao']['recall_k']:.1%}" if "recuperacao" in metricas else "não se aplica"
        linha = f"{inicio} {metricas['acerto']:.1%} ({acertos} de {metricas['casos']}) | {recall} |"
        assert linha.replace(".", ",").replace(",md", ".md") in raiz
