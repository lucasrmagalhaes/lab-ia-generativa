from pathlib import Path

import pytest

from treinar_qlora import (
    CAMINHO_PADRAO,
    CATEGORIAS,
    MODULOS_ALVO,
    carregar_emails,
    config_qlora,
    main,
    montar_texto_treino,
    validar,
)


def test_dataset_de_exemplo_cobre_as_categorias():
    exemplos = carregar_emails(CAMINHO_PADRAO)
    assert validar(exemplos) == []
    assert set(exemplo.categoria for exemplo in exemplos) == set(CATEGORIAS)
    for categoria in CATEGORIAS:
        assert sum(exemplo.categoria == categoria for exemplo in exemplos) >= 4


def test_texto_de_treino_pede_so_a_categoria():
    exemplo = carregar_emails(CAMINHO_PADRAO)[0]
    texto = montar_texto_treino(exemplo)
    assert exemplo.assunto in texto
    assert "Responda somente com a categoria" in texto
    assert texto.strip().endswith(exemplo.categoria)
    sem_rotulo = montar_texto_treino(exemplo, incluir_rotulo=False)
    assert not sem_rotulo.strip().endswith(exemplo.categoria)


def test_config_qlora_aponta_para_o_qwen_pequeno():
    ajuste = config_qlora()
    assert ajuste["modelo"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert ajuste["bits"] == 4
    assert ajuste["target_modules"] == list(MODULOS_ALVO)


def test_somente_checar_nao_baixa_modelo(capsys):
    assert main(["--dados", str(CAMINHO_PADRAO), "--somente-checar"]) == 0
    saida = capsys.readouterr().out
    assert "Checagem concluída" in saida
    assert "rag-vault" in saida


def test_sem_gpu_explica_colab_e_o_rag(capsys):
    codigo = main(["--dados", str(CAMINHO_PADRAO), "--saida", "modelo-emails"])
    assert codigo == 2
    erro = capsys.readouterr().err
    assert "Colab" in erro
    assert "rag-vault" in erro


def test_categoria_invalida(tmp_path: Path):
    caminho = tmp_path / "ruim.csv"
    caminho.write_text("assunto,corpo,categoria\nOi,texto,spam\n", encoding="utf-8")
    exemplos = carregar_emails(caminho)
    erros = validar(exemplos)
    assert erros
    assert main(["--dados", str(caminho), "--somente-checar"]) == 1
