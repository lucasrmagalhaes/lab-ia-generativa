import json
import re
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


def test_exemplo_do_notebook_nao_repete_o_treino():
    """Testar com um e-mail quase igual a um do CSV faria o adaptador parecer melhor do que é."""

    caminho = CAMINHO_PADRAO.parents[1] / "notebooks" / "ajuste_qlora_emails.ipynb"
    celulas = json.loads(caminho.read_text(encoding="utf-8"))["cells"]
    codigo = "".join("".join(c["source"]) for c in celulas if c["cell_type"] == "code")
    palavras = _palavras(" ".join(re.findall(r'(?:assunto|corpo)="([^"]+)"', codigo)))
    assert len(palavras) >= 5
    for exemplo in carregar_emails(CAMINHO_PADRAO):
        comuns = palavras & _palavras(f"{exemplo.assunto} {exemplo.corpo}")
        assert len(comuns) <= 1, (exemplo.assunto, comuns)


def _palavras(texto: str) -> set[str]:
    return {p for p in re.findall(r"[a-zà-ú]+", texto.lower()) if len(p) > 3}


def test_config_lora_carrega_num_qwen_minusculo():
    """Só roda onde peft e transformers existem. Pesos aleatórios, na CPU, sem baixar nada."""

    pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    ajuste = config_qlora()
    base = transformers.Qwen2ForCausalLM(
        transformers.Qwen2Config(
            vocab_size=64, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        )
    )
    campos = ("r", "lora_alpha", "lora_dropout", "bias", "task_type", "target_modules")
    modelo = peft.get_peft_model(base, peft.LoraConfig(**{campo: ajuste[campo] for campo in campos}))
    com_lora = {nome.split(".lora_A")[0].split(".")[-1] for nome, _ in modelo.named_parameters() if "lora_A" in nome}
    assert com_lora == set(MODULOS_ALVO)
