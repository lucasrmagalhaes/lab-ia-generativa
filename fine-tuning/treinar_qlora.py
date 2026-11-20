"""Ajuste fino QLoRA de um modelo pequeno para classificar e-mails.

A tarefa é fechada: a saída é uma categoria. Pergunta aberta sobre as notas
do vault deve ir antes para o rag-vault. Ajuste fino não é o lugar de ensinar
fatos novos.

O treino em 4 bits precisa de GPU NVIDIA. Rode o notebook no Google Colab
gratuito. Sem CUDA, este script recusa treinar.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import csv

CATEGORIAS = ("pessoal", "trabalho", "financeiro", "newsletter", "urgente")
MODELO_PADRAO = "Qwen/Qwen2.5-0.5B-Instruct"
MODULOS_ALVO = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
CAMINHO_PADRAO = Path(__file__).resolve().parent / "dados" / "emails.csv"


class SistemaErro(RuntimeError):
    """O ambiente não serve para o treino QLoRA."""


class ExemploEmail:
    def __init__(self, assunto: str, corpo: str, categoria: str, identificador: str = "") -> None:
        self.assunto = assunto.strip()
        self.corpo = corpo.strip()
        self.categoria = categoria.strip().lower()
        self.identificador = identificador.strip()


def carregar_emails(caminho: Path) -> list[ExemploEmail]:
    with Path(caminho).open(encoding="utf-8", newline="") as arquivo:
        leitor = csv.DictReader(arquivo)
        esperadas = {"assunto", "corpo", "categoria"}
        if not leitor.fieldnames or not esperadas <= set(leitor.fieldnames):
            raise ValueError(
                "O CSV precisa das colunas assunto, corpo e categoria. "
                f"Encontrei: {leitor.fieldnames}"
            )
        exemplos = []
        for linha in leitor:
            exemplos.append(
                ExemploEmail(
                    assunto=linha.get("assunto") or "",
                    corpo=linha.get("corpo") or "",
                    categoria=linha.get("categoria") or "",
                    identificador=(linha.get("id") or "").strip(),
                )
            )
    return exemplos


def validar(exemplos: list[ExemploEmail]) -> list[str]:
    erros = []
    if not exemplos:
        erros.append("O dataset está vazio.")
    for posicao, exemplo in enumerate(exemplos, start=1):
        if not exemplo.assunto or not exemplo.corpo:
            erros.append(f"Linha {posicao}: assunto e corpo são obrigatórios.")
        if exemplo.categoria not in CATEGORIAS:
            erros.append(
                f"Linha {posicao}: categoria {exemplo.categoria!r} fora da lista "
                f"{', '.join(CATEGORIAS)}."
            )
    return erros


def contagem(exemplos: list[ExemploEmail]) -> dict[str, int]:
    return dict(Counter(exemplo.categoria for exemplo in exemplos))


def montar_texto_treino(exemplo: ExemploEmail, incluir_rotulo: bool = True) -> str:
    categorias = ", ".join(CATEGORIAS)
    texto = (
        "### Instrução\n"
        "Classifique o e-mail em uma única categoria: "
        f"{categorias}.\n"
        "Responda somente com a categoria, sem explicação.\n\n"
        "### E-mail\n"
        f"Assunto: {exemplo.assunto}\n"
        f"Corpo: {exemplo.corpo}\n\n"
        "### Categoria\n"
    )
    if incluir_rotulo:
        texto += exemplo.categoria
    return texto


def config_qlora(modelo: str = MODELO_PADRAO) -> dict:
    return {
        "modelo": modelo,
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": list(MODULOS_ALVO),
        "bits": 4,
        "quant_type": "nf4",
    }


def descrever(exemplos: list[ExemploEmail]) -> str:
    linhas = ["Dataset de e-mails para QLoRA", f"Exemplos: {len(exemplos)}"]
    totais = contagem(exemplos)
    for categoria in CATEGORIAS:
        linhas.append(f"- {categoria}: {totais.get(categoria, 0)}")
    linhas.append(
        "Se a tarefa for responder com base nas notas, use o rag-vault antes deste treino."
    )
    return "\n".join(linhas)


def treinar(exemplos: list[ExemploEmail], saida: Path, modelo: str, passos: int) -> None:
    """Roda QLoRA. Só é chamado quando o usuário pede treino de verdade."""

    try:
        import torch
    except ImportError as exc:
        raise SistemaErro(
            "As dependências de treino não estão instaladas. "
            "Abra fine-tuning/notebooks/ajuste_qlora_emails.ipynb no Google Colab gratuito. "
            "Este treino pede CUDA. "
            "Para perguntas sobre as notas, use o rag-vault antes de pensar em ajuste fino."
        ) from exc
    if not torch.cuda.is_available():
        raise SistemaErro(
            "QLoRA em 4 bits precisa de uma GPU NVIDIA com CUDA. "
            "Use o notebook no Google Colab gratuito (GPU T4). "
            "Sem essa GPU, o script para aqui. "
            "Para perguntas sobre as notas, use o rag-vault antes de pensar em ajuste fino."
        )
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    ajuste = config_qlora(modelo)
    tokenizer = AutoTokenizer.from_pretrained(ajuste["modelo"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantizacao = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=ajuste["quant_type"],
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    modelo_base = AutoModelForCausalLM.from_pretrained(
        ajuste["modelo"],
        quantization_config=quantizacao,
        device_map="auto",
    )
    modelo_base.config.use_cache = False
    modelo_base = prepare_model_for_kbit_training(modelo_base)
    lora = LoraConfig(
        r=ajuste["r"],
        lora_alpha=ajuste["lora_alpha"],
        lora_dropout=ajuste["lora_dropout"],
        bias=ajuste["bias"],
        task_type=ajuste["task_type"],
        target_modules=ajuste["target_modules"],
    )
    modelo_peft = get_peft_model(modelo_base, lora)
    dataset = Dataset.from_list(
        [{"text": montar_texto_treino(exemplo)} for exemplo in exemplos]
    )

    def tokenizar(lote):
        saida_tokens = tokenizer(
            lote["text"],
            truncation=True,
            max_length=384,
            padding="max_length",
        )
        rotulos = []
        for ids, mascara in zip(saida_tokens["input_ids"], saida_tokens["attention_mask"]):
            rotulos.append([identificador if marca == 1 else -100 for identificador, marca in zip(ids, mascara)])
        saida_tokens["labels"] = rotulos
        return saida_tokens

    tokenizado = dataset.map(tokenizar, batched=True, remove_columns=["text"])
    argumentos = TrainingArguments(
        output_dir=str(saida),
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        max_steps=passos,
        learning_rate=2e-4,
        logging_steps=5,
        save_strategy="no",
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        report_to="none",
    )
    treinador = Trainer(model=modelo_peft, args=argumentos, train_dataset=tokenizado)
    treinador.train()
    saida.mkdir(parents=True, exist_ok=True)
    modelo_peft.save_pretrained(saida)
    tokenizer.save_pretrained(saida)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Confere o dataset e, só com GPU NVIDIA, treina QLoRA no Qwen2.5-0.5B."
    )
    parser.add_argument("--dados", type=Path, default=CAMINHO_PADRAO)
    parser.add_argument("--saida", type=Path, default=Path("modelo-emails"))
    parser.add_argument("--modelo", default=MODELO_PADRAO)
    parser.add_argument("--passos", type=int, default=40)
    parser.add_argument(
        "--somente-checar",
        action="store_true",
        help="Valida o CSV e lista as categorias, sem baixar modelo e sem treinar.",
    )
    args = parser.parse_args(argv)
    if not args.dados.exists():
        print(f"Arquivo não encontrado: {args.dados}", file=sys.stderr)
        return 1
    try:
        exemplos = carregar_emails(args.dados)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    erros = validar(exemplos)
    print(descrever(exemplos))
    if erros:
        print("Erros:", file=sys.stderr)
        for erro in erros:
            print(f"- {erro}", file=sys.stderr)
        return 1
    if args.somente_checar:
        print("Checagem concluída. Nenhum modelo foi baixado.")
        return 0
    if args.passos < 1:
        print("O número de passos precisa ser positivo.", file=sys.stderr)
        return 1
    try:
        treinar(exemplos, args.saida, args.modelo, args.passos)
    except SistemaErro as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"Adaptador salvo em {args.saida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
