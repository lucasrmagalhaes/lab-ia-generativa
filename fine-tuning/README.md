# Ajuste fino com QLoRA

Classifica e-mails fictícios em cinco categorias: pessoal, trabalho, financeiro, newsletter, urgente. O modelo base é o `Qwen/Qwen2.5-0.5B-Instruct`, com QLoRA em 4 bits (`r=8`, `lora_alpha=16`, módulos de atenção e do MLP).

## Quando este treino cabe

Pergunta sobre o conteúdo das notas cabe no `rag-vault`, que cita o arquivo. Este ajuste cabe quando a saída é um rótulo fechado, como a categoria do e-mail.

O dataset de exemplo está em `dados/emails.csv`. São 25 textos inventados, cinco por categoria, sem caixa de entrada real. O repositório não guarda métrica de um treino executado.

## Onde treinar

O treino pede GPU NVIDIA (bitsandbytes e CUDA). Sem CUDA, `treinar_qlora.py` termina com código 2. Abra o notebook no Google Colab gratuito, com a T4:

`notebooks/ajuste_qlora_emails.ipynb`

No Colab, clone a URL pública deste repositório. Não cole token no notebook.

```bash
cd lab-ia-generativa/fine-tuning
pip install -r requirements.txt
python treinar_qlora.py --somente-checar
python treinar_qlora.py --passos 40 --saida modelo-emails
```

`--somente-checar` valida o CSV e não baixa modelo. Dá para rodar em qualquer máquina e na suíte de testes.

## Conferir localmente

Na raiz do repositório:

```bash
pytest fine-tuning/tests
```
