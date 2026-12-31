# Ajuste fino com QLoRA

Classifica e-mails fictícios em cinco categorias: pessoal, trabalho, financeiro, newsletter, urgente. O modelo base é o `Qwen/Qwen2.5-0.5B-Instruct`, com QLoRA em 4 bits (`r=8`, `lora_alpha=16`, módulos de atenção e do MLP).

## Quando este treino cabe

Pergunta sobre o conteúdo das notas cabe no `rag-vault`, que cita o arquivo. Este ajuste cabe quando a saída é um rótulo fechado, como a categoria do e-mail.

O dataset de exemplo está em `dados/emails.csv`. São 25 textos inventados, cinco por categoria, sem caixa de entrada real.

## O que foi treinado de verdade

Nada que dê para conferir aqui. O repositório tem o código, a configuração e o dataset, mas nenhum adaptador, log ou métrica de treino. O notebook está sem saídas.

O que foi verificado, sem treinar: o CSV passa na validação, e a configuração LoRA carrega num Qwen2 minúsculo de pesos aleatórios, na CPU, com transformers 5.27.1 e peft 0.22.0. A quantização em 4 bits e o treino em si pedem CUDA e não foram testados.

O treino usa os 25 e-mails, sem separar validação. Por isso ele demonstra o processo e não permite falar em acurácia. Para medir, reserve e-mails que o modelo nunca viu.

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
