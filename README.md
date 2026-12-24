# Laboratório de IA generativa

Portfólio de Lucas Magalhães, em português. Quatro projetos em Python mostram RAG com citação de fonte, APIs FastAPI, busca vetorial e ajuste fino com QLoRA.

O corpus versionado é público: trechos de Machado de Assis (domínio público) e uma nota técnica deste repositório. Chave de API, token e caminho de outro corpus entram só por variável de ambiente. O arquivo `.env` fica de fora do Git.

## O que cada pasta faz

| Pasta | O que faz |
| --- | --- |
| `rag-vault/` | Indexa notas Markdown no Qdrant e responde em HTTP, citando `[caminho#indice]`. Se os trechos não bastam, a frase é exatamente `Não encontrei isso no vault.` |
| `agente-web/` | Agente ReAct (LangChain) com busca DuckDuckGo. `POST /pesquisar` devolve resumo em português e as URLs que a busca retornou. |
| `busca-semantica/` | Um vetor por nota no Chroma, MMR e sugestão de `[[wikilink]]`. Não chama LLM. |
| `fine-tuning/` | QLoRA de um modelo pequeno para classificar e-mail sintético em cinco categorias. O treino pede GPU NVIDIA e está no notebook de Colab. |
| `comum/` | Provedor de LLM, embeddings locais, leitura das notas e observabilidade (traces em JSON). Os serviços importam daqui. |
| `evals/` | Golden set e eval do RAG e do agente, com modo mock no CI e piso mínimo. Ver [evals/README.md](evals/README.md). |

Pergunta sobre o conteúdo das notas cabe no `rag-vault`, porque a resposta cita o arquivo e acompanha uma nota editada. Classificar um e-mail num rótulo fechado cabe no `fine-tuning`.

## Arquitetura

```mermaid
flowchart LR
  corpus["Corpus Markdown<br/>dados/vault"]
  rag["rag-vault<br/>FastAPI"]
  qdrant[("Qdrant")]
  ui["Interface<br/>Streamlit"]
  busca["busca-semantica<br/>FastAPI"]
  chroma[("Chroma")]
  agente["agente-web<br/>FastAPI"]
  llm["Provedor de LLM<br/>variável LLM_PROVEDOR"]
  web["DuckDuckGo"]
  treino["fine-tuning<br/>QLoRA"]
  csv["emails.csv<br/>sintético"]

  corpus --> rag
  corpus --> busca
  rag --> qdrant
  rag --> llm
  ui --> rag
  busca --> chroma
  agente --> llm
  agente --> web
  csv --> treino
```

Os três serviços HTTP sobem com Docker Compose, junto com o Qdrant. A interface só fala com a API do `rag-vault`. Embeddings são locais (`paraphrase-multilingual-MiniLM-L12-v2`, CPU). O ajuste fino não entra nesse Compose: ele roda à parte, com CUDA.

A reindexação do RAG e da busca semântica compara o SHA-256 de cada arquivo. Nota igual não volta para o banco. Arquivo apagado sai do índice. `forcar: true` zera a coleção e grava de novo.

## Stack

- Python 3.11, FastAPI, Pydantic, Uvicorn, HTTPX
- Qdrant e Chroma
- sentence-transformers na CPU
- LangChain, no agente, com a biblioteca `ddgs`
- Streamlit na interface
- Provedor de LLM por HTTP: Gemini, NVIDIA NIM ou Ollama. O pacote `openai` não entra no projeto
- QLoRA com Transformers, PEFT e bitsandbytes, no modelo `Qwen/Qwen2.5-0.5B-Instruct`
- Docker Compose. As imagens de base publicam `linux/amd64` e `linux/arm64`. A roda do PyTorch nos Dockerfiles é a de CPU

## Como rodar

Os testes não pedem chave, Qdrant nem modelo de embedding.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
```

Para subir a stack:

```bash
cp .env.example .env
```

No `.env`, preencha `GEMINI_API_KEY` ou troque `LLM_PROVEDOR` para `ollama` (ou `nvidia`, com `NVIDIA_API_KEY`). O corpus de exemplo já está em `dados/vault`.

```bash
docker compose up -d --build
```

As portas padrão escutam só em `127.0.0.1`.

| Serviço | URL na própria máquina |
| --- | --- |
| Interface do corpus | http://127.0.0.1:8501 |
| API do RAG | http://127.0.0.1:8000/docs |
| Agente web | http://127.0.0.1:8001/docs |
| Busca semântica | http://127.0.0.1:8002/docs |
| Qdrant | http://127.0.0.1:6333/dashboard |

Depois da subida, a primeira indexação baixa o modelo de embedding para o volume `hf_cache`.

```bash
curl -s -X POST http://127.0.0.1:8000/indexar -H 'Content-Type: application/json' -d '{"forcar": false}'
curl -s -X POST http://127.0.0.1:8000/perguntar -H 'Content-Type: application/json' -d '{"pergunta": "Quem é o defunto autor?"}'
curl -s -X POST http://127.0.0.1:8002/indexar -H 'Content-Type: application/json' -d '{}'
curl -s -X POST http://127.0.0.1:8002/relacionadas -H 'Content-Type: application/json' -d '{"caminho": "literatura/dom-casmurro.md"}'
curl -s -X POST http://127.0.0.1:8001/pesquisar -H 'Content-Type: application/json' -d '{"tema": "RAG com banco vetorial"}'
```

Ollama, se for o provedor escolhido:

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2
```

No `.env`, `LLM_PROVEDOR=ollama`. Os containers alcançam o Ollama do host por `host.docker.internal`.

### Outro corpus

O padrão é a pasta `dados/vault`. Para apontar outra pasta, use uma cópia fora do Git e ajuste o ambiente:

```bash
VAULT_CAMINHO_HOST=/caminho/fora/do/repositorio
VAULT_CLONAR=false
```

`VAULT_CLONAR=true` só clona quando a pasta ainda não tem Markdown. Nesse caso `VAULT_REPO` é a URL HTTPS do repositório. Se o clone precisar de credencial, ela fica em `VAULT_TOKEN`, no `.env`. O token vai no cabeçalho do Git, fora da URL e da linha de comando. Não commite essa pasta nem o `.env`.

Cada serviço também lê `VAULT_CAMINHO` dentro do container (o Compose monta a pasta do host em `/dados/vault`).

### Sem Docker

Na raiz, `pip install -e .` instala o pacote `comum`. Qdrant local: `docker run -p 6333:6333 qdrant/qdrant:v1.13.4`. Exporte `QDRANT_URL`, `VAULT_CAMINHO` e a chave do provedor, instale as dependências da pasta e suba com Uvicorn, por exemplo:

```bash
uvicorn rag_vault.api:app --host 127.0.0.1 --port 8000
```

O comando roda dentro de `rag-vault/`, com o `PYTHONPATH` apontando para essa pasta. Os READMEs de `agente-web/`, `busca-semantica/` e `fine-tuning/` repetem o caminho de cada serviço. A suíte de testes usa armazenamento em memória e não precisa do Qdrant.

## Evals e observabilidade

`python -m evals`, na raiz, roda 35 casos rotulados contra o `rag-vault` e o `agente-web`. O modo padrão é mock: determinístico, sem chave e sem baixar modelo. Ele mede acerto, recusa nas gap questions, recuperação (recall@k, MRR), fidelidade das citações e, no agente, o uso da busca e as URLs citadas. Abaixo do piso de `evals/limites.json`, sai com código 1, e o CI roda esse passo. `--modo real` usa o LLM configurado e `--juiz` acrescenta um juiz com nota de 0 a 5.

Os serviços gravam um trace por requisição, em JSON, com spans de recuperação, geração e ferramenta, latência, tokens (do `usageMetadata` do Gemini, quando vem) e custo estimado. O `trace_id` volta no cabeçalho `X-Trace-Id`. Fica ligado por padrão, sem gravar o texto das perguntas; `OBS_ATIVA=0` desliga.

Métricas, piso, formato do relatório e dos traces: [evals/README.md](evals/README.md).

## Corpus de exemplo

Cinco notas em `dados/vault/`:

| Arquivo | Origem |
| --- | --- |
| `bem-vindo.md` | Nota deste repositório, com o mapa do corpus |
| `literatura/dom-casmurro.md` | Machado de Assis, domínio público |
| `literatura/memorias-postumas.md` | Machado de Assis, domínio público |
| `literatura/o-alienista.md` | Machado de Assis, domínio público |
| `tecnica/citacao.md` | Nota técnica deste repositório |

Machado de Assis morreu em 1908. Os trechos estão com ortografia atualizada a partir do texto do Wikisource. As notas literárias se ligam por wikilink, e a nota técnica descreve o contrato de citação.

## Resultados

Este repositório não inclui métrica medida de treino, nem avaliação humana. As métricas de recuperação e de resposta registradas vêm do eval mock (`python -m evals`), que usa dublês de embedding e de LLM. Elas travam regressão do código, mas não medem a qualidade do Gemini. Para isso existe o `--modo real`, que não tem resultado versionado.

O que está versionado, e dá para conferir no código e nos testes:

- O corpus de exemplo tem 5 notas Markdown.
- `fine-tuning/dados/emails.csv` tem 25 e-mails sintéticos, cinco em cada categoria: pessoal, trabalho, financeiro, newsletter, urgente. Não há caixa de entrada real.
- A configuração QLoRA em `fine-tuning/treinar_qlora.py` usa `Qwen/Qwen2.5-0.5B-Instruct`, 4 bits NF4, `r=8`, `lora_alpha=16`, `lora_dropout=0.05` e os módulos de atenção e do MLP. O padrão da linha de comando é 40 passos. O script recusa treinar quando não há CUDA e termina com código 2.
- A API do RAG descarta citação cujo identificador não estava entre os trechos recuperados.
- A reindexação incremental e a recusa com índice vazio têm teste automatizado. `pytest` cobre isso sem baixar modelo.

## Variáveis de ambiente

O modelo está em `.env.example`. Resumo:

| Variável | Papel |
| --- | --- |
| `LLM_PROVEDOR` | `gemini`, `nvidia` ou `ollama` |
| `GEMINI_API_KEY`, `GEMINI_MODELO` | Google AI Studio. Padrão do modelo: `gemini-2.5-flash` |
| `NVIDIA_API_KEY`, `NVIDIA_MODELO`, `NVIDIA_BASE_URL` | NVIDIA NIM. Padrão do modelo: `meta/llama-3.1-8b-instruct` |
| `OLLAMA_BASE_URL`, `OLLAMA_MODELO` | Modelo local. Padrão: `llama3.2` |
| `VAULT_CAMINHO_HOST` | Pasta de notas no host. Padrão: `./dados/vault` |
| `VAULT_REPO`, `VAULT_TOKEN`, `VAULT_CLONAR` | Clone opcional. Padrão: não clona e não há token |
| `QDRANT_COLECAO`, `CHROMA_COLECAO` | Nome das coleções. Padrão: `notas_exemplo` |
| `EMBEDDING_MODELO`, `EMBEDDINGS_PROVEDOR` | Embedding local, ou `falso` nos testes |
| `QDRANT_PORTA`, `RAG_PORTA`, `RAG_UI_PORTA`, `AGENTE_PORTA`, `BUSCA_PORTA` | Bind no host. Padrão: `127.0.0.1` |
| `OBS_ATIVA`, `OBS_ARQUIVO`, `OBS_CONTEUDO` | Traces em JSON. Padrão: ligado, no stderr, sem o texto das perguntas |
| `OBS_PRECO_ENTRADA_USD_MTOK`, `OBS_PRECO_SAIDA_USD_MTOK`, `OBS_LIMITE_LATENCIA_MS` | Preço para o custo estimado e alerta de latência |

Um cliente HTTP (um fluxo de automação, por exemplo) chama `POST /pesquisar` no agente. Na mesma rede Docker o endereço interno é `http://agente-web:8001/pesquisar`, com corpo `{"tema": "..."}`.
