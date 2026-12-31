# Pergunte ao corpus

RAG de notas Markdown. A resposta cita o arquivo no formato `[caminho#indice]`. Se os trechos recuperados não tiverem a resposta, ou se o modelo responder sem citar nenhum deles, o texto é `Não encontrei isso no vault.` Citação de fonte que não foi recuperada sai do texto e aparece em `citacoes_descartadas`.

O banco vetorial é o Qdrant. O embedding é local, na CPU.

## Endpoints

- `GET /saude`
- `POST /indexar` com `{"forcar": false}`
- `POST /perguntar` com `{"pergunta": "...", "k": 4}`

A reindexação compara o SHA-256 de cada arquivo. Nota igual não gera trecho novo. Arquivo apagado sai do Qdrant. `forcar: true` zera a coleção e grava de novo.

## Interface

O serviço `rag-vault-ui` do Compose abre o Streamlit em `http://127.0.0.1:8501`. Ele só fala com a API. Não carrega modelo. A URL da API vem de `RAG_API_URL`.

## Corpus

`VAULT_CAMINHO` aponta para as notas. O padrão do repositório é `dados/vault`, com textos em domínio público. Com `VAULT_CLONAR=true` e a pasta sem Markdown, a indexação clona `VAULT_REPO`. `VAULT_TOKEN`, se existir, vai no cabeçalho do Git, fora da linha de comando.

Pastas `.git`, `.obsidian` e arquivos acima de 1 MB ficam de fora.

## Rodar o teste

Na raiz do repositório: `pytest rag-vault/tests comum/tests`. Não precisa de Qdrant nem de chave.

## Rodar a API fora do Compose

Suba um Qdrant, exporte `QDRANT_URL`, `VAULT_CAMINHO` e a chave do provedor (`GEMINI_API_KEY`, ou outro valor de `LLM_PROVEDOR`). Com as dependências instaladas ([passo a passo](../README.md#sem-docker)), execute na raiz:

```bash
uvicorn --app-dir rag-vault rag_vault.api:app --host 127.0.0.1 --port 8000
```

O passo a passo da stack está no README da raiz.
