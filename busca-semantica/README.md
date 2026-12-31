# Busca semântica

Chroma persistido sobre as notas do corpus, com MMR e sugestão de `[[wikilink]]`. Não usa LLM.

O MMR evita uma lista de notas quase duplicadas.

## CLI

Dentro de `busca-semantica/`, depois de instalar o pacote `comum` e as dependências ([passo a passo](../README.md#sem-docker)):

```bash
export VAULT_CAMINHO=../dados/vault
export CHROMA_CAMINHO=../dados/chroma
export EMBEDDINGS_PROVEDOR=local
python -m busca_semantica indexar
python -m busca_semantica relacionadas literatura/dom-casmurro
```

`EMBEDDINGS_PROVEDOR=falso` gera vetores locais determinísticos, só para teste.

## HTTP

- `POST /indexar`
- `POST /relacionadas` com `{"caminho": "literatura/dom-casmurro.md", "k": 5, "lambda_mmr": 0.5}`

O wikilink usa o nome do arquivo quando ele é único (`[[dom-casmurro]]`). Se houver outro arquivo com o mesmo nome, a sugestão inclui a pasta (`[[literatura/dom-casmurro]]`).

A reindexação é incremental, pelo hash do arquivo, no mesmo critério do `rag-vault`. `VAULT_CAMINHO`, `VAULT_REPO`, `VAULT_TOKEN` e `VAULT_CLONAR` seguem o mesmo contrato da raiz: o corpus de exemplo já funciona, e um token fica só no ambiente.

## Teste

`pytest busca-semantica/tests` sobe um Chroma temporário e não baixa modelo de embedding.
