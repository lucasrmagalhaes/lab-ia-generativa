# Agente web

Agente ReAct do LangChain com busca DuckDuckGo, exposto em `POST /pesquisar`.

O resumo sai do mesmo provedor do pacote `comum` (Gemini, NVIDIA NIM ou Ollama). A escolha e a chave ficam em variáveis de ambiente.

## Chamada

```bash
curl -s -X POST http://127.0.0.1:8001/pesquisar \
  -H 'Content-Type: application/json' \
  -d '{"tema": "energia solar no Rio Grande do Sul", "max_passos": 4}'
```

A resposta traz `resumo` e `fontes` (título, URL e trecho). O agente deve usar só URLs devolvidas pela busca.

Qualquer cliente HTTP serve. Na mesma rede Docker o endereço interno é `http://agente-web:8001/pesquisar`.

Os marcadores `Action` e `Final Answer` ficam em inglês porque o interpretador do LangChain procura essas palavras. A instrução pede o resumo em português.

## Teste

`pytest agente-web/tests` usa um dublê de LLM e uma busca falsa. Não chama a internet nem gasta cota.
