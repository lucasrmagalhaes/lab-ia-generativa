# Agente web

Agente ReAct do LangChain com busca na web pela biblioteca `ddgs`, exposto em `POST /pesquisar`. A `ddgs` escolhe os buscadores (Wikipédia, DuckDuckGo, Yahoo e outros).

O agente não abre as páginas: o resumo sai do título e do trecho que a busca devolve.

O resumo sai do mesmo provedor do pacote `comum` (Gemini, NVIDIA NIM ou Ollama). A escolha e a chave ficam em variáveis de ambiente.

## Chamada

```bash
curl -s -X POST http://127.0.0.1:8001/pesquisar \
  -H 'Content-Type: application/json' \
  -d '{"tema": "energia solar no Rio Grande do Sul", "max_passos": 4}'
```

A resposta traz `resumo`, `fontes` (título, URL e trecho) e `urls_removidas`, os links que o modelo escreveu e a busca não devolveu. Sem nenhuma fonte, o resumo diz que não encontrou, em vez de responder de memória.

## Limites de segurança

O que vem da busca é dado de terceiros, nunca ordem. As regras ficam no código (`agente_web/seguranca.py`), sem depender da obediência do modelo.

| Risco | O que o código faz |
| --- | --- |
| Endereço interno | Só entra `http` e `https` para endereço público. Localhost, IP privado, metadados de nuvem, nome sem ponto e formas disfarçadas (`127.1`, `0x7f.0.0.1`, IPv6 com IPv4 dentro) saem das fontes. Na API, o nome também é resolvido, e sai se algum IP for interno |
| Instrução no trecho | O texto vira uma linha só, sem caractere invisível nem os marcadores do agente (`Final Answer:`, `Action:`). O link que não veio da busca sai do resumo |
| Tamanho | 5 resultados por busca, título de 200 e trecho de 1.000 caracteres, URL de até 2.000 |
| Tempo | 20 segundos por busca e 180 por pesquisa (`AGENTE_PRAZO_SEGUNDOS`) |
| Passos | `max_passos` de 1 a 8 |

O que isso não cobre:

- O texto de uma página ainda pode influenciar o conteúdo do resumo. Um domínio escrito sem `http` nem `www` também passa.
- A checagem vale para a hora da busca. Quem for abrir uma URL de `fontes` precisa conferir de novo o endereço, também depois de cada redirecionamento, porque o DNS pode mudar.

Qualquer cliente HTTP serve. Na mesma rede Docker o endereço interno é `http://agente-web:8001/pesquisar`.

Os marcadores `Action` e `Final Answer` ficam em inglês porque o interpretador do LangChain procura essas palavras. A instrução pede o resumo em português.

## Teste

`pytest agente-web/tests` usa um dublê de LLM e uma busca falsa. `test_ataques.py` traz as tentativas de furar os limites, com um servidor falso em `127.0.0.1`. Não chama a internet nem gasta cota.
