# comum

Pacote compartilhado do laboratório.

- `provedor.py`: Gemini, NVIDIA NIM ou Ollama. HTTP direto, sem SDK da OpenAI. A chave sai do ambiente.
- `embeddings.py`: sentence-transformers multilingual na CPU, mais um gerador determinístico para testes.
- `notas.py`: leitura das notas Markdown, corte por título e plano de reindexação por hash.
- `observabilidade.py`: traces e logs JSON por requisição, com spans, tokens, custo estimado e mascaramento de segredo. Variáveis `OBS_*` em [evals/README.md](../evals/README.md#observabilidade).
- `vault.py`: usa a pasta montada. Se `VAULT_CLONAR` estiver ativo e a pasta não tiver Markdown, clona `VAULT_REPO`. O token, quando existe, não vai na URL.

```bash
pip install -e .
```

O comando acima é na raiz do repositório. O pacote instalado se chama `comum`.

Na imagem Docker da API e da busca semântica, o extra de embeddings entra junto com a roda CPU do PyTorch. Os testes não instalam esse extra.
