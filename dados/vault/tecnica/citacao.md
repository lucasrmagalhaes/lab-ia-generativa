---
title: Citação no RAG
---

# Citação no RAG

Nota técnica deste repositório. Explica o contrato dos dois índices que leem esta pasta.

O serviço `rag-vault` corta cada nota em trechos, gera um embedding local e grava os vetores no Qdrant. A reindexação compara o SHA-256 do arquivo: nota igual não é regravada. A resposta cita a fonte no formato [caminho#indice]. Se os trechos recuperados não tiverem a resposta, o texto é exatamente: Não encontrei isso no vault.

O serviço `busca-semantica` guarda um vetor por nota no Chroma e sugere um wikilink com MMR, para não devolver várias notas quase iguais. Esse caminho não chama um modelo de linguagem.

O corpus público que alimenta os dois serviços está em [[bem-vindo]], com três textos de Machado de Assis: [[dom-casmurro]], [[memorias-postumas]] e [[o-alienista]].
