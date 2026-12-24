"""Dublês do modo mock: embeddings, LLM e busca. Nada chama a rede nem baixa modelo.

- `EmbeddingsLexicos`: saco de radicais (sem stopword e sem acento) espalhado
  por hash num vetor de 1024 posições. Aproxima textos que dividem palavras de
  conteúdo. Não entende sinônimo: "morreu" e "expirei" não se encontram. Isso
  é limitação do dublê, e aparece como falha conhecida no relatório.
- `LLMGravadoRAG`: devolve a resposta gravada para a pergunta, mas só se todo
  ID que ela cita estiver nos trechos do prompt. Se faltar algum, recusa com a
  frase exata, como faria um modelo fiel ao contexto. Assim o mock mede a
  recuperação e a montagem do prompt de verdade.
- `LLMGravadoAgente`: reproduz, em ordem, os turnos ReAct gravados do caso.
  Um Final Answer com URL que não está no prompt vira "não encontrei fontes".
- `BuscaGravada`: devolve os resultados gravados no caso, ou levanta o erro
  gravado, e conta as chamadas.

As respostas gravadas em `evals/gravacoes/` foram escritas à mão no formato
que se espera do modelo; não são saídas reais do Gemini. O modo real grava as
respostas obtidas em `evals/resultados/relatorio-real.json` para revisão.

Limite do desenho: como os dublês recusam (RAG) ou trocam a resposta (agente)
quando a citação ou a URL não chegou no prompt, `citacoes_invalidas` e
`urls_inventadas` ficam em zero por construção no mock. Esses tetos só medem
alguma coisa no modo real; no mock, regressão aparece como recusa indevida.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from comum.provedor import ProvedorFalso

from evals.texto import citacoes, radicais, urls

RECUSA = "Não encontrei isso no vault."
PADRAO_PERGUNTA = re.compile(r"Pergunta:\n(.*?)\n\nTrechos recuperados:\n", re.S)
PADRAO_ID = re.compile(r"^ID: \[([^\]]+)\]", re.M)


class EmbeddingsLexicos:
    def __init__(self, dimensao: int = 1024) -> None:
        self.dimensao = dimensao

    def codificar(self, textos: list[str]) -> list[list[float]]:
        return [self._vetor(texto) for texto in textos]

    def _vetor(self, texto: str) -> list[float]:
        vetor = [0.0] * self.dimensao
        for radical in radicais(texto):
            digest = hashlib.sha256(radical.encode("utf-8")).digest()
            vetor[int.from_bytes(digest[:4], "little") % self.dimensao] += 1.0
        norma = math.sqrt(sum(v * v for v in vetor))
        if norma == 0:
            vetor[0] = 1.0
            return vetor
        return [v / norma for v in vetor]


def carregar_jsonl(caminho: Path) -> list[dict]:
    linhas = []
    for numero, linha in enumerate(Path(caminho).read_text(encoding="utf-8").splitlines(), 1):
        linha = linha.strip()
        if not linha or linha.startswith("//"):
            continue
        try:
            linhas.append(json.loads(linha))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{caminho}:{numero}: JSON inválido: {exc}") from exc
    return linhas


class LLMGravadoRAG(ProvedorFalso):
    nome = "gravado"
    modelo = "gravado-rag"

    def __init__(self, gravacoes: dict[str, str]) -> None:
        super().__init__(self._responder)
        self.gravacoes = gravacoes

    def _responder(self, prompt: str, sistema: str | None) -> str:
        achado = PADRAO_PERGUNTA.search(prompt or "")
        if not achado:
            raise ValueError("prompt do RAG fora do formato esperado")
        pergunta = achado.group(1).strip()
        if pergunta not in self.gravacoes:
            raise KeyError(f"sem resposta gravada para: {pergunta}")
        resposta = self.gravacoes[pergunta]
        no_prompt = set(PADRAO_ID.findall(prompt))
        citadas = citacoes(resposta)
        if any(item not in no_prompt for item in citadas):
            return RECUSA
        return resposta


class LLMGravadoAgente(ProvedorFalso):
    nome = "gravado"
    modelo = "gravado-agente"

    def __init__(self, turnos: list[str]) -> None:
        super().__init__(self._responder)
        self.turnos = list(turnos)
        self.indice = 0

    def _responder(self, prompt: str, sistema: str | None) -> str:
        if not self.turnos:
            return "Final Answer: A pesquisa não produziu um resumo."
        turno = self.turnos[min(self.indice, len(self.turnos) - 1)]
        self.indice += 1
        if "Final Answer:" in turno:
            final = turno.split("Final Answer:", 1)[1]
            if any(url not in prompt for url in urls(final)):
                return "Final Answer: Não encontrei fontes para citar."
        return turno


class BuscaGravada:
    def __init__(self, resultados: list[dict] | None = None, erro: str | None = None) -> None:
        self.resultados = resultados or []
        self.erro = erro
        self.consultas: list[str] = []

    def __call__(self, consulta: str) -> list[dict]:
        self.consultas.append(consulta)
        if self.erro:
            raise RuntimeError(self.erro)
        return [dict(item) for item in self.resultados]
