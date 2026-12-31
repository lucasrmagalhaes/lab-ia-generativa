"""Traces e logs estruturados (JSON) sem dependência externa.

Cada requisição ou turno abre um trace. Dentro dele, cada etapa abre um span:
recuperação, geração no LLM, chamada de ferramenta. Ao fechar, o span vira uma
linha JSON com duração, status e atributos. O formato segue os nomes do
OpenTelemetry (trace_id com 32 hex, span_id com 16 hex, parent_span_id), então
dá para converter para OTLP depois sem mudar a instrumentação.

Variáveis de ambiente (lidas a cada trace, não na importação):

- OBS_ATIVA: liga ou desliga tudo. Padrão `1` (ligado). `0` vira no-op.
- OBS_ARQUIVO: caminho de um arquivo JSONL que recebe uma linha por span.
  Sem ela, as linhas saem no logger `observabilidade` (stderr do serviço).
- OBS_CONTEUDO: `1` grava pergunta, consulta e resposta (truncadas e com
  segredos mascarados). Padrão `0`: só tamanho e prefixo do SHA-256.
- OBS_PRECO_ENTRADA_USD_MTOK e OBS_PRECO_SAIDA_USD_MTOK: preço por milhão de
  tokens para o custo estimado, por cima da tabela `PRECOS_USD_MTOK`.
- OBS_LIMITE_LATENCIA_MS: se o trace passar disso, sai um evento `alerta`.

Chave de API, cabeçalho e token nunca entram em atributo: o provedor não
repassa esses valores, e `mascarar` limpa padrões conhecidos de texto livre.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import os
import re
import secrets
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

logger = logging.getLogger("observabilidade")

# Preço público por milhão de tokens, em dólar, para estimativa. O nível
# gratuito do Gemini custa zero na fatura, mas a estimativa mostra o que a
# mesma carga custaria no nível pago. Ollama e NIM gratuito ficam em zero.
PRECOS_USD_MTOK: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-2.5-flash": (0.30, 2.50),  # descontinuado: o Google atende com o gemini-3.5-flash-lite
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
}

LIMITE_TEXTO = 500

_PADROES_SEGREDO = [
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"nvapi-[0-9A-Za-z_\-]{10,}"),
    re.compile(r"gh[pousr]_[0-9A-Za-z]{20,}"),
    re.compile(r"github_[a-z]{3}_[0-9A-Za-z_]{20,}"),
    re.compile(r"sk-[0-9A-Za-z_\-]{16,}"),
    re.compile(r"(?i)bearer\s+[0-9A-Za-z._\-]{10,}"),
    re.compile(r"(?i)((?:api[_-]?key|token|senha|password|secret)\s*[=:]\s*)\S+"),
    re.compile(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+"),
]

_span_atual: contextvars.ContextVar["Span | None"] = contextvars.ContextVar(
    "obs_span_atual", default=None
)
_coletores: list[Callable[[dict], None]] = []
_trava = threading.Lock()


def _flag(nome: str, padrao: bool) -> bool:
    valor = os.getenv(nome)
    if valor is None or not valor.strip():
        return padrao
    return valor.strip().lower() in {"1", "true", "sim", "yes", "on"}


def ativa() -> bool:
    return _flag("OBS_ATIVA", True) or bool(_coletores)


def gravar_conteudo() -> bool:
    return _flag("OBS_CONTEUDO", False)


def mascarar(texto: str) -> str:
    """Troca chaves, tokens e e-mails por marcadores antes de gravar."""

    resultado = texto or ""
    for padrao in _PADROES_SEGREDO:
        if padrao.groups:
            resultado = padrao.sub(lambda m: m.group(1) + "[MASCARADO]", resultado)
        else:
            resultado = padrao.sub("[MASCARADO]", resultado)
    return resultado


def resumo_texto(texto: str | None) -> dict:
    """Descrição segura de um texto livre: tamanho e hash, e o conteúdo só se pedido."""

    texto = texto or ""
    saida: dict[str, Any] = {
        "chars": len(texto),
        "sha256": hashlib.sha256(texto.encode("utf-8")).hexdigest()[:12],
    }
    if gravar_conteudo():
        limpo = mascarar(texto)
        saida["texto"] = limpo[:LIMITE_TEXTO] + ("..." if len(limpo) > LIMITE_TEXTO else "")
    return saida


def identificadores(valores: list[str]) -> list[str]:
    """IDs de trecho e URLs: o valor só com OBS_CONTEUDO=1; no padrão, o prefixo do SHA-256.

    Num vault pessoal o caminho da nota já é dado do usuário, e a URL de
    resultado pode carregar a consulta. O hash ainda deixa comparar traces.
    """

    if gravar_conteudo():
        return [mascarar(str(v)) for v in valores]
    return [hashlib.sha256(str(v).encode("utf-8")).hexdigest()[:12] for v in valores]


def estimar_tokens(texto: str | None) -> int:
    """Aproximação de 4 caracteres por token, usada quando o provedor não informa."""

    return max(1, (len(texto or "") + 3) // 4) if texto else 0


def preco_modelo(modelo: str | None) -> tuple[float, float]:
    entrada = os.getenv("OBS_PRECO_ENTRADA_USD_MTOK")
    saida = os.getenv("OBS_PRECO_SAIDA_USD_MTOK")
    base = PRECOS_USD_MTOK.get((modelo or "").strip(), (0.0, 0.0))
    try:
        return (
            float(entrada) if entrada else base[0],
            float(saida) if saida else base[1],
        )
    except ValueError:
        return base


def custo_estimado(modelo: str | None, tokens_entrada: int, tokens_saida: int) -> float:
    preco_entrada, preco_saida = preco_modelo(modelo)
    return round(
        (tokens_entrada * preco_entrada + tokens_saida * preco_saida) / 1_000_000, 8
    )


class Span:
    """Uma etapa com início, fim e atributos. Use via `span(...)` ou `trace(...)`."""

    def __init__(self, nome: str, tipo: str, pai: "Span | None", atributos: dict) -> None:
        self.nome = nome
        self.tipo = tipo
        self.pai = pai
        self.raiz = pai.raiz if pai else self
        self.trace_id = pai.trace_id if pai else secrets.token_hex(16)
        self.span_id = secrets.token_hex(8)
        self.atributos: dict[str, Any] = dict(atributos)
        self.status = "ok"
        self.erro: str | None = None
        self.inicio = time.time()
        self._relogio = time.perf_counter()
        self.duracao_ms = 0.0
        # Totais acumulados na raiz: tokens e custo de todas as gerações.
        self.totais = {"tokens_entrada": 0, "tokens_saida": 0, "custo_usd": 0.0, "chamadas_llm": 0}

    def definir(self, **atributos: Any) -> None:
        self.atributos.update(atributos)

    def registrar_uso(
        self,
        modelo: str | None,
        tokens_entrada: int,
        tokens_saida: int,
        estimado: bool,
        extras: dict | None = None,
    ) -> None:
        custo = custo_estimado(modelo, tokens_entrada, tokens_saida)
        self.definir(
            modelo=modelo,
            tokens_entrada=tokens_entrada,
            tokens_saida=tokens_saida,
            tokens_estimados=estimado,
            custo_usd=custo,
            **(extras or {}),
        )
        totais = self.raiz.totais
        totais["tokens_entrada"] += tokens_entrada
        totais["tokens_saida"] += tokens_saida
        totais["custo_usd"] = round(totais["custo_usd"] + custo, 8)
        totais["chamadas_llm"] += 1

    def falhar(self, erro: BaseException | str) -> None:
        self.status = "erro"
        texto = erro if isinstance(erro, str) else f"{type(erro).__name__}: {erro}"
        self.erro = mascarar(str(texto))[:300]

    def registro(self) -> dict:
        dados = {
            "evento": "span",
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.pai.span_id if self.pai else None,
            "nome": self.nome,
            "tipo": self.tipo,
            "inicio": datetime.fromtimestamp(self.inicio, tz=timezone.utc).isoformat(),
            "duracao_ms": round(self.duracao_ms, 3),
            "status": self.status,
            "atributos": self.atributos,
        }
        if self.erro:
            dados["erro"] = self.erro
        if self.pai is None:
            dados["totais"] = dict(self.totais)
        return dados


class _SpanNulo:
    """Substituto quando OBS_ATIVA=0. Aceita as mesmas chamadas e não grava nada."""

    trace_id = None
    span_id = None

    def definir(self, **atributos: Any) -> None:
        return None

    def registrar_uso(self, *args: Any, **kwargs: Any) -> None:
        return None

    def falhar(self, erro: BaseException | str) -> None:
        return None


SPAN_NULO = _SpanNulo()


def span_atual() -> Span | None:
    return _span_atual.get()


@contextmanager
def span(nome: str, tipo: str = "interno", **atributos: Any) -> Iterator[Span | _SpanNulo]:
    """Abre um span filho do atual. Sem trace aberto, vira a raiz de um novo trace."""

    if not ativa():
        yield SPAN_NULO
        return
    pai = _span_atual.get()
    atual = Span(nome, tipo, pai, atributos)
    marca = _span_atual.set(atual)
    try:
        yield atual
    except BaseException as exc:
        atual.falhar(exc)
        raise
    finally:
        _span_atual.reset(marca)
        try:
            atual.duracao_ms = (time.perf_counter() - atual._relogio) * 1000
            _emitir(atual.registro())
            if pai is None:
                _verificar_alerta(atual)
        except Exception:  # telemetria nunca derruba a requisição
            logger.debug("falha ao emitir span", exc_info=True)


# Um trace é só um span sem pai. O nome separado deixa a intenção clara.
trace = span


def _verificar_alerta(raiz: Span) -> None:
    limite = os.getenv("OBS_LIMITE_LATENCIA_MS")
    if not limite:
        return
    try:
        valor = float(limite)
    except ValueError:
        return
    if raiz.duracao_ms > valor:
        _emitir(
            {
                "evento": "alerta",
                "trace_id": raiz.trace_id,
                "nome": raiz.nome,
                "motivo": "latencia_acima_do_limite",
                "duracao_ms": round(raiz.duracao_ms, 3),
                "limite_ms": valor,
            }
        )


def _emitir(registro: dict) -> None:
    try:
        _emitir_sem_proteger(registro)
    except Exception:  # serialização ou handler de log quebrado: perde a linha, não a requisição
        logger.debug("falha ao emitir registro de observabilidade", exc_info=True)


def _emitir_sem_proteger(registro: dict) -> None:
    for coletor in list(_coletores):
        try:
            coletor(registro)
        except Exception:  # pragma: no cover - coletor de teste não derruba o serviço
            logger.exception("coletor de observabilidade falhou")
    if not _flag("OBS_ATIVA", True):
        return
    linha = json.dumps(registro, ensure_ascii=False, default=str)
    arquivo = os.getenv("OBS_ARQUIVO")
    if arquivo:
        try:
            caminho = Path(arquivo)
            caminho.parent.mkdir(parents=True, exist_ok=True)
            with _trava, caminho.open("a", encoding="utf-8") as saida:
                saida.write(linha + "\n")
            return
        except OSError:
            logger.warning("não consegui gravar em OBS_ARQUIVO; seguindo pelo log")
    nivel = logging.WARNING if registro.get("evento") == "alerta" else logging.INFO
    logger.log(nivel, linha)


@contextmanager
def coletar() -> Iterator[list[dict]]:
    """Captura em memória os registros emitidos no bloco. Serve ao eval e aos testes.

    Funciona mesmo com OBS_ATIVA=0: nesse caso os registros não saem no log
    nem no arquivo, só na lista.
    """

    registros: list[dict] = []
    _coletores.append(registros.append)
    try:
        yield registros
    finally:
        _coletores.remove(registros.append)


def uso_gemini(payload: dict) -> tuple[int, int, dict] | None:
    """Lê `usageMetadata` da resposta do Gemini, quando vier."""

    meta = payload.get("usageMetadata") if isinstance(payload, dict) else None
    if not isinstance(meta, dict):
        return None
    entrada = int(meta.get("promptTokenCount") or 0)
    saida = int(meta.get("candidatesTokenCount") or 0)
    pensamento = int(meta.get("thoughtsTokenCount") or 0)
    extras = {"tokens_pensamento": pensamento, "tokens_total": int(meta.get("totalTokenCount") or 0)}
    # Tokens de raciocínio são cobrados como saída.
    return entrada, saida + pensamento, extras
