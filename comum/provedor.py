"""Provedores de LLM que cabem no custo zero.

A ordem prática é: Gemini no nível gratuito (padrão), NVIDIA NIM com Llama 3
(chave gratuita do catálogo) ou Ollama na própria máquina. A chamada sai por
HTTP direto. Este módulo não usa o SDK nem a API da OpenAI.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any, Mapping

import httpx

from comum import observabilidade as obs


class ProvedorErro(RuntimeError):
    """Falha de configuração ou de resposta de um provedor gratuito."""


class ProvedorLLM(ABC):
    """Contrato mínimo usado pelo RAG e pelo agente web."""

    nome: str

    @abstractmethod
    def gerar(self, prompt: str, sistema: str | None = None, temperatura: float = 0.2) -> str:
        """Devolve o texto gerado para um único turno."""


class ProvedorGemini(ProvedorLLM):
    """API gratuita do Google AI Studio."""

    nome = "gemini"

    def __init__(
        self,
        api_key: str,
        modelo: str = "gemini-3.5-flash-lite",
        cliente: httpx.Client | None = None,
        timeout: float = 60,
    ) -> None:
        self.api_key = api_key
        self.modelo = modelo
        self.cliente = cliente
        self.timeout = timeout

    def gerar(self, prompt: str, sistema: str | None = None, temperatura: float = 0.2) -> str:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.modelo}:generateContent"
        )
        corpo: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperatura},
        }
        if sistema:
            corpo["system_instruction"] = {"parts": [{"text": sistema}]}
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        with _span_geracao(self, prompt, sistema, temperatura) as span:
            payload = self._enviar(url, corpo, headers)
            texto = _texto_gemini(payload)
            _registrar_uso(span, self.modelo, prompt, sistema, texto, lambda: obs.uso_gemini(payload))
            return texto

    def _enviar(self, url: str, corpo: dict, headers: dict) -> dict:
        try:
            resposta = _post(self.cliente, url, corpo, headers, self.timeout)
        except httpx.HTTPError as exc:
            raise ProvedorErro(f"Falha de rede ao chamar o Gemini: {exc}") from exc
        if resposta.status_code >= 400:
            raise ProvedorErro(
                f"Gemini respondeu HTTP {resposta.status_code}: {resposta.text[:300]}"
            )
        return resposta.json()


class ProvedorNvidia(ProvedorLLM):
    """NVIDIA NIM no catálogo gratuito. O modelo padrão é o Llama 3.1 8B."""

    nome = "nvidia"

    def __init__(
        self,
        api_key: str,
        modelo: str = "meta/llama-3.1-8b-instruct",
        base_url: str = "https://integrate.api.nvidia.com/v1",
        cliente: httpx.Client | None = None,
        timeout: float = 60,
    ) -> None:
        self.api_key = api_key
        self.modelo = modelo
        self.base_url = base_url.rstrip("/")
        self.cliente = cliente
        self.timeout = timeout

    def gerar(self, prompt: str, sistema: str | None = None, temperatura: float = 0.2) -> str:
        mensagens = []
        if sistema:
            mensagens.append({"role": "system", "content": sistema})
        mensagens.append({"role": "user", "content": prompt})
        corpo = {
            "model": self.modelo,
            "messages": mensagens,
            "temperature": temperatura,
            "max_tokens": 1024,
            "stream": False,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        with _span_geracao(self, prompt, sistema, temperatura) as span:
            try:
                resposta = _post(
                    self.cliente,
                    f"{self.base_url}/chat/completions",
                    corpo,
                    headers,
                    self.timeout,
                )
            except httpx.HTTPError as exc:
                raise ProvedorErro(f"Falha de rede ao chamar a NVIDIA NIM: {exc}") from exc
            if resposta.status_code >= 400:
                raise ProvedorErro(
                    f"NVIDIA NIM respondeu HTTP {resposta.status_code}: {resposta.text[:300]}"
                )
            payload = resposta.json()
            try:
                texto = payload["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise ProvedorErro("NVIDIA NIM devolveu um payload sem texto.") from exc
            texto = (texto or "").strip()
            if not texto:
                raise ProvedorErro("NVIDIA NIM devolveu uma resposta vazia.")
            _registrar_uso(span, self.modelo, prompt, sistema, texto, lambda: _uso_openai(payload))
            return texto


class ProvedorOllama(ProvedorLLM):
    """Modelo local servido pelo Ollama, sem chave e sem custo."""

    nome = "ollama"

    def __init__(
        self,
        modelo: str = "llama3.2",
        base_url: str = "http://127.0.0.1:11434",
        cliente: httpx.Client | None = None,
        timeout: float = 120,
    ) -> None:
        self.modelo = modelo
        self.base_url = base_url.rstrip("/")
        self.cliente = cliente
        self.timeout = timeout

    def gerar(self, prompt: str, sistema: str | None = None, temperatura: float = 0.2) -> str:
        mensagens = []
        if sistema:
            mensagens.append({"role": "system", "content": sistema})
        mensagens.append({"role": "user", "content": prompt})
        corpo = {
            "model": self.modelo,
            "messages": mensagens,
            "stream": False,
            "options": {"temperature": temperatura},
        }
        with _span_geracao(self, prompt, sistema, temperatura) as span:
            try:
                resposta = _post(
                    self.cliente,
                    f"{self.base_url}/api/chat",
                    corpo,
                    {"Content-Type": "application/json"},
                    self.timeout,
                )
            except httpx.HTTPError as exc:
                raise ProvedorErro(
                    "Falha de rede ao chamar o Ollama. Confira se o serviço está no ar "
                    f"em {self.base_url}: {exc}"
                ) from exc
            if resposta.status_code >= 400:
                raise ProvedorErro(
                    f"Ollama respondeu HTTP {resposta.status_code}: {resposta.text[:300]}"
                )
            payload = resposta.json()
            texto = ((payload.get("message") or {}).get("content") or "").strip()
            if not texto:
                raise ProvedorErro("Ollama devolveu uma resposta vazia.")
            _registrar_uso(span, self.modelo, prompt, sistema, texto, lambda: _uso_ollama(payload))
            return texto


class ProvedorFalso(ProvedorLLM):
    """Substituto determinístico para testes. Não chama a rede."""

    nome = "falso"
    modelo = "falso"

    def __init__(self, resposta: Any = "Resposta de teste.") -> None:
        self.resposta = resposta
        self.chamadas: list[dict[str, Any]] = []

    def gerar(self, prompt: str, sistema: str | None = None, temperatura: float = 0.2) -> str:
        self.chamadas.append(
            {"prompt": prompt, "sistema": sistema, "temperatura": temperatura}
        )
        with _span_geracao(self, prompt, sistema, temperatura) as span:
            if callable(self.resposta):
                texto = self.resposta(prompt, sistema)
            else:
                texto = str(self.resposta)
            _registrar_uso(span, self.modelo, prompt, sistema, texto, None)
            return texto


def criar_provedor(
    nome: str | None = None,
    ambiente: Mapping[str, str] | None = None,
    cliente: httpx.Client | None = None,
) -> ProvedorLLM:
    """Monta o provedor pedido em LLM_PROVEDOR.

    Valores aceitos: gemini, nvidia, ollama, falso. `falso` existe só para
    teste local da interface, sem gastar cota.
    """

    env = ambiente if ambiente is not None else os.environ
    escolhido = (nome or env.get("LLM_PROVEDOR") or "gemini").strip().lower()
    if escolhido in {"nvidia_nim", "nim", "llama"}:
        escolhido = "nvidia"
    if escolhido == "gemini":
        chave = (env.get("GEMINI_API_KEY") or "").strip()
        if not chave:
            raise ProvedorErro(
                "GEMINI_API_KEY ausente. Crie uma chave gratuita no Google AI Studio "
                "(https://aistudio.google.com/apikey) ou troque LLM_PROVEDOR para "
                "ollama ou nvidia."
            )
        return ProvedorGemini(
            api_key=chave,
            modelo=(env.get("GEMINI_MODELO") or "gemini-3.5-flash-lite").strip(),
            cliente=cliente,
        )
    if escolhido == "nvidia":
        chave = (env.get("NVIDIA_API_KEY") or "").strip()
        if not chave:
            raise ProvedorErro(
                "NVIDIA_API_KEY ausente. Gere uma chave gratuita em "
                "https://build.nvidia.com ou troque LLM_PROVEDOR para gemini ou ollama."
            )
        return ProvedorNvidia(
            api_key=chave,
            modelo=(env.get("NVIDIA_MODELO") or "meta/llama-3.1-8b-instruct").strip(),
            base_url=(env.get("NVIDIA_BASE_URL") or "https://integrate.api.nvidia.com/v1").strip(),
            cliente=cliente,
        )
    if escolhido == "ollama":
        return ProvedorOllama(
            modelo=(env.get("OLLAMA_MODELO") or "llama3.2").strip(),
            base_url=(env.get("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").strip(),
            cliente=cliente,
        )
    if escolhido == "falso":
        return ProvedorFalso(
            "Modo de teste local, sem modelo. Defina LLM_PROVEDOR=gemini, nvidia ou ollama."
        )
    raise ProvedorErro(
        f"LLM_PROVEDOR desconhecido: {escolhido}. Use gemini, nvidia ou ollama."
    )


def _post(
    cliente: httpx.Client | None,
    url: str,
    corpo: dict,
    headers: dict,
    timeout: float,
) -> httpx.Response:
    if cliente is not None:
        return cliente.post(url, json=corpo, headers=headers)
    with httpx.Client(timeout=timeout) as proprio:
        return proprio.post(url, json=corpo, headers=headers)


def _span_geracao(provedor: ProvedorLLM, prompt: str, sistema: str | None, temperatura: float):
    """Span de geração. Guarda provedor, modelo e o resumo seguro da entrada."""

    return obs.span(
        "llm.gerar",
        "geracao",
        provedor=provedor.nome,
        modelo=getattr(provedor, "modelo", None),
        temperatura=temperatura,
        entrada=obs.resumo_texto(prompt),
        sistema=obs.resumo_texto(sistema),
    )


def _registrar_uso(span, modelo, prompt, sistema, texto, uso) -> None:
    """Tokens informados pelo provedor ou, sem eles, estimados por caracteres.

    Payload de uso estranho não pode derrubar uma geração que deu certo.
    """

    try:
        if callable(uso):
            uso = uso()
        if uso is not None:
            entrada, saida, extras = uso
            span.registrar_uso(modelo, entrada, saida, estimado=False, extras=extras)
        else:
            entrada = obs.estimar_tokens(prompt) + obs.estimar_tokens(sistema)
            span.registrar_uso(modelo, entrada, obs.estimar_tokens(str(texto)), estimado=True)
        span.definir(saida=obs.resumo_texto(str(texto)))
    except Exception:  # noqa: BLE001 - telemetria é melhor esforço
        span.definir(uso_indisponivel=True)


def _uso_ollama(payload: dict):
    if payload.get("prompt_eval_count") is None and payload.get("eval_count") is None:
        return None
    return int(payload.get("prompt_eval_count") or 0), int(payload.get("eval_count") or 0), {}


def _uso_openai(payload: dict):
    uso = payload.get("usage") if isinstance(payload, dict) else None
    if not isinstance(uso, dict):
        return None
    return int(uso.get("prompt_tokens") or 0), int(uso.get("completion_tokens") or 0), {}


def _texto_gemini(payload: dict) -> str:
    candidatos = payload.get("candidates") or []
    if not candidatos:
        feedback = payload.get("promptFeedback") or {}
        raise ProvedorErro(f"Gemini não retornou candidatos: {feedback}")
    partes = ((candidatos[0].get("content") or {}).get("parts") or [])
    textos = []
    for parte in partes:
        # Modelos com raciocínio devolvem partes internas. A resposta fica nas outras.
        if parte.get("thought"):
            continue
        if parte.get("text"):
            textos.append(parte["text"])
    texto = "\n".join(textos).strip()
    if not texto:
        raise ProvedorErro("Gemini devolveu uma resposta vazia.")
    return texto
