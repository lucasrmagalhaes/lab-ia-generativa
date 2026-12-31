import json

import httpx
import pytest

from comum.provedor import (
    ProvedorErro,
    ProvedorGemini,
    ProvedorNvidia,
    ProvedorOllama,
    criar_provedor,
)


def test_gemini_sem_chave():
    with pytest.raises(ProvedorErro, match="GEMINI_API_KEY"):
        criar_provedor("gemini", ambiente={"GEMINI_API_KEY": ""})


def test_nvidia_sem_chave():
    with pytest.raises(ProvedorErro, match="NVIDIA_API_KEY"):
        criar_provedor("nvidia", ambiente={})


def test_ollama_nao_exige_chave():
    provedor = criar_provedor("ollama", ambiente={})
    assert provedor.nome == "ollama"
    assert provedor.base_url == "http://127.0.0.1:11434"


def test_provedor_desconhecido():
    with pytest.raises(ProvedorErro, match="desconhecido"):
        criar_provedor("openai", ambiente={})


def test_gemini_interpreta_resposta_e_ignora_raciocinio():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith(":generateContent")
        assert request.headers["x-goog-api-key"] == "chave-teste"
        corpo = json.loads(request.content)
        assert corpo["contents"][0]["parts"][0]["text"] == "oi"
        assert corpo["system_instruction"]["parts"][0]["text"] == "sistema"
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"thought": True, "text": "rascunho interno"},
                                {"text": "olá do vault"},
                            ]
                        }
                    }
                ]
            },
        )

    cliente = httpx.Client(transport=httpx.MockTransport(handler))
    provedor = ProvedorGemini(api_key="chave-teste", modelo="gemini-3.5-flash-lite", cliente=cliente)
    assert provedor.gerar("oi", sistema="sistema") == "olá do vault"


def test_nvidia_interpreta_chat():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        assert request.headers["Authorization"] == "Bearer nv-teste"
        corpo = json.loads(request.content)
        assert corpo["model"] == "meta/llama-3.1-8b-instruct"
        assert corpo["messages"][0]["role"] == "system"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "resumo llama"}}]},
        )

    cliente = httpx.Client(transport=httpx.MockTransport(handler))
    provedor = ProvedorNvidia(api_key="nv-teste", cliente=cliente)
    assert provedor.gerar("tema", sistema="regras") == "resumo llama"


def test_ollama_interpreta_chat():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        corpo = json.loads(request.content)
        assert corpo["model"] == "llama3.2"
        assert corpo["stream"] is False
        return httpx.Response(200, json={"message": {"content": "resposta local"}})

    cliente = httpx.Client(transport=httpx.MockTransport(handler))
    provedor = ProvedorOllama(cliente=cliente)
    assert provedor.gerar("oi") == "resposta local"


def test_erro_http_nao_vaza_a_chave():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="limite da cota gratuita")

    cliente = httpx.Client(transport=httpx.MockTransport(handler))
    provedor = ProvedorGemini(api_key="chave-super-secreta", cliente=cliente)
    with pytest.raises(ProvedorErro, match="HTTP 429") as exc:
        provedor.gerar("oi")
    assert "chave-super-secreta" not in str(exc.value)
