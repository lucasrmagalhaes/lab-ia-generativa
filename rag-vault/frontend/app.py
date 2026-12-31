"""Interface do Pergunte ao meu vault. O texto da tela está em português."""

from __future__ import annotations

import os

import httpx
import streamlit as st

API = os.getenv("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="Pergunte ao meu vault", layout="centered")
st.title("Pergunte ao meu vault")
st.caption(
    "Corpus público do vault, com citação do arquivo de origem. "
    "Se o assunto não estiver nas notas, a resposta recusa em vez de inventar."
)


def chamar(metodo: str, caminho: str, json: dict | None = None, timeout: float = 180):
    with httpx.Client(timeout=timeout) as cliente:
        resposta = cliente.request(metodo, f"{API}{caminho}", json=json)
        resposta.raise_for_status()
        return resposta.json()


def obter_saude():
    try:
        with httpx.Client(timeout=2) as cliente:
            resposta = cliente.get(f"{API}/saude")
            resposta.raise_for_status()
            return resposta.json()
    except httpx.HTTPError:
        return None


if "resposta" not in st.session_state:
    st.session_state.resposta = None
    st.session_state.citacoes = []
    st.session_state.descartadas = []
    st.session_state.trechos = []
    st.session_state.relatorio = None

saude = obter_saude()
with st.sidebar:
    st.subheader("Serviço")
    st.write(f"API: `{API}`")
    if saude is None:
        st.warning("A API do vault não respondeu. Confira se o serviço rag-vault-api está no ar.")
    else:
        st.success(f"API no ar. Provedor: {saude.get('provedor', 'gemini')}")

forcar = st.checkbox("Forçar reindexação", value=False)
if st.button("Indexar notas"):
    try:
        with st.spinner("Lendo as notas e atualizando o índice..."):
            st.session_state.relatorio = chamar("POST", "/indexar", {"forcar": forcar})
    except httpx.HTTPError as exc:
        detalhe = exc.response.text if getattr(exc, "response", None) is not None else str(exc)
        st.error(f"Não foi possível indexar. {detalhe}")

relatorio = st.session_state.relatorio
if relatorio:
    st.success(
        f"Indexação concluída. {relatorio.get('notas', 0)} notas, "
        f"{relatorio.get('incluidas', 0)} atualizadas, "
        f"{relatorio.get('inalteradas', 0)} sem mudança."
    )
    if relatorio.get("notas", 0) == 0:
        st.info("Nenhuma nota encontrada na pasta do vault.")

pergunta = st.text_area("Sua pergunta", height=120, placeholder="Quem é o defunto autor?")
if st.button("Perguntar"):
    if not pergunta or len(pergunta.strip()) < 2:
        st.warning("Escreva uma pergunta.")
    else:
        try:
            with st.spinner("Consultando as notas..."):
                corpo = chamar("POST", "/perguntar", {"pergunta": pergunta.strip()})
            st.session_state.resposta = corpo.get("resposta", "")
            st.session_state.citacoes = corpo.get("citacoes", [])
            st.session_state.descartadas = corpo.get("citacoes_descartadas", [])
            st.session_state.trechos = corpo.get("trechos", [])
        except httpx.HTTPError as exc:
            detalhe = exc.response.text if getattr(exc, "response", None) is not None else str(exc)
            st.error(f"A pergunta não foi respondida. {detalhe}")

if st.session_state.resposta:
    st.subheader("Resposta")
    if st.session_state.resposta.strip() == "Não encontrei isso no vault.":
        st.info(st.session_state.resposta)
    else:
        st.write(st.session_state.resposta)
    st.subheader("Citações na resposta")
    if not st.session_state.citacoes:
        st.caption("A resposta não citou um trecho recuperado.")
    for citacao in st.session_state.citacoes:
        st.markdown(f"**[{citacao['id']}]**")
        st.caption(citacao.get("titulo") or citacao["caminho"])
    if st.session_state.descartadas:
        st.warning("O modelo citou fonte que não estava entre os trechos. A citação foi retirada.")
    with st.expander("Trechos consultados"):
        for trecho in st.session_state.trechos:
            st.markdown(f"`{trecho['caminho']}`")
            st.write(trecho.get("trecho", ""))
