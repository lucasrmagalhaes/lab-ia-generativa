"""O que vem da web é dado de terceiros: endereço, texto e tempo têm limite.

O agente não abre páginas. Ele lê título, URL e trecho que o buscador devolve.
Mesmo assim, uma URL interna na lista de fontes pode ser aberta por quem chama a
API, e um trecho pode trazer instruções escritas para o modelo.
"""

from __future__ import annotations

import contextvars
import ipaddress
import re
import socket
import threading
import unicodedata
from typing import Any, Callable
from urllib.parse import urlsplit

LIMITE_URL = 2000
PRAZO_DNS = 2.0
LINK_REMOVIDO = "[link removido]"

SUFIXOS_INTERNOS = (".localhost", ".local", ".internal", ".lan", ".home", ".corp", ".intranet", ".home.arpa")
NAT64 = ipaddress.ip_network("64:ff9b::/96")

_MARCADORES = re.compile(r"(?i)\b(action input|action|observation|final answer|thought|question)\s*[:\uff1a]")
_LINK = re.compile(r"(?i)(?:[a-z][a-z0-9+.\-]*://|www\.|javascript:|data:)(?:\[[0-9a-f:.%]*\])?[^\s<>\"'`\[\]|]+")
# O que pode sobrar depois de uma URL conhecida: pontuação ou o fecho de um link Markdown.
_SOBRA = re.compile(r"[.,;:!?*}]*(?:\)[^/@:\\]*)?")


class PrazoEsgotado(TimeoutError):
    """A etapa passou do tempo permitido."""


def com_prazo(funcao: Callable[[], Any], segundos: float) -> Any:
    """Roda `funcao` numa thread e desiste depois de `segundos`.

    A thread abandonada termina sozinha, pelo tempo limite de quem ela chamou.
    """

    if segundos <= 0:
        raise PrazoEsgotado("tempo esgotado")
    caixa: dict[str, Any] = {}
    contexto = contextvars.copy_context()  # mantém o trace aberto dentro da thread

    def alvo() -> None:
        try:
            caixa["valor"] = contexto.run(funcao)
        except BaseException as exc:  # noqa: BLE001 - devolvida a quem chamou
            caixa["erro"] = exc

    thread = threading.Thread(target=alvo, daemon=True)
    thread.start()
    thread.join(min(segundos, threading.TIMEOUT_MAX))
    if thread.is_alive():
        raise PrazoEsgotado("tempo esgotado")
    if "erro" in caixa:
        raise caixa["erro"]
    return caixa["valor"]


def resolver_dns(nome: str) -> list[str]:
    return [str(item[4][0]) for item in socket.getaddrinfo(nome, None, type=socket.SOCK_STREAM)]


def url_publica(url: str, resolver: Callable[[str], list[str]] | None = None) -> bool:
    """Aceita só http(s) para um endereço público.

    Com `resolver`, o nome também não pode apontar para dentro. Nome que não
    resolve fica: ele não leva a lugar interno nenhum, e o agente não o abre.
    """

    if not url or len(url) > LIMITE_URL or re.search(r"[\s\\\x00-\x1f\x7f]", url):
        return False
    try:
        partes = urlsplit(url)
        _ = partes.port  # porta inválida levanta ValueError
        nome = unicodedata.normalize("NFKC", partes.hostname or "").replace("\u3002", ".").rstrip(".").lower()
    except ValueError:
        return False
    if partes.scheme.lower() not in {"http", "https"} or not nome or "@" in partes.netloc or "%" in nome:
        return False
    ip = _como_ip(nome)
    if ip is not None:
        return _ip_publico(ip)
    # Nome sem ponto é serviço da rede local, como os do Compose.
    if "." not in nome or nome.endswith(SUFIXOS_INTERNOS):
        return False
    if resolver is None:
        return True
    try:
        enderecos = com_prazo(lambda: resolver(nome), PRAZO_DNS)
    except (OSError, UnicodeError):  # PrazoEsgotado também é OSError
        return True
    return all(_ip_publico(ipaddress.ip_address(item.split("%")[0])) for item in enderecos)


def limpar_texto(texto: Any, limite: int) -> str:
    """Uma linha só, sem caractere invisível, sem os marcadores do ReAct e com tamanho máximo."""

    bruto = unicodedata.normalize("NFC", str(texto or "")[: limite * 4])
    visivel = "".join(c for c in bruto if unicodedata.category(c) not in {"Cf", "Cs", "Co"})
    linha = re.sub(r"[\s\x00-\x1f\x7f]+", " ", visivel).strip()
    return _MARCADORES.sub(r"\1 -", linha)[:limite]


def remover_links_estranhos(texto: str, permitidas: list[str]) -> tuple[str, list[str]]:
    """Tira do texto todo link que não veio da busca. Devolve também o que saiu."""

    conhecidas = {variante for url in permitidas for variante in (url, url.rstrip("/"), url.rstrip("/") + "/")}
    removidas: list[str] = []

    def trocar(achado: re.Match[str]) -> str:
        link = achado.group(0)
        candidatas = [link, f"https://{link}", f"http://{link}"]
        if any(c.startswith(u) and _SOBRA.fullmatch(c[len(u) :]) for c in candidatas for u in conhecidas):
            return link
        limpo = link.rstrip(".,;:!?*)}")
        removidas.append(limpo)
        return LINK_REMOVIDO + link[len(limpo) :]

    return _LINK.sub(trocar, texto), removidas


def _como_ip(nome: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(nome)
    except ValueError:
        pass
    # Formas que o sistema aceita como IPv4: 127.1, 2130706433, 0x7f.0.0.1, 0177.0.0.1.
    if re.fullmatch(r"(0x[0-9a-f]*|\d+)(\.(0x[0-9a-f]*|\d+))*", nome):
        try:
            return ipaddress.IPv4Address(socket.inet_aton(nome))
        except OSError:
            return ipaddress.IPv4Address("0.0.0.0")  # número que não é endereço: recusa
    return None


def _ip_publico(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address):
        embutido = ip.ipv4_mapped or ip.sixtofour or (ip.teredo[1] if ip.teredo else None)
        if embutido is None and ip in NAT64:
            embutido = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if embutido is not None:
            return _ip_publico(embutido)
    return ip.is_global and not ip.is_multicast
