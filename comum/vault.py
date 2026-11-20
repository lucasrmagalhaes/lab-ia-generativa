"""Garante a pasta do corpus: pasta montada ou clone opcional.

O token, quando existe, vai na configuração do Git via ambiente. Ele não entra
na URL nem na lista de argumentos, para não aparecer em `ps` nem no log do clone.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

PLACEHOLDERS = {".gitkeep", ".gitignore"}


class VaultErro(RuntimeError):
    """A pasta do vault não pôde ser preparada."""


def montar_comando_clone(repo: str, destino: Path) -> list[str]:
    return ["git", "clone", "--depth", "1", repo, str(destino)]


def ambiente_clone(token: str | None, base: dict[str, str] | None = None) -> dict[str, str]:
    ambiente = dict(base if base is not None else os.environ)
    ambiente["GIT_TERMINAL_PROMPT"] = "0"
    if token:
        ambiente["GIT_CONFIG_COUNT"] = "1"
        ambiente["GIT_CONFIG_KEY_0"] = "http.extraheader"
        ambiente["GIT_CONFIG_VALUE_0"] = f"AUTHORIZATION: bearer {token}"
    return ambiente


def garantir_vault(
    caminho: Path,
    repo: str | None = None,
    token: str | None = None,
    clonar: bool = False,
    executor=None,
) -> Path:
    """Usa as notas que já estão na pasta. Só clona se ela não tiver Markdown.

    Uma pasta que já tem Markdown vence o clone. O exemplo versionado
    não é sobrescrito por acidente.
    """

    caminho = Path(caminho)
    caminho.mkdir(parents=True, exist_ok=True)
    if token and any(caractere in token for caractere in "\r\n"):
        raise VaultErro("VAULT_TOKEN inválido.")
    if any(caminho.rglob("*.md")):
        return caminho
    if not clonar:
        return caminho
    if not repo:
        raise VaultErro("VAULT_CLONAR está ativo, mas VAULT_REPO está vazio.")
    if (caminho / ".git").exists():
        raise VaultErro(
            f"{caminho} já é um repositório Git, mas não há notas .md. "
            "Confira VAULT_REPO."
        )
    _esvaziar_placeholders(caminho)
    comando = montar_comando_clone(repo, caminho)
    ambiente = ambiente_clone(token)
    rodar = executor or subprocess.run
    resultado = rodar(
        comando,
        capture_output=True,
        text=True,
        env=ambiente,
        timeout=180,
    )
    if getattr(resultado, "returncode", 1) != 0:
        erro = (getattr(resultado, "stderr", "") or getattr(resultado, "stdout", "") or "erro desconhecido")
        if token:
            erro = erro.replace(token, "***")
        raise VaultErro(f"Falha ao clonar o vault: {erro.strip()[:500]}")
    return caminho


def _esvaziar_placeholders(destino: Path) -> None:
    entradas = [item for item in destino.iterdir() if item.name != ".git"]
    if not entradas:
        return
    if all(item.name in PLACEHOLDERS and item.is_file() for item in entradas):
        for item in entradas:
            item.unlink()
        return
    raise VaultErro(
        f"A pasta {destino} não está vazia e não contém notas .md. "
        "Esvazie a pasta para clonar o vault ou monte a pasta que já tem as notas."
    )
