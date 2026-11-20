import subprocess
from pathlib import Path

from comum.vault import VaultErro, ambiente_clone, garantir_vault, montar_comando_clone
import pytest


def test_pasta_com_notas_nao_clona(tmp_path: Path):
    (tmp_path / "nota.md").write_text("# oi", encoding="utf-8")
    chamado = {"vezes": 0}

    def executor(*args, **kwargs):
        chamado["vezes"] += 1
        return subprocess.CompletedProcess(args, 0, "", "")

    garantir_vault(
        tmp_path,
        repo="https://example.com/corpus-exemplo.git",
        token="segredo",
        clonar=True,
        executor=executor,
    )
    assert chamado["vezes"] == 0


def test_clone_nao_poe_token_no_comando(tmp_path: Path):
    vistos = {}

    def executor(comando, **kwargs):
        vistos["comando"] = comando
        vistos["env"] = kwargs["env"]
        return subprocess.CompletedProcess(comando, 0, "", "")

    garantir_vault(
        tmp_path,
        repo="https://example.com/corpus-exemplo.git",
        token="segredo",
        clonar=True,
        executor=executor,
    )
    assert "segredo" not in " ".join(vistos["comando"])
    assert vistos["env"]["GIT_CONFIG_VALUE_0"] == "AUTHORIZATION: bearer segredo"
    assert "extraheader" not in " ".join(vistos["comando"])


def test_falha_de_clone_redige_o_token(tmp_path: Path):
    def executor(comando, **kwargs):
        return subprocess.CompletedProcess(comando, 1, "", "fatal: segredo recusado")

    with pytest.raises(VaultErro, match=r"\*\*\*") as exc:
        garantir_vault(
            tmp_path,
            repo="https://example.com/corpus-exemplo.git",
            token="segredo",
            clonar=True,
            executor=executor,
        )
    assert "segredo" not in str(exc.value)


def test_comando_de_clone_aponta_para_o_repositorio():
    comando = montar_comando_clone(
        "https://example.com/corpus-exemplo.git",
        Path("/dados/vault"),
    )
    assert comando[:3] == ["git", "clone", "--depth"]
    ambiente = ambiente_clone(None, base={})
    assert ambiente["GIT_TERMINAL_PROMPT"] == "0"
    assert "GIT_CONFIG_VALUE_0" not in ambiente
