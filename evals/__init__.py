"""Avaliação (evals) do rag-vault e do agente-web.

Rode da raiz do repositório: `python -m evals` (modo mock, sem rede).
"""

from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
for _pasta in ("rag-vault", "agente-web", ""):
    _caminho = str(RAIZ / _pasta) if _pasta else str(RAIZ)
    if _caminho not in sys.path:
        sys.path.insert(0, _caminho)
