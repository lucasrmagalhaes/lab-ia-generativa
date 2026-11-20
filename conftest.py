"""Garante que os pacotes do monorepo vençam a pasta homônima na raiz."""

from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
for pasta in ("rag-vault", "agente-web", "busca-semantica", "fine-tuning"):
    caminho = str(RAIZ / pasta)
    if caminho in sys.path:
        sys.path.remove(caminho)
    sys.path.insert(0, caminho)

