"""Protections appliquées avant tout import de langchain.

« transformers » n'est jamais utilisé par l'application. Pourtant
langchain-core < 1.6 tente de l'importer dès son chargement, en
n'interceptant que ImportError. Dans un environnement partagé où
transformers est installé avec un PyTorch défectueux (cas fréquent sous
Windows : « WinError 1114 ... torch\\lib\\c10.dll »), l'import lève un
OSError : langchain, et donc tous les agents de langage, deviennent
inutilisables.

Marquer le module comme absent (``sys.modules[name] = None``) fait lever un
ImportError propre à tout ``import transformers`` ultérieur : langchain le
traite comme « non installé » et poursuit normalement. Aucun import réel
n'est tenté, donc aucun coût au démarrage.
"""

from __future__ import annotations

import os
import sys

UNUSED_HEAVY_MODULES = ("transformers",)


def block_unused_heavy_modules() -> None:
    if os.getenv("BI_ALLOW_TRANSFORMERS") == "1":
        return
    for name in UNUSED_HEAVY_MODULES:
        sys.modules.setdefault(name, None)


block_unused_heavy_modules()
