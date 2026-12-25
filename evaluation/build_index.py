"""Reconstruit l'index vectoriel versionne (knowledge/novatech_index.json) et en controle la qualite.

A lancer apres toute modification de CHUNK_SIZE, CHUNK_OVERLAP, CHUNK_STRIP_BOILERPLATE,
EMBED_MODEL ou du PDF source : la signature encodee dans l'index rend alors l'ancien
fichier incompatible et le Space le reconstruirait au demarrage. Le reconstruire ici
rend au contraire le demarrage du Space instantane.
"""

import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
METRICS = Path(__file__).resolve().parent / "metrics"
METRICS.mkdir(parents=True, exist_ok=True)

PROJECT = REPO
sys.path.insert(0, str(PROJECT))
os.chdir(PROJECT)
os.environ.setdefault("PYTHONUNBUFFERED", "1")

from core import vector_store as vs  # noqa: E402
from core.telemetry import configure_logging  # noqa: E402

configure_logging()
t0 = time.time()
state = vs.initialise("build-script")
print("\nSTATE:", json.dumps(state, indent=2, default=str))
print("INDEX EXISTS:", vs.INDEX_PATH.exists(),
      vs.INDEX_PATH.stat().st_size if vs.INDEX_PATH.exists() else 0, "bytes")

queries = [
    ("Quelles certifications NovaTech a-t-elle obtenues, et lesquelles sont en cours ?", "certifications"),
    ("What discount is granted for a 36-month commitment?", "remise"),
    ("Quel est le délai de première réponse pour le support Business Critical ?", "sla"),
]
print("\n=== CONTROLE QUALITE DE RECUPERATION ===")
for q, label in queries:
    hits = vs.search(q, top_k=3, request_id="build-script")
    print(f"\n[{label}] {q}")
    for h in hits:
        print(f"   score={h['score']:.4f} p.{h['page']} :: {h['text'][:150]}")

print(f"\ntotal {time.time() - t0:.1f}s")
