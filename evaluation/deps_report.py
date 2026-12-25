"""Inventaire reproducible des dependances attendues par le pipeline.

`metrics/deps_report.json` etait cite dans ce dossier sans script pour le produire : un chiffre
sans mesure n'est pas une preuve. Ce harnais re-emet le rapport en important reellement chaque
paquet dans l'interpreteur qui sert l'application — c'est ce que le conteneur du Space fait au
démarrage, pas une lecture de `requirements.txt`.

Aucun appel fournisseur : 0 requete sortante vers Groq ou Anthropic.
Usage : venv/Scripts/python.exe evaluation/deps_report.py
"""
import importlib
import json
import os
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(REPO), str(HERE)]

from provenance import snapshot  # noqa: E402

METRICS = HERE / "metrics"
METRICS.mkdir(parents=True, exist_ok=True)

# (paquet, nom d'import, ce qui l'utilise dans l'application)
DEPENDENCIES = [
    ("fastapi", "fastapi", "api/ — backend HTTP"),
    ("uvicorn", "uvicorn", "app.py — processus serveur"),
    ("gradio", "gradio", "interface/gradio_app.py — demonstration publique"),
    ("httpx", "httpx", "core/llm.py — seul transport vers le fournisseur"),
    ("python-dotenv", "dotenv", "core/llm.py — lecture de .env hors conteneur"),
    ("qdrant-client", "qdrant_client", "core/vector_store.py — backend vectoriel"),
    ("sentence-transformers", "sentence_transformers",
     "core/vector_store.py — encodeur local bge-small-en-v1.5"),
    ("langgraph", "langgraph", "core/graph.py — graphe du pipeline"),
    ("langchain-core", "langchain_core", "agents/orchestrator.py — messages d'etat"),
    ("pydantic", "pydantic", "api/models.py — contrats d'entree/sortie"),
]

# Ce qui doit etre absent : aucun SDK payant ne doit pouvoir se glisser dans le chemin normal.
OPTIONAL_ABSENT = [("groq", "groq"), ("anthropic", "anthropic"), ("langfuse", "langfuse")]


def probe(module: str) -> dict:
    try:
        mod = importlib.import_module(module)
    except Exception as exc:  # noqa: BLE001 - l'absence est le resultat utile
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:160]}
    return {"ok": True, "version": getattr(mod, "__version__", "sans __version__")}


report = {
    "provenance": {**snapshot(REPO), "provider_calls": 0,
                   "python": sys.version.split()[0],
                   "interpreter": str(Path(sys.executable).name),
                   "platform": platform.platform()},
    "attendues": {},
    "facultatives_absentes": {},
    "secrets": {},
}
for dist, module, used_by in DEPENDENCIES:
    entry = probe(module)
    entry["utilise_par"] = used_by
    report["attendues"][dist] = entry

for dist, module in OPTIONAL_ABSENT:
    entry = probe(module)
    report["facultatives_absentes"][dist] = {
        "installe": entry["ok"],
        "note": ("importable mais jamais appele tant que ENABLE_PAID_FALLBACK est faux"
                 if entry["ok"] else "absente de l'interpreteur — chemin payant inexistant")}

# Forme non reversible : presence et longueur seulement, jamais la valeur.
# `core.llm` est importe ici parce que c'est lui qui charge `.env` : sans ce meme chemin, le
# rapport afficherait « cle absente » la ou l'application la voit.
from core import llm  # noqa: E402,F401
from core.telemetry import secret_shape  # noqa: E402

report["secrets"] = {
    "GROQ_API_KEY": secret_shape(os.getenv("GROQ_API_KEY")),
    "ANTHROPIC_API_KEY": secret_shape(os.getenv("ANTHROPIC_API_KEY")),
    "QDRANT_API_KEY": secret_shape(os.getenv("QDRANT_API_KEY")),
    "LANGFUSE_PUBLIC_KEY": secret_shape(os.getenv("LANGFUSE_PUBLIC_KEY")),
    "LANGFUSE_SECRET_KEY": secret_shape(os.getenv("LANGFUSE_SECRET_KEY")),
}
report["fournisseur_actif"] = {
    "LLM_PROVIDER": os.getenv("LLM_PROVIDER", "groq"),
    "ENABLE_PAID_FALLBACK": os.getenv("ENABLE_PAID_FALLBACK", "false"),
    "roles": {kind: llm.role_models(kind) for kind in ("generate", "router", "evaluate")},
    "budget_applicatif": {"requetes_jour": llm.DAILY_REQUEST_LIMIT,
                          "tokens_jour": llm.DAILY_TOKEN_LIMIT},
}

missing = [d for d, e in report["attendues"].items() if not e["ok"]]
(METRICS / "deps_report.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

print(f"interpreteur {sys.executable} — python {sys.version.split()[0]}")
for dist, entry in report["attendues"].items():
    print(f"{'OK  ' if entry['ok'] else 'MAN'} {dist:22} {entry.get('version', entry.get('error'))}")
print("\nabsentes volontairement :",
      {d: e["installe"] for d, e in report["facultatives_absentes"].items()})
print("secrets :", report["secrets"])
print(f"\ndependances attendues manquantes : {len(missing)} {missing}")
print("JSON : evaluation/metrics/deps_report.json (0 appel fournisseur)")
