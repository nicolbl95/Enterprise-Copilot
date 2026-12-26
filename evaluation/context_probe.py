"""Sonde de contexte : un fait attendu etait-il reellement presente au generateur ?

Pourquoi ce script existe : l'audit de la reponse publique (`answer_audit.py`) releve une ligne du
tableau 10.2 absente (DORA). Dire « omission venue du retrieval » ou « omission venue de la
generation » ne se decide pas a l'oral : la meme requete que celle du visiteur est rejouee contre
l'index local, et on cherche le fait dans les passages rendus. 0 appel fournisseur — seul le modele
d'embedding local tourne — donc cette mesure ne consomme aucun quota.

Sortie : evaluation/metrics/context_probe.json
"""
import argparse
import io
import json
import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from dotenv import load_dotenv  # noqa: E402
from provenance import snapshot  # noqa: E402

load_dotenv(REPO / ".env")

DEFAULT_QUESTION = "Quelles certifications NovaTech a-t-elle obtenues, et lesquelles sont en cours ?"
DEFAULT_MARKERS = ["DORA", "ISO 9001", "ISO 27001", "SOC 2", "SecNumCloud", "HDS", "PCI-DSS"]
DRIVING = ("core/vector_store.py", "agents/orchestrator.py", "evaluation/answer_audit.py")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", default=DEFAULT_QUESTION)
    ap.add_argument("--markers", default=",".join(DEFAULT_MARKERS))
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--out", default=str(HERE / "metrics" / "context_probe.json"))
    args = ap.parse_args()

    from core import vector_store

    markers = [m.strip() for m in args.markers.split(",") if m.strip()]
    hits = vector_store.search(args.question, top_k=args.top_k)

    passages = []
    for rank, h in enumerate(hits, start=1):
        text = h.get("text", "")
        found = [m for m in markers if re.search(re.escape(m), text, re.I)]
        passages.append({"rang": rank, "page": h["page"], "fichier": h["file_name"],
                         "score": round(float(h["score"]), 4), "longueur": len(text),
                         "marqueurs": found})

    porteurs = {m: [p["rang"] for p in passages if m in p["marqueurs"]] for m in markers}
    absents = sorted(m for m, r in porteurs.items() if not r)

    report = {
        "question": args.question,
        "top_k": args.top_k,
        "passages": passages,
        "marqueurs": markers,
        "faits_portes_par_le_contexte": {m: r for m, r in porteurs.items() if r},
        "faits_absents_du_contexte": absents,
        "conclusion": ("le fait absent de la reponse etait bien presente au generateur : "
                       "omission imputable a la generation"
                       if not absents else
                       "au moins un fait attendu n'est pas dans le contexte : omis par le retrieval"),
        "provenance": snapshot(REPO, driving=DRIVING, provider_calls=0),
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                               encoding="utf-8")

    print(f"question : {args.question}")
    for p in passages:
        print(f"  rang {p['rang']} p. {p['page']} score={p['score']} marques={p['marqueurs']}")
    print("faits absents du contexte :", absents or "aucun")
    print("->", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
