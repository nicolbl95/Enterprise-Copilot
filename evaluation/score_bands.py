"""Distribution des scores de similarite : questions pertinentes vs hors sujet.

Le SIMILARITY_FLOOR herite (0.20) ne rejette jamais rien avec bge-small-en-v1.5 :
cette mesure remplace une valeur supposee par un seuil justifie, et verifie qu'il
ne coupe aucune question legitime.
"""

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROJECT = REPO
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

os.chdir(PROJECT)
from core import vector_store as vs  # noqa: E402
from provenance import snapshot  # noqa: E402
from questions import TUNED, HELDOUT, pdf_pages, verified  # noqa: E402

METRICS = Path(__file__).resolve().parent / "metrics"
METRICS.mkdir(parents=True, exist_ok=True)


vs.initialise("floor")

# 1. questions dont la reponse EST dans le PDF (tunees + held-out)
pages = pdf_pages()
on_topic = []
for group in (TUNED, HELDOUT):
    for label, question, pattern, lang, found in verified(group, pages)[0]:
        on_topic.append((f"ON::{label}", question))

# 2. questions completement etrangeres au manuel d'entreprise
off_topic = [
    ["Recette", "Quelle est la recette des crêpes au sarrasin ?"],
    ["Capitale", "Quelle est la capitale du Japon ?"],
    ["Meteo", "Quel temps fera-t-il demain à Marseille ?"],
    ["Sport", "Qui a gagné la coupe du monde de football 2022 ?"],
    ["Chanson", "Quelles sont les paroles de Imagine de John Lennon ?"],
    ["Astronomie", "Quelle est la distance entre la Terre et la Lune ?"],
    ["Vol", "Quel est le prix d'un vol Paris-New York demain ?"],
    ["EN recipe", "How do I bake a chocolate cake at home?"],
    ["EN weather", "Will it rain in London this weekend?"],
    ["EN movie", "Who directed the movie Inception?"],
]

# 3. questions sur NovaTech mais sans reponse dans le document (cas delicat pour la demo)
absent = [
    ["TVA", "Quel est le numéro de TVA intracommunautaire de NovaTech ?"],
    ["Conjoint", "Comment s'appelle le conjoint du directeur général ?"],
    ["Bourse", "À quel cours l'action NovaTech est-elle cotée en bourse ?"],
    ["IBAN", "Quel est l'IBAN du compte bancaire de NovaTech ?"],
    ["EN stock", "What is NovaTech's share price today?"],
    ["EN vacation", "How many vacation days does the CEO personally take?"],
]

rows = []
for title, question in on_topic + off_topic + absent:
    hits = vs.search(question, top_k=8, request_id="floor")
    group = title.split("::")[0] if title.startswith("ON") else (
        "ABSENT" if any(title == a[0] for a in absent) else "OFF")
    rows.append({"group": group, "label": title, "question": question,
                 "scores": [round(h["score"], 4) for h in hits],
                 "pages": [h["page"] for h in hits]})
    print(f"{group:7} {title:18} top1={rows[-1]['scores'][0]:.4f} "
          f"top8min={min(rows[-1]['scores']):.4f} all={rows[-1]['scores']}")


def band(group):
    s = [r["scores"][0] for r in rows if r["group"] == group]
    return {"n": len(s), "min": round(min(s), 4), "max": round(max(s), 4),
            "median": round(sorted(s)[len(s) // 2], 4)}


print("\n=== TOP-1 PAR GROUPE ===")
summary = {g: band(g) for g in ("ON", "OFF", "ABSENT")}
print(json.dumps(summary, indent=2))
(METRICS / "score_bands.json").write_text(
    json.dumps({"summary": summary, "rows": rows,
                # Le mode de classement est consigne : les scores changes sont ceux du chemin
                # reellement execute (cosine seule ou fusion lexicale), pas d'une configuration
                # theorique.
                "retrieval": vs.status().get("retrieval"),
                "provenance": snapshot(REPO, provider_calls=0)},
               indent=2, ensure_ascii=False), encoding="utf-8")
