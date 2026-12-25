"""Ce que decide reellement le routeur (grader) sur les 3 familles de questions.

Objectif : savoir si vider le contexte refuse par le grameur provoque de faux refus
sur les questions dont la reponse EST dans le PDF, avant de changer le comportement.
"""

import json
import os
import sys
from pathlib import Path

PROJECT = REPO
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(PROJECT)

from core import vector_store as vs  # noqa: E402
from agents import orchestrator as o  # noqa: E402
from cases import TUNED, HELDOUT, pdf_pages, verified  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
METRICS = Path(__file__).resolve().parent / "metrics"
METRICS.mkdir(parents=True, exist_ok=True)


vs.initialise("grader")
pages = pdf_pages()

ON = [v[:2] for v in verified(TUNED, pages)[0]] + [v[:2] for v in verified(HELDOUT, pages)[0]]
# On garde les questions les plus faibles en score pour risquer un faux refus.
ON = ON[:12]
OFF = [["Recette", "Quelle est la recette des crêpes au sarrasin ?"],
       ["Sport", "Qui a gagné la coupe du monde de football 2022 ?"],
       ["Meteo", "Quel temps fera-t-il demain à Marseille ?"],
       ["EN movie", "Who directed the movie Inception?"],
       ["Astronomie", "Quelle est la distance entre la Terre et la Lune ?"],
       ["Chanson", "Quelles sont les paroles de Imagine de John Lennon ?"]]
ABSENT = [["TVA", "Quel est le numéro de TVA intracommunautaire de NovaTech ?"],
          ["Bourse", "À quel cours l'action NovaTech est-elle cotée en bourse ?"],
          ["Conjoint", "Comment s'appelle le conjoint du directeur général ?"],
          ["EN stock", "What is NovaTech's share price today?"],
          ["EN vacation", "How many vacation days does the CEO personally take?"]]

rows = []
for group, items in (("ON", ON), ("OFF", OFF), ("ABSENT", ABSENT)):
    for label, question in items:
        hits = vs.search(question, top_k=o.RETRIEVAL_TOP_K, request_id="grader")
        usable = [h for h in hits if h["score"] >= o.SIMILARITY_FLOOR and h["text"]]
        context = "\n\n".join(f"[{h['file_name']} — p. {h['page']}]\n{h['text']}" for h in usable)
        prompt = f"""Analyse la question, l'historique conversationnel et le contexte documentaire.

Tu dois répondre UNIQUEMENT par 'OUI' ou 'NON'.

Réponds OUI si :
- le contexte documentaire contient l'information nécessaire ;
- OU l'historique conversationnel contient l'information nécessaire ;
- OU la question est une question de suivi qui dépend de la conversation précédente.

Réponds NON seulement si ni le contexte documentaire ni l'historique ne permettent de répondre.

Historique conversationnel :
Aucun historique conversationnel disponible.

Question actuelle :
{question}

Contexte documentaire :
{context[:6000]}
"""
        decision = o.call_llm("grader", "router", max_tokens=8,
                              messages=[{"role": "user", "content": prompt}]).upper()
        routed = "generate" if ("OUI" in decision or "YES" in decision) else "web_search"
        rows.append({"group": group, "label": label, "question": question,
                     "decision": decision[:12], "routed": routed, "sources": len(usable),
                     "top1": round(hits[0]["score"], 4) if hits else 0})
        print(f"{group:7} {label:14} decision={decision[:10]!r:14} -> {routed}")

confusion = {}
for g in ("ON", "OFF", "ABSENT"):
    subset = [r for r in rows if r["group"] == g]
    confusion[g] = {"total": len(subset),
                    "grade_ok_generate": sum(1 for r in subset if r["routed"] == "generate"),
                    "sent_to_web": sum(1 for r in subset if r["routed"] == "web_search")}
print("\n=== DECISIONS DU GRADER ===")
print(json.dumps(confusion, indent=2, ensure_ascii=False))
(METRICS / "grader_decisions.json").write_text(
    json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
