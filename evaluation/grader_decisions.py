"""Ce que decide reellement le routeur (grader) sur les 3 familles de questions.

Objectif : savoir si vider le contexte refuse par le grameur provoque de faux refus
sur les questions dont la reponse EST dans le PDF, avant de changer le comportement.

Cout reel : une question = un appel fournisseur. Par defaut la grille complete consomme
23 appels (12 ON + 6 OFF + 5 ABSENT) sur le quota gratuit de 100/jour. `--dry-run` mesure
exactement la meme chose cote retrieval (contexte assemble, scores, sources) sans aucun
appel modele ; `--limit N` borne la grille quand le quota restant est serré.

Usage :  python evaluation/grader_decisions.py [--dry-run] [--limit N]
Sortie : evaluation/metrics/grader_decisions.json
"""

import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROJECT = REPO
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(PROJECT)

from core import llm  # noqa: E402
from core import vector_store as vs  # noqa: E402
from agents import orchestrator as o  # noqa: E402
from questions import TUNED, HELDOUT, pdf_pages, verified  # noqa: E402

METRICS = Path(__file__).resolve().parent / "metrics"
METRICS.mkdir(parents=True, exist_ok=True)


def provenance():
    """Trace de ce qui a produit l'artefact : revision, etat reel de l'arbre, roles mesurés."""
    from provenance import snapshot

    return snapshot(REPO, provider=llm.PROVIDER,
                    router_models=llm.role_models("router"), real_provider_calls=None)


vs.initialise("grader")
pages = pdf_pages()

# Le quota gratuit est compté par modele et glissant : l'operateur doit pouvoir borner la
# grille sans modifier le script.
dry_run = "--dry-run" in sys.argv
limit = None
if "--limit" in sys.argv:
    limit = int(sys.argv[sys.argv.index("--limit") + 1])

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
asked = 0
stopped = None
flat = [(group, label, question) for group, items in (("ON", ON), ("OFF", OFF), ("ABSENT", ABSENT))
        for label, question in items]
for group, label, question in (flat[:limit] if limit is not None else flat):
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
    if dry_run:
        # Le contexte assemble se verifie sans consommer un seul appel : c'est la moitie de
        # la decision du routeur, et la seule partie reproductible hors ligne.
        decision, routed, billed, elapsed = "", "generate" if usable else "web_search", {}, None
    else:
        asked += 1
        request_id = f"grader-{asked}"
        t0 = time.monotonic()
        try:
            decision = o.call_llm(request_id, "router", prompt=prompt,
                                  max_tokens=o.ROUTER_MAX_TOKENS).upper()
        except Exception as exc:  # noqa: BLE001 - une panne reelle doit etre ecrite, pas masquee
            stopped = {"group": group, "label": label, "question": question,
                       "error": f"{type(exc).__name__}: {exc}"[:400]}
            break
        elapsed = round(time.monotonic() - t0, 2)
        billed = (o.take_usage(request_id).get("calls") or {}).get("router") or {}
        routed = "generate" if ("OUI" in decision or "YES" in decision) else "web_search"
    rows.append({"group": group, "label": label, "question": question,
                 "decision": decision[:12], "routed": routed, "sources": len(usable),
                 "prompt_chars": len(prompt), "s": elapsed,
                 "model": billed.get("model"),
                 "input_tokens": billed.get("input"),
                 "output_tokens": billed.get("output"),
                 "reasoning_tokens": billed.get("reasoning"),
                 "top1": round(hits[0]["score"], 4) if hits else 0})
    print(f"{group:7} {label:14} decision={decision[:10]!r:14} -> {routed}"
          + (f" [{rows[-1]['model']} {elapsed}s in={billed.get('input')}]" if not dry_run else ""))

confusion = {}
for g in ("ON", "OFF", "ABSENT"):
    subset = [r for r in rows if r["group"] == g]
    confusion[g] = {"total": len(subset),
                    "grade_ok_generate": sum(1 for r in subset if r["routed"] == "generate"),
                    "sent_to_web": sum(1 for r in subset if r["routed"] == "web_search")}
print("\n=== DECISIONS DU GRADER ===")
print(json.dumps(confusion, indent=2, ensure_ascii=False))
meta = provenance()
meta["real_provider_calls"] = asked
meta["dry_run"] = dry_run
meta["input_tokens"] = sum(r.get("input_tokens") or 0 for r in rows)
meta["output_tokens"] = sum((r.get("output_tokens") or 0) + (r.get("reasoning_tokens") or 0)
                            for r in rows)
meta["models_used"] = sorted({r["model"] for r in rows if r.get("model")})
report = {"provenance": meta, "confusion": confusion, "rows": rows,
          "complete": stopped is None and not dry_run}
if stopped:
    # Un artefact partiel ne doit pas pouvoir se lire comme la grille complete — ni, surtout,
    # ecraser la version precedente qui porte les decisions reellement obtenues.
    report["stopped_reason"] = stopped
    report["hint"] = ("relancer apres la remise a zero glissante du quota gratuit ; ne pas "
                      "publier un artefact incomplet comme preuve de la grille")
# Le fichier principal ne porte que la grille reelle complete : un dry-run (0 appel) ou une
# course coupee par le quota va dans son propre artefact, sinon la mesure perdue ne revient pas.
out_name = ("grader_decisions_dryrun.json" if dry_run else
            "grader_decisions_partial.json" if stopped else "grader_decisions.json")
(METRICS / out_name).write_text(
    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"artefact ecrit : evaluation/metrics/{out_name}")
print(f"appels fournisseur reels : {asked} (dry_run={dry_run}) "
      f"tokens entrees={meta['input_tokens']} sorties+raisonnement={meta['output_tokens']} "
      f"modeles={meta['models_used']}")
if stopped:
    print("ARRET sur panne reelle : " + json.dumps(stopped, ensure_ascii=False))
