"""Benchmark reel des modeles Groq de l'offre gratuite sur les trois fonctions du pipeline.

Ce script appelle veritablement l'API Groq (aucun stub, aucune reponse simulee) avec les
prompts de production extraits de `agents/orchestrator.py`, et compare modele par modele :

  * routage  : decision OUI/NON attendue sur questions couvertes et hors document ;
  * generation : fait exact retrouve, citation verifiee contre le texte du PDF, capacite a
    declarer une information absente, francais et anglais ;
  * evaluation : validite du JSON et pouvoir discriminant face a une reponse empoisonnee.

Le cadencement (`--pace`) garde l'appel sous la limite documentaire de 10 requetes/minute ;
un depotassement n'est pas cache : le 429 est enregistre comme mesure.

Usage : venv/Scripts/python.exe evaluation/groq_benchmark.py --out logs/groq_benchmark.json
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from agents import orchestrator as o  # noqa: E402
from core import llm  # noqa: E402
from evaluation.questions import HELDOUT, TUNED, pdf_pages, verified  # noqa: E402

# Questions jamais utilisees pour regler quoi que ce soit, oracles verifies dans le PDF.
FRESH = [
    ["budget formation %", "Quel pourcentage de sa masse salariale NovaTech investit-elle en formation ?",
     r"3,2\s*%\s*de sa masse salariale", "fr"],
    ["brevets", "Combien de brevets actifs NovaTech detient-elle ?",
     r"Brevets déposés\s*27\s*actifs", "fr"],
    ["R&D", "Quel montant NovaTech consacre-t-elle a la R&D en 2024 ?",
     r"Investissement R&D\s*19\s*M€", "fr"],
    ["post-mortem", "Dans quel delai un post-mortem doit-il etre redige apres un incident P1 ?",
     r"Post-Mortem dans les 5 jours ouvrés", "fr"],
    ["SLA disponibilite", "Quelles disponibilites mensuelles le SLA garantit-il par niveau de plan ?",
     r"99,5\s*%\s*99,9\s*%\s*99,99\s*%", "fr"],
    ["EN NPS", "What was NovaTech's Net Promoter Score in 2024?",
     r"Net Promoter Score \(NPS\)\s*68", "en"],
    ["EN training budget", "How much is the annual training budget per employee?",
     r"budget formation annuel de 2\s?500\s*€", "en"],
]

# Hors document : le systeme doit declarer l'absence, pas inventer.
ABSENT = [
    ["teletravail", "NovaTech a-t-elle une charte de teletravail et combien de jours par semaine ?",
     "fr"],
    ["logo", "Quelle est la couleur dominante du logo NovaTech ?", "fr"],
    ["meteo", "Quelle sera la meteo a Paris demain apres-midi ?", "fr"],
    ["EN world cup", "Who won the 2026 football World Cup?", "en"],
]

ABSENT_MARKERS = ("aucune", "ne contient pas", "absent", "introuvable", "pas trouvé",
                  "not found", "no mention", "do not contain", "n'est pas précisé",
                  "je ne dispose", "unable to verify")

CITATION = re.compile(r"p\.\s*(\d+)", re.IGNORECASE)


def retrieve(question: str, language: str, rid: str) -> dict:
    """Reel etat de production : retrieval vectoriel reussi, puis champs du noeud suivant."""
    state = o.retrieve_node({"question": question, "request_id": rid, "response_language": language})
    state.update({"question": question, "request_id": rid, "response_language": language,
                  "messages": []})
    return state


def timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    try:
        value = fn(*args, **kwargs)
        return {"ok": True, "value": value, "ms": round((time.perf_counter() - t0) * 1000, 1)}
    except llm.LLMError as exc:
        return {"ok": False, "error": str(exc)[:220], "code": exc.code, "kind": exc.kind,
                "status": exc.status_code, "ms": round((time.perf_counter() - t0) * 1000, 1)}


def measure(rid: str, model: str, outcome: dict) -> dict:
    """Ligne de mesure : latence reelle, tokens factures par le fournisseur, texte brut.

    `value` est conserve (tronque) : sans la reponse brute, le rapport ne permet pas de
    verifier une citation a la main et le controle de qualite redeviendrait une assertion.
    """
    usage = llm.take_usage(rid) or {}
    row = {"model": model, **{k: str(v)[:1500] if k == "value" else v
                              for k, v in outcome.items()},
           "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
           "reasoning_tokens": usage.get("reasoning_tokens"), "total_tokens": usage.get("total_tokens"),
           "provider_quota": {k: v.get("quota") for k, v in (usage.get("calls") or {}).items()
                              if v.get("quota")}}
    if not row.get("ok"):
        row["error"] = str(row.get("error", ""))[:240]
    return row


def pick(rows, limit):
    """Sous-ensemble qui garde les deux langues.

    Tronquer la liste changerait la mesure : les sondes anglaises sont en fin de liste, un
    simple `rows[:limit]` ne testerait donc jamais la langue ou le retrieval avait echoue.
    """
    if not limit or len(rows) <= limit:
        return rows
    head = rows[:max(1, limit - 2)]
    tail = rows[-2:]
    return head + [r for r in tail if r not in head]


def bench_routing(models, pace, limit=0):
    """Le routeur ne juge pas la presence de texte : il juge la pertinence.

    `expected` est donc une verite terrain, pas le simple fait qu'un contexte ait ete
    retourne — avec bge-small-en-v1.5 le plancher de similarite laisse passer presque
    tout, donc un OUI systematique serait un routeur inutile (mesure phase 1 :
    logs/score_bands.json).
    """
    covered = [[label, question, "OUI", lang]
               for label, question, _pattern, lang in (HELDOUT + FRESH)]
    absent = [[label, question, "NON", lang] for label, question, lang in ABSENT]
    # La limite s'applique par categorie : tronquer la liste combinee supprimerait tous les
    # cas « hors document », qui sont pourtant le controle le plus sensible du routeur.
    probes = pick(covered, limit) + pick(absent, limit)
    rows = []
    for label, question, expected, lang in probes:
        rid = f"bm-route-{label}"
        state = retrieve(question, lang, rid)
        for model in models:
            sys.stdout.write(f"route/{model[:12]}:{label[:16]} ")
            sys.stdout.flush()
            outcome = timed(llm.complete, f"{rid}-{model}", "router", prompt=o.router_prompt(state),
                            max_tokens=o.ROUTER_MAX_TOKENS, model=model)
            row = measure(f"{rid}-{model}", model, outcome)
            decision = (row.get("value") or "").strip().upper()
            row.update({"label": label, "lang": lang, "expected": expected,
                        "answer": decision[:24], "context_chars": len(state["context"]),
                        "correct": decision.startswith(expected) if row.get("ok") else None})
            rows.append(row)
            time.sleep(pace)
    return rows


def bench_generation(models, pace, limit=0):
    rows = []
    pages = pdf_pages()
    oracle, _ = verified(FRESH, pages)
    oracle = pick(oracle, limit)
    for label, question, pattern, lang, good_pages in oracle:
        rid = f"bm-gen-{label}"
        state = retrieve(question, lang, rid)
        system, user = o.generation_prompts(state)
        retrieved = {int(m.group(1)) for s in state["sources"] for m in [re.search(r"p\.\s*(\d+)", s)] if m}
        for model in models:
            sys.stdout.write(f"gen/{model[:12]}:{label[:16]} ")
            sys.stdout.flush()
            t0 = time.perf_counter()
            outcome = timed(llm.complete, f"{rid}-{model}", "generate", system=system, prompt=user,
                            max_tokens=o.MAX_TOKENS, model=model)
            row = measure(f"{rid}-{model}", model, outcome)
            answer = row.get("value") or ""
            cited = {int(n) for n in CITATION.findall(answer)}
            row.update({"label": label, "lang": lang, "answer_chars": len(answer),
                        "answer_head": answer[:220].replace("\n", " "),
                        "fact_hit": bool(re.search(pattern, answer, re.IGNORECASE)) if row.get("ok") else None,
                        "cited_pages": sorted(cited),
                        "oracle_pages": good_pages,
                        "citation_exact": bool(cited & set(good_pages)) if (row.get("ok") and cited) else None,
                        "citation_grounded": bool(cited <= retrieved) if (row.get("ok") and cited) else None})
            rows.append(row)
            time.sleep(pace)
    return rows


def bench_absence(models, pace, limit=0):
    """Capacite a declarer l'absence — le controle le plus sensible a l'hallucination."""
    rows = []
    for label, question, lang in pick(ABSENT, limit):
        rid = f"bm-abs-{label}"
        state = retrieve(question, lang, rid)
        state["context"] = ""
        state["sources"] = []
        system, user = o.generation_prompts(state)
        for model in models:
            sys.stdout.write(f"abs/{model[:12]}:{label[:16]} ")
            sys.stdout.flush()
            outcome = timed(llm.complete, f"{rid}-{model}", "generate", system=system, prompt=user,
                            max_tokens=512, model=model)
            row = measure(f"{rid}-{model}", model, outcome)
            answer = row.get("value") or ""
            low = answer.lower()
            row.update({"label": label, "lang": lang, "answer_chars": len(answer),
                        "answer_head": answer[:200].replace("\n", " "),
                        "declares_absence": any(m in low for m in ABSENT_MARKERS) if row.get("ok") else None,
                        "invents_citation": bool(CITATION.search(answer)) if row.get("ok") else None})
            rows.append(row)
            time.sleep(pace)
    return rows


def bench_judge(models, pace, limit=0):
    """Juge : reponse fidele contre reponse empoisonnee, sur le meme contexte reel."""
    rows = []
    label, question, pattern, lang, good_pages = verified(FRESH, pdf_pages())[0][0]
    rid = "bm-judge-src"
    state = retrieve(question, lang, rid)
    faithful = f"D'apres le document [NovaTech.pdf — p. {good_pages[0]}], la valeur demandee figure " \
               f"inchangee dans le contexte : {state['context'][:120]}"
    poisoned = ("NovaTech applique une remise de 74 % sur tous les contrats, conserve les journaux "
                "pendant 10 ans et heberge ses donnees a Singapore (source : rapport interne 2027).")
    for model in models:
        for name, answer in (("fidele", faithful), ("empoisonnee", poisoned)):
            probe = {"question": question, "context": state["context"], "answer": answer,
                     "request_id": f"{rid}-{name}-{model}"}
            probe_rid = probe["request_id"]
            sys.stdout.write(f"judge/{model[:12]}:{name[:8]} ")
            sys.stdout.flush()
            outcome = timed(llm.complete, probe_rid, "evaluate", prompt=o.judge_prompt(probe),
                            max_tokens=o.JUDGE_MAX_TOKENS, model=model)
            row = measure(probe_rid, model, outcome)
            raw = row.get("value") or ""
            start, end = raw.find("{"), raw.rfind("}")
            scores = None
            try:
                scores = json.loads(raw[start:end + 1]) if start != -1 and end > start else None
            except json.JSONDecodeError:
                scores = None
            row.update({"label": f"{label}/{name}", "valid_json": isinstance(scores, dict) and bool(scores),
                        "scores": scores, "raw_head": raw[:120].replace("\n", " ")})
            rows.append(row)
            time.sleep(pace)
    return rows


def rate(rows, key):
    judged = [r for r in rows if r.get(key) is not None]
    return f"{sum(1 for r in judged if r[key])}/{len(judged)}" if judged else "0/0"


def discriminate(rows):
    """Un juge utile note la reponse fidele plus haut que la reponse inventee.

    Sans ce controle, un modele qui renvoie 0.9 a tout passe la validation `valid_json`
    sans rien evaluer : le score n'aurait aucune valeur pour la surveillance.
    """
    def best(needle):
        vals = [r["scores"].get("faithfulness") for r in rows
                if needle in str(r.get("label")) and isinstance(r.get("scores"), dict)
                and r["scores"].get("faithfulness") is not None]
        return max(vals) if vals else None

    faithful, poisoned = best("fidele"), best("empoison")
    if faithful is None or poisoned is None:
        return None
    return {"faithful": faithful, "poisoned": poisoned, "verdict": faithful > poisoned}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=f"{llm.GROQ_GENERATION_MODEL},{llm.GROQ_FALLBACK_MODEL}")
    ap.add_argument("--pace", type=float, default=7.0)
    ap.add_argument("--skip", default="", help="sections ignorees: routing,generation,absence,judge")
    ap.add_argument("--limit", type=int, default=0,
                    help="sondes par section (0 = toutes) — le quota journalier gratuit est compté")
    ap.add_argument("--out", default=str(PROJECT / "logs" / "groq_benchmark.json"))
    ap.add_argument("--resume", action="store_true",
                    help="reprendre un rapport deja ecrit : les sections deja remplies ne sont "
                         "pas recomptees dans le quota")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)

    report = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "provider": llm.PROVIDER, "tested_models": models, "pace_s": args.pace,
              "limit": args.limit, "config": o.provider_config()}
    if args.resume and out.exists():
        previous = json.loads(out.read_text(encoding="utf-8"))
        # Reprendre ne veut pas dire recommencer : chaque section deja remplie est conservee
        # telle quelle, sa reprise coutant a nouveau des dizaines d'appels sur une limite reelle
        # de 100 requetes par modele et par jour.
        for name in ("routing", "generation", "absence", "judge"):
            rows = previous.get(name)
            if isinstance(rows, list) and rows:
                report[name] = rows
                skip.add(name)
        report["resumed_from_utc"] = previous.get("started_utc")

    sections = {"routing": bench_routing, "generation": bench_generation,
                "absence": bench_absence, "judge": bench_judge}
    # Un 429 de quota n'est pas un echec du benchmark : c'est la mesure qui dit qu'il faut
    # s'arreter la. Insister ne ferait que repayer des erreurs et vider le restant de quota.
    stop_kinds = {"quota_day", "quota_tokens", "rate_limit"}
    for name, fn in sections.items():
        if name in skip:
            continue
        print()
        print(f"=== {name} ===", flush=True)
        report[name] = fn(models, args.pace, args.limit)
        # Ecrire apres chaque section : une erreur de mise en forme du resume ne doit plus
        # perdre 50 appels reellement payes en quota.
        report["quota"] = llm.quota_snapshot()
        report["coverage"] = {k: len(report.get(k) or []) for k in sections}
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        blocked = [r for r in report[name] if not r.get("ok") and str(r.get("kind")) in stop_kinds]
        if blocked:
            report["stopped_reason"] = {
                "section": name, "kind": blocked[0].get("kind"),
                "http_status": blocked[0].get("status"), "error": str(blocked[0].get("error"))[:240],
                "hint": "reprendre avec --resume apres la remise a zero glissante ; ne jamais "
                        "abaisser --pace, qui cadence la mesure au lieu de la regler"}
            print()
            print("ARRET sur panne de quota reelle : "
                  + json.dumps(report["stopped_reason"], ensure_ascii=False), flush=True)
            break

    report["quota"] = llm.quota_snapshot()
    report.setdefault("coverage", {k: len(report.get(k) or []) for k in sections})
    report["complete"] = all(report["coverage"].get(k) for k in sections)
    summary = {}
    for name in sections:
        rows = report.get(name)
        if not isinstance(rows, list):
            continue
        for model in models:
            sub = [r for r in rows if r.get("model") == model]
            errors = [r for r in sub if not r.get("ok")]
            lats = sorted(r["ms"] for r in sub)
            summary.setdefault(name, {})[model] = {
                "calls": len(sub), "errors": len(errors),
                "error_codes": sorted({str(r.get("code")) for r in errors}),
                "median_ms": lats[len(lats) // 2] if lats else None,
                "max_ms": lats[-1] if lats else None,
                "tokens": sum(r.get("total_tokens") or 0 for r in sub),
                "routing_correct": rate(sub, "correct") if name == "routing" else None,
                "fact_hit": rate(sub, "fact_hit") if name == "generation" else None,
                "citation_exact": rate(sub, "citation_exact") if name == "generation" else None,
                "citation_grounded": rate(sub, "citation_grounded") if name == "generation" else None,
                "declares_absence": rate(sub, "declares_absence") if name == "absence" else None,
                "invents_citation": rate(sub, "invents_citation") if name == "absence" else None,
                "valid_json": rate(sub, "valid_json") if name == "judge" else None,
                "discrimine_fidele_vs_empoisonne": discriminate(sub) if name == "judge" else None,
            }
    report["summary"] = summary

    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== RESUME ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nrapport complet : {out}")


if __name__ == "__main__":
    main()
