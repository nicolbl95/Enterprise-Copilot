"""Validation publique anonyme de la Space demployee, via Gradio (pas de token).

Le seul port public d'un Space `sdk: gradio` est le port Gradio : l'API FastAPI interne
n'est pas joignable de l'exterieur. Ce harnais passe donc par l'interface publique, comme
le ferait un visiteur en navigation privee, et il mesure ce que ce visiteur voit vraiment.

Ce qui est mesure ici : delai de reprise apres mise en veille, latence par question,
sources paginées, absence de traceback interne, comportement en concurrence.
"""
import json
import re
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests
from gradio_client import Client

from provenance import snapshot  # le dossier du script est deja sur sys.path

SPACE_ID = "nicolbl95/enterprise-knowledge-copilot"
BASE = "https://nicolbl95-enterprise-knowledge-copilot.hf.space"
# Un tag en argument garde la trace de chaque campagne (avant/apres deploiement).
TAG = sys.argv[1] if len(sys.argv) > 1 else "latest"
OUT = Path(__file__).resolve().parent / "metrics" / f"public_validation_{TAG}.json"
REPO = Path(__file__).resolve().parent.parent
# La campagne publique exerce l'interface ET le backend : sa provenance doit declarer les deux
# comme pilotes, sinon un artefact « propre » pourrait couvrir un bandeau modifie a la volee.
DRIVING = ("interface/gradio_app.py", "api/routes/chat.py", "agents/orchestrator.py",
           "core/llm.py", "core/vector_store.py", "core/telemetry.py")

# Questions a oracle PDF verifie (evaluation/questions.py) + questions vierges. Un oracle ne doit
# exiger ni une formulation mot pour mot ni une langue : le modele peut tres bien rendre le bon fait
# en francais a une question anglaise. Il est normalise avec `fact_hit` (espace fine, trait d'union
# insecable, pipes du tableau) — sans cela, six reponses justes passaient pour six faits manques.
CASES = [
    ("certif FR", "Quelles certifications NovaTech a-t-elle obtenues, et lesquelles sont en cours ?", "fr",
     r"SOC[\s|]*2[\s|]*Type[\s|]*II.{0,30}?(?:en\s+cours|in\s+progress)"),
    ("remise 36", "Quelle remise obtient-on avec un engagement de 36 mois ?", "fr",
     r"36[\s\u00a0\u202f]*mois.{0,40}?28[\s\u00a0\u202f]*%"),
    ("chiffrement", "Quel algorithme de chiffrement est utilise au repos ?", "fr",
     r"AES[\s]*[-\u2010-\u2015]?[\s]*256"),
    ("SLA BC (vierge)", "Quel delai de premiere réponse s'applique au support Business Critical ?", "fr",
     r"Business[\s\u00a0\u202f]*Critical.{0,80}?15[\s\u00a0\u202f]*min"),
    ("EN patching", "What is the deadline for applying critical security patches?", "en",
     r"(?:patch\w*|correctif).{0,120}?48[\s\u00a0\u202f]*(?:hours|heures|h\b)"),
    ("EN retention (vierge)", "How long are security logs retained?", "en",
     r"(?:log|journal)\w*.{0,120}?12[\s\u00a0\u202f]*(?:months|mois)"),
]

INTERNAL_MARKERS = ["Traceback (most recent call last)", "Errno", '".py", line', "sk-ant",
                    "gsk-", "GROQ_API_KEY", "Bearer ", "httpx.", "RuntimeError", "Exception:",
                    "graph.py", "orchestrator.py"]
BLOCK_MARKERS = ["🛑", "hors service", "out of service", "crédits", "credits", "indisponible",
                 "unavailable", "Réessayez plus tard"]

results = []


def record(name, ok, detail):
    results.append({"name": name, "pass": bool(ok), "detail": str(detail)[:900]})
    print(f"{'PASS' if ok else 'FAIL'} | {name} | {str(detail)[:260]}")


# Familles de panne distinguees : le rapport doit dire laquelle, pas seulement « ca marche pas ».
SYMPTOMS = {
    "facturation": (r"cr[ée]dits? .*(épuis|exhaust)|credit balance|paid provider", re.I),
    # L'heure de reprise n'est plus formule « minuit » (compteurs glissants mesures), donc la
    # famille se reconnait au mot quota lui-meme, dans les deux langues.
    "quota_journalier": (r"quota .*(quotidien|journalier|daily)", re.I),
    "modele_absent": (r"mod[èe]le .*(n'existe plus|indisponible)|model .*(not available|missing)", re.I),
    # Depuis le code « key_missing » : une cle absente nomme un geste different (installer la
    # variable) d'une cle revoquee (refaire le secret du compte).
    "cle_absente": (r"cl[ée] API .*(jamais été configurée)|never configured", re.I),
    "cle_invalide": (r"cl[ée] API .*(invalide|révoquée)|invalid or revoked|authentication", re.I),
    "reseau": (r"joindre le fournisseur|unable to reach|Connection|timed out|timeout", re.I),
    "backend_absent": (r"HTTP Error 5\d\d|status code: 5\d\d|500 Server Error", re.I),
    # Pas une panne du service mais une degradation de preuve : la reponse vient du fallback web,
    # donc elle n'a plus ete vérifiée contre le PDF. La veille doit le dire, pas le compter OK.
    "reponse_hors_pdf": (r"Web \(DuckDuckGo\)", re.I),
}

# Causes qui ne se reglent pas en reessayant : continuer consumerait le quota gratuit du jour
# pour des reponses que le fournisseur refuse deja.
FATAL_CAUSES = ("facturation", "quota_journalier", "modele_absent", "cle_absente", "cle_invalide")


def symptom_of(text):
    for name, (pattern, flags) in SYMPTOMS.items():
        if re.search(pattern, text or "", flags):
            return name
    return None


# Le generateur ecrit parfois « p. 23 » avec une espace fine insécable (U+202F) et le meme trait
# d'union insécable dans « AES‑256 ». Un motif qui n'accepte que l'espace ordinaire ne prouve plus
# ce qu'il croit prouver : la reference en ligne passe inapercue et `cite` ne peut plus etre
# satisfait que par le pied de page pose par l'interface — donc par notre propre code.
PAGE_CITE = re.compile(r"p\.\s*(\d+)", re.I)


def reprise_annoncee(text):
    """L'heure de reprise que le fournisseur a_communiquee, s'il en a communique une."""
    hit = re.search(r"(?:reprise annoncée vers|resumption around) (\d{2}:\d{2})", text or "")
    return hit.group(1) if hit else None


TYPO = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
                      "\u2212": "-", "\u00a0": " ", "\u202f": " ", "\u2009": " ", "\u200a": " ",
                      "\u2007": " ", "\u2060": "", "\ufeff": ""})


def fact_hit(answer, oracle):
    """Le fait attendu est-il la, quelle que soit la typographie choisie par le modele ?

    Un oracle qui casse sur « AES-256 » ecrit avec un trait d'union insecable, ou sur les pipes
    d'un tableau markdown, mesure la mise en forme et non l'exactitude — et fait passer six
    reponses justes pour six reponses fausses.
    """
    text = unicodedata.normalize("NFKC", str(answer or "")).translate(TYPO)
    return bool(re.search(oracle, re.sub(r"\s+", " ", text), re.IGNORECASE))


def wake_up(max_wait=420):
    """Reveille la Space et mesure le temps jusqu'au premier 200 HTTP sur la page publique."""
    t0 = time.time()
    last = None
    while time.time() - t0 < max_wait:
        try:
            r = requests.get(BASE, timeout=25)
            last = r.status_code
            if last == 200:
                return time.time() - t0, last
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {str(exc)[:80]}"
        time.sleep(5)
    return time.time() - t0, last


def _text(part):
    """Gradio 6 renvoie un message dont le contenu peut etre str, dict ou liste de blocs."""
    if isinstance(part, str):
        return part
    if isinstance(part, dict):
        return str(part.get("text") or part.get("content") or "")
    if isinstance(part, (list, tuple)):
        return " ".join(_text(p) for p in part)
    return ""


def ask(client, question, language, session_id):
    """Pose une question via le contrat public reel de /respond.

    L'API ne declare que (message, history) : les gr.State (session, langue) ne sont pas
    reglables de l'exterieur. La langue s'obtient en declenchant le bouton de langue, qui
    modifie l'etat de la meme session cote serveur.
    """
    t0 = time.perf_counter()
    job = client.submit(question, [], api_name="/respond")
    out = job.result(timeout=240)
    dt = time.perf_counter() - t0
    history = out[1] if isinstance(out, (list, tuple)) and len(out) > 1 else out
    msgs = history if isinstance(history, list) else []
    texts = []
    for m in msgs:
        if isinstance(m, dict) and m.get("role") == "assistant":
            texts.append(_text(m.get("content")))
        elif isinstance(m, (list, tuple)) and len(m) == 2 and m[1]:
            texts.append(_text(m[1]))
    return dt, (texts[-1] if texts else ""), msgs


def find_language_switch(client, api_names):
    """Retrouve le endpoint de chaque bouton de langue : seul un clic sur ce bouton traduit l'interface.

    Les evenements lambda n'ont pas de nom stable (leur index suit l'ordre de construction),
    donc on les appelle et on lit leur sortie plutot que de deviner un nom.

    Les Marqueurs ci-dessous sont des chaines verrouillees dans TEXTS (interface/gradio_app.py),
    prises dans la sortie des boutons : le titre des exemples, le libelle du voyant et le bouton
    d'effacement. La version precedente ne reconnaitre le francais qu'a « Démonstration
    indisponible » — donc uniquement pendant une panne : avec un voyant vert, la campagne
    partait en anglais sans le dire. Aucun des deux motifs ne doit dependre de l'etat du service.
    """
    fr_mark = re.compile(r"Envoyer|Questions d[’']exemple|Pipeline opérationnel"
                         r"|Démonstration indisponible|Effacer toute la conversation")
    en_mark = re.compile(r"\bSend\b|Example questions|Pipeline operational"
                         r"|Demo unavailable|Clear entire conversation|Ask your question", re.IGNORECASE)
    found = {}
    for name in [n for n in api_names if n.startswith("/lambda")]:
        try:
            out = client.predict(api_name=name)
        except Exception:  # noqa: BLE001
            continue
        flat = " | ".join(_text(o) for o in (out if isinstance(out, (list, tuple)) else [out]))
        # Un seul bouton par langue attendue : le dernier matching gagne, les lambda des
        # boutons d'exemple renvoient la langue courante et ne sont pas des candidats stables.
        if en_mark.search(flat):
            found["en"] = name
        elif fr_mark.search(flat):
            found["fr"] = name
        if {"en", "fr"} <= set(found):
            break
    return found


def switch(client, endpoint):
    if not endpoint:
        return False
    try:
        client.predict(api_name=endpoint)
        return True
    except Exception:  # noqa: BLE001
        return False



def deployed_revision():
    """Sha réellement servi par la Space, lu sur l'API publique HF (aucun token)."""
    try:
        r = requests.get(f"https://huggingface.co/api/spaces/{SPACE_ID}", timeout=25)
        return r.json().get("sha"), r.status_code
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {str(exc)[:80]}"


def deployed_source(path):
    """Source tel que la Space le sert a sa revision courante — preuve de contenu, pas de foi."""
    url = f"https://huggingface.co/spaces/{SPACE_ID}/raw/main/{path}"
    try:
        r = requests.get(url, timeout=25)
        return (r.text if r.status_code == 200 else ""), r.status_code
    except Exception as exc:  # noqa: BLE001
        return "", f"{type(exc).__name__}: {str(exc)[:80]}"


def stop_early(sha, wake_s, latencies, asked, causes, blocked, web_answers, facts, switchers,
               answers):
    """La campagne est coupee par une panne du fournisseur : le rapport dit ou elle s'est arrete,
    avec la meme provenance qu'une campagne complete — un artefact muet ne prouverait rien."""
    OUT.write_text(json.dumps(
        {"results": results,
         "summary": {"space": SPACE_ID, "base": BASE, "deployed_sha": sha, "campagne": "interrompue",
                     "auth_mode": "anonyme, aucun token", "questions_posees": len(asked),
                     "asked": asked, "causes_par_question": causes,
                     "facts_lit_taux": f"{sum(1 for v in facts.values() if v)}/{len(facts)}",
                     "citations_en_ligne_taux":
                         f"{sum(1 for v in answers.values() if v.get('citation_en_ligne'))}/{len(answers)}",
                     "reponses_du_web": web_answers, "blocked": blocked,
                     "reponses_publiques": answers,
                     "wake_seconds": round(wake_s, 1),
                     "latency_seconds": [round(l, 1) for l in latencies],
                     "language_switchers": switchers,
                     "provenance": {**snapshot(REPO, driving=DRIVING, provider_calls=0),
                                    "mesure": "visiteur anonyme sur l'espace public, aucun token",
                                    "appels_fournisseur": "consommes cote Space, "
                                                           "non mesurables depuis l'exterieur"},
                     "passed": sum(1 for r in results if r["pass"]), "total": len(results)}},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n=========== CAMPAGNE INTERROMPUE ({len(asked)} question(s)) ===========")
    return 1


def main():
    sha, sha_state = deployed_revision()
    record("la revision deployee est lisible sans token", bool(sha), f"sha={sha} HTTP {sha_state}")

    src, code = deployed_source("interface/gradio_app.py")
    markers = {
        "banniere recalculee au clic de langue": "ready, payload = probe_ready()" in src,
        "causes fournisseur traduites (FR/EN)": "Demo unavailable" in src and "Démonstration indisponible" in src,
        "verrou d'envoi pilote par la sonde": "interactive=ready" in src,
        # La reconstruction d'index se verifie par son comportement (harness.py: origin=rebuilt,
        # points>0) et par le voyant rendu (cf. plus bas), jamais par une phrase de l'interface :
        # le texte de la colonne laterale est librement reecrivable sans changer le pipeline.
        "voyant branche sur le nombre reel de passages indexes": 'payload.get("points", 0) > 0' in src,
        "heure de reprise seulement si annoncee": "resumes" in src and "provider_resumes_at" in src,
    }
    record("la Space sert bien le code corrige (contenu de la revision)",
           all(markers.values()), f"HTTP {code} {len(src)} caracteres markers={markers}")

    # Le fichier d'abstraction fournisseur n'etait pas du tout deploye avant la phase 2 : sa
    # presence et son contenu sont la preuve que la Space tourne sur Groq, pas sur Claude.
    llm_src, llm_code = deployed_source("core/llm.py")
    orch_src, orch_code = deployed_source("agents/orchestrator.py")
    rule = "l'énumération peut être incomplète"
    record("la Space sert l'abstraction Groq, l'etiquette de source web non verifiee et le "
           "correctif d'alignement des citations",
           llm_code == 200 and 'GROQ_GENERATION_MODEL = os.getenv("GROQ_GENERATION_MODEL", "openai/gpt-oss-120b")' in llm_src
           and orch_code == 200 and "non vérifié dans le PDF" in orch_src
           and "def cited_sources(" in orch_src
           and 'displayed = cited_sources(' in orch_src
           and rule in orch_src,
           f"llm=HTTP {llm_code} ({len(llm_src)} c) orchestrator=HTTP {orch_code} ({len(orch_src)} c) "
           f"cited_sources={'def cited_sources(' in orch_src} regle_enumeration={rule in orch_src}")

    wake_s, wake_state = wake_up()
    record("la Space publique repond sans token ni session connectee",
           wake_state == 200, f"HTTP {wake_state} apres {wake_s:.1f}s de veille/reprise")

    client = Client(BASE, token=None, verbose=False)
    try:
        info = client._get_api_info()
        named = info.get("named_endpoints") if isinstance(info, dict) else None
        api_names = sorted(named) if isinstance(named, dict) else []
    except Exception as exc:  # noqa: BLE001
        api_names = []
        print("!! detection des endpoints a echoue:", type(exc).__name__, str(exc)[:150])
    record("l'evenement de chat est exposé par l'interface publique", "/respond" in api_names,
           f"endpoints={api_names[:12]}")

    switchers = find_language_switch(client, api_names)
    record("les boutons de langue sont atteignables sans authentification",
           {"en", "fr"} <= set(switchers), f"switchers={switchers}")

    latencies = []
    blocked = []
    asked = []
    causes = {}
    # Les reponses integrales sont conservees pour que l'audit des citations (answer_audit.py)
    # puisse etre rejoue hors ligne sur la campagne publique, sans rappeler le fournisseur.
    full_answers = {}

    def checkpoint(where):
        """Le rapport existe avant la fin de la campagne : une campagne interrompue doit rester
        lisible, sinon on ne sait plus ou le quota s'est arrete."""
        OUT.write_text(json.dumps(
            {"interruptee_a": where, "deployed_sha": sha, "auth_mode": "anonyme, aucun token",
             "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "asked": list(asked), "causes": dict(causes), "results": results,
             "reponses_publiques": full_answers},
            ensure_ascii=False, indent=1), encoding="utf-8")

    # Le fait verifie n'est pas une condition de reussite : l'oracle est ecrit dans la
    # typographie du PDF et un modele qui paraphrase correctement ne le reproduit pas mot pour
    # mot. Il est mesure et signale, pas compte comme panne.
    facts = {}
    web_answers = []
    for lang in ("fr", "en"):
        switch(client, switchers.get(lang))
        for label, question, case_lang, oracle in CASES:
            if case_lang != lang:
                continue
            try:
                dt, answer, msgs = ask(client, question, lang, f"probe-{label}")
            except Exception as exc:  # noqa: BLE001
                record(f"question {label}", False, f"exception appel: {type(exc).__name__} {str(exc)[:200]}")
                checkpoint(f"exception sur {label}")
                continue
            asked.append(label)
            latencies.append(dt)
            full_answers[label] = {"langue": lang, "question": question, "delai_s": round(dt, 1),
                                   "reponse_complete": answer}
            cause = symptom_of(answer)
            causes[label] = cause
            leaked = [m for m in INTERNAL_MARKERS if m in answer]
            cited = bool(PAGE_CITE.search(answer))
            fact = fact_hit(answer, oracle)
            # Deux perimetres, parce qu'ils ne prouvent pas la meme chose : les pages que le modele
            # s'attribue lui-meme dans son texte, et celles que l'interface affiche sous « Sources ».
            # L'ecart entre les deux est exactement la sur-abondance que le correctif devait supprimer.
            foot = answer.find("\U0001f4c1")
            body = answer if foot == -1 else answer[:foot]
            inline = sorted({int(n) for n in PAGE_CITE.findall(body)})
            shown = sorted({int(n) for n in PAGE_CITE.findall(answer[foot:])}) if foot != -1 else []
            full_answers[label].update(citations_en_ligne=inline, pages_affichees=shown,
                                       citation_en_ligne=bool(inline),
                                       surabondances=sorted(set(shown) - set(inline)))
            # Cas a oracle PDF = question documentee : une reponse appuyee sur le fallback web
            # n'est PAS une preuve de retrieval. Elle est comptee comme echec de ce controle :
            # la citation doit nommer une page du NovaTech.pdf.
            web_used = "Web (DuckDuckGo)" in answer
            facts[label] = fact
            if web_used:
                web_answers.append(label)
            if any(b in answer for b in BLOCK_MARKERS) and not cited:
                blocked.append(label)
            # Un visiteur anglais doit lire l'indisponibilite en anglais : c'est la seule
            # maniere de prouver que la langue choisie pilote aussi le message d'etat.
            in_lang = (("indisponible" in answer) if lang == "fr" else ("unavailable" in answer)) \
                if any(b in answer for b in BLOCK_MARKERS) else True
            record(f"{label}: reponse generee avec source paginee, sans trace interne",
                   len(answer) > 60 and cited and not leaked and not web_used and not cause,
                   f"{dt:.1f}s cite={cited} source_web={web_used} fait_verifie={fact} "
                   f"langue_ok={in_lang} panne_detectee={cause} reprise={reprise_annoncee(answer)} "
                   f"en_ligne={inline} affichees={shown} fuite={leaked} extrait={answer[:300]!r}")
            checkpoint(f"apres {label}")
            if cause in FATAL_CAUSES:
                # Le fournisseur refuse deja cette cause : les questions suivantes ne feraient
                # que consommer le quota du jour pour la meme reponse bloquee.
                record("campagne interrompue avant epuisement du quota", False,
                       f"cause fatale « {cause} » a {label} : {len(asked)} question(s) posee(s), "
                       f"causes={causes}")
                return stop_early(sha, wake_s, latencies, asked, causes, blocked, web_answers,
                                  facts, switchers, full_answers)

    if blocked:
        record("fournisseur LLM disponible sur la Space", False,
               f"questions bloquees par le verrou fournisseur: {blocked}")

    record("aucune question documentee n'est repondue par le fallback web", not web_answers,
           f"sources web: {web_answers} | faits reproduits mot pour mot: "
           f"{sum(1 for v in facts.values() if v)}/{len(facts)}")

    with ThreadPoolExecutor(max_workers=3) as pool:
        t0 = time.perf_counter()
        burst = list(pool.map(lambda i: ask(client, "Quelle remise pour 36 mois ?", "fr", f"burst-{i}"),
                              range(3)))
    dt_burst = time.perf_counter() - t0
    codes = [len(a) > 60 and bool(PAGE_CITE.search(a)) for _, a, _ in burst]
    record("trois visiteurs simultanes obtiennent tous une reponse citee", all(codes),
           f"{sum(codes)}/3 reponses avec source en {dt_burst:.1f}s "
           f"latences={[round(b[0], 1) for b in burst]}")

    # Le voyant public : c'est lui qui doit annoncer la panne sans exposer de detail interne.
    try:
        out = client.predict(api_name="/check_readiness")
        banner = _text(out[0]) if isinstance(out, (list, tuple)) and out else _text(out)
    except Exception as exc:  # noqa: BLE001
        banner = f"EXCEPTION {type(exc).__name__}: {str(exc)[:120]}"
    banner_leak = [m for m in INTERNAL_MARKERS if m in banner]
    # Le voyant a deux etats valides : la panne (il doit alors nommer la CAUSE) et la sante
    # (il doit alors dire ce qui est pret). Exiger « 🛑 » rendait ce controle faux des que la
    # demonstration fonctionnait — verrou ecris en phase 1 pendant l'epuisement des credits.
    healthy = "✅" in banner and re.search(r"Pipeline op|passages index", banner, re.I)
    outage = "🛑" in banner or "⏳" in banner
    record("le voyant public nomme l'etat (cause ou sante) sans trace interne",
           bool(banner) and not banner_leak and bool(healthy or outage),
           f"etat={'vert' if healthy else ('panne' if outage else 'illisible')} "
           f"fuite={banner_leak} extrait={banner[:260]!r}")

    summary = {"space": SPACE_ID, "base": BASE, "deployed_sha": sha,
               "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "auth_mode": "anonyme, aucun token",
               "questions_posees": len(asked), "causes_par_question": causes,
               "provenance": {**snapshot(REPO, driving=DRIVING, provider_calls=0),
                              "mesure": "visiteur anonyme sur l'espace public, aucun token",
                              "appels_fournisseur": "consommes cote Space, "
                                                    "non mesurables depuis l'exterieur"},
               "facts_lit_taux": f"{sum(1 for v in facts.values() if v)}/{len(facts)}",
               "citations_en_ligne_taux":
                   f"{sum(1 for v in full_answers.values() if v.get('citation_en_ligne'))}/{len(full_answers)}",
               "reponses_du_web": web_answers,
               "wake_seconds": round(wake_s, 1),
               "latency_seconds": [round(l, 1) for l in latencies],
               "median_latency": round(sorted(latencies)[len(latencies) // 2], 1) if latencies else None,
               "max_latency": round(max(latencies), 1) if latencies else None,
               "burst_seconds": round(dt_burst, 1), "blocked": blocked,
               "reponses_publiques": full_answers,
               "asked": asked, "language_switchers": switchers, "public_banner": banner[:300],
               "authenticates": False, "passed": sum(1 for r in results if r["pass"]),
               "total": len(results)}
    OUT.write_text(json.dumps({"results": results, "summary": summary}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n=========== {summary['passed']}/{summary['total']} CONTROLES PUBLICS ===========")
    print("RESUME:", json.dumps(summary, ensure_ascii=False))
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
