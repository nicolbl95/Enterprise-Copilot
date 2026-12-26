"""Campagne 4 — le generateur principal meurt-il, la demonstration publique repond-elle encore ?

Le risque documente (BLOC 4) est un retire de modele chez le fournisseur : `openai/gpt-oss-120b`
disparait du compte gratuit. Il ne sert a rien de le simuler en local — la chaine de secours est
justement ce qui doit tenir **dans le conteneur en ligne**. Ce harnais fait donc exactement une
 chose :

  1. il declare la variable `GROQ_GENERATION_MODEL` du Space avec un identifiant que le fournisseur
     ne connait pas (`openai/gpt-oss-0000-inexistant`) — c'est le meme geste que le retrait reel,
     sans attendre qu'un fournisseur le fasse ;
  2. il attend le redemarrage, puis pose **une** question en visiteur anonyme et releve ce que le
     visiteur voit reellement (bandeau, reponse, page citee, scores) ;
  3. il relit les journaux du conteneur pour retrouver la trace du secours (refus du modele, bascule,
     second appel) — les lignes sont redigees, aucun secret n'y transite ;
  4. il **supprime la variable**, attend le retour, et repose une question pour prouver que la
     demonstration est rendue a son etat normal.

Securites : la restauration passe par un `finally` (une exception ne laisse pas la Space configuree
en panne) ; la variable n'est ecrasee que si elle etait absente ; le token vient du cache du
proprietaire et sa valeur n'est jamais ecrite ; deux generations seulement sont consommees.

`--local` fait la meme injection dans le processus local, chez le meme fournisseur reel, et releve les
lignes de journal que le visiteur ne voit pas : c'est la couche qui a tranche, pas une simulation.

Usage : python evaluation/provider_secours.py [--local]
Sortie : evaluation/metrics/provider_secours_production.json
         evaluation/metrics/provider_secours_local.json
"""
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import public_probe as probe  # noqa: E402

from provenance import snapshot  # noqa: E402

SPACE_ID = probe.SPACE_ID
BOGUS = "openai/gpt-oss-0000-inexistant"
NOMINAL = "gpt-oss-120b"
KEY = "GROQ_GENERATION_MODEL"
QUESTION = ("Quelles certifications NovaTech a-t-elle obtenues, et lesquelles sont en cours ?")
OUT = _HERE / "metrics" / "provider_secours_production.json"
OUT_LOCAL = _HERE / "metrics" / "provider_secours_local.json"
REDACT = re.compile(r"(gsk_|hf_|sk-ant)[A-Za-z0-9_\-]{6,}|Bearer\s+\S+")
# Les lignes qui prouvent le chemin emprunte : refus du modele, choix du suivant, appel parti.
# Le 429 y figure parce que c'est lui, pas le 404, qui a fait echouer la premiere tentative :
# le modele de secours est aussi celui du routeur, donc son quota journalier est deja entame.
TRACE = re.compile(r"refuse par le fournisseur|retire de la liste|epuise|step_start service="
                   r"|step_ok step=groq|Rate limit reached|model_not_found|gpt-oss-0000", re.I)


def api_token():
    from huggingface_hub.utils import get_token

    return get_token()


def hub(tok):
    from huggingface_hub import HfApi

    return HfApi(token=tok)


def runtime(api):
    rt = api.get_space_runtime(SPACE_ID)
    return rt.stage, rt.sha


def variable_names(api):
    """Les noms declares par le Space — secrets ET variables, ces API ne rendent jamais une valeur.

    Premier bogue du harnais : l'API rend une liste de chaines, pas de dictionnaires. Lue comme
    telle, elle donnait `[]` et la restauration se croyait reussie alors que la variable vivait.
    """
    names = set()
    for kind in (api.get_space_secrets, api.get_space_variables):
        try:
            names |= {str(k) for k in kind(SPACE_ID)}
        except Exception as exc:  # noqa: BLE001 — un Space peut n'avoir aucune variable declaree
            print(f"  {kind.__name__}: {type(exc).__name__}")
    return sorted(names)


def wait_config(api, want, label, budget=600):
    """Attend que le bandeau **public** nomme `want` — seule preuve que le conteneur en service a relu sa config.

    Constate deux fois : ~2 s apres un changement de variable, `runtime.stage` etait deja RUNNING
    alors que le conteneur servi datait encore de l'ancienne configuration. HF redemarre en differe ;
    un harnais qui attend l'etat du conteneur mesure donc la panne d'avant. On ne conditionne pas a
    l'etat declare mais a ce qu'un visiteur lit.
    """
    t0, last = time.time(), ""
    while time.time() - t0 < budget:
        try:
            client = probe.Client(probe.BASE, token=None, verbose=False)
            banner = probe._text(client.predict(api_name="/check_readiness")[0])
        except Exception as exc:  # noqa: BLE001 — pendant le rebuild, l'API Gradio ne repond pas
            banner = f"INDISPONIBLE ({type(exc).__name__})"
        if banner != last:
            print(f"[{label} {time.time() - t0:5.0f}s] {banner[:130]}", flush=True)
            last = banner
        if want in banner:
            return {"attente_s": round(time.time() - t0, 1), "voyant": banner[:300]}
        time.sleep(8)
    return {"attente_s": round(time.time() - t0, 1), "voyant": last[:300], "timeout": True,
            "attendait": want}


def ask_once(tag):
    """Une question, en visiteur anonyme, en francais — comme la campagne publique."""
    client = probe.Client(probe.BASE, token=None, verbose=False)
    named = sorted((client._get_api_info().get("named_endpoints") or {}))
    switchers = probe.find_language_switch(client, named)
    probe.switch(client, switchers.get("fr"))
    dt, answer, _ = probe.ask(client, QUESTION, "fr", tag)
    foot = answer.find("\U0001f4c1")
    inline = sorted({int(n) for n in probe.PAGE_CITE.findall(answer[:foot] if foot != -1 else answer)})
    shown = sorted({int(n) for n in probe.PAGE_CITE.findall(answer[foot:])}) if foot != -1 else []
    gen = re.findall(r"gpt-oss-[0-9a-z]+", answer)
    return {"delai_s": round(dt, 1), "caracteres": len(answer), "citations_en_ligne": inline,
            "pages_affichees": shown, "modeles_cites": sorted(set(gen)),
            "trace_interne": [m for m in probe.INTERNAL_MARKERS if m in answer],
            "panne": probe.symptom_of(answer), "reponse_complete": answer}


def container_logs(tok, seconds=40):
    """Lignes du conteneur, filtrees sur le chemin de secours, systematiquement redigees."""
    url = f"https://huggingface.co/api/spaces/{SPACE_ID}/logs/run"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})
    kept, seen = [], 0
    deadline = time.time() + seconds
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            for raw in resp:
                if time.time() > deadline or seen > 20000:
                    break
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                seen += 1
                try:
                    obj = json.loads(line[5:].strip())
                except json.JSONDecodeError:
                    continue
                for item in obj.get("logs") or []:
                    text = str(item.get("line", "")) if isinstance(item, dict) else str(item)
                    if TRACE.search(text):
                        kept.append(REDACT.sub("[REDACTE]", text)[:400])
    except Exception as exc:  # noqa: BLE001
        kept.append(f"journal inaccessible: {type(exc).__name__} {str(exc)[:120]}")
    return kept[-40:]


def local_run():
    """Meme geste, hors conteneur : la variable est faux et le pipeline complet repond chez le vrai fournisseur.

    Cette moitie de la mesure existe parce que la version en ligne ne laisse voir que le message
    final du visiteur. Elle ne remplace pas la preuve publique — elle dit quelle couche a decide,
    et consomme les lignes de log que le bandeau ne peut pas rendre (404, bascule, 429 du secours).
    """
    import os
    import logging

    sys.path.insert(0, str(_HERE.parent))
    os.environ[KEY] = BOGUS
    from agents.orchestrator import run_agentic_rag
    from core import llm

    lines = []

    class Collect(logging.Handler):
        def emit(self, record):
            text = record.getMessage()
            if TRACE.search(text):
                lines.append(REDACT.sub("[REDACTE]", text)[:400])

    handler = Collect()
    logging.getLogger().addHandler(handler)
    started = time.time()
    out = {"chaine_generee": llm.role_models("generate"), "question": QUESTION}
    try:
        result = run_agentic_rag(QUESTION, session_id="campagne4-local", response_language="fr",
                                 request_id="campagne4-local")
        answer = result.get("answer") or ""
        foot = answer.find("\U0001f4c1")
        out["reponse"] = {
            "delai_s": round(time.time() - started, 1), "caracteres": len(answer),
            "citations_en_ligne": sorted({int(n) for n in probe.PAGE_CITE.findall(
                answer[:foot] if foot != -1 else answer)}),
            "pages_affichees": sorted({int(n) for n in probe.PAGE_CITE.findall(answer[foot:])})
            if foot != -1 else [],
            "modeles_cites": sorted(set(re.findall(r"gpt-oss-[0-9a-z]+", answer))),
            "trace_interne": [m for m in probe.INTERNAL_MARKERS if m in answer],
            "panne": probe.symptom_of(answer), "reponse_complete": answer}
    except Exception as exc:  # noqa: BLE001 — l'echec est une mesure, pas un accident du harnais
        out["reponse"] = {"delai_s": round(time.time() - started, 1),
                          "erreur": f"{type(exc).__name__}: {REDACT.sub('[REDACTE]', str(exc))[:300]}",
                          "code": getattr(exc, "code", None),
                          "kind": getattr(exc, "kind", None),
                          "caracteres": 0, "panne": probe.symptom_of(str(exc))}
    finally:
        logging.getLogger().removeHandler(handler)
        os.environ.pop(KEY, None)
    out["journal_local"] = lines[-40:]
    gen = out["reponse"]
    out["constat"] = {
        "reponse_rendue_alors_que_le_modele_principal_n_existe_plus":
            gen["caracteres"] > 200 and not gen["trace_interne"] and not gen["panne"],
        "second_modeleutilise": any("gpt-oss-20b" in l and "step_ok" in l for l in lines)}
    OUT_LOCAL.write_text(json.dumps(
        {"mesure": "panne injectee hors conteneur (variable d'environnement du meme code) puis "
                   "question reelle chez le fournisseur — preuve de la couche qui decide",
         "modele_declare": BOGUS, "variable": KEY, "attente": "aucun: le processus local relit "
                                                              "l'environnement a chaque appel",
         "provenance": {**snapshot(_HERE.parent, provider_calls=3),
                        "mesure": "fournisseur reel, 2 a 4 appels, aucun secret ecrit"},
         **out}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n-> {OUT_LOCAL}")
    return 0 if out["constat"]["reponse_rendue_alors_que_le_modele_principal_n_existe_plus"] else 1


def production_run():
    tok = api_token()
    if not tok:
        print("aucun token HF local — la campagne 4 ne peut pas modifier la configuration du Space")
        return 1
    api = hub(tok)
    deja = variable_names(api)
    if KEY in deja:
        print(f"!! {KEY} est deja definie cote Space ({deja}) — aucun reglage existant ne sera "
              f"ecrase, campagne annulee")
        return 1
    report = {"mesure": "panne injectee en production par declaration d'un modele generateur "
                        "inexistant, puis restauration immediate — visiteur anonyme sans token",
              "modele_declare": BOGUS, "variable": KEY, "variables_avant": deja,
              "attente": "le harnais conditionne a ce que lit un visiteur (le modele nomme par le "
                         "voyant public), jamais a `runtime.stage` ni au code HTTP de l'API Hub",
              "provenance": {**snapshot(_HERE.parent, provider_calls=2),
                             "mesure": "config du Space modifiee puis restauree, 2 generations"},
              "etat_initial": {}, "panne": {}, "restaure": {}, "journal_pendant_panne": []}
    rc = 1
    try:
        st, sha = runtime(api)
        report["etat_initial"] = {"stage": st, "sha": sha,
                                  "voyant": wait_config(api, NOMINAL, "avant", 90)}
        api.add_space_variable(SPACE_ID, KEY, BOGUS)
        print(f"add_space_variable -> {KEY}={BOGUS}")
        reprise = wait_config(api, BOGUS, "panne injectee", 600)
        report["panne"] = {"reprise_en_compte": reprise}
        if reprise.get("timeout"):
            report["constat"] = {"campagne_invalidee":
                                     "le conteneur en service n'a pas recharge la variable dans le "
                                     "delai : la question ci-dessous aurait ete generee par le "
                                     "modele nominal, aucune preuve de secours n'est donc etablie"}
            return 1
        report["panne"]["question"] = ask_once("secours")
        report["journal_pendant_panne"] = container_logs(tok)
        q = report["panne"]["question"]
        print(f"    reponse pendant la panne: {q['delai_s']}s {q['caracteres']} c "
              f"panne={q['panne']} fuite={q['trace_interne']}")
        ok_panne = q["caracteres"] > 200 and not q["trace_interne"] and not q["panne"]
        report["constat"] = {"reponse_rendue_alors_que_le_modele_principal_n_existe_plus": ok_panne}
        rc = 0 if ok_panne else 1
    finally:
        # La restauration est le seul point irreversible de la campagne : si la Space restait
        # configuree sur un modele inexistant, la demonstration publique serait degradee pour tous
        # les visiteurs suivants. L'appel officiel seul est credite : un DELETE artisanal a rendu
        # 200 en laissant la variable declaree, et le conteneur a servi la panne ensuite.
        for attempt in range(3):
            try:
                api.delete_space_variable(SPACE_ID, KEY)
                code = 200
                break
            except Exception as exc:  # noqa: BLE001
                code = type(exc).__name__
                print(f"delete_space_variable tentative {attempt + 1} -> {str(exc)[:80]}")
                time.sleep(5)
        report["restauration"] = {"statut": code, "tentatives": attempt + 1,
                                 "declarees_apres_suppression": variable_names(api)}
        try:
            rendu = wait_config(api, NOMINAL, "restauree", 600)
            report["restaure"] = {"reprise_en_compte": rendu}
            if not rendu.get("timeout"):
                report["restaure"]["question"] = ask_once("restaure")
            report["constat"] = {**(report.get("constat") or {}),
                                 "revient_sur_le_modele_principal":
                                     NOMINAL in rendu["voyant"]}
        except Exception as exc:  # noqa: BLE001
            report["restaure"] = {"erreur": f"{type(exc).__name__}: {str(exc)[:160]}"}
        report["variables_apres"] = variable_names(api)
        OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n-> {OUT}")
    return rc


def main():
    if "--local" in sys.argv:
        return local_run()
    return production_run()


if __name__ == "__main__":
    sys.exit(main())
