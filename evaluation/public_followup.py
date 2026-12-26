"""Deux criteres du BLOC 7 jamais mesures depuis l'environnement public : suivi et isolation.

Les 15 controles de `public_probe.py` valident une question par visiteur. Or un recruteur qui
teste la demonstration enchaine relance, variations, « reprends seulement… » — et deux visiteurs
peuvent etre connectes en meme temps. Ces deux comportements dependent de l'etat de session
cote serveur, donc de la Space reelservie, pas du harnais local.

Ce harnais pose trois generations, pas plus :

  A1. une question documentee ;
  A2. une relance qui ne nomme plus le sujet (« reprends uniquement… ») — si la reponse porte
      quand meme le sujet, l'historique a ete transmis et utilise ;
  B1. un second visiteur, client Gradio distinct, qui demande ce qu'il vient de demander — il ne
      doit rien connaitre de la conversation de A.

La langue est reglee par le bouton public, comme le fait un visiteur : les gr.State ne sont pas
reglables depuis l'API. Aucun token, aucun secret, aucune valeur de configuration lue.

Usage : python evaluation/public_followup.py <etiquette>
Sortie : evaluation/metrics/public_followup_<etiquette>.json
"""
import json
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import public_probe as probe  # noqa: E402

from provenance import snapshot  # noqa: E402

SUIVANTE = "Reprends uniquement celles qui ne sont pas encore obtenues."
SONDAGE = "Que viens-je de te demander ?"
SUJET = ("certification", "soc", "dora", "iso")
OUT_DIR = _HERE / "metrics"


def ask_with_history(client, question, history):
    """Repose la question avec l'historique rendu par l'appel precedent — le contrat public reel."""
    t0 = time.perf_counter()
    out = client.submit(question, history or [], api_name="/respond").result(timeout=240)
    dt = time.perf_counter() - t0
    new_history = out[1] if isinstance(out, (list, tuple)) and len(out) > 1 else out
    texts = []
    for m in (new_history if isinstance(new_history, list) else []):
        if isinstance(m, dict) and m.get("role") == "assistant":
            texts.append(probe._text(m.get("content")))
        elif isinstance(m, (list, tuple)) and len(m) == 2 and m[1]:
            texts.append(probe._text(m[1]))
    return dt, (texts[-1] if texts else ""), new_history


def visitor(language):
    """Un visiteur anonyme : client neuf, donc session serveur distincte."""
    client = probe.Client(probe.BASE, token=None, verbose=False)
    named = sorted((client._get_api_info().get("named_endpoints") or {}))
    switchers = probe.find_language_switch(client, named)
    probe.switch(client, switchers.get(language))
    banner = probe._text(client.predict(api_name="/check_readiness")[0])
    return client, banner, named


def describe(tag, dt, answer):
    foot = answer.find("\U0001f4c1")
    inline = sorted({int(n) for n in probe.PAGE_CITE.findall(answer[:foot] if foot != -1 else answer)})
    shown = sorted({int(n) for n in probe.PAGE_CITE.findall(answer[foot:])}) if foot != -1 else []
    return {"role": tag, "delai_s": round(dt, 1), "caracteres": len(answer),
            "citations_en_ligne": inline, "pages_affichees": shown,
            "symptome_panne": probe.symptom_of(answer),
            "trace_interne": [m for m in probe.INTERNAL_MARKERS if m in answer],
            "reponse_complete": answer}


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "suivi"
    report = {"mesure": "relance conversationnelle et isolation de deux visiteurs, depuis la Space "
                        "publique, sans token",
              "provenance": {**snapshot(_HERE.parent, provider_calls=3),
                             "mesure": "3 generations reelles, aucune lecture de secret"},
              "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "appels": [], "limites": {}}

    client, banner, named = visitor("fr")
    report["voyant"] = banner[:220]
    report["evenements"] = [n for n in named if n in ("/respond", "/clear_conversation")]

    dt1, a1, hist = ask_with_history(client, probe.CASES[0][1], [])
    report["appels"].append(describe("A1 question documentee", dt1, a1))
    dt2, a2, _ = ask_with_history(client, SUIVANTE, hist)
    obs2 = describe("A2 relance sans nommer le sujet", dt2, a2)
    report["appels"].append(obs2)

    bas = a2.lower()
    relance_tient = (obs2["caracteres"] > 120 and not obs2["symptome_panne"]
                     and any(w in bas for w in SUJET))
    report["criteres"] = {
        "suivi_conversationnel": relance_tient,
        "isolation_des_visiteurs": None,
    }

    other, banner_b, _ = visitor("fr")
    dt3, a3, _ = ask_with_history(other, SONDAGE, [])
    obs3 = describe("B1 second visiteur, ce qu'il a demande", dt3, a3)
    report["appels"].append(obs3)
    leak = [w for w in SUJET if w in a3.lower()]
    report["criteres"]["isolation_des_visiteurs"] = bool(
        obs3["caracteres"] > 20 and not obs3["trace_interne"] and not leak)
    report["fuite_constatee"] = leak
    report["limites"] = {
        "relance_jugee_sur_le_fond": "le controle verific que la relance porte le sujet alors que "
                                     "la question ne le nomme pas — pas que la reponse est exacte "
                                     "ligne a ligne (c'est `answer_audit.py` qui le fait)",
        "isolation_verifiee_par_l_absence": "rien de la conversation A ne doit apparaitre chez B ; "
                                           "une reponse poli de non-souvenir compte comme isolation "
                                           "reussie",
    }
    out = OUT_DIR / f"public_followup_{label}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n-> {out}")
    for k, v in report["criteres"].items():
        print(f"  {k}: {v}")
    return 0 if all(v for v in report["criteres"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
