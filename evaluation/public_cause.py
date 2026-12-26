"""Mesure la cause affichee par la Space deployee, cle absente comme cle installee.

Capture reelle (aucun texte invente) : un visiteur anonyme pose une question sur l'espace
public, et on releve ce que le conteneur renvoie — banniere de panne ou reponse generee. Le
script la confronte a la cause vraie (code « key_missing » distinct du 401 « auth », presence
de la variable lue par leur nom seul) et conserve la reponse entiere pour que l'exactitude
factuelle et les numeros de page soient verificables hors ligne contre le PDF.

Usage : python evaluation/public_cause.py   (1 question publique, 0 appel payant)
"""
import json
import re
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import requests  # noqa: E402
from gradio_client import Client  # noqa: E402

from evaluation.provenance import snapshot  # noqa: E402

SPACE_ID = "nicolbl95/enterprise-knowledge-copilot"
BASE = "https://nicolbl95-enterprise-knowledge-copilot.hf.space"
METRICS = Path(__file__).resolve().parent / "metrics"
OUT = METRICS / "public_provider_cause.json"
QUESTION = "Quelles certifications NovaTech a-t-elle obtenues, et lesquelles sont en cours ?"


def assistant_text(out):
    history = out[1] if isinstance(out, (list, tuple)) and len(out) > 1 else out
    text = ""
    for m in history if isinstance(history, list) else []:
        if isinstance(m, dict) and m.get("role") == "assistant":
            c = m.get("content")
            if isinstance(c, str):
                text = c
            elif isinstance(c, list):
                text = " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
    return text


def secret_names():
    """Noms des variables du conteneur — cette API ne renvoie jamais une valeur.

    Utile seulement en local (le token est celui deja cached par le proprietaire) ; la veille,
    elle, tourne sans aucun token.
    """
    try:
        from huggingface_hub.utils import get_token

        r = requests.get(f"https://huggingface.co/api/spaces/{SPACE_ID}/secrets",
                         headers={"Authorization": f"Bearer {get_token()}"}, timeout=30)
        return sorted(r.json()) if r.status_code == 200 else None
    except Exception:  # noqa: BLE001
        return None


def main():
    served = requests.get(f"https://huggingface.co/api/spaces/{SPACE_ID}", timeout=30).json()
    revision = (served.get("runtime") or {}).get("sha")
    names = secret_names()

    client = Client(BASE, verbose=False)
    t0 = time.perf_counter()
    out = client.submit(QUESTION, [], api_name="/respond").result(timeout=300)
    elapsed = round(time.perf_counter() - t0, 2)
    banner = assistant_text(out)

    if "invalide ou révoquée" in banner or "invalid or revoked" in banner:
        cause, constat = "auth", ("fausse cause : le visiteur est invite a retablir un compte alors "
                                  "que rien n'a ete configure dans le conteneur")
    elif "jamais été configurée" in banner or "never configured" in banner:
        cause, constat = "key_missing", "cause vraie affichee : l'absence de cle est nommee comme telle"
    elif re.search(r"p\.\s*\d+", banner) and "🛑" not in banner:
        # Le cas qui compte : une reponse reellement generee, appuyee sur une page du PDF.
        cause, constat = "genere", "reponse generee avec citation de page"
    else:
        cause, constat = "autre", "ni banniere de panne, ni reponse citee : la Space n'est pas dans un etat connu"

    reel = ("variable GROQ_API_KEY installee dans le conteneur" if names and "GROQ_API_KEY" in names
            else "aucune variable GROQ_API_KEY dans le conteneur du Space" if names is not None
            else "nom des variables du conteneur illisible (aucun token local)")
    # La reponse complete est conservee telle quelle : verifier l'exactitude factuelle et les
    # numeros de page contre le PDF exige le texte entier, pas un extrait qui couperait la citation.
    verdict = {"revision_servie": revision, "observe_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "question": QUESTION, "delai_s": elapsed,
               "banniere_visiteur": banner[:600], "reponse_complete": banner,
               "citations": sorted({f"p.{n}" for n in re.findall(r"p\.\s*(\d+)", banner)},
                                   key=lambda s: int(s[2:])),
               "caracteres": len(banner), "cause_annoncee": cause,
               "cause_reelle": reel,
               "constat": constat,
               "fuites_detectees": [t for t in ("gsk_", "sk-ant", "Traceback", "Bearer ", "org_01")
                                    if t in banner]}
    print(json.dumps(verdict, indent=2, ensure_ascii=False))

    observations = []
    if OUT.exists():
        observations = json.loads(OUT.read_text(encoding="utf-8")).get("observations", [])
    observations = [o for o in observations if o.get("revision_servie") != revision] + [verdict]
    OUT.write_text(json.dumps({
        "provenance": {**snapshot(ROOT), "provider_calls": 0,
                       "mesure": "boutique publique Gradio, visiteur anonyme, aucun token"},
        "observations": observations}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("JSON :", OUT)


if __name__ == "__main__":
    main()
