"""Matrice BLOC 3 : dix-huit situations de reprise, et laquelle est réellement testée.

Le script n'appelle personne : il relit les artefacts déjà émis et **vérifie l'ancre** qu'il
cite. Une situation dont l'ancre manque est marquée `ancre_absente` au lieu d'être affirmée —
c'est la différence entre « la démonstration y survit » et « on le suppose ».
"""
import io
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MET = HERE / "metrics"
OUT = MET / "disponibilite.json"
_json_cache: dict = {}

# statut : "mesure_production" | "mesure_locale" | "mesure_bouchon" | "deduit"
SITUATIONS = [
    {"situation": "premiere visite apres plusieurs semaines ou plusieurs mois",
     "statut": "deduit",
     "pourquoi": "rien ne s'use cote service : la Space se recharge depuis l'image et l'index "
                 "versionne. La veille longue elle-meme n'est pas rejouable ici.",
     "preuves": [("test_autonomy.json", "index versionne recharge sans reconstruction")]},
    {"situation": "mise en veille automatique par Hugging Face",
     "statut": "mesure_production",
     "pourquoi": "le delai de mise en veille lu par un visiteur est consigne (gc_timeout 48 h) et "
                 "la reprise depuis un etat non chaud a ete chronometree.",
     "preuves": [("restart_measured.json", "gc_timeout"),
                 ("public_validation_redemarre_9070ac5.json", "veille/reprise")],
     "limite": "la veille courte reprise toute seule est observee (HTTP 200 apres 0,3 s) ; les "
               "48 h annoncees par gc_timeout ne sont pas rejouees — la reprise depuis une veille "
               "de 48 h reste raisonnee, pas mesuree."},
    {"situation": "reveil automatique declenche par le premier visiteur",
     "statut": "mesure_production",
     "pourquoi": "aucun geste du proprietaire : la page et le pipeline repondent a un visiteur sans "
                 "token, y compris pendant la reprise.",
     "preuves": [("public_validation_redemarre_9070ac5.json", "sans token ni session"),
                 ("watchdog_2026-12-26.json", "page publique repond sans token")]},
    {"situation": "redemarrage complet du conteneur",
     "statut": "mesure_production",
     "pourquoi": "redemarrage reels declenches : un via POST /restart (129,8 s jusqu'a RUNNING, "
                 "voyant a 132,5 s), deux via git push sur une nouvelle revision (83,8 s et 73,7 s).",
     "preuves": [("restart_measured.json", "stage_running_s"),
                 ("space_sync.json", "attente_stage_running_et_sha_s")]},
    {"situation": "reconstruction complete de l'environnement de deploiement",
     "statut": "mesure_production",
     "pourquoi": "trois revisions differentes ont ete baties et servies le 2026-12-26 ; chacune a "
                 "recharge l'index de 69 passages et nomme le generateur nominal sans intervention.",
     "preuves": [("space_sync.json", "deploiement_mesure"),
                 ("public_ready.json", "Pipeline opérationnel")]},
    {"situation": "perte du stockage temporaire du conteneur",
     "statut": "mesure_locale",
     "pourquoi": "le cache est detruit puis l'index rebati depuis le PDF versionne ; aucun stock "
                 "age persistant n'est requis par la Space.",
     "preuves": [("test_autonomy.json", "reconstruction automatique sans index preexistant"),
                 ("test_autonomy.json", "empreinte compatible avec le free tier HF")]},
    {"situation": "index vectoriel absent",
     "statut": "mesure_bouchon",
     "pourquoi": "reconstruit depuis le document, 69 points, en 27,4 s.",
     "preuves": [("test_faults.json", "index absent -> reconstruction automatique")]},
    {"situation": "index vectoriel corrompu",
     "statut": "mesure_bouchon",
     "pourquoi": "l'index corrompu est ecarté jamais utilise partiellement, puis rebati.",
     "preuves": [("test_faults.json", "index corrompu -> reconstruction automatique"),
                 ("test_autonomy.json", "index corrompu ecarte puis reconstruit")]},
    {"situation": "indisponibilite temporaire d'un modele Groq",
     "statut": "mesure_bouchon",
     "pourquoi": "le primaire qui repond 404 ou qui tombe sort de la chaine et le secours gratuit "
                 "produit la reponse — la chaine elle-meme est relue dans /ready.",
     "preuves": [("test_faults.json", "modele primaire 404"),
                 ("test_faults.json", "modèle primaire indisponible")]},
    {"situation": "epuisement temporaire des quotas d'un modele",
     "statut": "mesure_production",
     "pourquoi": "mesure en ligne, pas seulement simulee : une question anonyme a recu sa reponse "
                 "pendant que le modele leger etait a 0 requete du jour.",
     "preuves": [("degraded_light_model.json", "symptome_panne"),
                 ("groq_429_secours_production.json", "429_recu"),
                 ("test_faults.json", "fenetre TPD glissante")]},
    {"situation": "interruption reseau temporaire vers le fournisseur",
     "statut": "mesure_bouchon",
     "pourquoi": "l'erreur reseau est classee provisoire et retryable, le quota du jour n'est pas "
                 "entame par la panne.",
     "preuves": [("test_faults.json", "reseau coupe vers le fournisseur")]},
    {"sitution_note": None,
     "situation": "indisponibilite de Langfuse (telemetrie)",
     "statut": "mesure_bouchon",
     "pourquoi": "sonde en mode degrade, /ready et /chat reussissent serveur Langfuse mort.",
     "preuves": [("test_faults.json", "Langfuse injoignable"),
                 ("test_faults.json", "serveur avec Langfuse mort")]},
    {"situation": "indisponibilite de l'evaluateur (LLM-as-judge)",
     "statut": "mesure_production",
     "pourquoi": "un 429 recu du fournisseur sur le juge en production : la reponse est conservee, "
                 "l'evaluation repart sur l'autre modele, le visiteur voit un score ou son absence.",
     "preuves": [("groq_429_secours_production.json", "tentatives_evaluateur"),
                 ("test_faults.json", "JSON d'evaluation invalide")]},
    {"situation": "absence totale de credits Anthropic",
     "statut": "mesure_production",
     "pourquoi": "le chemin d'execution n'importe jamais le SDK — transport HTTP brut dans "
                 "core/llm.py — le fournisseur actif est groq avec des roles qui ne nomment aucun "
                 "modele claude, et 0 occurrence d'anthropic dans les journaux reels du conteneur.",
     "limite": "l'SDK reste installe par requirements.txt et agents/evaluator.py l'importe encore : "
               "ce fichier n'est appele par aucune route, ce qui est verifie par grep, pas par un "
               "test. La preuve publique reste l'absence d'appel dans les journaux.",
     "preuves": [("deps_report.json", "fournisseur_actif"),
                 ("deps_report.json", "ENABLE_PAID_FALLBACK"),
                 ("groq_429_secours_production.json", "aucun_appel_anthropic")]},
    {"situation": "ordinateur personnel du proprietaire eteint",
     "statut": "deduit",
     "pourquoi": "la Space ne sert aucun chemin local et l'automatisation locale ne touche aucun "
                 "fichier d'execution ; les campagnes publiques ont ete lues par des visiteurs sans "
                 "token, ce qui prouve l'absence de dependance a une session locale, pas l'extinction "
                 "de la machine elle-meme.",
     "preuves": [("space_sync.json", "fichiers_d_execution"),
                 ("watchdog_2026-12-26.json", "3.12.16")]},
    {"situation": "absence de session authentifiee GitHub ou Hugging Face",
     "statut": "mesure_production",
     "pourquoi": "toutes les validations publiques sont etiquetees « anonyme, aucun token » et le "
                 "watchdog fonctionne sans cle cote client.",
     "preuves": [("public_validation_redemarre_9070ac5.json", "anonyme, aucun token"),
                 ("public_ready.json", "anonyme, aucun token")]},
    {"situation": "repli web qui inventerait une reponse",
     "statut": "mesure_production",
     "pourquoi": "aucune des questions documentees n'a ete renvoyee par le fallback web en "
                 "production ; le cas ou le grader dit NON est teste avec sources vides.",
     "preuves": [("public_validation_redemarre_9070ac5.json", "fallback web"),
                 ("test_faults.json", "grader dit NON")]},
    {"situation": "un deuxieme visiteur lit la conversation du premier",
     "statut": "non mesure",
     "pourquoi": "le harnais existe (public_followup.py, 3 generations) mais la fenetre de quota "
                 "n'a pas encore permis de l'emettre sans entamer la reserve de la validation finale.",
     "preuves": []},
]

DEPENDANCES_EXCLUES = [
    ("ordinateur personnel", "deduit", "rien dans les 18 fichiers d'execution ne reference un chemin "
                                       "local ; la Space est reconstruite depuis l'image trois fois "
                                       "dans la journee", "space_sync.json"),
    ("Qoder ou tout agent present", "deduit", "les campagnes sont des scripts Python versionnes, "
                                              "relancables sans IDE", "README.md"),
    ("automatisation locale", "mesure_production", "les trois validations publiques et le watchdog "
                                                   "GitHub Actions tournent sans le poste local ; "
                                                   "l'automatisation ne sert qu'a finir les campagnes",
     "watchdog_2026-12-26.json"),
    ("abonnement payant", "mesure_production", "aucune carte sur le compte Groq, paiement payant "
                                                "coupe, et le refus de debit est lu comme provisoire",
     "groq_quota_cut.json"),
    ("renouvellement manuel de credits", "mesure_production", "la reprise est une date calculee par "
                                                              "le fournisseur, pas un geste humain",
     "test_faults.json"),
    ("base vectorielle distante", "mesure_production", "Qdrant Cloud force puis tue -> repli embarque "
                                                       "fonctionnel de bout en bout", "test_faults.json"),
    ("session authentifiee", "mesure_production", "visiteur anonyme sans token sur l'espace public",
     "public_ready.json"),
]


def _text(name: str) -> str:
    p = MET / name
    if not p.exists():
        return ""
    return p.read_text(encoding="utf-8", errors="replace")


def _registre(name: str, want: str):
    """Retourne l'etat d'enregistrement qui porte l'ancre, pas seulement sa presence textuelle.

    « le controle existe » ne vaut pas « le controle a reussi » : on relit le champ de resultat.
    """
    if name not in _json_cache:
        try:
            _json_cache[name] = json.loads(_text(name))
        except (json.JSONDecodeError, ValueError):
            _json_cache[name] = None
    d = _json_cache[name]
    if d is None:
        return "artefact_absent_ou_non_json"
    for cle in ("results", "checks", "controls"):
        for x in (d.get(cle) or []) if isinstance(d, dict) else []:
            if not isinstance(x, dict):
                continue
            label = str(x.get("test") or x.get("name") or "")
            if want in label:
                return bool(x.get("pass", x.get("ok")))
    if isinstance(d, dict):
        for x in (d.get("summary") or {}).get("results", []) if isinstance(d.get("summary"), dict) else []:
            if isinstance(x, dict) and want in str(x.get("name") or ""):
                return bool(x.get("pass", x.get("ok")))
    return "sans_registre_nomme"


def main() -> int:
    cache, rows, missing = {}, [], []
    for item in SITUATIONS:
        item = {k: v for k, v in item.items() if not k.endswith("_note")}
        ancres = []
        for art, want in item["preuves"]:
            if art not in cache:
                cache[art] = _text(art)
            found = bool(cache[art]) and want in cache[art]
            etat = _registre(art, want) if found else False
            ancres.append({"artefact": art, "ancre": want, "presente": found,
                           "registre_favorable": etat})
            if not found or etat is False:
                missing.append(f"{item['situation']} :: {art} :: {want} ({etat})")
        item["preuves_verifiees"] = ancres
        item["ancre_absente"] = not all(a["presente"] for a in ancres)
        rows.append(item)
    exclus = []
    for nom, statut, pourquoi, art in DEPENDANCES_EXCLUES:
        if art not in cache:
            cache[art] = _text(art)
        exclus.append({"dependance": nom, "statut": statut, "pourquoi": pourquoi, "artefact": art,
                       "artefact_lu": bool(cache[art])})
    compte = {}
    for r in rows:
        compte[r["statut"]] = compte.get(r["statut"], 0) + (0 if r["ancre_absente"] else 1)
    doc = {"mesure": "dix-huit situations de reprise et sept dependances exclues, chacune rattachee "
                     "a l'artefact qui la prouve — ancre verifiee dans le fichier, pas recitee de "
                     "memoire ; 0 appel fournisseur",
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "statuts": {"mesure_production": "observe sur l'espace public en service",
                       "mesure_locale": "uvicorn reel sur le poste, aucun bouchon metier",
                       "mesure_bouchon": "panne injectee contre le bouchon HTTP local "
                                          "(evaluation/llm_stub.py) — mecanisme prouve, pas le reseau",
                       "deduit": "raisonne depuis l'architecture, aucune mesure possible ici",
                       "non mesure": "harnais pret, campagne encore emise"},
           "situations": rows,
           "dependances_exclues": exclus,
           "compte_par_statut": compte,
           "lacunes": missing,
           "a_ne_pas_confondre": "une mesure sur bouchon prouve le mecanisme de secours, pas la "
                                 "disponibilite du fournisseur ; seule la campagne publique anonyme "
                                 "vaut preuve en production",
           }
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"situations={len(rows)} ancres_absentes={len(missing)} -> {OUT.name}")
    for m in missing:
        print("  ANCRE ABSENTE:", m)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
