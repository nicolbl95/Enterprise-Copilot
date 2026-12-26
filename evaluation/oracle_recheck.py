"""Re-jeu hors ligne des oracles et de l'alignement des citations sur les campagnes stockees.

0 appel fournisseur : `public_probe.py` conserve les reponses integrales dans
`summary.reponses_publiques`, donc cette mesure se rejoue sur l'artefact deja ecrit. Elle existe
pour une raison precise : deux campagnes consignaient `fait_verifie=False` et `citations_en_ligne`
vide alors que les reponses etaient justes et citees — l'espace fine insécable (U+202F) que le
generateur emploie parfois faisait manquer a la fois le fait attendu et la reference de page.
Corriger la mesure, ce n'est pas corriger le resultat : les reponses publics sont celles du
conteneur, intactes.

Usage : python evaluation/oracle_recheck.py [tag ...]
Sortie : evaluation/metrics/oracle_recheck.json
"""
import json
import sys
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import public_probe as probe  # noqa: E402

from provenance import snapshot  # noqa: E402

METRICS = Path(_HERE) / "metrics"
DEFAULT_TAGS = ["phase-finale_1c0f724", "phase-finale2_1c0f724", "redemarre_9070ac5"]
ORACLES = {c[0]: c[3] for c in probe.CASES}


def rescore(tag):
    path = METRICS / f"public_validation_{tag}.json"
    if not path.exists():
        return None
    art = json.loads(path.read_text(encoding="utf-8"))
    answers = (art.get("summary") or {}).get("reponses_publiques") or {}
    rows = []
    for label, rec in answers.items():
        text = rec["reponse_complete"]
        foot = text.find("\U0001f4c1")
        body = text if foot == -1 else text[:foot]
        inline = sorted({int(n) for n in probe.PAGE_CITE.findall(body)})
        shown = sorted({int(n) for n in probe.PAGE_CITE.findall(text[foot:])}) if foot != -1 else []
        rows.append({"question": label, "fait_verifie": probe.fact_hit(body, ORACLES.get(label, "")),
                    "citations_en_ligne": inline, "pages_affichees": shown,
                    "surabondantes": sorted(set(shown) - set(inline))})
    return {"campagne": tag, "revision_servie": art["summary"].get("deployed_sha"),
            "questions": rows,
            "faits": f"{sum(1 for r in rows if r['fait_verifie'])}/{len(rows)}",
            "citations_en_ligne": f"{sum(1 for r in rows if r['citations_en_ligne'])}/{len(rows)}",
            "sans_surabondance": f"{sum(1 for r in rows if not r['surabondantes'])}/{len(rows)}"}


def main():
    tags = sys.argv[1:] or DEFAULT_TAGS
    campaigns = [c for t in tags if (c := rescore(t))]
    if not campaigns:
        print("aucune campagne avec reponses integrales conservees")
        return 1
    for c in campaigns:
        print(f"--- {c['campagne']} (rev {str(c['revision_servie'])[:7]})  faits {c['faits']} · "
              f"citations en ligne {c['citations_en_ligne']} · sans surabondance {c['sans_surabondance']}")
        for r in c["questions"]:
            print(f"    {'FAIT  ' if r['fait_verifie'] else 'MANQUE'} | {r['question']:22s} "
                  f"en ligne {r['citations_en_ligne']} affichees {r['pages_affichees']} "
                  f"surabondantes {r['surabondantes'] or '-'}")
    out = {"mesure": "re-jeu hors ligne, sur les reponses integralement conservees par les "
                     "campagnes publiques — 0 appel fournisseur",
           "corrige": "oracles tolerants (espace fine, trait d'union insecable, pipes markdown, "
                      "FR comme EN) et motif de page unique « p. suivi de chiffres »",
           "campagnes": campaigns,
           "provenance": snapshot(Path(_HERE).parent, provider_calls=0,
                                  driving=("evaluation/public_probe.py",))}
    (METRICS / "oracle_recheck.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                 encoding="utf-8")
    print(f"\n-> {METRICS / 'oracle_recheck.json'}")
    return 0 if all(c["faits"].split("/")[0] == c["faits"].split("/")[1] for c in campaigns) else 1


if __name__ == "__main__":
    sys.exit(main())
