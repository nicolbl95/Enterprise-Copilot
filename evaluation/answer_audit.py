"""Exactitude factuelle et documentaire de la reponse publique, confrontee au PDF (0 appel).

Deux mesures separees, parce qu'elles ne disent pas la meme chose :

  * fidelite  — chaque echeance, duree et statut repris par le modele est-il celui de sa ligne ?
  * completude — les 8 lignes du tableau 10.2 (page 23) sont-elles toutes reprises ?

Une reponse partielle mais juste passe en fidelite ; une reponse complete mais inventee passe en
completude. Les comparer sans les distinguer revient a choisir la mesure qui arrange.

Aucune attente n'est ecrite a la main : le tableau est decoupe par ses 8 ancrages officiels dans le
texte extrait du PDF par pypdf, et les champs compares (`Mars 2021`, `3 ans`, `Annuel`, `En cours de
certification`…) viennent de ces lignes. Le pied de page pose par l'interface — sources, parcours
des agents, chronometre — est retire avant comparaison : ce n'est pas du texte du modele.

Usage : python evaluation/answer_audit.py [--observation N]
Sortie : evaluation/metrics/answer_audit.json
"""
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
REPO = Path(_HERE).parent

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from provenance import snapshot  # noqa: E402
from questions import pdf_pages  # noqa: E402

METRICS = Path(_HERE) / "metrics"
SOFT = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
                      "\u2013": "-", "\u2014": "-", "\u2010": "-", "\u2011": "-",
                      "\u2212": "-", "\u2022": " "})
MONTHS = "Janvier|Février|Mars|Avril|Mai|Juin|Juillet|Août|Septembre|Octobre|Novembre|Décembre"
# Un statut nu (« prevu », « en cours ») ne compte pas seul : il se retrouve dans n'importe quelle
# en-tete de tableau et masquerait une date erronee. Seule une echeance accrochee engage la ligne.
ITEM_RE = re.compile(rf"(?:{MONTHS})\s+20\d\d|T\d\s*20\d\d|Q\d\s*20\d\d|\d+\s*ans|Annuel|Continue|"
                     r"En cours de certification|(?:Prévu|Conformité prévue)\s+(?:(?:{MONTHS})\s*)?"
                     r"(?:[QT]\d\s*)?20\d\d", re.I)
# Les 8 lignes du tableau 10.2, dans l'ordre du document. Un ancrage = premier champ de la ligne.
ROW_MARKERS = ["ISO/IEC 27001:2022", "ISO 9001:2015", "SOC 2 Type I", "SOC 2 Type II",
               "SecNumCloud", "HDS (Hébergeur", "PCI-DSS Niveau 3", "DORA (Digital"]
TABLE_END = "10.3 Audits"
# Les affirmations hors tableau que la reponse publique porte aussi.
EXTRA = [("attestations disponibles sous NDA", r"sous\s+NDA"),
         ("délivrance par l'account manager", r"account\s+manager")]
STOP = {"certification", "certifications", "annuel", "prevue", "conformite", "page", "novatech",
        "industries", "manuel", "entreprise", "confidentiel", "droits", "reserve", "reserves",
        "tous", "en", "cours"}


def norm(s):
    """Enleve uniquement la mise en forme : esperces, apostrophes typographiques, markdown."""
    s = unicodedata.normalize("NFKC", str(s)).translate(SOFT)
    return re.sub(r"\s+", " ", re.sub(r"[*`|_>#]", " ", s)).strip()


def items(text):
    return sorted({re.sub(r"\s+", " ", m.group(0)).title() for m in ITEM_RE.finditer(text or "")})


def alias(marker):
    """Motif du nom court, tolérant à la typographie du modèle (« ISO / IEC », « 27001 :2022 »).

    Construit caractère par caractère : `re.escape` rend « \\- » et casserait la classe de tirets.
    Une ligne écrite avec son nom complet doit compter comme reprise — un faux négatif ici ferait
    croire à une omission du modèle ce qui est une limitation du motif.
    Le garde final evite que « SOC 2 Type I » soit credité par la presence de « SOC 2 Type II ».
    """
    core = marker.split(" (")[0]
    out = []
    for ch in core:
        if ch == " ":
            out.append(r"[\s]*")
        elif ch == "/":
            out.append(r"[\s]*/[\s]*")
        elif ch in "-‐‑":
            out.append(r"[\s]*[-‐‑][\s]*")
        elif ch.isalnum():
            out.append(re.escape(ch))
        else:
            out.append(r"[\s]*" + re.escape(ch) + r"[\s]*")
    return "".join(out) + r"(?![0-9A-Za-zÀ-ÿ])"


def rows_of(text):
    starts = sorted((text.find(m), m) for m in ROW_MARKERS if text.find(m) != -1)
    out = {}
    for index, (at, marker) in enumerate(starts):
        nxt = starts[index + 1][0] if index + 1 < len(starts) else text.find(TABLE_END)
        out[marker] = re.sub(r"\s+", " ", text[at:nxt if nxt != -1 else len(text)]).strip()
    return out


def stems(text):
    words = {w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ]{5,}", text or "")}
    return {"".join(c for c in unicodedata.normalize("NFD", w) if unicodedata.category(c) != "Mn")
            for w in words if w not in STOP}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--observation", type=int, default=-1,
                    help="index dans public_provider_cause.json (-1 = la plus recente)")
    ap.add_argument("--public", default=None,
                    help="artifact de public_probe.py : audite une reponse integralement capturee "
                         "pendant la campagne publique, sans rappel du fournisseur")
    ap.add_argument("--case", default="certif FR",
                    help="cle de summary.reponses_publiques avec --public")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.public:
        art = json.loads(Path(args.public).read_text(encoding="utf-8"))
        rec = art["summary"]["reponses_publiques"][args.case]
        obs = {"reponse_complete": rec["reponse_complete"], "delai_s": rec["delai_s"],
               "question": rec["question"],
               "revision_servie": art["summary"].get("deployed_sha")}
        source_artefact = str(args.public)
        default_name = f"answer_audit_{args.case.replace(' ', '_').replace('(', '').replace(')', '')}.json"
    else:
        art = json.loads((METRICS / "public_provider_cause.json").read_text(encoding="utf-8"))
        obs = art["observations"][args.observation]
        source_artefact = "evaluation/metrics/public_provider_cause.json"
        default_name = "answer_audit.json"
    args.out = args.out or str(METRICS / default_name)
    full = norm(obs["reponse_complete"])
    # Le pied de page de l'interface est le seul a commencer par l'emoji dossier. Une reponse peut
    # tres bien ecrire « Sources : » en ligne — c'est du texte du modele, pas le pied de page.
    # Couper au premier « Sources : » tronquait la reponse et faussait la completude mesuree.
    foot = full.find("📁")
    if foot == -1:
        foot = full.rfind("Sources :")
    body = full[:foot].strip()
    tail = full[foot:]
    # Deux perimetres distincts, et c'est leur ecart qui mesure la correction demandee : les pages
    # que la reponse s'attribue elle-meme, et celles que l'interface affiche sous « Sources ».
    inline = sorted({int(n) for n in re.findall(r"p\.\s*(\d+)", body)})
    displayed = sorted({int(n) for n in re.findall(r"p\.\s*(\d+)", tail)})
    cited = sorted(set(inline) | set(displayed))
    pages = {n: norm(t) for n, t in pdf_pages().items()}

    # Le tableau n'existe que sur la page portant le plus d'ancrages : les autres pages citent les
    # certifications en prose (FAQ p. 27), ce n'est pas le meme perimetre de comparaison.
    table_page = max(pages, key=lambda n: sum(m in pages[n] for m in ROW_MARKERS))
    pdf_rows = {m: {"row": r, "pages": [table_page]} for m, r in rows_of(pages[table_page]).items()}
    carriers = {m: sorted(n for n, t in pages.items() if re.search(alias(m), t, re.I))
                for m in ROW_MARKERS}

    print(f"revision servie {str(obs['revision_servie'])[:7]}  delai {obs['delai_s']}s  "
          f"pages citees {cited}  tableau page {table_page}")
    print(f"lignes du tableau portées par le PDF : {len(pdf_rows)}/{len(ROW_MARKERS)}")

    fidelity = []
    for marker, info in pdf_rows.items():
        hit = re.search(alias(marker), body, re.I)
        window = ""
        if hit:
            nxt = [m.start() for m in (re.search(alias(o), body[hit.end():], re.I)
                                       for o in ROW_MARKERS) if m]
            window = body[hit.start(): hit.end() + (min(nxt) if nxt else len(body))].strip()
        said, expected = items(window), items(info["row"])
        elsewhere = {i for o in pdf_rows.values() for i in items(o["row"])}
        moved = [i for i in said if i not in expected and i in elsewhere]
        invented = [i for i in said if i not in expected and i not in elsewhere]
        missing = [i for i in expected if i not in said]
        justified = bool(set(info["pages"]) & set(cited))
        exact = bool(hit) and justified and not moved and not invented and not missing
        fidelity.append({"certification": marker, "repris": bool(hit), "pages_pdf": info["pages"],
                         "page_citee": justified, "champs_pdf": expected, "champs_repris": said,
                         "champs_absents": missing, "champs_deplaces": moved,
                         "champs_inventes": invented,
                         "mots_perimetre_absents": sorted(
                             stems(info["row"]) - stems(window) - stems(full)),
                         "exact": exact})
        print(f"  {'OK ' if exact else ('— non reprise' if not hit else 'KO ')} | "
              f"{marker[:34]:34s} | citée={justified} absents={missing or '-'} "
              f"déplacés={moved or '-'} inventés={invented or '-'}")

    asserted = [r for r in fidelity if r["repris"]]
    completeness = []
    for marker in ROW_MARKERS:
        present = bool(re.search(alias(marker), body, re.I))
        completeness.append({"certification": marker, "dans_la_reponse": present,
                             "page_pdf": carriers[marker]})
        print(f"  {'reprise' if present else 'OMISE  '} | {marker}")

    dates = sorted(set(re.findall(rf"(?:{MONTHS})\s+20\d\d|[QT]\d\s*20\d\d", body)))
    dates_map = {d: sorted(n for n, t in pages.items() if d.lower() in t.lower()) for d in dates}
    invented_dates = [d for d, w in dates_map.items() if not w]
    for d, where in dates_map.items():
        print(f"  date {d:16s} page(s) {where or 'AUCUNE — fait inventé'}")

    per_page = []
    for n in cited:
        carried = [m for m, w in carriers.items() if n in w]
        nda = "sous NDA" in pages.get(n, "")
        per_page.append({"page": n, "lignes_portees": carried, "attestation_nda": nda})
    useful = sum(1 for r in per_page if r["lignes_portees"] or r["attestation_nda"])

    extra_rows = []
    for label, pat in EXTRA:
        said = bool(re.search(pat, body, re.I))
        where = sorted(n for n, t in pages.items() if re.search(pat, t, re.I))
        extra_rows.append({"affirmation": label, "dans_la_reponse": said, "pages_pdf": where,
                           "justifiee": said and bool(set(where) & set(cited))})

    n_exact = sum(1 for r in asserted if r["exact"])
    n_full = sum(1 for r in completeness if r["dans_la_reponse"])
    out = {
        "mesure": "réponse capturée sur l'espace public anonyme, confrontée champ par champ au "
                  "texte extrait du NovaTech.pdf par pypdf — 0 appel fournisseur",
        "revision_servie": obs["revision_servie"],
        "delai_s": obs["delai_s"],
        "question": obs.get("question") or "",
        "page_du_tableau": table_page,
        "fidelite": fidelity,
        "fidelite_score": f"{n_exact}/{len(asserted)}",
        "lignes_non_reprises": [r["certification"] for r in fidelity if not r["repris"]],
        "completude": completeness,
        "completude_score": f"{n_full}/{len(ROW_MARKERS)}",
        "faits_omis": [r["certification"] for r in completeness if not r["dans_la_reponse"]],
        "affirmations_hors_tableau": extra_rows,
        "dates_enoncees": dates_map,
        "dates_inventees": invented_dates,
        "pages_utiles": per_page,
        "citation_score": f"{useful}/{len(cited)}",
        "citations_inline": inline,
        "citations_affichees": displayed,
        "citations_alignees": inline == displayed,
        "citations_surabondantes": sorted(set(displayed) - set(inline)),
        "provenance": snapshot(REPO, driving=("evaluation/public_cause.py",
                                              "evaluation/questions.py",
                                              "interface/assets/NovaTech.pdf"),
                               source_artefact=source_artefact),
    }
    out["verdict"] = ("exacte mais partielle" if invented_dates == [] and n_exact == len(asserted)
                      and n_full < len(ROW_MARKERS) else
                      "exacte et complete" if n_exact == len(asserted) and not invented_dates
                      and n_full == len(ROW_MARKERS) else "inexactitude relevee")
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nfidélité {out['fidelite_score']} | complétude {out['completude_score']} | "
          f"pages utiles {out['citation_score']} | citations alignées "
          f"{'oui' if out['citations_alignees'] else 'non, surabondance ' + str(out['citations_surabondantes'])} | "
          f"dates inventées {invented_dates or 'aucune'} | verdict {out['verdict']}")
    print(f"-> {args.out}")
    return 1 if (invented_dates or n_exact != len(asserted)) else 0


if __name__ == "__main__":
    sys.exit(main())
