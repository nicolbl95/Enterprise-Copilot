"""A/B hors ligne du retrieval hybride vectoriel + lexical (BLOC 7).

Question posee : deux questions anglaises du jeu tenu en reserve ne ramenaient pas le fait
attendu dans le top-8. Un score lexical sur le texte DEJA stocke dans l'index — donc sans
re-embedding, sans service et sans cout — peut-il les remonter ?

Le classement est demande a `core.vector_store.search()` elle-meme, alpha regle a chaud :
ce qui est mesure ici est donc L'ORDRE DE PRODUCTION, pas une implementation parallele qui
pourrait en diverger. Le rang est calcule sur les 69 passages (et non tronque a top_k) pour
que « hors du top-8 » reste distingue de « introuvable dans la base ».

Critere d'adoption exige : rappel HELDOUT en hausse, AUCUNE nouvelle miss, rappel TUNED non
degrade, et un cout negligence en latence, en memoire et en comportement. Les trois sont
mesures ici : RAM par object walk + tracemalloc + releve processus, et diff du contexte
assemble / de la route choisie sur les questions couvertes, hors sujet et hors document.

Aucun appel fournisseur : 0 generation, 0 routeur. Seule la machine locale travaille.

Usage :  python evaluation/hybrid_ab.py [--top-k 8]
Sortie : evaluation/metrics/hybrid_ab.json
"""

import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
METRICS = Path(__file__).resolve().parent / "metrics"
METRICS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(REPO)

from questions import TUNED, HELDOUT, pdf_pages, verified  # noqa: E402

TOP_K = int(sys.argv[sys.argv.index("--top-k") + 1]) if "--top-k" in sys.argv else 8
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
RRF_K = 60


def ranks_in(order, pattern):
    """Rang (1-based) du premier passage contenant le fait attendu ; 0 = absent de la base."""
    for position, hit in enumerate(order, 1):
        if re.search(pattern, hit["text"], re.IGNORECASE):
            return position
    return 0


def _walk(obj, seen):
    """Marque les ids deja visits, sans rien additionner."""
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, dict):
        for key, value in obj.items():
            _walk(key, seen)
            _walk(value, seen)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for value in obj:
            _walk(value, seen)


def _deep_size(obj, seen):
    """Octets des objets joignables depuis `obj`, en ignorant ceux dont l'id est dans `seen`."""
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    total = sys.getsizeof(obj)
    if isinstance(obj, dict):
        for key, value in obj.items():
            total += _deep_size(key, seen) + _deep_size(value, seen)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for value in obj:
            total += _deep_size(value, seen)
    return total


def lexical_ram(vs, records):
    """Memoire du cache lexical, en deux chiffres qu'il ne faut pas confondre.

    `resident_mib` = tout ce qui est atteignable depuis le cache. C'est une MAJORATION :
    les vecteurs et les textes y sont les MEMES objets que ceux de l'index charge, donc deja
    payes par Qdrant embarque.

    `incremental_mib` = les seuls objets que la fusion ajoute, en amorcant la visite avec tout
    ce qui est deja joignable depuis `records`. C'est le surcout reellement attribuable a alpha.

    `tracemalloc_mib` = octets alloues par un deuxieme appel a `_build_lexical` : contre-ecoute
    independante, qui ne se fie pas aux ids.
    """
    import gc
    import tracemalloc

    gc.collect()
    base = set()
    _walk(records, base)
    resident = _deep_size(vs._lexical, set())
    incremental = _deep_size(vs._lexical, set(base))

    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    probe = vs._build_lexical(records)
    after = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    del probe
    gc.collect()
    mib = lambda n: round(n / 1048576, 3)  # noqa: E731
    return {"resident_mib": mib(resident), "incremental_mib": mib(incremental),
            "tracemalloc_mib": mib(max(0, after - before))}


def process_ram(vs, captured):
    """Releve RAM du processus avec le cache, puis cache + index laches, puis retablis.

    Le working set Windows ne se rend pas immediatement apres un gc : `private_mib`
    (octets communies) est le releve sensible, `working_set_mib` ne sert qu'a confirmer. Le
    chiffre sorti est donc un plancher mesure, pas une estimation theorique. Le cache est
    reconstruit a la fin pour que le module revienne a son etat de production.
    """
    import gc
    import ram_watch

    def reading():
        s = ram_watch.sample(os.getpid()) or {}
        return {"working_set_mib": s.get("total_working_set"), "private_mib": s.get("total_private")}

    with_cache = reading()
    vs._lexical = None
    captured.pop("records", None)
    gc.collect()
    gc.collect()
    bare = reading()
    records = vs.load_records("hybrid-ab-ram")
    vs._lexical = vs._build_lexical(records)
    captured["records"] = records
    gc.collect()
    restored = reading()

    def diff(a, b):
        if a is None or b is None:
            return None
        return round(a - b, 1)

    return {"with_cache": with_cache, "cache_relache": bare, "retabli": restored,
            "private_delta_mib": diff(with_cache["private_mib"], bare["private_mib"]),
            "working_set_delta_mib": diff(with_cache["working_set_mib"], bare["working_set_mib"])}


OFF_TOPIC = [
    ("Recette", "Quelle est la recette des crêpes au sarrasin ?"),
    ("Sport", "Qui a gagné la coupe du monde de football 2022 ?"),
    ("Meteo", "Quel temps fera-t-il demain à Marseille ?"),
    ("EN movie", "Who directed the movie Inception?"),
    ("Astronomie", "Quelle est la distance entre la Terre et la Lune ?"),
    ("Chanson", "Quelles sont les paroles de Imagine de John Lennon ?"),
]
NOT_IN_DOC = [
    ("TVA", "Quel est le numéro de TVA intracommunautaire de NovaTech ?"),
    ("Bourse", "À quel cours l'action NovaTech est-elle cotée en bourse ?"),
    ("Conjoint", "Comment s'appelle le conjoint du directeur général ?"),
    ("EN stock", "What is NovaTech's share price today?"),
    ("EN vacation", "How many vacation days does the CEO personally take?"),
]


def behavior_diff(vs, o, items, alpha):
    """Effet d'un alpha sur le PIPELINE, question par question, sans aucun appel modele.

    Le routeur decide a partir du contexte assemble apres filtre SIMILARITY_FLOOR : si l'ordre
    change, la decision peut changer. On mesure donc, avec les constantes de production, le
    route choisie, le nombre de passages retenus, la presence du fait attendu dans le contexte
    et la taille du prompt — pour les questions couvertes comme pour celles qu'il FAUT refuser.

    `score` rendu par `search()` reste la cosine meme sous fusion, donc la comparaison du filtre
    a le meme sens des deux cotes.
    """
    vs.RETRIEVAL_HYBRID_ALPHA = alpha
    rows = {}
    for group, label, question, pattern in items:
        hits = vs.search(question, top_k=o.RETRIEVAL_TOP_K, request_id="hybrid-ab")
        usable = [h for h in hits if h["score"] >= o.SIMILARITY_FLOOR and h["text"]]
        rows[f"{group}/{label}"] = {
            "route": "generate" if usable else "web_search",
            "usable": len(usable),
            "pages": [h["page"] for h in usable],
            "context_chars": sum(len(h["text"]) for h in usable),
            "fact_in_context": (None if not pattern
                                else any(re.search(pattern, h["text"], re.IGNORECASE) for h in usable)),
        }
    return rows


def behavior_delta(base, adopted):
    """Ce que la fusion change, question par question — les regressions avant les gains."""
    flips, lost, gained, reordered = [], [], [], []
    for key in base:
        a, b = base[key], adopted[key]
        if a["route"] != b["route"]:
            flips.append({"question": key, "from": a["route"], "to": b["route"]})
        if a["fact_in_context"] and not b["fact_in_context"]:
            lost.append(key)
        if b["fact_in_context"] and not a["fact_in_context"]:
            gained.append(key)
        if a["pages"] != b["pages"]:
            reordered.append(key)
    return {"route_flips": flips, "facts_lost": lost, "facts_gained": gained,
            "contexts_reordered": reordered, "questions_compared": len(base)}


def main():
    from core import vector_store as vs

    # Capture des records reellement utilisees pour construire le cache : sans l'objet exact,
    # la mesure memoire "incrementale" compareraient des copies et compteraient les vecteurs
    # deux fois.
    captured = {}
    original_build = vs._build_lexical

    def capture(records):
        captured["records"] = records
        return original_build(records)

    vs._build_lexical = capture
    try:
        vs.initialise("hybrid-ab")
    finally:
        vs._build_lexical = original_build
    st = vs.status()
    if st["backend"] != "qdrant_embedded":
        print(f"ABORT : backend={st['backend']} — la fusion ne se mesure que sur le corpus embarque")
        return 2
    corpus = len(vs._lexical["meta"])
    # La valeur adoptee est restauree a la fin de chaque mesure, pas « 0 » : depuis l'adoption,
    # 0 n'est plus le defaut du module et un reset errone fausserait toute mesure suivante.
    default_alpha = vs.RETRIEVAL_HYBRID_ALPHA
    print(f"index : {corpus} passages, alpha={st['retrieval']['alpha']}, backend={st['backend']}")

    pages = pdf_pages()
    groups = {}
    for name, group in (("TUNED", TUNED), ("HELDOUT", HELDOUT)):
        kept, rejected = verified(group, pages)
        groups[name] = kept
        for label, _, _, _, _ in rejected:
            print(f"  oracle rejete [{name}] {label} : le fait est absent du PDF")

    # Une question, un vecteur : sans ce cache, chaque alpha re-encoderait la requete et la
    # latence mesuree ne serait plus celle d'un appel de production.
    vectors = {}
    # Deux mesures separees : encoder la requete coute ~15 ms une fois le modele chaud (et
    # plusieurs secondes au premier appel, chargement du modele inclus) — ce n'est pas le cout du
    # classement. Les mélanger donnerait un max sans rapport avec la fusion.
    search_ms = []
    embed_ms = []

    def order_for(question, alpha):
        if question not in vectors:
            started = time.perf_counter()
            vectors[question] = vs.embed_query(question)
            embed_ms.append((time.perf_counter() - started) * 1000)

        def embed(_text):
            return vectors[question]

        vs.RETRIEVAL_HYBRID_ALPHA = alpha
        original = vs.embed_query
        vs.embed_query = embed
        try:
            started = time.perf_counter()
            full = vs.search(question, top_k=corpus, request_id="hybrid-ab")
            elapsed = (time.perf_counter() - started) * 1000
        finally:
            vs.embed_query = original
            vs.RETRIEVAL_HYBRID_ALPHA = default_alpha
        search_ms.append(elapsed)
        return full

    rows = {name: [] for name in groups}
    grid = {name: {str(a): [] for a in ALPHAS} for name in groups}
    for name in groups:
        grid[name]["rrf"] = []

    for name, group in groups.items():
        for label, question, pattern, lang, oracle_pages in group:
            cos_order = order_for(question, 0.0)
            lex_order = order_for(question, 1.0)
            text_rank_cos = {h["text"]: r for r, h in enumerate(cos_order, 1)}
            text_rank_lex = {h["text"]: r for r, h in enumerate(lex_order, 1)}
            rrf_order = sorted(cos_order,
                               key=lambda h: -(1 / (RRF_K + text_rank_cos[h["text"]])
                                               + 1 / (RRF_K + text_rank_lex.get(h["text"], corpus + 1))))
            grid[name]["rrf"].append(ranks_in(rrf_order, pattern))
            grid[name]["0.0"].append(ranks_in(cos_order, pattern))
            grid[name]["1.0"].append(ranks_in(lex_order, pattern))
            for a in ALPHAS:
                if a in (0.0, 1.0):
                    continue
                grid[name][str(a)].append(ranks_in(order_for(question, a), pattern))
            rows[name].append({
                "label": label, "lang": lang,
                "cosine_rank": grid[name]["0.0"][-1],
                "lexical_rank": grid[name]["1.0"][-1],
                "hybrid_rank": grid[name]["0.5"][-1],
                "rrf_rank": grid[name]["rrf"][-1],
                "oracle_pages": oracle_pages,
                "cos_top1_page": (cos_order[0].get("page") if cos_order else None),
            })

    print("\n=== RANG DU FAIT ATTENDU, SUR LES %d PASSAGES (0 = introuvable dans la base) ===" % corpus)
    for name in ("HELDOUT", "TUNED"):
        print(f"\n[{name}]")
        for r in rows[name]:
            flag = "  <<< INTROUVABLE" if r["cosine_rank"] == 0 and r["lexical_rank"] == 0 else ""
            gain = "  << REMONTE par le lexical" if r["cosine_rank"] > TOP_K >= r["hybrid_rank"] else ""
            print(f"  {r['label']:16s}[{r['lang']}] cosine={r['cosine_rank'] or '-':>3} "
                  f"lexical={r['lexical_rank'] or '-':>3} hybride(0,5)={r['hybrid_rank'] or '-':>3} "
                  f"rrf={r['rrf_rank'] or '-':>3}{flag}{gain}")

    print(f"\n=== RAPPEL@{TOP_K} PAR CONFIGURATION ===")
    print(f"{'config':>11} | {'HELDOUT':>16} | {'TUNED':>16}")
    table = {}
    for key in [str(a) for a in ALPHAS] + ["rrf"]:
        line = {}
        for name in ("HELDOUT", "TUNED"):
            rk = grid[name][key]
            hits = sum(1 for r in rk if 0 < r <= TOP_K)
            line[name] = {"n": len(rk), "recall": round(hits / len(rk), 3), "hits": hits,
                          "mrr": round(sum(1 / r if r else 0 for r in rk) / len(rk), 3)}
        table[key] = line
        print(f"{key:>11} | {line['HELDOUT']['hits']:>5}/{line['HELDOUT']['n']}={line['HELDOUT']['recall']:.3f}"
              f"   | {line['TUNED']['hits']:>5}/{line['TUNED']['n']}={line['TUNED']['recall']:.3f}")

    ram = {}
    if captured.get("records") is not None:
        ram = lexical_ram(vs, captured["records"])
        ram.update(process_ram(vs, captured))
        print(f"\n=== MEMOIRE DU CACHE LEXICAL ===\n{json.dumps(ram, indent=2, ensure_ascii=False)}")

    # La structure du cache ne depend pas d'alpha : ce controle le prouve par le releve plutot
    # que par la lecture du code. 30 passages de tout le corpus classement complet par alpha,
    # requetes deja encodees, donc seul le cout du classement travaille.
    import gc as _gc
    import ram_watch as _rw
    probe_questions = [q for _, q, _, _, _ in groups["HELDOUT"]][:10]
    stability = {}
    for alpha_key, label in ((0.0, "alpha_0"), (0.1, "alpha_0_1"), (1.0, "alpha_1")):
        for _ in range(30):
            for question in probe_questions:
                order_for(question, alpha_key)
        _gc.collect()
        s = _rw.sample(os.getpid()) or {}
        stability[label] = {"private_mib": s.get("total_private"),
                            "working_set_mib": s.get("total_working_set")}
    vs.RETRIEVAL_HYBRID_ALPHA = default_alpha
    if all(v["private_mib"] for v in stability.values()):
        spread = round(max(v["private_mib"] for v in stability.values())
                       - min(v["private_mib"] for v in stability.values()), 1)
        stability["private_mib_amplitude"] = spread
    print(f"\n=== STABILITE RAM SELON ALPHA ===\n{json.dumps(stability, indent=2, ensure_ascii=False)}")

    # Diff comportemental : la fusion ne doit pas ouvrir la porte du web aux questions couvertes
    # ni fermer celle du refus aux questions hors sujet. Le routeur est rejoue avec les constantes
    # de production, mais sans un seul appel modele (le route « generate » = contexte non vide
    # apres le filtre, exactement la definition utilisee par grader_decisions.py en mode sec).
    from agents import orchestrator as o

    items = [("ON", label, q, pattern)
             for name in ("TUNED", "HELDOUT")
             for label, q, pattern, _lang, _pages in groups[name]]
    items += [("OFF", label, q, "") for label, q in OFF_TOPIC]
    items += [("ABSENT", label, q, "") for label, q in NOT_IN_DOC]
    runs = {}
    for alpha in (0.0, default_alpha):
        runs[str(alpha)] = behavior_diff(vs, o, items, alpha)
    vs.RETRIEVAL_HYBRID_ALPHA = default_alpha
    behavior = behavior_delta(runs["0.0"], runs[str(default_alpha)])
    behavior["context_chars_mean"] = {
        k: round(statistics.mean(r["context_chars"] for r in v.values())) for k, v in runs.items()}
    behavior["usable_mean"] = {
        k: round(statistics.mean(r["usable"] for r in v.values()), 2) for k, v in runs.items()}
    # Le controle des refus n'a de sens que si le proxy en produit. Or le filtre
    # SIMILARITY_FLOOR=0,20 laisse passer les 8 passages MEME sur une question hors sujet (mesure
    # 2026-12-25 : usable_mean = 8 partout) : refuser est la decision du routeur LLM, pas la sienne.
    # Annoncer « refus preserve » sur un ensemble vide serait une verification qui n'a rien verifie.
    refused = {k for k, v in runs["0.0"].items() if v["route"] == "web_search"}
    behavior["refus_proxy_attendus"] = len(refused)
    behavior["refus_preserve"] = (None if not refused else all(
        runs[str(default_alpha)][k]["route"] == "web_search" for k in refused))
    behavior["refus_non_testes"] = not refused
    print(f"\n=== DIFF PIPELINE alpha=0 vs alpha={default_alpha} ===\n"
          f"{json.dumps(behavior, indent=2, ensure_ascii=False)}")

    base = table["0.0"]["HELDOUT"]["recall"]
    candidates = [k for k in table if k != "0.0"
                  and table[k]["HELDOUT"]["recall"] > base
                  and table[k]["TUNED"]["recall"] >= table["0.0"]["TUNED"]["recall"]]
    best = max(candidates, key=lambda k: table[k]["HELDOUT"]["recall"]) if candidates else "0.0"
    # Une configuration n'est adoptable que si elle ne fait PERDRE aucune question que la
    # cosine trouvait deja : un gain accompagne d'une régression est un echange, pas une reparation.
    cosine_hits = {r["label"] for r in rows["HELDOUT"] if 0 < r["cosine_rank"] <= TOP_K}
    best_ranks = grid["HELDOUT"][best]
    best_hits = {r["label"] for r, rank in zip(rows["HELDOUT"], best_ranks) if 0 < rank <= TOP_K}
    decision = {
        "heldout_recall_cosine": base,
        "heldout_recall_best": table[best]["HELDOUT"]["recall"],
        "best_config": best,
        "tuned_recall_kept": table[best]["TUNED"]["recall"] >= table["0.0"]["TUNED"]["recall"],
        "lost_questions": sorted(cosine_hits - best_hits),
        "gained_questions": sorted(best_hits - cosine_hits),
        "adopted_alpha": float(best) if best != "rrf" else "rrf",
        "search_ms_median_local": round(statistics.median(search_ms), 2),
        "search_ms_max_local": round(max(search_ms), 2),
        "embed_ms_median_local": round(statistics.median(embed_ms), 1),
        "embed_ms_warmup_local": round(max(embed_ms), 1),
        # Critere RAM du brief : ce que la fusion coute au conteneur. `incremental_mib` est le
        # surcout propre au cache, `private_delta_mib` le releve processus (plancher) ; le delta
        # entre alpha=0 et alpha=0,1 est nul par construction, la structure est identique.
        "lexical_cache_incremental_mib": ram.get("incremental_mib"),
        "lexical_cache_pinned_private_mib": ram.get("private_delta_mib"),
        "alpha_ram_amplitude_mib": stability.get("private_mib_amplitude"),
        "route_flips": len(behavior["route_flips"]),
        "facts_lost": behavior["facts_lost"],
        "facts_gained": behavior["facts_gained"],
        "refus_proxy_attendus": behavior["refus_proxy_attendus"],
        "refus_hors_sujet_preserves": behavior["refus_preserve"],
        # Le prompt genere grandit de quelques dizaines de caracteres : c'est le seul effet de
        # bord mesurable sur le quota de tokens, il est mesure ici plutot qu'ignore.
        "context_chars_par_question": behavior["context_chars_mean"],
    }
    if ram:
        decision["ram_probe"] = ram
        decision["alpha_ram_stability"] = stability
    # Rang de chaque question avec la configuration retenue : « rappel identique » ne suffit pas,
    # il faut pouvoir montrer que le gain ne deplace aucune question deja bien placee.
    for name in groups:
        for row, rank in zip(rows[name], grid[name][best]):
            row["adopted_rank"] = rank

    print("\n=== DECISION ===")
    print(json.dumps(decision, indent=2, ensure_ascii=False))

    from provenance import snapshot

    (METRICS / "hybrid_ab.json").write_text(json.dumps({
        "provenance": {**snapshot(REPO), "index": vs.INDEX_PATH.name, "passages": corpus,
                       "top_k": TOP_K, "rrf_k": RRF_K, "provider_calls": 0,
                       "measured_through": "core.vector_store.search()",
                       "ranked_corpus_size": "69 passages complets, puis troncature a top_k"},
        "rows": rows, "grid": table, "decision": decision,
        "pipeline_diff": {"baseline_alpha_0": runs["0.0"],
                          f"adopted_alpha_{default_alpha}": runs[str(default_alpha)],
                          "delta": behavior},
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nJSON : {METRICS / 'hybrid_ab.json'} (0 appel fournisseur)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
