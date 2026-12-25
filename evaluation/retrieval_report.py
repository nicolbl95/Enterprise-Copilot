"""Qualite du retrieval mesuree : rappel, rang, diversite, redondance, tokens, latence, citations.

Deux jeux volontairement separes (definitions dans questions.py) :
  * TUNED   : questions ayant servi au reglage de CHUNK_SIZE / RETRIEVAL_TOP_K - biaisees ;
  * HELDOUT : questions ine dites FR + EN, jamais utilisees pour regler quoi que ce soit.

Le verdict ne porte que sur HELDOUT : si HELDOUT reste proche de TUNED, les reglages ne
sont pas propres aux questions affichees dans l'interface.

Usage :  python evaluation/retrieval_report.py
Sortie : evaluation/metrics/retrieval_quality.json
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

PROJECT = REPO
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(PROJECT)
# Index jetable : la mesure ne doit jamais ecraser l'index versionne dans le depot.
os.environ["VECTOR_INDEX_PATH"] = str(METRICS / "_quality_index.json")

from core import vector_store as vs  # noqa: E402
from questions import TUNED, HELDOUT, pdf_pages, verified  # noqa: E402

TOP_K = int(os.getenv("TOP_K", os.getenv("RETRIEVAL_TOP_K", "8")))


def word_set(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def evaluate(group, top_k):
    """Un rang est compte quand le fait attendu apparait dans le passage recupere."""
    rows, latencies = [], []
    for label, question, pattern, lang, oracle_pages in group:
        if not oracle_pages:
            continue
        started = time.perf_counter()
        hits = vs.search(question, top_k=top_k, request_id="quality")
        latencies.append((time.perf_counter() - started) * 1000)

        ranks = [i + 1 for i, h in enumerate(hits) if re.search(pattern, h["text"], re.IGNORECASE)]
        rank = ranks[0] if ranks else 0
        pages = [h["page"] for h in hits]
        # Deux passages qui se recouvrent a > 60 % n'apportent qu'un surcout de tokens.
        sets = [word_set(h["text"]) for h in hits]
        dupes = sum(1 for i in range(len(sets)) for j in range(i + 1, len(sets))
                    if sets[i] and sets[j]
                    and len(sets[i] & sets[j]) / min(len(sets[i]), len(sets[j])) > 0.6)
        chars = sum(len(h["text"]) for h in hits)
        rows.append({
            "label": label, "lang": lang, "rank": rank, "hits_for_fact": len(ranks),
            "top_pages": pages, "unique_pages": len(set(pages)),
            "redundant_pairs": dupes, "context_chars": chars,
            "context_tokens_approx": round(chars / 3.6),
            "page_cited_ok": bool(ranks) and hits[ranks[0] - 1]["page"] in oracle_pages,
            "oracle_pages": oracle_pages,
        })

    n = len(rows)
    by_language = {}
    for language in ("fr", "en"):
        subset = [r for r in rows if r["lang"] == language]
        if subset:
            by_language[language] = {
                "n": len(subset),
                f"recall@{top_k}": round(sum(1 for r in subset if r["rank"]) / len(subset), 3),
                "mrr": round(sum(1 / r["rank"] if r["rank"] else 0 for r in subset) / len(subset), 3),
                "page_cited_ok": round(sum(1 for r in subset if r["page_cited_ok"]) / len(subset), 3),
            }
    return {
        "n": n, "top_k": top_k,
        "recall@k": round(sum(1 for r in rows if r["rank"]) / n, 3),
        "recall@1": round(sum(1 for r in rows if r["rank"] == 1) / n, 3),
        "mrr": round(sum(1 / r["rank"] if r["rank"] else 0 for r in rows) / n, 3),
        "page_cited_ok_rate": round(sum(1 for r in rows if r["page_cited_ok"]) / n, 3),
        "mean_unique_pages": round(sum(r["unique_pages"] for r in rows) / n, 2),
        "mean_redundant_pairs": round(sum(r["redundant_pairs"] for r in rows) / n, 2),
        "mean_context_chars": int(statistics.mean(r["context_chars"] for r in rows)),
        "mean_context_tokens_approx": round(statistics.mean(r["context_tokens_approx"] for r in rows)),
        "search_ms_median": round(statistics.median(latencies), 1),
        "search_ms_max": round(max(latencies), 1),
        "by_language": by_language,
        "misses": [r["label"] for r in rows if not r["rank"]],
        "wrong_page": [r["label"] for r in rows if r["rank"] and not r["page_cited_ok"]],
        "rows": rows,
    }


t0 = time.time()
vs.initialise("quality")
status = vs.status()
print(f"initialisation {time.time()-t0:.1f}s " + json.dumps(
    {k: status.get(k) for k in ("backend", "points", "index_origin", "chunking")}, ensure_ascii=False))

pages = pdf_pages()
print("\n=== VALIDATION DES ORACLES (le fait existe-t-il reellement dans le PDF ?) ===")
groups = {}
for name, group in (("TUNED", TUNED), ("HELDOUT", HELDOUT)):
    kept, rejected = verified(group, pages)
    groups[name] = kept
    for label, _, pattern, _, _ in rejected:
        print(f"  ORACLE REJETE [{name}] {label} : {pattern!r} est absent du PDF")
    print(f"  {name} : {len(kept)} retenues, {len(rejected)} rejetees")

print(f"\n=== MESURES top_k={TOP_K} ===")
summary = {}
for name, group in groups.items():
    summary[name] = evaluate(group, TOP_K)
    s = summary[name]
    print(f"\n[{name}] n={s['n']} recall@{s['top_k']}={s['recall@k']} recall@1={s['recall@1']} "
          f"MRR={s['mrr']} page_citee_juste={s['page_cited_ok_rate']}")
    print(f"      pages_uniques_moy={s['mean_unique_pages']} "
          f"paires_redondantes_moy={s['mean_redundant_pairs']} "
          f"contexte~{s['mean_context_tokens_approx']} tokens  recherche {s['search_ms_median']}ms "
          f"(max {s['search_ms_max']}ms)")
    print(f"      par langue : {json.dumps(s['by_language'], ensure_ascii=False)}")
    for r in s["rows"]:
        flags = "" if r["rank"] else "  <<< FAIT NON RECUPERE"
        if r["rank"] and not r["page_cited_ok"]:
            flags += f"  <<< PAGE ATTENDUE {r['oracle_pages']}"
        print(f"      {r['label']:16s}[{r['lang']}] rang={r['rank'] or '-'} "
              f"pages={r['top_pages'][:4]}{flags}")

tuned, heldout = summary["TUNED"], summary["HELDOUT"]
overfit = {
    "delta_recall": round(tuned["recall@k"] - heldout["recall@k"], 3),
    "delta_mrr": round(tuned["mrr"] - heldout["mrr"], 3),
    "conclusion": ("HELDOUT >= TUNED - 0,15 : les reglages ne sont pas propres aux questions "
                   "d'exemple" if heldout["recall@k"] >= tuned["recall@k"] - 0.15
                   else "ECART IMPORTANT : reglages possiblement surappris"),
}
print("\n=== CONTROLE DE SURAPPRENTISSAGE ===")
print(json.dumps(overfit, indent=2, ensure_ascii=False))

(METRICS / "retrieval_quality.json").write_text(
    json.dumps({"top_k": TOP_K, "index": status, "summary": summary, "overfit_check": overfit},
               indent=2, ensure_ascii=False), encoding="utf-8")
Path(os.environ["VECTOR_INDEX_PATH"]).unlink(missing_ok=True)
print(f"\nJSON : {METRICS / 'retrieval_quality.json'}")
