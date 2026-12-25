"""Comparaison d'encodeurs sur le MEME oracle (FR + EN), dimensions et cout de chargement.

Le corpus est francais et la demonstration publique est bilingue : un encodeur
uniquement entraine sur l'anglais rend mal une question posee en anglais. Ce test
mesure ce compromis au lieu de le supposer.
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
os.chdir(PROJECT)

CASES_BUNDLE = json.loads((METRICS / "quality_cases.json").read_text(encoding="utf-8"))
CASES = CASES_BUNDLE["tuned"] + CASES_BUNDLE["heldout"]
GROUP = {c[0]: ("TUNED" if c in CASES_BUNDLE["tuned"] else "HELDOUT") for c in CASES}

CANDIDATES = [
    {"EMBED_MODEL": "BAAI/bge-small-en-v1.5",
     "EMBED_QUERY_INSTRUCTION": "Represent this sentence for searching relevant passages: ",
     "EMBED_PASSAGE_INSTRUCTION": ""},
    {"EMBED_MODEL": "intfloat/multilingual-e5-small",
     "EMBED_QUERY_INSTRUCTION": "query: ", "EMBED_PASSAGE_INSTRUCTION": "passage: "},
    {"EMBED_MODEL": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
     "EMBED_QUERY_INSTRUCTION": "", "EMBED_PASSAGE_INSTRUCTION": ""},
]

rows = []
for cand in CANDIDATES:
    for name in [m for m in list(sys.modules) if m == "core" or m.startswith("core.")]:
        del sys.modules[name]
    scratch = METRICS / "_model_index.json"
    scratch.unlink(missing_ok=True)
    os.environ.update(cand)
    os.environ["VECTOR_INDEX_PATH"] = str(scratch)
    os.environ["EMBED_DIM"] = "384"

    from core import vector_store as vs  # noqa: E402

    t = time.perf_counter()
    vs.initialise("model")
    load_s = round(time.perf_counter() - t, 1)
    cache_dir = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface"))
    snapshot = cache_dir / "hub" / ("models--" + cand["EMBED_MODEL"].replace("/", "--"))
    disk_mb = round(sum(f.stat().st_size for f in snapshot.rglob("*") if f.is_file()) / 1e6, 1) if snapshot.exists() else None

    ranks = {}
    for label, question, pattern, lang, oracle_pages in CASES:
        hits = vs.search(question, top_k=8, request_id="model")
        r = next((i + 1 for i, h in enumerate(hits) if re.search(pattern, h["text"], re.IGNORECASE)), 0)
        ranks[label] = (r, lang)

    scored = [(r, lang) for r, lang in ranks.values()]
    per_lang = {}
    for lang in ("fr", "en"):
        subset = [r for r, l in scored if l == lang]
        if subset:
            per_lang[lang] = {
                "recall@8": round(sum(1 for r in subset if r) / len(subset), 3),
                "mrr": round(sum(1 / r if r else 0 for r in subset) / len(subset), 3),
            }

    per_group = {}
    for group in ("TUNED", "HELDOUT"):
        subset = [r for label, (r, _) in ranks.items() if GROUP[label] == group]
        per_group[group] = {
            "recall@8": round(sum(1 for r in subset if r) / len(subset), 3),
            "mrr": round(sum(1 / r if r else 0 for r in subset) / len(subset), 3),
        }

    rows.append({"model": cand["EMBED_MODEL"], "load_and_build_s": load_s, "disk_mb": disk_mb,
                 "points": vs.status()["points"], "by_language": per_lang, "by_group": per_group,
                 "overall_recall@8": round(sum(1 for r, _ in scored if r) / len(scored), 3),
                 "overall_mrr": round(sum(1 / r if r else 0 for r, _ in scored) / len(scored), 3),
                 "ranks": {k: v[0] for k, v in ranks.items()}})
    print(json.dumps(rows[-1], indent=2, ensure_ascii=False))
    scratch.unlink(missing_ok=True)

best = max(rows, key=lambda r: (r["by_language"].get("en", {}).get("recall@8", 0),
                                r["by_language"].get("fr", {}).get("recall@8", 0),
                                r["overall_mrr"]))
print("\n=== MEILLEUR BILAN FR+EN ===", best["model"])
(METRICS / "ab_models.json").write_text(
    json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
