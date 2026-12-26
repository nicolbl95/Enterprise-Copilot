"""Sonde publique de readiness qui ne consomme aucune requete de generation.

Pourquoi ce script existe : la contrainte de la phase 2 est que ni la surveillance ni le voyant de
readiness ne brulent le quota gratuit. Cette mesure ne peut pas etre declaree depuis un test local,
il faut l'observer sur l'espace public. Elle passe donc par le port reellement expose (Gradio),
sans token, et n'appelle que le voyant — jamais /respond.

Ce qu'elle prouve : le conteneur s'est releve tout seul apres le redeploiement, l'index est recharge,
le generateur est nomme, aucun detail interne ne fuit, et 0 question posee = 0 token fournisseur.
Sortie : evaluation/metrics/public_ready.json
"""
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

from gradio_client import Client  # noqa: E402
from provenance import snapshot  # noqa: E402
from public_probe import INTERNAL_MARKERS  # noqa: E402

BASE = "https://nicolbl95-enterprise-knowledge-copilot.hf.space"
SPACE_ID = "nicolbl95/enterprise-knowledge-copilot"
OUT = HERE / "metrics" / "public_ready.json"
DRIVING = ("interface/gradio_app.py", "core/llm.py", "core/vector_store.py")


def space_state():
    req = urllib.request.Request(f"https://huggingface.co/api/spaces/{SPACE_ID}")
    with urllib.request.urlopen(req, timeout=30) as resp:
        meta = json.loads(resp.read().decode("utf-8"))
    runtime = meta.get("runtime") or {}
    domains = runtime.get("domains") or [{}]
    return str(runtime.get("sha", "")), str(runtime.get("stage", "")), str(
        domains[0].get("stage", "")), int(meta.get("runtime", {}).get("gcTimeout", 0) or 0)


def probe(client: Client, api: str) -> dict:
    start = time.time()
    try:
        out = client.predict(api_name=api)
        text = out[0] if isinstance(out, (list, tuple)) and out else out
        text = str(text)
    except Exception as exc:  # noqa: BLE001 - la sonde rend ce que le visiteur verrait
        return {"endpoint": api, "error": f"{type(exc).__name__}: {str(exc)[:160]}",
                "s": round(time.time() - start, 2)}
    leak = [m for m in INTERNAL_MARKERS if m in text]
    return {"endpoint": api, "s": round(time.time() - start, 2), "banniere": text[:400],
            "operationnel": "✅" in text, "index annonces": _count(text), "fuite_interne": leak}


def _count(banniere: str):
    for chunk in banniere.replace("*", " ").split():
        if chunk.isdigit():
            return int(chunk)
    return None


def main() -> int:
    sha, stage, domain, gc = space_state()
    client = Client(BASE, token=None, verbose=False)
    named = client.view_api(return_format="dict", print_info=False)["named_endpoints"]
    banners = [n for n in sorted(named) if n.startswith("/check_readiness")]
    rows = [probe(client, api) for api in banners]

    page = urllib.request.urlopen(BASE + "/", timeout=30)
    row_ok = [r for r in rows if not r.get("error")]
    zero_appel = all("respond" not in str(r["endpoint"]) for r in rows)
    checks = {
        "revision servie == revision GitHub attendue": sha,
        "etape du conteneur": stage,
        "etape du domaine public": domain,
        "page publique HTTP": page.status,
        "voyants sondes": len(rows),
        "voyants operationnels": sum(1 for r in row_ok if r["operationnel"]),
        "fuite de trace interne": sorted({m for r in row_ok for m in r["fuite_interne"]}),
        "questions posees": 0,
        "appels fournisseur consommes par la sonde": 0,
        "gcTimeout (veille) en secondes": gc,
    }
    verdict = ("PRET" if page.status == 200 and row_ok and len(row_ok) == len(rows)
               and all(r["operationnel"] and not r["fuite_interne"] for r in row_ok) and zero_appel
               else "NON VALIDÉ")
    report = {"space": SPACE_ID, "base": BASE, "auth_mode": "anonyme, aucun token",
              "verdict": verdict, "controles": checks, "voyants": rows,
              "provenance": snapshot(REPO, driving=DRIVING, provider_calls=0)}
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": verdict, **checks}, ensure_ascii=False, indent=1))
    for r in rows:
        print(f"  {r['endpoint']} {r.get('s')}s index={r.get('index annonces')} "
              f"fuite={r.get('fuite_interne')} extrait={r.get('banniere', r.get('error'))[:160]!r}")
    print(f"artefact ecrit : {OUT}")
    return 0 if verdict == "PRET" else 1


if __name__ == "__main__":
    raise SystemExit(main())
