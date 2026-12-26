"""Surveillance hebdomadaire de la demonstration publique — gratuite, anonyme, sans cle.

Ce script ne tourne que sur un planneur (GitHub Actions). Il verifie ce qu'un visiteur
verifie : la Space publique repond-elle, une question documentaire recoit-elle une reponse
citee du PDF, et le generateur est-il toujours en etat de produire ?

Aucun secret n'est utilise : ni cle Groq (les appels partent du backend de la Space), ni token
Hugging Face (l'API publique `huggingface.co/api/spaces/...` est ouverte). Il ne fait qu'un
nombre borne de requetes — une reprise de veille et deux questions — donc il ne consomme
qu'une part infime du quota gratuit du jour et ne remplace en rien la campagne complete
(`evaluation/public_probe.py`, tous ses controles).

Ce qui est volontairement ABSENT : aucune sonde permanente, aucun keep-alive. Reveiller la
Space pour la maintenir eveillee falsifierait le comportement reel du free tier.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]

import public_probe as probe  # noqa: E402  (reutilise le contrat public reel de la Space)

from provenance import snapshot  # noqa: E402

# Une seule question par langue, prise du jeu a oracle verifie sur le PDF.
CHECKS = [("certifications FR", "certif FR"), ("patchs EN", "EN patching")]
# Une seule classification pour la veille et pour la campagne : le bandeau public se lit
# exactement de la meme maniere des deux cotes, sinon deux rapports pourraient dire deux
# choses differentes de la meme panne.
symptom_of = probe.symptom_of


def main():
    started = time.time()
    report = {"space": probe.SPACE_ID, "checked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "provenance": {**snapshot(HERE.parent, provider_calls=0),
                             "mesure": "visiteur anonyme sur l'espace public, aucun token"},
              "controls": []}

    def add(name, ok, detail=""):
        report["controls"].append({"name": name, "ok": bool(ok), "detail": str(detail)[:400]})
        print(f"{'OK  ' if ok else 'KO  '} | {name} | {str(detail)[:200]}", flush=True)

    sha, sha_state = probe.deployed_revision()
    add("revision deployee lisible sans token", bool(sha), f"sha={sha} HTTP {sha_state}")
    report["deployed_sha"] = sha

    wake_s, wake_state = probe.wake_up(max_wait=300)
    report["wake_seconds"] = round(wake_s, 1)
    add("page publique repond sans token", wake_state == 200, f"HTTP {wake_state} apres {wake_s:.1f}s")
    if wake_state != 200:
        return finish(report, started, "La Space n'a pas redemarre dans le delai — aucun test de "
                                       "question n'a ete tente.")

    try:
        client = probe.Client(probe.BASE, token=None, verbose=False)
        info = client._get_api_info()
        named = info.get("named_endpoints") if isinstance(info, dict) else {}
        api_names = sorted(named or {})
    except Exception as exc:  # noqa: BLE001
        add("contrat Gradio public accessible", False, f"{type(exc).__name__}: {str(exc)[:180]}")
        return finish(report, started, "Interface publique injoignable : l'API Gradio n'a pas repondu.")
    add("endpoint de chat expose publiquement", "/respond" in api_names, f"endpoints={api_names[:10]}")

    switchers = probe.find_language_switch(client, api_names)
    latencies = []
    for label, case_id in CHECKS:
        question, lang, oracle = _case(case_id)
        probe.switch(client, switchers.get(lang))
        try:
            dt, answer, _msgs = probe.ask(client, question, lang, f"watch-{case_id}")
        except Exception as exc:  # noqa: BLE001
            add(f"question {label}", False, f"exception: {type(exc).__name__} {str(exc)[:160]}")
            continue
        latencies.append(dt)
        cited = bool(re.search(r"p\. ?\d+", answer))
        leaked = [m for m in probe.INTERNAL_MARKERS if m in answer]
        cause = symptom_of(answer)
        # Une reponse sortie du fallback web n'est plus vérifiée contre le PDF : ce n'est pas
        # une panne du service mais c'est une perte de preuve, et la veille doit la nommer.
        web_used = "Web (DuckDuckGo)" in answer
        add(f"question {label} -> reponse citee, sans trace interne",
            len(answer) > 60 and cited and not leaked and not cause and not web_used,
            f"{dt:.1f}s cite={cited} source_web={web_used} panne_detectee={cause} fuite={leaked} "
            f"fait_verifie={bool(re.search(oracle, answer, re.IGNORECASE))} extrait={answer[:220]!r}")
        report.setdefault("answers", {})[label] = {"seconds": round(dt, 1), "cited": cited,
                                                   "source_web": web_used,
                                                   "oracle_hit": bool(re.search(oracle, answer, re.I)),
                                                   "symptom": cause, "excerpt": answer[:400]}

    try:
        out = client.predict(api_name="/check_readiness")
        banner = probe._text(out[0]) if isinstance(out, (list, tuple)) and out else probe._text(out)
    except Exception as exc:  # noqa: BLE001
        banner = f"EXCEPTION {type(exc).__name__}: {str(exc)[:120]}"
    report["public_banner"] = banner[:300]
    banner_leak = [m for m in probe.INTERNAL_MARKERS if m in banner]
    # Meme regle que la campagne : un voyant qui ne nomme ni panne ni sante ne surveille rien.
    named = ("🛑" in banner or "⏳" in banner
             or re.search(r"Pipeline op|passages index", banner, re.I))
    add("voyant public nomme l'etat, sans trace interne", bool(banner) and not banner_leak and bool(named),
        f"fuite={banner_leak} {banner[:180]!r}")

    report["median_latency"] = round(sorted(latencies)[len(latencies) // 2], 1) if latencies else None
    failed = [c["name"] for c in report["controls"] if not c["ok"]]
    report["passed"] = len(report["controls"]) - len(failed)
    report["total"] = len(report["controls"])
    return finish(report, started, "OK" if not failed else " controles en echec : " + "; ".join(failed))


def _case(case_id):
    for _label, question, lang, oracle in probe.CASES:
        if _label == case_id:
            return question, lang, oracle
    raise KeyError(case_id)


def finish(report, started, verdict):
    report["verdict"] = verdict
    report["duration_seconds"] = round(time.time() - started, 1)
    out = HERE / "metrics" / f"watchdog_{report['checked_at_utc'][:10]}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        lines = [f"### Veille hebdomadaire de la demo — {report['checked_at_utc']}",
                 f"- Verdict : **{report['verdict']}**",
                 f"- Revision deployee : `{report.get('deployed_sha')}`",
                 f"- Reprise de veille : {report.get('wake_seconds')} s",
                 f"- Controles : {report.get('passed', 0)}/{report.get('total', 0)}",
                 "", "| Controle | Etat | Detail |", "| --- | --- | --- |"]
        lines += [f"| {c['name']} | {'OK' if c['ok'] else 'KO'} | {c['detail'][:160]} |"
                  for c in report["controls"]]
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    print(f"\n=========== VEILLE : {report['verdict']} ({report['duration_seconds']}s) ===========")
    return 0 if report.get("total") and not [c for c in report["controls"] if not c["ok"]] else 1


if __name__ == "__main__":
    sys.exit(main())
