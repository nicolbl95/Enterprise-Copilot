"""Verifie l'interface Gradio elle-meme sur la panne reelle du fournisseur (aucun credit).

Lance un vrai backend, puis execute les fonctions de callbacks de l'interface contre lui :
ce qui doit s'afficher, la zone de saisie doit etre bloquee, et le message doit etre dans la
langue choisie. A lancer avec le venv qui contient Gradio.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

# Console Windows = cp1252 : un emoji du message 503 (🛑) casse autrement le harnais.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import netkit  # noqa: E402
TEST_PY = Path(os.getenv("TEST_PYTHON", sys.executable))
PORT = int(os.getenv("TEST_API_PORT", "0")) or netkit.free_port()
netkit.require_free(PORT)
sys.path.insert(0, str(PROJECT))

env = dict(os.environ)
for line in ((PROJECT / ".env").read_text(encoding="utf-8").splitlines() if (PROJECT / ".env").exists() else []):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, _, v = line.partition("=")
        env.setdefault(k.strip(), v.strip().strip('"'))
env.update({"PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(PROJECT),
            "VECTOR_INDEX_PATH": str(PROJECT / "knowledge" / "novatech_index.json")})

backend = subprocess.Popen(
    [str(TEST_PY), "-m", "uvicorn",
     "api.routes.chat:app", "--host", "127.0.0.1", "--port", str(PORT)],
    cwd=str(PROJECT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

os.environ["API_BASE_URL"] = f"http://127.0.0.1:{PORT}"
results = []


def record(label, ok, detail=""):
    results.append({"label": label, "ok": bool(ok), "detail": str(detail)[:300]})
    print(f"{'PASS' if ok else 'FAIL'} | {label} | {str(detail)[:220]}", flush=True)


try:
    deadline = time.time() + 300
    ready_payload = {}
    while time.time() < deadline:
        import interface.gradio_app as ui_app

        ready, payload = ui_app.probe_ready()
        ready_payload = payload
        if payload.get("provider_kind") or ready:
            break
        time.sleep(3)

    print(f"\n/ready observe : {str(ready_payload)[:400]}")
    record("l'interface voit le refus du backend (pipeline non pret)", ready_payload.get("pipeline_ready") is False,
           f"pipeline_ready={ready_payload.get('pipeline_ready')} points={ready_payload.get('points')}")
    record("l'interface recoit la cause du fournisseur", ready_payload.get("provider_kind") == "billing",
           ready_payload.get("provider_kind"))

    for lang, needle in (("fr", "crédits du fournisseur Claude sont épuisés"),
                         ("en", "Claude provider credits are exhausted")):
        banner = ui_app.status_line(ui_app.TEXTS[lang], lang, False, ready_payload)
        record(f"banniere [{lang}] nomme la panne au lieu d'annoncer une initialisation",
               needle in banner and "Initialisation" not in banner and "starting" not in banner,
               banner[:200])

    outputs = ui_app.check_readiness("fr")
    status_md = outputs[0]
    textbox = outputs[1]
    submit = outputs[2]
    record("zone de saisie et bouton desactives tant que le generateur est hors service",
           textbox.get("interactive") is False and submit.get("interactive") is False,
           {"textbox": textbox.get("interactive"), "submit": submit.get("interactive")})
    record("le statut affiche au visiteur est le message bloque (fr)",
           "crédits" in status_md, status_md[:180])

    # Le controle ci-dessus appelle status_line() directement : il passait deja alors que la
    # banniere restait francaise apres un clic sur EN, parce que l'evenement du bouton ne
    # declarait pas la banniere dans ses sorties. On verifie donc le câblage reel, pas la
    # fonction isolee.
    banner_index = None
    for key, fn in enumerate(getattr(ui_app.demo, "fns", {}) or {}):
        f = ui_app.demo.fns[key]
        if ui_app.en_btn in list(f.outputs or []) and ui_app.status_md in list(f.outputs or []):
            banner_index = list(f.outputs).index(ui_app.status_md)
            record("le clic sur un bouton de langue met a jour la banniere d'etat", True,
                   f"event={key} n_outputs={len(list(f.outputs or []))}")
            break
    record("l'evenement de changement de langue pilote la banniere", banner_index is not None,
           f"banniere en position {banner_index} des sorties de l'evenement")

    if banner_index is not None:
        en_out = ui_app.select_language("en")
        record("select_language renvoie autant de valeurs que de sorties declarees",
               len(en_out) == len(list(ui_app.demo.fns[
                   [k for k, v in ui_app.demo.fns.items() if ui_app.en_btn in list(v.outputs or [])][0]
               ].outputs or [])), f"{len(en_out)} valeurs")
        en_banner = en_out[banner_index]
        record("banniere recalculee en anglais sur clic EN (panne reelle)",
               "Claude provider credits are exhausted" in en_banner and "indisponible" not in en_banner,
               en_banner[:220])
        # positions 4 (zone de saisie) et 5 (bouton Envoyer) du tuple de sorties
        record("le verrou d'envoi suit la langue : meme blocage apres un clic EN",
               en_out[4].get("interactive") is False and en_out[5].get("interactive") is False,
               {"textbox": en_out[4].get("interactive"), "submit": en_out[5].get("interactive")})
        fr_banner = ui_app.select_language("fr")[banner_index]
        record("retour en FR : la banniere redevient francaise",
               "crédits du fournisseur Claude sont épuisés" in fr_banner, fr_banner[:200])

    reply_hist = [{"role": "user", "content": "Quelles certifications ?"}]
    out = ui_app.respond("Quelles certifications NovaTech a-t-elle obtenues ?", reply_hist, "s1", "fr")
    assistant = out[1][-1]["content"] if isinstance(out[1], list) else ""
    record("si un visiteur envoie malgre tout, la reponse affichee explique la panne",
           "crédits" in assistant and "Initialisation" not in assistant, assistant[:200])
    record("aucun texte invente de reponse documentaire n'est retourne",
           "NovaTech.pdf — p." not in assistant, assistant[:120])
finally:
    backend.terminate()
    try:
        backend.wait(timeout=15)
    except subprocess.TimeoutExpired:
        backend.kill()

passed = sum(1 for r in results if r["ok"])
print(f"\n=========== {passed}/{len(results)} CONTROLES INTERFACE ===========")
(HERE / "metrics" / "ui_gate.json").write_text(
    __import__("json").dumps({"passed": passed, "total": len(results), "results": results},
                             indent=2, ensure_ascii=False), encoding="utf-8")
sys.exit(0 if passed == len(results) else 1)
