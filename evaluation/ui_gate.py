"""Verifie l'interface Gradio face a un fournisseur definitivement hors service.

Lance un vrai backend, puis execute les fonctions de callbacks de l'interface contre lui :
ce qui doit s'afficher, la zone de saisie doit etre bloquee, et le message doit etre dans la
langue choisie. A lancer avec le venv qui contient Gradio.

Mesure de la phase 1 : la scenario etait reel (credits Anthropic a zero). Il dependait de
l'etat du compte et ne se rejouait plus des que le compte etait ravitaille. Le bouchon
fournit maintenant la meme panne (HTTP 402 « credit balance is too low ») sur un vrai
processus uvicorn : le controle est rejouable sans compter sur un solde exsangue, et sans
consommer le quota gratuit de Groq.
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
import llm_stub  # noqa: E402
import netkit  # noqa: E402
from provenance import snapshot  # noqa: E402
TEST_PY = Path(os.getenv("TEST_PYTHON", sys.executable))
PORT = int(os.getenv("TEST_API_PORT", "0")) or netkit.free_port()
STUB_PORT = netkit.free_port()
netkit.require_free(PORT)
netkit.require_free(STUB_PORT)
sys.path.insert(0, str(PROJECT))

env = dict(os.environ)
for line in ((PROJECT / ".env").read_text(encoding="utf-8").splitlines() if (PROJECT / ".env").exists() else []):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, _, v = line.partition("=")
        env.setdefault(k.strip(), v.strip().strip('"'))
stub, stub_url = llm_stub.start(STUB_PORT)
env.update({"PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(PROJECT),
            "VECTOR_INDEX_PATH": str(PROJECT / "knowledge" / "novatech_index.json"),
            "LLM_PROVIDER": "groq", "GROQ_BASE_URL": stub_url,
            # Cle factice : le bouchon la lit comme une demande de panne « credits epuises ».
            "GROQ_API_KEY": "gsk-stub-billing-local-non-reelle",
            "ANTHROPIC_API_KEY": "", "ENABLE_PAID_FALLBACK": "false"})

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
    # Le verrou « fournisseur hors service » ne se pose qu'apres un echec reel constate : la
    # liste des modeles repond encore quand le solde est a zero (mesure phase 1). On joue donc
    # la premiere question d'un visiteur pour armer la panne, puis on regarde ce que voit le
    # visiteur suivant — c'est l'etat que l'interface doit rendre lisible.
    import json as _json
    import urllib.error
    import urllib.request

    def api(path, payload=None, timeout=180):
        body = None if payload is None else _json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=body,
                                        headers={"content-type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.status, _json.loads(response.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            try:
                return exc.code, _json.loads(raw)
            except _json.JSONDecodeError:
                return exc.code, {"detail": raw}
        except urllib.error.URLError as exc:
            # Le backend met ~25 s a charger le modele d'embeddings : tant que la socket n'est
            # pas en ecoute, « connexion refusee » est une etape du demarrage, pas un echec.
            return 0, {"detail": repr(exc)}

    arm_code, arm_body = 0, {}
    end = time.time() + 300
    while time.time() < end:
        arm_code, arm_body = api("/chat", {"question": "Quelles certifications NovaTech a-t-elle ?",
                                          "response_language": "fr", "session_id": "ui-gate-arm"})
        if arm_code != 0:
            break
        time.sleep(3)
    arm_text = _json.dumps(arm_body, ensure_ascii=False)
    record("premier visiteur sur credits epuises -> echec honnete qui nomme la cause, jamais 500",
           arm_code == 503 and "crédits payants du fournisseur" in arm_text
           and "Traceback" not in arm_text, f"code={arm_code} body={arm_text[:160]}")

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

    for lang, needle in (("fr", "crédits payants du fournisseur sont épuisés"),
                         ("en", "the paid provider credits are exhausted")):
        banner = ui_app.status_line(ui_app.TEXTS[lang], lang, False, ready_payload)
        record(f"banniere [{lang}] nomme la panne au lieu d'annoncer une initialisation",
               needle in banner and "Initialisation" not in banner and "starting" not in banner,
               banner[:200])

    # Une cle qu'on n'a jamais installee n'est pas une cle revoquee : les deux causes doivent
    # rester distinctes cote visiteur, sinon la banniere envoie l'operateur verifier le mauvais
    # compte (constate sur la Space deployee a 99e0ad0, avant le code « key_missing »).
    for lang, (missing, revoked) in (
            ("fr", ("n'a jamais été configurée", "invalide ou révoquée")),
            ("en", ("never configured", "invalid or revoked"))):
        text_missing = ui_app.status_line(ui_app.TEXTS[lang], lang, False,
                                          dict(ready_payload, provider_kind="key_missing"))
        text_revoked = ui_app.status_line(ui_app.TEXTS[lang], lang, False,
                                          dict(ready_payload, provider_kind="auth"))
        guidance = {"fr": "Variables du déploiement", "en": "deployment Variables"}[lang]
        record(f"banniere [{lang}] : cle absente et cle revoquee sont deux causes distinctes",
               missing in text_missing and revoked not in text_missing
               and revoked in text_revoked and missing not in text_revoked,
               {"absente": text_missing[:130], "revoquee": text_revoked[:130]})
        record(f"banniere [{lang}] : la cle absente nomme le geste operateur (Variables), "
               f"pas une revocation de compte",
               guidance in text_missing and "rétablir le compte" not in text_missing
               and "restore the account" not in text_missing,
               text_missing[-160:])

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
               "the paid provider credits are exhausted" in en_banner and "indisponible" not in en_banner,
               en_banner[:220])
        # positions 4 (zone de saisie) et 5 (bouton Envoyer) du tuple de sorties
        record("le verrou d'envoi suit la langue : meme blocage apres un clic EN",
               en_out[4].get("interactive") is False and en_out[5].get("interactive") is False,
               {"textbox": en_out[4].get("interactive"), "submit": en_out[5].get("interactive")})
        fr_banner = ui_app.select_language("fr")[banner_index]
        record("retour en FR : la banniere redevient francaise",
               "crédits payants du fournisseur sont épuisés" in fr_banner, fr_banner[:200])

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
    stub.shutdown()

passed = sum(1 for r in results if r["ok"])
print(f"\n=========== {passed}/{len(results)} CONTROLES INTERFACE ===========")
(HERE / "metrics" / "ui_gate.json").write_text(
    _json.dumps({"passed": passed, "total": len(results),
                 "provenance": snapshot(HERE.parent,
                                        driving=("interface/gradio_app.py", "api/routes/chat.py",
                                                 "core/llm.py"),
                                        provider_calls=0,
                                        fournisseur="panne rejouee par llm_stub.py (HTTP 402 a "
                                                   "l'application, aucun appel payant)"),
                 "results": results},
                indent=2, ensure_ascii=False), encoding="utf-8")
sys.exit(0 if passed == len(results) else 1)
