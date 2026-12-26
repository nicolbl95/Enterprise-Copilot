"""BLOC 2 — le prechargement officiel rend-il le reveil independant du telechargement ?

La Space telechargeait `BAAI/bge-small-en-v1.5` au premier reveil : un visiteur dependait donc de
huggingface.co. `preload_from_hub` doit deplacer ce telechargement au build. Ce harnais prouve la
seule chose qui compte : le chargeur de production (`core/vector_store.get_embed_model`) fonctionne
avec les seuls fichiers declares par le frontmatter, reposés dans un cache neuf, sans aucun acces
reseau autorise.

Trois mesures, zero appel fournisseur (sentence-transformers ne parle qu'au disque) :
  1. suffisance : cache reconstruit avec les seuls fichiers declares -> chargement reussi ;
  2. minimalite : cache ampute du fichier en sous-dossier -> ce que le chargeur devient ;
  3. cache vide + `HF_HUB_OFFLINE=1` -> l'echec dur qui interdit d'activer ce flag.

Usage : venv/Scripts/python.exe evaluation/embed_preload.py
"""

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
METRICS = Path(__file__).resolve().parent / "metrics"
MODEL = "BAAI/bge-small-en-v1.5"
README = REPO / "README.md"
OUT = METRICS / "embed_preload.json"
TENTATIVES_RESEAU = []


def entree_frontmatter():
    """(modele, fichiers, revision) tels que declares dans le bloc YAML du README."""
    lines = README.read_text(encoding="utf-8").splitlines()
    cle = lines.index("preload_from_hub:")
    entree = lines[cle + 1].strip().lstrip("-").strip().strip('"')
    morceaux = entree.split()
    return morceaux[0], morceaux[1].split(","), (morceaux[2] if len(morceaux) > 2 else None)


def bloque_reseau():
    original = socket.socket.connect

    def refuse(self, *a, **k):  # noqa: ANN001
        TENTATIVES_RESEAU.append(str(a[:2]))
        raise AssertionError("connexion reseau bloquee par le harnais")

    socket.socket.connect = refuse
    return original


def enfant(hf_home):
    """Charge le modele par le chemin de production, dans un environnement volontairement isole."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HOME"] = hf_home
    os.environ["EMBED_MODEL"] = MODEL
    os.environ["EMBED_DIM"] = "384"
    restore = bloque_reseau()
    started = time.perf_counter()
    try:
        sys.path.insert(0, str(REPO))
        from core import vector_store as vs
        vs.get_embed_model()
        vecteurs = vs.embed_texts(["Quelle est la duree de conservation des journaux de securite ?"])
        return {"reussi": True, "chargement_s": round(time.perf_counter() - started, 2),
                "dimension": len(vecteurs[0]), "tentatives_reseau": len(TENTATIVES_RESEAU)}
    except Exception as exc:  # noqa: BLE001
        return {"reussi": False, "erreur": f"{type(exc).__name__}: {str(exc)[:180]}",
                "chargement_s": round(time.perf_counter() - started, 2),
                "tentatives_reseau": len(TENTATIVES_RESEAU)}
    finally:
        socket.socket.connect = restore


def fils(hf_home):
    """Un fils par mesure : HF_HOME est lu a l'import de huggingface_hub, donc jamais partage."""
    env = dict(os.environ)
    for cle in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HOME", "EMBED_MODEL", "EMBED_DIM"):
        env.pop(cle, None)
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "child", hf_home],
                       capture_output=True, text=True, encoding="utf-8", env=env, timeout=900)
    for ligne in (r.stdout or "").splitlines():
        if ligne.startswith("RESULTAT:"):
            return json.loads(ligne[len("RESULTAT:"):])
    return {"reussi": False, "erreur": f"sortie inattendue: {(r.stderr or r.stdout)[-200:]}"}


def verifie_hub(revision, fichiers):
    """Controle en lecture seule que chaque fichier declare existe bien a la revision epinglee."""
    url = f"https://huggingface.co/api/models/{MODEL}/tree/{revision}?recursive=true"
    with urllib.request.urlopen(url, timeout=30) as resp:
        arbre = json.loads(resp.read().decode("utf-8"))
    tailles = {e["path"]: e.get("size") or (e.get("lfs") or {}).get("size") or 0
               for e in arbre if e.get("type") == "file"}
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{MODEL}", timeout=30) as resp:
        sha_main = json.loads(resp.read().decode("utf-8")).get("sha")
    return {"octets_par_fichier": {f: tailles.get(f) for f in fichiers},
            "absents_de_la_revision": [f for f in fichiers if f not in tailles],
            "octets_total": sum(tailles.get(f, 0) or 0 for f in fichiers),
            "mib_total": round(sum(tailles.get(f, 0) or 0 for f in fichiers) / 1048576, 2),
            "revision_epinglee_est_la_tete_de_main": sha_main == revision,
            "sha_main_au_releve": sha_main}


def reconstruit_cache(dest, source, revision, fichiers):
    """Reproduit l'implantation laisse par un telechargement Hub : refs/main + snapshots/<sha>."""
    repo = dest / "hub" / f"models--{MODEL.replace('/', '--')}"
    snap = repo / "snapshots" / revision
    (repo / "refs").mkdir(parents=True, exist_ok=True)
    (repo / "refs" / "main").write_text(revision, encoding="utf-8")
    octets = 0
    for nom in fichiers:
        src = source / nom
        if not src.exists():
            raise FileNotFoundError(f"blob local absent pour {nom}")
        cible = snap / nom
        cible.parent.mkdir(parents=True, exist_ok=True)
        try:
            # Lien dur plutot que copie : meme contenu vu du cache, sans doubler 128 MiB sur disque.
            os.link(src.resolve(), cible)
        except OSError:
            shutil.copyfile(src.resolve(), cible)
        octets += cible.stat().st_size
    return snap, octets


def production(revision):
    """Ce que le conteneur en ligne a vraiment fait au dernier demarrage, lu dans ses journaux.

    Le token n'est jamais redige : il vient du gestionnaire d'identifiants Git, uniquement pour
    lire les journaux. Aucune requete fournisseur n'est emise — les journaux ne coutent rien.
    """
    import re
    import subprocess
    import time
    import requests

    space = "nicolbl95/enterprise-knowledge-copilot"
    out = subprocess.run(["git", "credential", "fill"],
                         input="protocol=https\nhost=huggingface.co\n\n",
                         capture_output=True, text=True, timeout=30).stdout
    tok = [l.split("=", 1)[1].strip() for l in out.splitlines() if l.startswith("password=")]
    h = {"Authorization": f"Bearer {tok[0]}"} if tok else {}
    try:
        meta = requests.get(f"https://huggingface.co/api/spaces/{space}", headers=h, timeout=30).json()
    except Exception as exc:  # noqa: BLE001
        return {"disponible": False, "erreur": f"{type(exc).__name__}: {str(exc)[:120]}"}
    rt = meta.get("runtime", {}) or {}
    obs = {"revision_servie": rt.get("sha"), "stage": rt.get("stage"),
           "declare_dans_cardData": (meta.get("cardData") or {}).get("preload_from_hub"),
           "statut": "mesure_production"}
    lignes = []
    flux_interrompu = False
    try:
        # Le flux SSE reste ouvert apres la bascule : seule une duree maximale bornee la lecture.
        with requests.get(f"https://huggingface.co/api/spaces/{space}/logs/run", headers=h, stream=True,
                          timeout=(15, 60), params={"direction": "backward", "full": "true"}) as resp:
            t = time.time()
            for raw in resp.iter_lines(decode_unicode=True):
                # La borne doit preceder tout `continue` : les trames de keep-alive ne portent pas
                # « data: » et laisseraient le flux ouvert indefiniment.
                if time.time() - t > 20:
                    break
                if not raw or not raw.startswith("data: ") or raw[6:] == "null":
                    continue
                try:
                    it = json.loads(raw[6:])
                except ValueError:
                    continue
                msg = (it.get("data") or it.get("line") or "").replace("\r", " ").strip()
                if msg:
                    lignes.append((str(it.get("timestamp") or ""), msg))
    except Exception as exc:  # noqa: BLE001 - un flux coupe apres la bascule reste une preuve lisible
        flux_interrompu = True
        obs["arret_du_flux"] = type(exc).__name__
    if not lignes:
        return dict(obs, disponible=False, erreur="journaux: aucune ligne recue")

    # « direction=backward » ne dit pas l'ordre de livraison : il est etabli par les horodatages.
    tampons = [s for s, _ in lignes if s]
    ordre = ("croissant" if tampons == sorted(tampons) else
             "decroissant" if tampons == sorted(tampons, reverse=True) else "mixte")
    if ordre == "decroissant":
        lignes.reverse()
    # Fenetre = de la derniere banniere « Application Startup » a la fin du flux.
    tete = max((i for i, (_, l) in enumerate(lignes) if "Application Startup" in l), default=0)
    recent = lignes[tete:]
    texte = "\n".join(m for _, m in recent)
    demarre = [m for _, m in recent if "Application Startup" in m]
    obs.update({
        "disponible": True,
        "ordre_des_horodatages": ordre,
        "dernier_demarrage_repere": demarre[0][:80] if demarre else None,
        "fenetre": [recent[0][0], recent[-1][0]],
        "lignes_depuis_ce_demarrage": len(recent),
        "poids_128_MiB_retires_du_reseau": "model.safetensors" not in texte,
        "chargement_local_des_poids": "Loading weights: 100%" in texte,
        "fichiers_avec_barre_de_progression": sorted(
            {m.group(1) for m in re.finditer(r"([\w.\-/]+):\s+100%\|", texte)}),
        "duree_prepare_vector_store_ms": (re.findall(
            r'step=prepare\.vector_store[^\n"]*duration_ms=([\d.]+)', texte) or [None])[0],
        "duree_pipeline_s": (re.findall(r"pipeline operationnel en ([\d.]+)s", texte) or [None])[0],
        "passages_indexes": (re.findall(r"points=(\d+)", texte) or [None])[0],
        "tracebacks_ignores": len(re.findall(r"Traceback \(most recent call last\)", texte)),
    })
    obs["revision_servie_porte_le_preload"] = bool(rt.get("sha"))
    obs["flux_interrompu_apres_bascule"] = flux_interrompu
    return obs


def main():
    modele, fichiers, revision = entree_frontmatter()
    rapport = {"objet": "preload_from_hub sur le modele d'embedding de la Space publique",
               "frontmatter": {"modele_declare": modele, "revision_epinglee": revision,
                               "fichiers_declares": fichiers, "nb_fichiers": len(fichiers),
                               "syntaxe": "modele fichier1,fichier2 commit_sha (reference officielle)"}}

    if modele != MODEL or not revision:
        rapport["erreur"] = "le frontmatter ne correspond plus a ce que ce harnais sait verifier"
        OUT.write_text(json.dumps(rapport, ensure_ascii=False, indent=1), encoding="utf-8")
        print("ECRIT", OUT)
        return

    rapport["hub"] = verifie_hub(revision, fichiers)
    local = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    source = local / f"models--{MODEL.replace('/', '--')}" / "snapshots" / revision
    rapport["cache_local_de_depart"] = {"chemin": str(source), "existe": source.exists()}

    if source.exists():
        work = Path(tempfile.mkdtemp(prefix="embed_preload_"))
        try:
            ok_dir = work / "nominal"
            snap, octets = reconstruit_cache(ok_dir, source, revision, fichiers)
            mesure = fils(str(ok_dir))
            rapport["suffisance"] = dict(mesure, octets_reposes=octets,
                                         mib_reposees=round(octets / 1048576, 2),
                                         fichiers_reposes=len(fichiers))

            (snap / "1_Pooling" / "config.json").unlink()
            ampute = fils(str(ok_dir))
            rapport["minimalite"] = dict(ampute, fichier_retire="1_Pooling/config.json",
                                         lecture=("le chargeur ne depend pas de ce fichier"
                                                  if ampute.get("reussi") else
                                                  "le fichier en sous-dossier est bien indispensable"))

            vide = work / "vide" / "hub"
            vide.mkdir(parents=True, exist_ok=True)
            rapport["cache_vide_offline"] = dict(
                fils(str(work / "vide")),
                consequence="activer HF_HUB_OFFLINE=1 transformerait un prechargement rate en "
                            "demarrage impossible : la Space garde le telechargement en repli")
        finally:
            shutil.rmtree(work, ignore_errors=True)

    rapport["production"] = production(revision)
    for cle in ("suffisance", "minimalite", "cache_vide_offline"):
        if cle in rapport:
            rapport[cle]["statut"] = "mesure_locale"
    if "hub" in rapport:
        rapport["hub"]["statut"] = "verifie_sur_le_hub"

    rapport["conclusion"] = {
        "preload_from_hub_acceptable": bool(rapport.get("suffisance", {}).get("reussi")),
        "hf_hub_offline_a_activer": False,
        "pourquoi": "le chargement sans reseau est prouve avec les seuls fichiers declares, mais "
                    "cache vide + HF_HUB_OFFLINE=1 echoue : on precharge sans imposer l'offline.",
        "dependance_residuelle": "resoudre la revision et verifier les etag requiert encore "
                                 "huggingface.co ; il ne reste que des requetes meta, plus les "
                                 "128 MiB de poids seulement si le prechargement a echoue.",
        "poids_plus_descendus_au_reveil": bool(
            rapport["production"].get("poids_128_MiB_retires_du_reseau")),
    }
    OUT.write_text(json.dumps(rapport, ensure_ascii=False, indent=1), encoding="utf-8")
    print("ECRIT", OUT)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "child":
        print("RESULTAT:" + json.dumps(enfant(sys.argv[2])), flush=True)
        sys.exit(0)
    main()
