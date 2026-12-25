"""Identite de l'arbre qui a produit une mesure.

Un artefact versionne qui ne porte que `git_sha = HEAD` est trompeur pendant une campagne de
migration : la course a lieu sur un arbre modifie, donc le code mesure n'est pas celui du commit
cite. `snapshot()` consigne en plus l'etat reel de l'arbre et la liste des fichiers pilotes qui
s'en ecartent — verifiable apres coup par un simple `git diff <commit> -- <fichier>`.

Aucun de ces releves ne consomme d'appel fournisseur.
"""
import subprocess
import sys
import time
from pathlib import Path

# Le code qui decide réellement du classement, du routage et des secours.
DRIVING_FILES = ("core/vector_store.py", "agents/orchestrator.py", "core/llm.py",
                 "core/telemetry.py")


def _git(repo: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=str(repo),
                              capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001 - depot non versionne ou git absent
        return ""


def tree_state(repo: Path, driving=DRIVING_FILES) -> dict:
    """"propre" = arbre identique a HEAD ; sinon, quels pilotes s'en ecartent."""
    head = _git(repo, "rev-parse", "--short", "HEAD") or None
    if not head:
        return {"git_sha": None, "tree": "non versionne", "drift": []}
    if not _git(repo, "status", "--porcelain"):
        return {"git_sha": head, "tree": "propre", "drift": []}
    drift = [p for p in driving if _git(repo, "diff", "--name-only", "HEAD", "--", p)]
    return {"git_sha": head, "tree": "arbre modifie", "drift": drift}


def snapshot(repo: Path, driving=DRIVING_FILES, **extra) -> dict:
    """Provenance complete d'une mesure : revision, etat d'arbre, horodatage UTC, interpreteur."""
    prov = tree_state(repo, driving)
    prov.update({
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
    })
    if prov["tree"] == "arbre modifie" and not prov["drift"]:
        prov["note"] = ("arbre modifie, mais aucun des fichiers pilotes de la mesure ne differe "
                        "de HEAD : la mesure vaut pour le code versionne")
    prov.update(extra)
    return prov
