"""Sonde l'etat reel des cotes fournisseur LLM (requetes minimales, non facturees si refusees).

Affiche uniquement le nom des variables d'environnement, jamais leur valeur.
"""
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

for line in ((PROJECT / ".env").read_text(encoding="utf-8").splitlines() if (PROJECT / ".env").exists() else []):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

import anthropic  # noqa: E402

print("vars LLM presentes dans l'environnement :")
for name in sorted(os.environ):
    if any(t in name.upper() for t in ("API_KEY", "TOKEN", "MODEL", "BASE_URL")):
        value = os.environ[name]
        secret = any(t in name.upper() for t in ("KEY", "TOKEN", "SECRET"))
        print(f"  {name} = {'<masque,len=%d>' % len(value) if secret else value}")

key = os.environ.get("ANTHROPIC_API_KEY", "")
# Aucun caractere de la cle n'est affiche, pas meme le prefixe: la sortie de ce script est
# destinee a etre collee dans un ticket ou un journal.
print(f"\nANTHROPIC_API_KEY : length={len(key)} prefixe_ant={'oui' if key.startswith('sk-ant-') else 'non'}")

client = anthropic.Anthropic(api_key=key or "sk-ant-absent")
for label, model in (("generation", os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")),
                     ("sonnet explicite", "claude-sonnet-4-6"),
                     ("haiku", "claude-haiku-4-5-20251001")):
    try:
        r = client.messages.create(model=model, max_tokens=1,
                                   messages=[{"role": "user", "content": "Reply with exactly: READY"}])
        print(f"OK    [{label}] model={model} in={r.usage.input_tokens} out={r.usage.output_tokens}")
    except Exception as exc:  # noqa: BLE001
        print(f"ECHEC [{label}] model={model} http={getattr(exc, 'status_code', '?')} msg={str(exc)[:200]}")

try:
    org = client.with_options()
    me = org._client.get("/v1/me", timeout=15)
    print(f"\n/v1/me -> {me.status_code} {me.text[:300]}")
except Exception as exc:  # noqa: BLE001
    print(f"\n/v1/me indisponible : {type(exc).__name__} {str(exc)[:160]}")
