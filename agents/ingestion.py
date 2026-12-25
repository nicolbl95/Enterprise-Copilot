"""Re-indexation de la base vectorielle.

Usage normal : rien. L'index est versionne dans `knowledge/novatech_index.json` et
reconstruit automatiquement par `core.vector_store` si necessaire.

Usage manuel :

    python -m agents.ingestion                 # reconstruit et reecrit l'index local
    python -m agents.ingestion --push-cloud    # pousse aussi dans Qdrant Cloud (option)
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from core import vector_store  # noqa: E402
from core.telemetry import configure_logging, log  # noqa: E402


def build_index() -> Dict[str, Any]:
    """Retourne l'index complet, avec les vecteurs calcules depuis les PDF sources."""
    records = vector_store._build_records()  # noqa: SLF001 - point d'entete admin assumé
    vector_store.INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    vector_store.INDEX_PATH.write_text(
        __import__("json").dumps(records, ensure_ascii=False), encoding="utf-8")
    log().info(f"index ecrit: {vector_store.INDEX_PATH} ({len(records['points'])} points, "
               f"{records.get('build_seconds')}s)")
    return records


def push_to_cloud(points: List[Dict[str, Any]]) -> int:
    """Ecrit l'index dans Qdrant Cloud. Non appele par la demonstration publique."""
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams

    url = os.getenv("QDRANT_URL", "").strip()
    if not url:
        raise RuntimeError("QDRANT_URL absent, impossible de pousser vers le cloud")

    client = QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY") or None,
                          check_compatibility=False, timeout=int(os.getenv("QDRANT_TIMEOUT", "15")))
    collection = vector_store.COLLECTION_NAME
    client.recreate_collection(
        collection_name=collection,
        vectors_config=VectorParams(size=vector_store.VECTOR_DIM, distance=Distance.COSINE),
    )

    payloads = [
        PointStruct(id=p["id"], vector=p["vector"],
                    payload={"text": p["text"], "file_name": p["file_name"], "page": p.get("page")})
        for p in points
    ]
    for offset in range(0, len(payloads), 64):
        client.upsert(collection_name=collection, points=payloads[offset:offset + 64])
    return len(payloads)


def ingest_documents(folder_path: str | None = None) -> Dict[str, Any]:
    """Compatite avec l'ancien appel : le dossier source est desormais fixe."""
    if folder_path and Path(folder_path).resolve() != vector_store.SOURCE_DIR.resolve():
        log().warning(f"dossier {folder_path} ignore; source reelle: {vector_store.SOURCE_DIR}")
    records = build_index()
    return {"points": len(records["points"]), "sources": [s["file_name"] for s in records["sources"]]}


if __name__ == "__main__":
    configure_logging()
    parser = argparse.ArgumentParser(description="Reconstruit l'index vectoriel du Copilot")
    parser.add_argument("--push-cloud", action="store_true",
                        help="pousse aussi l'index dans Qdrant Cloud (necessite QDRANT_URL/API_KEY)")
    args = parser.parse_args()

    built = build_index()
    print(f"✅ {len(built['points'])} points, sources: {[s['file_name'] for s in built['sources']]}")
    print(f"   empreinte: {built['fingerprint'][:16]} | chunk: {built['chunk_size']}m/{built['chunk_overlap']}")

    if args.push_cloud:
        count = push_to_cloud(built["points"])
        print(f"✅ {count} points pousses vers Qdrant Cloud ({os.getenv('QDRANT_URL')})")
    else:
        print("ℹ️ Qdrant Cloud non touche. Utiliser --push-cloud pour le faire.")
