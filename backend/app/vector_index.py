"""ChromaDB wrapper. One collection per embedding model, so vectors from different
models are never compared. Vectors are keyed by chunk id; text and metadata live in
SQLite (the source of truth), with a small metadata copy kept in Chroma for inspection."""
from __future__ import annotations

import re
from pathlib import Path


def _slug(model_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", model_id).strip("-")[:40]


class VectorIndex:
    def __init__(self, path: Path, base_name: str, model_id: str):
        import chromadb
        from chromadb.config import Settings as ChromaSettings
        self.client = chromadb.PersistentClient(path=str(path), settings=ChromaSettings(anonymized_telemetry=False))
        self.model_id = model_id
        self.name = f"{base_name}__{_slug(model_id)}"
        self.collection = self.client.get_or_create_collection(
            self.name, metadata={"hnsw:space": "cosine", "embedding_model": model_id},
            embedding_function=None)

    def upsert(self, ids: list[str], embeddings: list[list[float]], metadatas: list[dict]) -> None:
        clean = [{k: v for k, v in m.items() if v is not None} for m in metadatas]
        self.collection.upsert(ids=ids, embeddings=embeddings, metadatas=clean)

    def query(self, embedding: list[float], k: int, where: dict | None = None) -> list[tuple[str, float]]:
        n = self.count()
        if n == 0:
            return []
        res = self.collection.query(query_embeddings=[embedding], n_results=min(k, n), where=where,
                                    include=["distances"])
        # cosine distance -> similarity in [-1, 1]
        return [(cid, 1.0 - float(d)) for cid, d in zip(res["ids"][0], res["distances"][0])]

    def delete_ids(self, ids: list[str]) -> None:
        for i in range(0, len(ids), 500):
            self.collection.delete(ids=ids[i:i + 500])

    def existing_ids(self, ids: list[str]) -> set[str]:
        found: set[str] = set()
        for i in range(0, len(ids), 500):
            found.update(self.collection.get(ids=ids[i:i + 500], include=[])["ids"])
        return found

    def get_embeddings(self, ids: list[str]) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {}
        for i in range(0, len(ids), 500):
            r = self.collection.get(ids=ids[i:i + 500], include=["embeddings"])
            for cid, emb in zip(r["ids"], r["embeddings"]):
                out[cid] = list(emb)
        return out

    def count(self) -> int:
        return self.collection.count()

    def list_collections(self) -> list[dict]:
        out = []
        for c in self.client.list_collections():
            col = self.client.get_collection(c.name if hasattr(c, "name") else c)
            out.append({"name": col.name, "count": col.count(), "metadata": col.metadata or {}})
        return out
