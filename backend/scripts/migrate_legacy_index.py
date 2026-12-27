"""Import chunks from an existing (older) ChromaDB collection without re-embedding
when the embedding model matches. The old collection is never modified or deleted.

Usage (from the backend folder):
    python -m scripts.migrate_legacy_index --list
    python -m scripts.migrate_legacy_index --collection my_old_chunks [--assume-model sentence-transformers/all-MiniLM-L6-v2]

A backup copy of the data folder is made first (data_backup_<timestamp>).
"""
import argparse
import json
import time

from app.config import settings
from app.engine import RAGEngine, copy_tree_safe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection")
    ap.add_argument("--assume-model", help="model id of the old vectors if the collection metadata lacks it")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    e = RAGEngine(settings)
    if a.list or not a.collection:
        print(json.dumps(e.vectors.list_collections(), indent=2))
        return
    e.close()
    backup = settings.data_dir.parent / f"data_backup_{time.strftime('%Y%m%d_%H%M%S')}"
    copy_tree_safe(settings.data_dir, backup)
    print(f"Backup written to {backup}")
    e = RAGEngine(settings)
    report = e.migrate_legacy_collection(a.collection, a.assume_model)
    print(json.dumps(report, indent=2))
    for d in report["documents"]:
        if "document_id" in d:
            v = e.validate(d["document_id"])
            print(d["source"], "integrity ok" if v["ok"] else f"issues: {v['issues'][:5]}")


if __name__ == "__main__":
    main()
