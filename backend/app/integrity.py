"""Chunk integrity validation. Detects and reports problems; it never claims that
nothing is missing, only what it could verify."""
from __future__ import annotations


def validate_document_chunks(document: dict, chunks: list[dict], groups: list[dict],
                             vector_ids: set[str] | None = None) -> dict:
    issues: list[dict] = []
    ids = [c["id"] for c in chunks]
    seen: set[str] = set()
    for cid in ids:
        if cid in seen:
            issues.append({"type": "duplicate_id", "chunk_id": cid})
        seen.add(cid)

    positions = sorted(c["position"] for c in chunks)
    if positions:
        expected = set(range(positions[0], positions[-1] + 1))
        for missing in sorted(expected - set(positions)):
            issues.append({"type": "missing_position", "position": missing})
        if positions[0] != 0:
            issues.append({"type": "missing_position", "position": 0, "detail": "first chunk is not position 0"})
    dupes = len(positions) - len(set(positions))
    if dupes:
        issues.append({"type": "duplicate_position", "count": dupes})

    by_id = {c["id"]: c for c in chunks}
    group_ids = {g["id"] for g in groups}
    full_text = document.get("full_text")
    for c in chunks:
        if c["document_id"] != document["id"]:
            issues.append({"type": "wrong_document", "chunk_id": c["id"]})
        if c.get("group_id") not in group_ids:
            issues.append({"type": "invalid_group", "chunk_id": c["id"], "group_id": c.get("group_id")})
        for ref, expect_pos in (("prev_id", c["position"] - 1), ("next_id", c["position"] + 1)):
            target = c.get(ref)
            if target is None:
                continue
            t = by_id.get(target)
            if t is None or t["position"] != expect_pos:
                issues.append({"type": "broken_neighbor", "chunk_id": c["id"], "field": ref, "target": target})
        if not (c.get("text") or "").strip():
            issues.append({"type": "empty_text", "chunk_id": c["id"]})
        if full_text is not None and c.get("char_start") is not None:
            if full_text[c["char_start"]:c["char_end"]] != c["text"]:
                issues.append({"type": "offset_mismatch", "chunk_id": c["id"]})
    # neighbors that should exist but are null
    for c in chunks:
        if c["position"] > positions[0] and c.get("prev_id") is None:
            issues.append({"type": "broken_neighbor", "chunk_id": c["id"], "field": "prev_id", "target": None})

    vector_missing: list[str] = []
    if vector_ids is not None:
        for c in chunks:
            if c["index_status"] == "indexed" and c["id"] not in vector_ids:
                vector_missing.append(c["id"])
        for cid in vector_missing:
            issues.append({"type": "vector_missing", "chunk_id": cid})

    status_counts: dict[str, int] = {}
    for c in chunks:
        status_counts[c["index_status"]] = status_counts.get(c["index_status"], 0) + 1

    return {
        "document_id": document["id"],
        "total_chunks": len(chunks),
        "indexed_chunks": status_counts.get("indexed", 0),
        "failed_chunks": status_counts.get("failed", 0),
        "pending_chunks": status_counts.get("pending", 0),
        "stale_chunks": status_counts.get("stale", 0),
        "groups": len(groups),
        "issues": issues,
        "ok": not issues and status_counts.get("indexed", 0) == len(chunks),
        "note": "Checks cover IDs, ordering, neighbor links, group references, offsets and vector "
                "presence. Text lost before extraction (e.g. scanned pages) cannot be detected here.",
    }
