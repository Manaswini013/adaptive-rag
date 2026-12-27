from app.chunking import build_chunk_records
from app.ingestion import extract
from app.integrity import validate_document_chunks


def records(corpus, name="helios_project_report.pdf", size=700, overlap=150):
    ext = "." + name.rsplit(".", 1)[1]
    doc = extract((corpus / name).read_bytes(), ext)
    chunks, groups = build_chunk_records("d1", name, doc, size, overlap, 8, "m")
    return doc, chunks, groups


def test_offsets_are_exact_and_neighbors_linked(corpus):
    doc, chunks, _ = records(corpus)
    for i, c in enumerate(chunks):
        assert doc.text[c["char_start"]:c["char_end"]] == c["text"]
        assert c["position"] == i
        assert c["prev_id"] == (chunks[i - 1]["id"] if i else None)
        assert c["next_id"] == (chunks[i + 1]["id"] if i + 1 < len(chunks) else None)
        assert len(c["text"]) <= 700


def test_sections_become_groups_and_chunks_do_not_cross_headings(corpus):
    _, chunks, groups = records(corpus)
    labels = [g["label"] for g in groups]
    assert "3. Methodology" in labels and "4. Results" in labels
    for g in groups:
        members = [c for c in chunks if c["group_id"] == g["id"]]
        assert len({c["section"] for c in members}) == 1
        assert [c["position"] for c in members] == list(range(g["first_position"], g["last_position"] + 1))


def test_cross_page_paragraph_has_page_range(corpus):
    _, chunks, _ = records(corpus)
    lyngen = next(c for c in chunks if "Lyngen" in c["text"])
    assert (lyngen["page_start"], lyngen["page_end"]) == (2, 3)


def test_overlap_reuses_whole_sentences(corpus):
    _, chunks, _ = records(corpus, "northbridge_lab_directory.txt", size=700, overlap=150)
    overlapping = [(a, b) for a, b in zip(chunks, chunks[1:]) if b["char_start"] < a["char_end"]]
    assert overlapping, "expected at least one overlapping pair"
    _, no_overlap, _ = records(corpus, "northbridge_lab_directory.txt", size=700, overlap=0)
    assert all(b["char_start"] >= a["char_end"] for a, b in zip(no_overlap, no_overlap[1:]))


def test_unheaded_text_groups_only_continuing_paragraphs(corpus):
    _, chunks, groups = records(corpus, "northbridge_lab_directory.txt")
    assert all(g["kind"].startswith("paragraph-run") for g in groups)
    assert len(groups) >= 2  # the unrelated visitor-rules paragraph is not merged into everything


def test_integrity_detects_problems(corpus):
    doc, chunks, groups = records(corpus)
    document = {"id": "d1", "full_text": doc.text}
    for c in chunks:
        c["index_status"] = "indexed"
    ok = validate_document_chunks(document, chunks, groups, {c["id"] for c in chunks})
    assert ok["ok"] and not ok["issues"]
    broken = [dict(c) for c in chunks if c["position"] != 2]   # drop a chunk
    broken[0]["text"] = "tampered"                             # offset mismatch
    report = validate_document_chunks(document, broken, groups, {c["id"] for c in chunks[:3]})
    kinds = {i["type"] for i in report["issues"]}
    assert {"missing_position", "broken_neighbor", "offset_mismatch", "vector_missing"} <= kinds
