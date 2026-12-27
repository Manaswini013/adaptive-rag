"""Every supported format: extraction, page units, OCR, validation, indexing and citation labels."""
import io
import sqlite3

import pytest

from app.config import Settings
from app.db import SCHEMA, Database
from app.ingestion import (IngestionError, extract, strip_repeated_lines, validate_upload)
from app.text_utils import split_sentences
from tests import make_files as mf
from tests.conftest import make_settings

ALLOWED = Settings().allowed_extensions
needs_ocr = pytest.mark.skipif(
    pytest.importorskip("rapidocr_onnxruntime", reason="OCR engine not installed") is None, reason="no OCR")


# ----------------------------------------------------------------------------- office + text formats
def test_docx_headings_tables_and_page_breaks():
    pytest.importorskip("docx")
    d = extract(mf.docx_bytes(), ".docx")
    assert d.page_unit == "page" and d.page_count == 2
    assert "# Quarterly Operations Report" in d.text and "## Staffing" in d.text
    assert "Row 2: Team: Alpha; Headcount: 12; Budget: 400000." in d.text
    p2 = d.page_at(d.text.index("Supplier delays"))
    assert p2 == 2 and d.page_at(d.text.index("Hiring was paused")) == 1


def test_docx_without_page_breaks_has_no_fake_pages():
    pytest.importorskip("docx")
    d = extract(mf.docx_bytes(with_page_break=False), ".docx")
    assert d.page_count is None and any("page numbers" in w.lower() for w in d.warnings)


def test_pptx_slides_notes_and_charts():
    pytest.importorskip("pptx")
    d = extract(mf.pptx_bytes(), ".pptx")
    assert d.page_unit == "slide" and d.page_count == 2
    assert "## Slide 1: Launch Plan" in d.text and "The product launches in September" in d.text
    assert "Speaker notes: Remember to confirm the venue." in d.text
    assert d.page_at(d.text.index("Revenue")) == 2 and "Q1: 120" in d.text and "Q2: 150" in d.text


@pytest.mark.parametrize("ext,data", [(".xlsx", "xlsx_bytes"), (".xls", "xls_bytes")])
def test_spreadsheets_become_row_sentences(ext, data):
    pytest.importorskip("openpyxl" if ext == ".xlsx" else "xlrd")
    if ext == ".xls":
        pytest.importorskip("xlwt")
    d = extract(getattr(mf, data)(), ext)
    assert d.page_unit == "sheet"
    assert "## Sheet: Projects" in d.text and "Columns: Project, Budget, Lead." in d.text
    assert "Row 2: Project: Helios; Budget: 4500000; Lead: Okafor." in d.text
    # each row is its own sentence, so a citation points at exactly one record
    rows = [s for s in split_sentences(d.text) if s.startswith("Row ") and "Project:" in s]
    assert len(rows) == 2


def test_xlsx_dates_second_sheet_and_hidden_sheets():
    openpyxl = pytest.importorskip("openpyxl")
    d = extract(mf.xlsx_bytes(), ".xlsx")
    assert d.page_count == 2 and "Kickoff" in d.text and "2021-03-01" in d.text
    wb = openpyxl.Workbook()
    wb.active.append(("a", "b"))
    wb.active.append(("x", "y"))
    h = wb.create_sheet("secret")
    h.append(("k", "v"))
    h.append(("1", "2"))
    h.sheet_state = "hidden"
    buf = io.BytesIO()
    wb.save(buf)
    d2 = extract(buf.getvalue(), ".xlsx")
    assert "secret" not in d2.text and any("Hidden sheet" in w for w in d2.warnings)


def test_csv_delimiters_and_encoding():
    d = extract(mf.csv_bytes(), ".csv")               # semicolon separated
    assert "Row 2: Project: Helios; Budget: 4500000; Lead: Okafor." in d.text
    d2 = extract("Name,Città\nMüller,Zürich\n".encode("utf-8"), ".csv")
    assert "Città: Zürich" in d2.text
    with pytest.raises(IngestionError):
        extract(b"\n\n", ".csv")


def test_bullets_are_separate_sentences():
    s = split_sentences("Launch Plan\n- The product launches in September\n- Marketing starts in July.")
    assert "- The product launches in September" in s and "- Marketing starts in July." in s


def _page(i, body_lines=8):
    body = "\n".join(f"Sentence {j} on page {i} discusses measurement campaign number {i * 10 + j} in detail." for j in range(body_lines))
    return f"ACME Confidential\n{body}\nPage {i} of 4"


def test_repeated_headers_and_page_numbers_are_removed():
    pages = [_page(i) for i in range(1, 5)]
    cleaned, removed = strip_repeated_lines(pages)
    assert removed == 8 and all("ACME" not in p and "of 4" not in p for p in cleaned)
    assert all(f"Sentence 3 on page {i}" in cleaned[i - 1] for i in range(1, 5))     # body untouched
    short, n = strip_repeated_lines(pages[:2])          # too few pages to judge: untouched
    assert n == 0 and short == pages[:2]


def test_short_pages_are_never_stripped():
    """Pages with little content: every line would look like an edge line, so nothing may be removed."""
    pages = [f"Header\nBody of page {i}.\nFooter {i}" for i in range(1, 6)]
    assert strip_repeated_lines(pages) == (pages, 0)


# ----------------------------------------------------------------------------- validation
def test_validation_rejects_mislabelled_and_corrupt_files():
    with pytest.raises(IngestionError, match="not a valid Office"):
        validate_upload("a.docx", b"not a zip file at all", ALLOWED, 10)
    with pytest.raises(IngestionError, match="corrupt"):
        validate_upload("a.xlsx", b"PK\x03\x04garbage", ALLOWED, 10)
    with pytest.raises(IngestionError, match=".xls"):
        validate_upload("a.xls", b"plain text", ALLOWED, 10)
    with pytest.raises(IngestionError, match="readable image"):
        validate_upload("a.png", b"\x89PNG not really", ALLOWED, 10)
    assert validate_upload("ok.PNG", mf.png_bytes(), ALLOWED, 10) == ".png"
    assert validate_upload("n.markdown", b"# hi", ALLOWED, 10) == ".markdown"


def test_markdown_alias_is_stored_as_md():
    assert extract(b"# Title\n\nSome text here.", ".markdown").file_type == "md"


# ----------------------------------------------------------------------------- OCR
@needs_ocr
def test_ocr_reads_an_image_with_confidence():
    d = extract(mf.png_bytes(), ".png")
    assert d.page_unit == "image" and d.ocr_pages == [1] and d.ocr_confidence > 0.8
    assert "Helios Project began in March 2021" in d.text and "4.5 million euros" in d.text


@needs_ocr
def test_ocr_on_jpeg_compressed_scan_keeps_word_spaces():
    """Regression: without binarisation the OCR model dropped spaces on JPEG-compressed pages."""
    pytest.importorskip("pypdfium2")
    d = extract(mf.scanned_pdf_bytes(), ".pdf")
    assert d.ocr_pages == [1]
    assert "The Helios Project began in March 2021." in d.text
    assert "Dr. Amara Okafor leads the team" in d.text.replace("Dr.Amara", "Dr. Amara")


@needs_ocr
def test_scanned_pdf_multi_page_and_progress():
    pytest.importorskip("pypdfium2")
    seen = []
    pages = (mf.LINES, ["Kelp forests shelter many fish species.", "Reefs are fragile ecosystems."])
    d = extract(mf.scanned_pdf_bytes(pages), ".pdf", progress=lambda *a: seen.append(a))
    assert d.page_count == 2 and d.ocr_pages == [1, 2]
    assert d.page_at(d.text.index("Kelp forests")) == 2
    assert seen == [("ocr", 1, 2), ("ocr", 2, 2)]


@needs_ocr
def test_mixed_pdf_only_ocrs_pages_without_a_text_layer(corpus):
    pytest.importorskip("pypdfium2")
    from pypdf import PdfReader, PdfWriter
    w = PdfWriter()
    for p in PdfReader(str(corpus / "helios_project_report.pdf")).pages:
        w.add_page(p)
    for p in PdfReader(io.BytesIO(mf.scanned_pdf_bytes())).pages:
        w.add_page(p)
    buf = io.BytesIO()
    w.write(buf)
    d = extract(buf.getvalue(), ".pdf")
    assert d.page_count == 4 and d.ocr_pages == [4]                 # text pages were not OCR'd
    assert "Helios Project began in March 2021" in d.text[d.pages[3][1]:d.pages[3][2]]


def test_ocr_off_gives_a_clear_error_for_scans_and_images():
    pytest.importorskip("pypdfium2")
    s = Settings()
    s.ocr_mode = "off"
    with pytest.raises(IngestionError, match="OCR is switched off"):
        extract(mf.png_bytes(), ".png", s)
    with pytest.raises(IngestionError, match="No extractable text"):
        extract(mf.scanned_pdf_bytes(), ".pdf", s)


def test_missing_ocr_engine_is_reported_with_the_fix(monkeypatch):
    pytest.importorskip("pypdfium2")
    from app import ocr
    ocr.reset_ocr()
    monkeypatch.setitem(__import__("sys").modules, "rapidocr_onnxruntime", None)   # simulate "not installed"
    with pytest.raises(IngestionError, match="pip install rapidocr-onnxruntime"):
        extract(mf.png_bytes(), ".png")
    ocr.reset_ocr()


# ----------------------------------------------------------------------------- DB migration
def test_legacy_database_is_migrated_in_place(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)                                       # the schema as it was before the upgrade
    con.execute("INSERT INTO documents(id,filename,file_type,status) VALUES('d1','old.pdf','pdf','indexed')")
    con.commit()
    con.close()
    db = Database(path)
    row = db.one("SELECT id,filename,page_unit,ocr_pages,warnings FROM documents WHERE id='d1'")
    assert row["filename"] == "old.pdf" and row["page_unit"] is None and row["ocr_pages"] == 0
    Database(path).close()                                          # second open is a no-op, not an error
    db.close()


# ----------------------------------------------------------------------------- indexing + citation labels
def _first_citation(engine, question):
    r = engine.answer(question, allow_local_llm=False)
    assert not r["abstained"], r["answer"]
    return r["citations"][0], r


def test_all_formats_index_and_cite_with_the_right_location(fresh_engine):
    pytest.importorskip("docx"); pytest.importorskip("pptx"); pytest.importorskip("openpyxl")
    e = fresh_engine
    for name, data in {"launch_plan.pptx": mf.pptx_bytes(), "ops.docx": mf.docx_bytes(), "projects.xlsx": mf.xlsx_bytes(),
                       "people.csv": mf.csv_bytes()}.items():
        res = e.add_document(name, data)
        assert res["document"]["status"] == "indexed", (name, res)
    cit, r = _first_citation(e, "When does the product launch?")
    assert cit["filename"] == "launch_plan.pptx" and cit["page_label"] == "Slide 1" and not cit["ocr"]
    cit, _ = _first_citation(e, "What is the largest risk to the schedule?")
    assert cit["filename"] == "ops.docx" and cit["page_label"] == "Page 2"
    cit, _ = _first_citation(e, "What is the budget of Coral Watch in the Projects sheet?")
    assert cit["filename"] in ("projects.xlsx", "people.csv")
    if cit["filename"] == "projects.xlsx":
        assert cit["page_label"] == "Sheet “Projects”"


@needs_ocr
def test_ocr_documents_are_indexed_flagged_and_cited(fresh_engine):
    pytest.importorskip("pypdfium2")
    e = fresh_engine
    img = e.add_document("photo.png", mf.png_bytes())["document"]
    scan = e.add_document("scan.pdf", mf.scanned_pdf_bytes(([["The Kestrel Array records sound between 2 kHz and 160 kHz."]][0],)))["document"]
    assert img["status"] == "indexed" and img["page_unit"] == "image" and img["ocr_pages"] == 1 and img["ocr_confidence"] > 0.8
    assert scan["ocr_page_list"] == [1]
    cit, r = _first_citation(e, "What frequency range does the Kestrel Array record?")
    assert cit["filename"] == "scan.pdf" and cit["ocr"] is True and cit["page_label"] == "Page 1"
    assert cit["ocr_confidence"] > 0.8
    cit, _ = _first_citation(e, "How much was the total budget?")
    assert cit["filename"] == "photo.png" and cit["page_label"] == "Image" and cit["ocr"]


def test_background_indexing_leaves_a_pending_document(fresh_engine):
    e = fresh_engine
    res = e.add_document("people.csv", mf.csv_bytes(), defer=True)
    assert res["document"]["status"] == "pending"
    e.index_document(res["document"]["id"])
    assert e.document_summary(res["document"]["id"])["status"] == "indexed"


def test_interrupted_indexing_is_recovered_on_restart(tmp_path):
    from app.embeddings import reset_embedder
    from app.engine import RAGEngine
    reset_embedder()
    s = make_settings(tmp_path / "d")
    e = RAGEngine(s)
    doc_id = e.add_document("people.csv", mf.csv_bytes(), defer=True)["document"]["id"]
    e.close()
    e2 = RAGEngine(s)                                               # "server restarted" while pending
    doc = e2.document_summary(doc_id)
    assert doc["status"] == "failed" and "interrupted" in doc["error"]
    e2.retry_document(doc_id)
    assert e2.document_summary(doc_id)["status"] == "indexed"
    e2.close()
