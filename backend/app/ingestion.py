"""File validation and text extraction for every supported format.

Produces one continuous document string plus a page map, so chunks can span page boundaries while
keeping exact page ranges. "Page" means the natural unit of the format: a PDF page, a slide, a sheet
or an image (see ExtractedDocument.page_unit).

Supported: PDF (text layer, with OCR for scanned pages), images (PNG/JPG/BMP/TIFF/WEBP, via OCR),
DOCX, PPTX, XLSX, XLS, CSV, TXT, Markdown.

Tables (DOCX/PPTX/XLSX/XLS/CSV) become one sentence per row, e.g.
    "Row 7: Project: Helios; Budget: 4.5 million; Lead: Dr Okafor."
so a row is a self-contained, citable fact that keeps its column names for both keyword and semantic search.
"""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import io
import logging
import math
import re
import unicodedata
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

log = logging.getLogger(__name__)

NO_IMAGE_TEXT = "[No readable image text]"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
OOXML_EXTS = {".docx", ".pptx", ".xlsx"}
HEADER_MAX_CHARS = 50          # running headers/footers are short; longer repeated-looking lines are body text
MAX_UNZIPPED_MB = 400          # zip-bomb guard for DOCX/PPTX/XLSX


class IngestionError(ValueError):
    """Raised for user-facing problems (bad type, empty file, unreadable PDF)."""


Progress = Callable[[str, int, int], None]


@dataclass
class ExtractedDocument:
    text: str
    # (page_number starting at 1, char_start, char_end) — empty when pages are unknown
    pages: list[tuple[int, int, int]]
    file_type: str
    page_unit: str = "page"                      # page | slide | sheet | image
    ocr_pages: list[int] = field(default_factory=list)
    ocr_confidence: float | None = None          # mean over OCR'd pages
    warnings: list[str] = field(default_factory=list)

    @property
    def page_count(self) -> int | None:
        return len(self.pages) or None

    def page_at(self, offset: int) -> int | None:
        for num, s, e in self.pages:
            if s <= offset < e or (offset == e and num == self.pages[-1][0]):
                return num
        # offset falls on the separator between pages -> next page
        for num, s, _ in self.pages:
            if offset < s:
                return num
        return self.pages[-1][0] if self.pages else None


def safe_filename(name: str) -> str:
    """Strip directories and unsafe characters. Prevents path traversal such as
    '../../etc/passwd' or 'C:\\Windows\\x'."""
    name = unicodedata.normalize("NFKC", name or "")
    name = name.replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip(" .")
    name = re.sub(r"_+", "_", name)
    if not name or name in {".", ".."}:
        name = "document"
    return name[:150]


def validate_upload(filename: str, data: bytes, allowed: tuple, max_mb: int) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in allowed:
        raise IngestionError(f"Unsupported file type '{ext or 'none'}'. Allowed: {', '.join(allowed)}")
    if len(data) == 0:
        raise IngestionError("The file is empty.")
    if len(data) > max_mb * 1024 * 1024:
        raise IngestionError(f"The file is larger than the {max_mb} MB limit.")
    if ext == ".pdf" and not data[:1024].lstrip().startswith(b"%PDF"):
        raise IngestionError("The file has a .pdf extension but is not a valid PDF.")
    if ext in OOXML_EXTS:
        if not data.startswith(b"PK\x03\x04"):
            raise IngestionError(f"The file has a {ext} extension but is not a valid Office file.")
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                if sum(i.file_size for i in z.infolist()) > MAX_UNZIPPED_MB * 1024 * 1024:
                    raise IngestionError("The Office file expands to an unreasonable size and was rejected.")
        except zipfile.BadZipFile as exc:
            raise IngestionError(f"The {ext} file is corrupt (not a valid zip container).") from exc
    if ext == ".xls" and not data.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
        raise IngestionError("The file has an .xls extension but is not a valid Excel 97-2003 file.")
    if ext in IMAGE_EXTS:
        try:
            from PIL import Image
            with Image.open(io.BytesIO(data)) as im:
                im.verify()
        except Exception as exc:
            raise IngestionError(f"The file is not a readable image ({type(exc).__name__}).") from exc
    return ext


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise IngestionError("Could not decode the text file.")


def _assemble(page_texts: list[str]) -> tuple[str, list[tuple[int, int, int]]]:
    """Join pages with a single newline (not a blank line) so a paragraph that
    continues on the next page stays one paragraph for chunking."""
    parts, pages, cursor = [], [], 0
    for i, raw in enumerate(page_texts, start=1):
        t = _clean(raw)
        if parts:
            parts.append("\n")
            cursor += 1
        pages.append((i, cursor, cursor + len(t)))
        parts.append(t)
        cursor += len(t)
    return "".join(parts), pages


# ======================================================================== shared helpers

def _norm_line(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def _edge_indexes(lines: list[str]) -> set[int]:
    """Indexes of the lines that can be running headers/footers: first/last two non-empty lines, but only on
    pages with enough content (>= 8 lines). Short pages are never touched, so body text cannot be removed."""
    non_empty = [i for i, ln in enumerate(lines) if ln.strip()]
    if len(non_empty) < 8:
        return set()
    return set(non_empty[:2] + non_empty[-2:])


def strip_repeated_lines(page_texts: list[str]) -> tuple[list[str], int]:
    """Remove running headers/footers/page numbers: a short line among the first or last two lines of a page
    that repeats (digits ignored) on at least 60% of >= 3 pages. They add noise to keyword search
    ("3", "Confidential") and never belong to an answer. Returns (new_pages, removed_line_count)."""
    n = len(page_texts)
    if n < 3:
        return page_texts, 0
    split = [t.split("\n") for t in page_texts]
    counts: dict[str, int] = {}
    for lines in split:
        seen = {_norm_line(lines[i]) for i in _edge_indexes(lines) if len(lines[i].strip()) <= HEADER_MAX_CHARS}
        for k in seen:
            counts[k] = counts.get(k, 0) + 1
    need = max(3, math.ceil(0.6 * n))
    bad = {k for k, v in counts.items() if v >= need and k}
    if not bad:
        return page_texts, 0
    removed, out = 0, []
    for lines in split:
        edge = _edge_indexes(lines)
        keep = []
        for i, ln in enumerate(lines):
            if i in edge and _norm_line(ln) in bad and len(ln.strip()) <= HEADER_MAX_CHARS:
                removed += 1
                continue
            keep.append(ln)
        out.append("\n".join(keep))
    return out, removed


def _garbled(text: str) -> bool:
    """A text layer that exists but is unusable (broken font maps): replacement chars, (cid:N) codes,
    or almost no letters."""
    t = text.strip()
    if len(t) < 20:
        return False
    if t.count("\ufffd") / len(t) > 0.1 or t.count("(cid:") >= 3:
        return True
    visible = [c for c in t if not c.isspace()]
    letters = sum(c.isalnum() for c in visible)
    return bool(visible) and letters / len(visible) < 0.45


def _cell(v) -> str:
    """One spreadsheet/table cell as short readable text."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return ""
        return str(int(v)) if v == int(v) and abs(v) < 1e15 else f"{v:.10g}"
    if isinstance(v, _dt.datetime):
        return v.date().isoformat() if v.time() == _dt.time(0) else v.isoformat(sep=" ", timespec="minutes")
    if isinstance(v, _dt.date):
        return v.isoformat()
    if isinstance(v, _dt.time):
        return v.strftime("%H:%M")
    return re.sub(r"\s+", " ", str(v)).strip()


def _looks_numeric(s: str) -> bool:
    return bool(re.fullmatch(r"[-+(]?[$€£₹]?\s?[\d.,]+\s?%?\)?", s.strip())) if s.strip() else False


def _is_header_row(cells: list[str], next_cells: list[str] | None) -> bool:
    filled = [c for c in cells if c]
    if len(filled) < 2 or len(filled) < 0.6 * len(cells):
        return False
    if sum(_looks_numeric(c) for c in filled) > 0.3 * len(filled):
        return False
    if len(set(filled)) != len(filled):
        return False
    return next_cells is not None


def _row_sentence(row_no: int, headers: list[str] | None, cells: list[str]) -> str:
    if headers:
        parts = [f"{h}: {c}" if h else c for h, c in zip(headers, cells) if c]
        parts += [c for c in cells[len(headers):] if c]
    else:
        parts = [c for c in cells if c]
    body = "; ".join(parts)
    return f"Row {row_no}: {body.rstrip('.;, ')}."


def table_to_lines(rows: Iterable[tuple[int, list[str]]], title: str | None = None) -> list[str]:
    """rows: (row_number, cells). Blank rows split a sheet into blocks; each block gets its own header
    detection. Output is one sentence per data row."""
    lines: list[str] = []
    block: list[tuple[int, list[str]]] = []

    def flush():
        if not block:
            return
        headers = None
        data = block
        cells0 = block[0][1]
        nxt = block[1][1] if len(block) > 1 else None
        if _is_header_row(cells0, nxt):
            headers = [re.sub(r"\s+", " ", c) for c in cells0]
            data = block[1:]
            lines.append("Columns: " + ", ".join(h for h in headers if h) + ".")
        for no, cells in data:
            lines.append(_row_sentence(no, headers, cells))
        block.clear()

    for no, cells in rows:
        cells = [_cell(c) for c in cells]
        while cells and not cells[-1]:
            cells.pop()
        if not any(cells):
            flush()
            continue
        block.append((no, cells))
    flush()
    if title and lines:
        return [title] + lines
    return lines


def _need_lib(mod: str, pip_name: str, what: str):
    try:
        return __import__(mod)
    except ImportError as exc:
        raise IngestionError(f"Reading {what} needs the '{pip_name}' package. Run: pip install {pip_name}") from exc


def _finish_pages(page_texts: list[str], file_type: str, page_unit: str, **kw) -> ExtractedDocument:
    text, pages = _assemble(page_texts)
    if not text.strip():
        raise IngestionError("The document contains no text.")
    return ExtractedDocument(text, pages, file_type, page_unit, **kw)


# ======================================================================== PDF (+ OCR)

def _extract_pdf(data: bytes, settings, progress: Progress | None) -> ExtractedDocument:
    from .ocr import OcrUnavailable, ocr_image
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise IngestionError("Encrypted PDFs are not supported.")
        page_texts = [(p.extract_text() or "") for p in reader.pages]
    except IngestionError:
        raise
    except Exception as exc:  # pypdf raises many types for malformed files
        raise IngestionError(f"Could not read the PDF: {type(exc).__name__}") from exc

    warnings: list[str] = []
    mode = (settings.ocr_mode or "auto").lower()
    cleaned = [_clean(t) for t in page_texts]
    if mode == "always":
        need = list(range(len(cleaned)))
    elif mode == "off":
        need = []
    else:
        need = [i for i, t in enumerate(cleaned) if len(t) < settings.ocr_min_page_chars or _garbled(t)]

    ocr_done: list[int] = []
    confs: list[float] = []
    if need:
        try:
            pdfium = _need_lib("pypdfium2", "pypdfium2", "scanned PDFs")
            from .ocr import get_ocr_engine
            get_ocr_engine(settings)
        except (OcrUnavailable, IngestionError) as exc:
            if len(need) == len(cleaned) and not any(cleaned):
                raise IngestionError(f"This PDF has no text layer (it looks scanned) and OCR is unavailable: {exc}") from exc
            warnings.append(f"{len(need)} page(s) without a text layer were skipped: {exc}")
            need = []
        if need:
            todo = need[: settings.ocr_max_pages]
            if len(need) > len(todo):
                warnings.append(f"OCR was limited to the first {len(todo)} of {len(need)} pages that need it "
                                f"(RAG_OCR_MAX_PAGES).")
            pdf = pdfium.PdfDocument(data)
            try:
                for n, i in enumerate(todo, start=1):
                    if progress:
                        progress("ocr", n, len(todo))
                    try:
                        img = pdf[i].render(scale=settings.ocr_dpi / 72).to_pil()
                        res = ocr_image(img, settings)
                    except Exception as exc:
                        warnings.append(f"Page {i + 1}: OCR failed ({type(exc).__name__}).")
                        continue
                    if res.text.strip():
                        page_texts[i] = res.text
                        cleaned[i] = _clean(res.text)
                        ocr_done.append(i + 1)
                        if res.confidence is not None:
                            confs.append(res.confidence)
                            if res.confidence < settings.ocr_min_confidence:
                                warnings.append(f"Page {i + 1}: low OCR confidence ({res.confidence:.0%}); "
                                                f"check answers against the original.")
            finally:
                pdf.close()
    page_texts, removed = strip_repeated_lines([cleaned[i] if cleaned[i] else page_texts[i] for i in range(len(cleaned))])
    if removed:
        warnings.append(f"Removed {removed} repeated header/footer line(s).")
    text, pages = _assemble(page_texts)
    if not text.strip():
        raise IngestionError("No extractable text found, even after OCR." if ocr_done or need
                             else "No extractable text found (the PDF may be scanned images; enable OCR).")
    return ExtractedDocument(text, pages, "pdf", "page", ocr_done,
                             round(sum(confs) / len(confs), 3) if confs else None, warnings)


# ======================================================================== images

def _extract_image(data: bytes, ext: str, settings, progress: Progress | None) -> ExtractedDocument:
    from .ocr import OcrUnavailable, ocr_image
    if (settings.ocr_mode or "auto").lower() == "off":
        raise IngestionError("Images need OCR, but OCR is switched off (RAG_OCR_MODE=off).")
    from PIL import Image, ImageOps, ImageSequence
    try:
        im = Image.open(io.BytesIO(data))
        frames = [ImageOps.exif_transpose(f.copy()) for f in ImageSequence.Iterator(im)][: settings.ocr_max_pages]
    except Image.DecompressionBombError as exc:
        raise IngestionError("The image is too large to process safely.") from exc
    except Exception as exc:
        raise IngestionError(f"Could not read the image ({type(exc).__name__}).") from exc
    texts, confs, warnings, done = [], [], [], []
    for n, fr in enumerate(frames, start=1):
        if progress:
            progress("ocr", n, len(frames))
        try:
            res = ocr_image(fr, settings)
        except OcrUnavailable as exc:
            raise IngestionError(str(exc)) from exc
        texts.append(res.text)
        if res.text.strip():
            done.append(n)
        if res.confidence is not None:
            confs.append(res.confidence)
            if res.confidence < settings.ocr_min_confidence:
                warnings.append(f"{'Image' if len(frames) == 1 else f'Frame {n}'}: low OCR confidence "
                                f"({res.confidence:.0%}); check answers against the original.")
    if not any(t.strip() for t in texts):
        texts[0] = NO_IMAGE_TEXT
        warnings.append("No readable text. Ask for the image scene to try local captioning.")
    text, pages = _assemble(texts)
    return ExtractedDocument(text, pages, ext.lstrip("."), "image" if len(frames) == 1 else "page", done,
                             round(sum(confs) / len(confs), 3) if confs else None, warnings)


# ======================================================================== DOCX

def _extract_docx(data: bytes, settings, progress: Progress | None) -> ExtractedDocument:
    _need_lib("docx", "python-docx", "Word documents")
    from docx import Document
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    try:
        doc = Document(io.BytesIO(data))
    except Exception as exc:
        raise IngestionError(f"Could not read the Word document: {type(exc).__name__}") from exc

    pages: list[list[str]] = [[]]
    has_breaks = False
    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

    def new_page():
        nonlocal has_breaks
        has_breaks = True
        pages.append([])

    def para_text(p: Paragraph) -> str:
        buf: list[str] = []
        for el in p._p.iter():
            tag = el.tag
            if tag == W + "t":
                buf.append(el.text or "")
            elif tag in (W + "tab",):
                buf.append(" ")
            elif tag == W + "lastRenderedPageBreak":
                pages[-1].append("".join(buf)) if "".join(buf).strip() else None
                buf = []
                new_page()
            elif tag == W + "br":
                if el.get(W + "type") == "page":
                    pages[-1].append("".join(buf)) if "".join(buf).strip() else None
                    buf = []
                    new_page()
                else:
                    buf.append(" ")
        return re.sub(r"\s+", " ", "".join(buf)).strip()

    def add_paragraph(p: Paragraph):
        style = (p.style.name if p.style is not None else "") or ""
        text = para_text(p)
        if not text:
            return
        m = re.match(r"Heading (\d)", style)
        if m:
            text = "#" * min(int(m.group(1)), 6) + " " + text
        elif style == "Title":
            text = "# " + text
        elif "List" in style or p._p.find(f".//{W}numPr") is not None:
            text = "- " + text
        pages[-1].append(text)

    def add_table(t: Table):
        rows = []
        for r_no, row in enumerate(t.rows, start=1):
            seen, cells = set(), []
            for c in row.cells:
                if id(c._tc) in seen:        # merged cells repeat the same cell object
                    continue
                seen.add(id(c._tc))
                cells.append(re.sub(r"\s+", " ", c.text).strip())
            rows.append((r_no, cells))
        pages[-1].extend(table_to_lines(rows))

    def walk(parent):
        for child in parent.iterchildren():
            if child.tag == W + "p":
                add_paragraph(Paragraph(child, doc))
            elif child.tag == W + "tbl":
                add_table(Table(child, doc))
            elif child.tag == W + "sdt":
                content = child.find(W + "sdtContent")
                if content is not None:
                    walk(content)

    walk(doc.element.body)
    texts = ["\n".join(p) for p in pages]
    if not has_breaks:
        texts = ["\n".join(pages[0])]
        text = _clean(texts[0])
        if not text:
            raise IngestionError("The document contains no text.")
        return ExtractedDocument(text, [], "docx", "page", warnings=[
            "Word files do not store fixed page numbers unless they were saved with page breaks; "
            "citations use section headings instead."])
    ed = _finish_pages(texts, "docx", "page", warnings=[
        "Page numbers come from the page breaks Word saved in the file and can differ slightly from what you see."])
    return ed


# ======================================================================== PPTX

def _extract_pptx(data: bytes, settings, progress: Progress | None) -> ExtractedDocument:
    _need_lib("pptx", "python-pptx", "PowerPoint files")
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    try:
        prs = Presentation(io.BytesIO(data))
    except Exception as exc:
        raise IngestionError(f"Could not read the presentation: {type(exc).__name__}") from exc

    warnings: list[str] = []
    ocr_pages: list[int] = []
    confs: list[float] = []
    texts: list[str] = []

    def shapes_in_order(shapes):
        for sh in sorted(shapes, key=lambda s: ((s.top or 0) // 200000, s.left or 0)):
            if sh.shape_type == MSO_SHAPE_TYPE.GROUP:
                yield from shapes_in_order(sh.shapes)
            else:
                yield sh

    for n, slide in enumerate(prs.slides, start=1):
        if progress:
            progress("slides", n, len(prs.slides))
        title = ""
        try:
            if slide.shapes.title is not None and slide.shapes.title.has_text_frame:
                title = re.sub(r"\s+", " ", slide.shapes.title.text_frame.text).strip()
        except Exception:
            pass
        lines = [f"## Slide {n}: {title[:70]}" if title else f"## Slide {n}"]
        for sh in shapes_in_order(slide.shapes):
            try:
                if sh.has_text_frame and not (title and sh == slide.shapes.title):
                    for para in sh.text_frame.paragraphs:
                        t = re.sub(r"\s+", " ", "".join(r.text for r in para.runs)).strip()
                        if t:
                            lines.append(("  " * min(para.level, 3) + "- " if para.level or len(sh.text_frame.paragraphs) > 1 else "") + t)
                elif getattr(sh, "has_table", False) and sh.has_table:
                    rows = [(i, [c.text for c in r.cells]) for i, r in enumerate(sh.table.rows, start=1)]
                    lines += table_to_lines(rows)
                elif getattr(sh, "has_chart", False) and sh.has_chart:
                    ch = sh.chart
                    ctitle = ch.chart_title.text_frame.text if ch.has_title and ch.chart_title.has_text_frame else "Chart"
                    for plot in ch.plots:
                        cats = [str(c) for c in plot.categories][:30]
                        for ser in plot.series:
                            vals = list(ser.values)[:30]
                            pairs = "; ".join(f"{c}: {_cell(v)}" for c, v in zip(cats, vals))
                            lines.append(f"{ctitle} — {ser.name}: {pairs}.")
                elif sh.shape_type == MSO_SHAPE_TYPE.PICTURE and settings.ocr_embedded_images \
                        and (settings.ocr_mode or "auto") != "off":
                    from PIL import Image
                    from .ocr import ocr_image
                    img = Image.open(io.BytesIO(sh.image.blob))
                    if min(img.size) >= 200:
                        res = ocr_image(img, settings)
                        if res.text.strip():
                            lines.append("Image text: " + re.sub(r"\s+", " ", res.text))
                            ocr_pages.append(n)
                            if res.confidence is not None:
                                confs.append(res.confidence)
            except Exception as exc:  # one odd shape must not fail the whole deck
                log.debug("Skipped a shape on slide %d: %s", n, exc)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes = re.sub(r"\s+", " ", slide.notes_slide.notes_text_frame.text).strip()
            if notes:
                lines.append(f"Speaker notes: {notes}")
        texts.append("\n".join(lines))
    if not any(len(t.split("\n")) > 1 for t in texts):
        raise IngestionError("The presentation contains no text.")
    return _finish_pages(texts, "pptx", "slide", ocr_pages=sorted(set(ocr_pages)),
                         ocr_confidence=round(sum(confs) / len(confs), 3) if confs else None, warnings=warnings)


# ======================================================================== XLSX / XLS / CSV

def _extract_xlsx(data: bytes, settings, progress: Progress | None) -> ExtractedDocument:
    _need_lib("openpyxl", "openpyxl", "Excel files")
    import openpyxl
    try:
        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception as exc:
        raise IngestionError(f"Could not read the Excel file: {type(exc).__name__}") from exc
    texts, warnings = [], []
    try:
        for n, ws in enumerate(wb.worksheets, start=1):
            if progress:
                progress("sheets", n, len(wb.worksheets))
            if getattr(ws, "sheet_state", "visible") != "visible":
                texts.append("")
                warnings.append(f"Hidden sheet '{ws.title}' was skipped.")
                continue
            rows = []
            truncated = False
            for r_no, row in enumerate(ws.iter_rows(values_only=True, max_col=settings.max_sheet_cols), start=1):
                if r_no > settings.max_sheet_rows:
                    truncated = True
                    break
                rows.append((r_no, list(row)))
            lines = table_to_lines(rows, title=None)
            if truncated:
                warnings.append(f"Sheet '{ws.title}' was limited to its first {settings.max_sheet_rows} rows.")
            texts.append(f"## Sheet: {ws.title[:70]}\n" + "\n".join(lines) if lines else "")
    finally:
        wb.close()
    if not any(texts):
        raise IngestionError("The workbook contains no text or values (formula results are only available if the "
                             "file was saved by Excel).")
    warnings.append("Formula results are read from the values Excel last saved.")
    return _finish_pages(texts, "xlsx", "sheet", warnings=warnings)


def _extract_xls(data: bytes, settings, progress: Progress | None) -> ExtractedDocument:
    xlrd = _need_lib("xlrd", "xlrd", "old Excel (.xls) files")
    try:
        book = xlrd.open_workbook(file_contents=data, on_demand=True)
    except Exception as exc:
        raise IngestionError(f"Could not read the .xls file: {type(exc).__name__}") from exc
    texts, warnings = [], []
    try:
        for n in range(book.nsheets):
            sh = book.sheet_by_index(n)
            if progress:
                progress("sheets", n + 1, book.nsheets)
            if sh.visibility != 0:
                texts.append("")
                warnings.append(f"Hidden sheet '{sh.name}' was skipped.")
                continue
            rows = []
            for r in range(min(sh.nrows, settings.max_sheet_rows)):
                cells = []
                for c in range(min(sh.ncols, settings.max_sheet_cols)):
                    cell = sh.cell(r, c)
                    if cell.ctype == xlrd.XL_CELL_DATE:
                        try:
                            cells.append(xlrd.xldate_as_datetime(cell.value, book.datemode))
                        except Exception:
                            cells.append(cell.value)
                    elif cell.ctype == xlrd.XL_CELL_BOOLEAN:
                        cells.append(bool(cell.value))
                    elif cell.ctype in (xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK, xlrd.XL_CELL_ERROR):
                        cells.append(None)
                    else:
                        cells.append(cell.value)
                rows.append((r + 1, cells))
            if sh.nrows > settings.max_sheet_rows:
                warnings.append(f"Sheet '{sh.name}' was limited to its first {settings.max_sheet_rows} rows.")
            lines = table_to_lines(rows)
            texts.append(f"## Sheet: {sh.name[:70]}\n" + "\n".join(lines) if lines else "")
            book.unload_sheet(n)
    finally:
        book.release_resources()
    if not any(texts):
        raise IngestionError("The workbook contains no text or values.")
    return _finish_pages(texts, "xls", "sheet", warnings=warnings)


def _extract_csv(data: bytes, settings) -> ExtractedDocument:
    raw = _decode(data)
    sample = raw[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    warnings = []
    rows = []
    try:
        for r_no, row in enumerate(csv.reader(io.StringIO(raw), dialect), start=1):
            if r_no > settings.max_sheet_rows:
                warnings.append(f"Only the first {settings.max_sheet_rows} rows were indexed.")
                break
            rows.append((r_no, row[: settings.max_sheet_cols]))
    except csv.Error as exc:
        raise IngestionError(f"Could not parse the CSV file: {exc}") from exc
    lines = table_to_lines(rows)
    if not lines:
        raise IngestionError("The document contains no text.")
    return ExtractedDocument(_clean("\n".join(lines)), [], "csv", "page", warnings=warnings)


# ======================================================================== dispatcher

def extract(data: bytes, ext: str, settings=None, progress: Progress | None = None) -> ExtractedDocument:
    """Extract text + page map from file bytes. `settings` defaults to the global settings;
    `progress(stage, current, total)` is called during slow steps (OCR, many sheets/slides)."""
    if settings is None:
        from .config import settings as _s
        settings = _s
    ext = ext.lower()
    if ext == ".pdf":
        return _extract_pdf(data, settings, progress)
    if ext in IMAGE_EXTS:
        return _extract_image(data, ext, settings, progress)
    if ext == ".docx":
        return _extract_docx(data, settings, progress)
    if ext == ".pptx":
        return _extract_pptx(data, settings, progress)
    if ext == ".xlsx":
        return _extract_xlsx(data, settings, progress)
    if ext == ".xls":
        return _extract_xls(data, settings, progress)
    if ext == ".csv":
        return _extract_csv(data, settings)

    raw = _decode(data)
    if "\f" in raw:  # form feeds mark pages in some text exports
        text, pages = _assemble(raw.split("\f"))
    else:
        text, pages = _clean(raw), []
    if not text.strip():
        raise IngestionError("The document contains no text.")
    return ExtractedDocument(text, pages, "md" if ext == ".markdown" else ext.lstrip("."))
