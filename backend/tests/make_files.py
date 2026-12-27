"""Builds small sample files in every supported format, in memory, so tests need no binary fixtures.
Optional libraries are imported lazily; tests skip a format when its library is missing."""
from __future__ import annotations

import datetime as dt
import glob
import io

LINES = [
    "The Helios Project began in March 2021.",
    "Total budget was 4.5 million euros.",
    "Dr. Amara Okafor leads the team in Tromso.",
]


def _font(size: int = 30):
    from PIL import ImageFont
    candidates = glob.glob("/usr/share/fonts/**/DejaVuSans.ttf", recursive=True) + [
        "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf"]
    for c in candidates:
        try:
            return ImageFont.truetype(c, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def text_image(lines=LINES, size=(1100, 120 + 70 * len(LINES))):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    f = _font()
    for i, ln in enumerate(lines):
        d.text((40, 40 + i * 70), ln, fill="black", font=f)
    return img


def png_bytes(lines=LINES) -> bytes:
    b = io.BytesIO()
    text_image(lines).save(b, "PNG")
    return b.getvalue()


def scan_page(lines, font_px: int = 26):
    """A letter-size page (150 dpi) with realistic text size."""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (1275, 1650), "white")
    d, f, y = ImageDraw.Draw(img), _font(font_px), 120
    for ln in lines:
        d.text((110, y), ln, fill="black", font=f)
        y += int(font_px * 1.6)
    return img


def scanned_pdf_bytes(pages=(LINES,), font_px: int = 26) -> bytes:
    """A PDF that contains only page images (no text layer), like a scanner produces. PIL stores RGB pages
    as JPEG, which is also what most real scanners do, so JPEG artefacts are part of the test."""
    imgs = [scan_page(p, font_px) for p in pages]
    b = io.BytesIO()
    imgs[0].save(b, "PDF", save_all=True, append_images=imgs[1:], resolution=150)
    return b.getvalue()


def docx_bytes(with_page_break: bool = True) -> bytes:
    import docx
    from docx.enum.text import WD_BREAK
    d = docx.Document()
    d.add_heading("Quarterly Operations Report", 1)
    d.add_paragraph("The operations team reduced downtime by 30 percent in Q3.")
    d.add_heading("Staffing", 2)
    d.add_paragraph("Hiring was paused in July.")
    t = d.add_table(rows=3, cols=3)
    for r, row in enumerate([("Team", "Headcount", "Budget"), ("Alpha", "12", "400000"), ("Beta", "7", "250000")]):
        for c, v in enumerate(row):
            t.cell(r, c).text = v
    if with_page_break:
        d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    d.add_heading("Risks", 2)
    d.add_paragraph("Supplier delays remain the largest risk to the schedule.")
    b = io.BytesIO()
    d.save(b)
    return b.getvalue()


def pptx_bytes() -> bytes:
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import XL_CHART_TYPE
    from pptx.util import Inches
    prs = Presentation()
    s1 = prs.slides.add_slide(prs.slide_layouts[1])
    s1.shapes.title.text = "Launch Plan"
    s1.placeholders[1].text = "The product launches in September.\nMarketing starts in July."
    s1.notes_slide.notes_text_frame.text = "Remember to confirm the venue."
    s2 = prs.slides.add_slide(prs.slide_layouts[5])
    s2.shapes.title.text = "Sales Forecast"
    cd = CategoryChartData()
    cd.categories = ["Q1", "Q2"]
    cd.add_series("Revenue", (120, 150))
    s2.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(1), Inches(2), Inches(6), Inches(4), cd)
    b = io.BytesIO()
    prs.save(b)
    return b.getvalue()


SHEET_ROWS = [("Project", "Budget", "Lead"), ("Helios", 4500000, "Okafor"), ("Coral Watch", 1200000, "Silva")]


def xlsx_bytes() -> bytes:
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Projects"
    for r in SHEET_ROWS:
        ws.append(r)
    ws2 = wb.create_sheet("Dates")
    ws2.append(("Milestone", "Date"))
    ws2.append(("Kickoff", dt.date(2021, 3, 1)))
    b = io.BytesIO()
    wb.save(b)
    return b.getvalue()


def xls_bytes() -> bytes:
    import xlwt
    wb = xlwt.Workbook()
    ws = wb.add_sheet("Projects")
    for r, row in enumerate(SHEET_ROWS):
        for c, v in enumerate(row):
            ws.write(r, c, v)
    b = io.BytesIO()
    wb.save(b)
    return b.getvalue()


def csv_bytes() -> bytes:
    return ("Project;Budget;Lead\nHelios;4500000;Okafor\nCoral Watch;1200000;Silva\n").encode("utf-8")
