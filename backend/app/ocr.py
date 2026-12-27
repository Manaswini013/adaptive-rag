"""OCR for images and scanned PDF pages.

Engines
  * rapidocr  (default)  pip-only (rapidocr-onnxruntime). Models ship inside the wheel, so it works
                         offline and needs no separate program. CPU only, ~1-3 s per page.
  * tesseract (optional) needs the Tesseract program installed (and `pip install pytesseract`).

The engine is created lazily on first use, so startup stays fast and users who never upload a scanned
file never pay for it. Output is plain text with paragraph breaks restored from the page layout
(reading order, two-column pages, line wraps), because sentence splitting and chunking work much better
on paragraphs than on one-line-per-box OCR output.
"""
from __future__ import annotations

import logging
import os
import statistics
import threading
from dataclasses import dataclass

log = logging.getLogger(__name__)


class OcrUnavailable(RuntimeError):
    """No OCR engine could be loaded. The message tells the user how to fix it."""


@dataclass
class OcrResult:
    text: str
    confidence: float | None   # mean recognition confidence 0..1 (None if the engine does not report it)
    lines: int


@dataclass
class _Box:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    score: float

    @property
    def h(self) -> float:
        return max(1.0, self.y1 - self.y0)

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2


# ------------------------------------------------------------------ layout
def _split_columns(boxes: list[_Box], page_w: float) -> list[list[_Box]]:
    """Detect a two-column page: a vertical gutter near the middle that no box crosses."""
    if len(boxes) < 8 or page_w <= 0:
        return [boxes]
    lo, hi = page_w * 0.35, page_w * 0.65
    step = max(1.0, page_w / 200)
    x = lo
    best = None
    while x <= hi:
        if not any(b.x0 < x < b.x1 for b in boxes):
            best = x
            break
        x += step
    if best is None:
        return [boxes]
    left = [b for b in boxes if (b.x0 + b.x1) / 2 < best]
    right = [b for b in boxes if (b.x0 + b.x1) / 2 >= best]
    if min(len(left), len(right)) < max(4, len(boxes) * 0.25):
        return [boxes]
    return [left, right]


def _boxes_to_text(boxes: list[_Box]) -> str:
    if not boxes:
        return ""
    med_h = statistics.median(b.h for b in boxes)
    boxes = sorted(boxes, key=lambda b: (b.yc, b.x0))
    lines: list[list[_Box]] = []
    for b in boxes:
        if lines and abs(b.yc - statistics.mean(x.yc for x in lines[-1])) < 0.55 * med_h:
            lines[-1].append(b)
        else:
            lines.append([b])
    out: list[str] = []
    prev_bottom = None
    for ln in lines:
        ln.sort(key=lambda b: b.x0)
        text = " ".join(b.text.strip() for b in ln if b.text.strip())
        if not text:
            continue
        top = min(b.y0 for b in ln)
        if prev_bottom is not None and top - prev_bottom > 0.9 * med_h:
            out.append("")           # clear vertical gap = new paragraph
        out.append(text)
        prev_bottom = max(b.y1 for b in ln)
    return "\n".join(out)


def assemble_text(boxes: list[_Box], page_w: float) -> str:
    return "\n\n".join(t for t in (_boxes_to_text(c) for c in _split_columns(boxes, page_w)) if t)


# ------------------------------------------------------------------ engines
def _binarize(img):
    """Adaptive threshold. Removes JPEG ringing, shadows and coloured backgrounds. Without it the bundled
    recogniser frequently drops the spaces between words on JPEG-compressed scans (measured: correct spacing
    on 17/36 test lines without it, 36/36 with it). Needs OpenCV, which rapidocr already depends on."""
    try:
        import cv2
        import numpy as np
        from PIL import Image
    except Exception:
        return img
    gray = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    block = max(25, (min(gray.shape) // 40) | 1)
    out = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 15)
    return Image.fromarray(out).convert("RGB")


def _prepare(image, max_side: int, binarize: bool = False):
    """RGB, bounded size. Large phone photos / 600-dpi scans are scaled down: OCR time grows with pixels
    and accuracy does not improve past ~200 dpi."""
    from PIL import Image, ImageOps
    img = image.convert("RGB") if image.mode not in ("RGB", "L") else image
    w, h = img.size
    scale = 1.0
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    elif max(w, h) < 700:                      # tiny screenshots: upscale a little for the detector
        scale = 2.0
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    if img.mode == "L":
        img = ImageOps.autocontrast(img)
    return _binarize(img) if binarize else img


def _better(a: "OcrResult", b: "OcrResult") -> "OcrResult":
    """Pick the more trustworthy of two OCR passes over the same page."""
    if not a.text.strip():
        return b
    if not b.text.strip():
        return a
    if len(b.text) < 0.6 * len(a.text):
        return a
    if len(a.text) < 0.6 * len(b.text):
        return b
    return a if (a.confidence or 0) >= (b.confidence or 0) else b


class RapidOcrEngine:
    name = "rapidocr"

    def __init__(self, settings):
        try:
            from rapidocr_onnxruntime import RapidOCR
        except Exception as exc:  # ImportError or a broken onnxruntime/opencv install
            raise OcrUnavailable(
                "OCR needs the 'rapidocr-onnxruntime' package. Run: pip install rapidocr-onnxruntime "
                f"({type(exc).__name__})") from exc
        self._ocr = RapidOCR()
        self._lock = threading.Lock()
        self._max_side = settings.ocr_max_side_px

    def _pass(self, img) -> OcrResult:
        import numpy as np
        with self._lock:
            result, _ = self._ocr(np.array(img.convert("RGB"))[:, :, ::-1])
        boxes, scores = [], []
        for box, text, score in (result or []):
            xs, ys = [p[0] for p in box], [p[1] for p in box]
            boxes.append(_Box(min(xs), min(ys), max(xs), max(ys), text, float(score)))
            scores.append(float(score))
        return OcrResult(assemble_text(boxes, img.size[0]),
                         round(sum(scores) / len(scores), 3) if scores else None, len(boxes))

    def run(self, image) -> OcrResult:
        # Pass 1: cleaned (binarized) page. Pass 2 (rare): the untouched page, only if pass 1 looks weak.
        first = self._pass(_prepare(image, self._max_side, binarize=True))
        if first.text.strip() and (first.confidence or 0) >= 0.75:
            return first
        return _better(first, self._pass(_prepare(image, self._max_side, binarize=False)))


class TesseractEngine:
    name = "tesseract"

    def __init__(self, settings):
        try:
            import pytesseract
        except Exception as exc:
            raise OcrUnavailable("Tesseract OCR needs: pip install pytesseract, plus the Tesseract program "
                                 "(https://github.com/UB-Mannheim/tesseract/wiki).") from exc
        cmd = os.environ.get("RAG_TESSERACT_CMD")
        if cmd:
            pytesseract.pytesseract.tesseract_cmd = cmd
        try:
            pytesseract.get_tesseract_version()
        except Exception as exc:
            raise OcrUnavailable("The Tesseract program was not found. Install it or set RAG_TESSERACT_CMD to "
                                 "its full path, or use RAG_OCR_ENGINE=rapidocr.") from exc
        self._t = pytesseract
        self._lang = settings.tesseract_lang
        self._max_side = settings.ocr_max_side_px

    def run(self, image) -> OcrResult:
        img = _prepare(image, self._max_side, binarize=True)
        d = self._t.image_to_data(img, lang=self._lang, output_type=self._t.Output.DICT)
        words: dict[tuple, list[_Box]] = {}
        scores = []
        for i, txt in enumerate(d["text"]):
            if not txt.strip() or float(d["conf"][i]) < 0:
                continue
            key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
            x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
            words.setdefault(key, []).append(_Box(x, y, x + w, y + h, txt, float(d["conf"][i]) / 100))
            scores.append(float(d["conf"][i]) / 100)
        boxes = []
        for ws in words.values():       # one box per line keeps Tesseract's own line grouping
            ws.sort(key=lambda b: b.x0)
            boxes.append(_Box(min(b.x0 for b in ws), min(b.y0 for b in ws), max(b.x1 for b in ws),
                              max(b.y1 for b in ws), " ".join(b.text for b in ws), 1.0))
        return OcrResult(assemble_text(boxes, img.size[0]),
                         round(sum(scores) / len(scores), 3) if scores else None, len(boxes))


_lock = threading.Lock()
_engine = None
_error: str | None = None


def get_ocr_engine(settings):
    """Return a ready engine or raise OcrUnavailable. The engine is cached for the process."""
    global _engine, _error
    with _lock:
        if _engine is not None:
            return _engine
        name = (settings.ocr_engine or "rapidocr").lower()
        try:
            _engine = TesseractEngine(settings) if name == "tesseract" else RapidOcrEngine(settings)
            _error = None
            log.info("OCR engine ready: %s", _engine.name)
            return _engine
        except OcrUnavailable as exc:
            _error = str(exc)
            raise


def ocr_status(settings=None) -> dict:
    return {"engine": _engine.name if _engine else None, "loaded": _engine is not None, "error": _error}


def reset_ocr() -> None:
    """Used by tests."""
    global _engine, _error
    with _lock:
        _engine, _error = None, None


def ocr_image(image, settings) -> OcrResult:
    return get_ocr_engine(settings).run(image)
