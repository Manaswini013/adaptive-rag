"""Structure-aware chunking with overlap, exact offsets, page ranges and logical groups.

Algorithm (see docs/ALGORITHMS.md):
1. Detect section headings line by line (numbered, markdown, ALL CAPS or short title lines).
2. Split each section body into sentence units with exact character offsets. Sentences
   longer than the chunk size are split on word boundaries.
3. Pack units greedily into chunks of <= chunk_size characters. The next chunk re-uses
   trailing whole sentences up to `overlap` characters. Chunks never cross a heading but
   may cross page boundaries (page_start/page_end record the range).
4. Group chunks: one group per section; long sections are split into parts at paragraph
   breaks. For documents without headings, consecutive chunks are grouped only while the
   text between them continues the same paragraph.
Chunk text is always full_text[char_start:char_end], so overlap can be removed exactly
and every sentence can be traced back to the chunk(s) containing it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .ingestion import ExtractedDocument
from .text_utils import split_sentences_with_offsets, is_heading

@dataclass
class Section:
    heading: str | None
    start: int          # offset of heading line (or section start)
    body_start: int
    end: int


@dataclass
class Unit:
    start: int
    end: int
    paragraph: int
    is_heading: bool = False


@dataclass
class ChunkDraft:
    position: int
    char_start: int
    char_end: int
    section: str | None
    section_index: int
    units: list[Unit] = field(default_factory=list)
    new_unit_index: int = 0  # index of first unit not shared with the previous chunk


def detect_sections(text: str) -> list[Section]:
    sections: list[Section] = []
    offset, prev, prev_head = 0, None, False
    lines = text.split("\n")
    heads: list[tuple[int, int, str]] = []
    for line in lines:
        prev_head = is_heading(line, prev, prev_head)
        if prev_head:
            heads.append((offset, offset + len(line), line.strip().lstrip("#").strip()))
        prev = line
        offset += len(line) + 1
    if not heads:
        return [Section(None, 0, 0, len(text))]
    if heads[0][0] > 0 and text[: heads[0][0]].strip():
        sections.append(Section(None, 0, 0, heads[0][0]))
    pending_start = None  # a heading with no body is merged into the following section
    for i, (s, e, title) in enumerate(heads):
        end = heads[i + 1][0] if i + 1 < len(heads) else len(text)
        if not text[e:end].strip() and i + 1 < len(heads):
            pending_start = s if pending_start is None else pending_start
            continue
        start = pending_start if pending_start is not None else s
        sections.append(Section(title, start, e, end))
        pending_start = None
    return sections


def _paragraph_ids(text: str) -> list[int]:
    """Paragraph boundaries are blank lines. Returns sorted paragraph start offsets."""
    starts = [0] + [m.end() for m in re.finditer(r"\n\s*\n", text)]
    return starts


def _paragraph_of(offset: int, starts: list[int]) -> int:
    lo, hi = 0, len(starts) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if starts[mid] <= offset:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _units_for_section(text: str, sec: Section, chunk_size: int, para_starts: list[int]) -> list[Unit]:
    units: list[Unit] = []
    if sec.heading is not None:
        units.append(Unit(sec.start, sec.body_start, _paragraph_of(sec.start, para_starts), True))
    body = text[sec.body_start:sec.end]
    for s, e in split_sentences_with_offsets(body):
        s, e = s + sec.body_start, e + sec.body_start
        if e - s <= chunk_size:
            units.append(Unit(s, e, _paragraph_of(s, para_starts)))
            continue
        # very long sentence: split on whitespace into chunk-sized pieces
        piece_start = s
        while piece_start < e:
            cut = min(piece_start + chunk_size, e)
            if cut < e:
                space = text.rfind(" ", piece_start + chunk_size // 2, cut)
                cut = space if space > piece_start else cut
            units.append(Unit(piece_start, cut, _paragraph_of(piece_start, para_starts)))
            piece_start = cut
            while piece_start < e and text[piece_start].isspace():
                piece_start += 1
    return units


def chunk_document(doc: ExtractedDocument, chunk_size: int, overlap: int) -> list[ChunkDraft]:
    text = doc.text
    para_starts = _paragraph_ids(text)
    drafts: list[ChunkDraft] = []
    for si, sec in enumerate(detect_sections(text)):
        units = _units_for_section(text, sec, chunk_size, para_starts)
        i = 0
        prev_tail: list[Unit] = []
        while i < len(units):
            current = list(prev_tail)
            new_index = len(current)
            # always take at least one new unit so the loop makes progress
            current.append(units[i])
            i += 1
            while i < len(units) and units[i].end - current[0].start <= chunk_size:
                current.append(units[i])
                i += 1
            drafts.append(ChunkDraft(len(drafts), current[0].start, current[-1].end,
                                     sec.heading, si, current, new_index))
            # overlap: trailing whole sentences (never the heading) up to `overlap` chars
            tail: list[Unit] = []
            if i < len(units) and overlap > 0:
                for u in reversed(current[new_index:]):
                    if u.is_heading or (current[-1].end - u.start) > overlap:
                        break
                    tail.insert(0, u)
                if len(tail) == len(current):  # never carry the whole chunk forward
                    tail = tail[1:]
            prev_tail = tail
    return drafts


def build_groups(drafts: list[ChunkDraft], text: str, max_per_group: int, headed: bool) -> list[dict]:
    """Return groups as dicts with label, kind and member positions (ordered)."""
    groups: list[dict] = []

    def continues(a: ChunkDraft, b: ChunkDraft) -> bool:
        """True if chunk b continues the paragraph that chunk a ends in."""
        if a.section_index != b.section_index:
            return False
        first_new = b.units[min(b.new_unit_index, len(b.units) - 1)]
        return a.units[-1].paragraph == first_new.paragraph

    by_section: dict[int, list[ChunkDraft]] = {}
    for d in drafts:
        by_section.setdefault(d.section_index, []).append(d)

    for si, members in by_section.items():
        label = members[0].section
        if headed and label is not None:
            runs = [members]
            kind = "section"
        else:
            # no heading: group only chunks that continue the same paragraph
            runs, cur = [], [members[0]]
            for a, b in zip(members, members[1:]):
                if continues(a, b):
                    cur.append(b)
                else:
                    runs.append(cur)
                    cur = [b]
            runs.append(cur)
            kind = "paragraph-run" if label is None else "section"
        for run in runs:
            if len(run) <= max_per_group:
                parts = [run]
            else:
                # split long sections, preferring paragraph boundaries
                parts, cur = [], []
                for a, b in zip(run, run[1:] + [None]):
                    cur.append(a)
                    at_break = b is None or not continues(a, b)
                    if len(cur) >= max_per_group or (at_break and len(cur) >= max_per_group // 2):
                        parts.append(cur)
                        cur = []
                if cur:
                    parts.append(cur)
            for pi, part in enumerate(parts):
                base = label or (f"Passage starting: {text[part[0].char_start:part[0].char_start + 40].strip()}…")
                groups.append({
                    "label": base if len(parts) == 1 else f"{base} (part {pi + 1})",
                    "kind": kind if len(parts) == 1 else f"{kind}-part",
                    "positions": [d.position for d in part],
                })
    return groups


def build_chunk_records(doc_id: str, filename: str, doc: ExtractedDocument, chunk_size: int,
                        overlap: int, max_per_group: int, embedding_model: str) -> tuple[list[dict], list[dict]]:
    if chunk_size < 1 or overlap < 0 or max_per_group < 1:
        raise ValueError("Use a positive chunk size and group limit and non-negative overlap")
    if overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    drafts = chunk_document(doc, chunk_size, overlap)
    headed = any(d.section is not None for d in drafts)
    groups = build_groups(drafts, doc.text, max_per_group, headed)
    pos_to_group: dict[int, str] = {}
    group_rows = []
    for gi, g in enumerate(groups):
        gid = f"{doc_id}:g{gi:03d}"
        for p in g["positions"]:
            pos_to_group[p] = gid
        group_rows.append({"id": gid, "document_id": doc_id, "label": g["label"], "kind": g["kind"],
                           "first_position": g["positions"][0], "last_position": g["positions"][-1],
                           "chunk_count": len(g["positions"])})
    chunk_rows = []
    for d in drafts:
        cid = f"{doc_id}:{d.position:05d}"
        chunk_rows.append({
            "id": cid, "document_id": doc_id, "filename": filename, "position": d.position,
            "text": doc.text[d.char_start:d.char_end],
            "page_start": doc.page_at(d.char_start) if doc.pages else None,
            "page_end": doc.page_at(max(d.char_start, d.char_end - 1)) if doc.pages else None,
            "section": d.section, "char_start": d.char_start, "char_end": d.char_end,
            "group_id": pos_to_group[d.position],
            "prev_id": f"{doc_id}:{d.position - 1:05d}" if d.position > 0 else None,
            "next_id": f"{doc_id}:{d.position + 1:05d}" if d.position + 1 < len(drafts) else None,
            "embedding_model": embedding_model, "index_status": "pending",
        })
    return chunk_rows, group_rows
