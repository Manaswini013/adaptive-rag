"""Lightweight, evidence-grounded entity graph.

Entities: capitalised phrases, acronyms and identifiers (rule-based, no LLM).
Edges: two entities mentioned in the same sentence. The edge keeps the chunk id, the
sentence and the connecting words as its label. Every edge therefore points to the
exact text that supports it; nothing is inferred or generated."""
from __future__ import annotations

import re
import threading
from collections import defaultdict

import networkx as nx

from .text_utils import split_sentences_with_offsets, STOPWORDS, QUESTION_WORDS, tokenize, looks_like_injection

_CAP_WORD = r"(?:[A-Z][a-zA-Z0-9'’]*[a-zA-Z0-9]|[A-Z])"
_ENTITY_RE = re.compile(
    rf"\b{_CAP_WORD}(?:(?:\s+(?:of|for|de)\s+|[ -]){_CAP_WORD})*\b"
    r"|\b[A-Za-z]+-\d[A-Za-z0-9-]*\b"
)
_STARTERS = {"the", "a", "an", "this", "these", "that", "those", "in", "on", "at", "for", "it", "its", "our",
             "we", "after", "before", "during", "however", "although", "because", "when", "while", "each",
             "both", "all", "figure", "table", "section", "chapter", "page", "dr", "mr", "ms", "mrs", "prof",
             "if", "as", "to", "from", "with", "by", "then", "also", "since", "unlike", "like", "there", "here"}
_TITLE = re.compile(r"^(?:Dr|Mr|Ms|Mrs|Prof|Professor)\.?\s+")
_VERBISH = re.compile(r"\b(\w+(?:ed|es|s)|is|was|are|were|leads?|led|built|made|founded|funds?|uses?|"
                      r"developed|manages?|located|supervis\w*|works?|reports?|owns?|created|designed|"
                      r"heads?|joined|acquired|partnered|part)\b", re.I)


def normalize_entity(surface: str) -> str:
    s = _TITLE.sub("", surface.strip())
    s = re.sub(r"^(?:the|a|an)\s+", "", s, flags=re.I)
    s = re.sub(r"['’]s$", "", s)
    return re.sub(r"\s+", " ", s).lower().strip()


def extract_entities(sentence: str) -> list[tuple[str, str]]:
    """Return (normalized, surface) pairs in order of appearance."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for m in _ENTITY_RE.finditer(sentence):
        surface = m.group(0).strip()
        words = surface.split()
        # strip leading sentence-starter words ("The Helios Project" -> "Helios Project")
        while words and words[0].lower().strip(".") in _STARTERS:
            words = words[1:]
        if not words:
            continue
        surface = " ".join(words)
        norm = normalize_entity(surface)
        if len(norm) < 3 or norm in STOPWORDS or norm in QUESTION_WORDS or norm in _STARTERS:
            continue
        if len(words) == 1 and m.start() == 0 and not (surface.isupper() or any(c.isdigit() for c in surface)):
            # single capitalised word at sentence start is usually just a capitalised common word
            if surface.lower() in STOPWORDS or len(surface) < 4:
                continue
        if norm not in seen:
            seen.add(norm)
            out.append((norm, surface))
    return out


def extract_graph_records(chunk: dict) -> tuple[list[tuple], list[tuple]]:
    """Mentions and sentence-level relations for one chunk."""
    mentions: dict[str, str] = {}
    relations: list[tuple] = []
    text = chunk["text"]
    for s, e in split_sentences_with_offsets(text):
        sent = text[s:e]
        if looks_like_injection(sent):
            continue
        ents = extract_entities(sent)
        for norm, surf in ents:
            mentions.setdefault(norm, surf)
        ents = ents[:6]
        for i in range(len(ents)):
            for j in range(i + 1, len(ents)):
                a_surf, b_surf = ents[i][1], ents[j][1]
                ia, ib = sent.find(a_surf), sent.find(b_surf)
                between = sent[ia + len(a_surf):ib].strip(" ,;:") if 0 <= ia < ib else ""
                label = " ".join(between.split()[:8]) if between and _VERBISH.search(between) else "co-mentioned with"
                relations.append((chunk["document_id"], chunk["id"], ents[i][0], ents[j][0], label, sent[:400]))
    mention_rows = [(chunk["id"], chunk["document_id"], n, s) for n, s in mentions.items()]
    return mention_rows, relations


class EntityGraph:
    def __init__(self, db):
        self.db = db
        self._lock = threading.Lock()
        self._version = None
        self.g = nx.MultiGraph()
        self._mentions: dict[str, set[str]] = defaultdict(set)
        self._names: dict[str, list[tuple[tuple[str, ...], str]]] = {}

    def index_chunks(self, chunks: list[dict]) -> None:
        mention_rows, rel_rows = [], []
        for c in chunks:
            m, r = extract_graph_records(c)
            mention_rows += m
            rel_rows += r
        ids = [c["id"] for c in chunks]
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            marks = ",".join("?" * len(part))
            self.db.execute(f"DELETE FROM entity_mentions WHERE chunk_id IN ({marks})", part)
            self.db.execute(f"DELETE FROM relations WHERE chunk_id IN ({marks})", part)
        self.db.executemany("INSERT OR IGNORE INTO entity_mentions(chunk_id,document_id,entity,surface) VALUES(?,?,?,?)", mention_rows)
        self.db.executemany("INSERT INTO relations(document_id,chunk_id,src,dst,relation,sentence) VALUES(?,?,?,?,?,?)", rel_rows)

    def ensure(self, version: str) -> None:
        with self._lock:
            if version == self._version:
                return
            g = nx.MultiGraph()
            mentions: dict[str, set[str]] = defaultdict(set)
            for r in self.db.query("SELECT m.entity, m.chunk_id FROM entity_mentions m JOIN chunks c ON c.id=m.chunk_id "
                                   "WHERE c.index_status='indexed'"):
                mentions[r["entity"]].add(r["chunk_id"])
                g.add_node(r["entity"])
            for r in self.db.query("SELECT r.* FROM relations r JOIN chunks c ON c.id=r.chunk_id WHERE c.index_status='indexed'"):
                g.add_edge(r["src"], r["dst"], relation=r["relation"], chunk_id=r["chunk_id"], sentence=r["sentence"])
            self.g, self._mentions, self._version = g, mentions, version
            # longest names first so "helios project" matches before "helios"
            by_first = defaultdict(list)
            for name in sorted(mentions, key=lambda n: (-len(n), n)):
                tokens = tuple(tokenize(name))
                if tokens:
                    by_first[tokens[0]].append((tokens, name))
            self._names = dict(by_first)

    def stats(self) -> dict:
        return {"entities": self.g.number_of_nodes(), "relations": self.g.number_of_edges()}

    def entities_in_text(self, text: str) -> list[str]:
        """Known entities mentioned in free text (case-insensitive, word-bounded)."""
        tokens = tuple(tokenize(text))
        found: list[str] = []
        end = 0
        for i, word in enumerate(tokens):
            if i < end:
                continue
            for seq, name in self._names.get(word, ()):
                if tokens[i:i+len(seq)] == seq:
                    if name not in found:
                        found.append(name)
                    end = i + len(seq)
                    break
        for norm, _ in extract_entities(text):
            if norm in self._mentions and norm not in found:
                found.append(norm)
        return found

    def chunk_entities(self, chunk_id: str) -> list[str]:
        return [r["entity"] for r in self.db.query("SELECT entity FROM entity_mentions WHERE chunk_id=?", (chunk_id,))]

    def mention_chunks(self, entity: str) -> set[str]:
        return set(self._mentions.get(entity, set()))

    def neighbors(self, entity: str) -> list[dict]:
        if entity not in self.g:
            return []
        out = []
        for _, other, data in self.g.edges(entity, data=True):
            out.append({"from": entity, "to": other, **data})
        return out

    def related_groups(self, min_shared: int = 2) -> dict[str, list[str]]:
        """Groups that share >= min_shared distinctive entities (mentioned in <= 5 groups)."""
        rows = self.db.query("SELECT DISTINCT m.entity, c.group_id FROM entity_mentions m JOIN chunks c ON c.id=m.chunk_id")
        groups_by_entity: dict[str, set[str]] = defaultdict(set)
        for r in rows:
            groups_by_entity[r["entity"]].add(r["group_id"])
        shared: dict[tuple[str, str], int] = defaultdict(int)
        for ent, gs in groups_by_entity.items():
            if 2 <= len(gs) <= 5:
                gl = sorted(gs)
                for i in range(len(gl)):
                    for j in range(i + 1, len(gl)):
                        shared[(gl[i], gl[j])] += 1
        related: dict[str, list[str]] = defaultdict(list)
        for (a, b), n in shared.items():
            if n >= min_shared:
                related[a].append(b)
                related[b].append(a)
        return related
