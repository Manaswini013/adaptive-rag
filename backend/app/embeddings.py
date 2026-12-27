"""Local embeddings. Default: sentence-transformers/all-MiniLM-L6-v2 (384-d, no API key).

If the model cannot be loaded (package missing or no internet for the first download)
and RAG_ALLOW_FALLBACK_EMBEDDER=true, a deterministic hashing embedder is used instead.
It is recorded under a *different* model id so its vectors are never mixed with
MiniLM vectors. It is much weaker semantically; results produced with it are labelled."""
from __future__ import annotations

import hashlib
import logging
import math
import re
import threading

from .text_utils import stem, STOPWORDS

# Keep persisted v1 vectors compatible even as lexical retrieval gains Unicode support.
_HASH_TOKENS = re.compile(r"[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*")

log = logging.getLogger(__name__)

FALLBACK_MODEL_ID = "fallback/hashing-ngram-384-v1"


class HashingEmbedder:
    """Feature hashing of word unigrams, bigrams and character trigrams, L2-normalised."""
    model_id = FALLBACK_MODEL_ID
    dim = 384

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        words = [stem(t) for t in _HASH_TOKENS.findall(text.lower()) if t not in STOPWORDS]
        feats = [("w", w, 1.0) for w in words]
        feats += [("b", f"{a}_{b}", 0.7) for a, b in zip(words, words[1:])]
        for w in words:
            padded = f"#{w}#"
            feats += [("c", padded[i:i + 3], 0.3) for i in range(len(padded) - 2)]
        for kind, f, weight in feats:
            h = int.from_bytes(hashlib.md5(f"{kind}:{f}".encode()).digest()[:8], "little")
            v[h % self.dim] += weight if (h >> 63) & 1 else -weight
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


class SentenceTransformerEmbedder:
    def __init__(self, name: str):
        from sentence_transformers import SentenceTransformer  # heavy import, done lazily
        self._model = SentenceTransformer(name)
        self.model_id = name
        get_dim = getattr(self._model, "get_embedding_dimension", None)
        self.dim = get_dim() if get_dim else self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vecs]


_lock = threading.Lock()
_instance = None
_requested = None
_load_error: str | None = None


def get_embedder(model_name: str, allow_fallback: bool):
    global _instance, _load_error, _requested
    with _lock:
        if _instance is not None and _requested == (model_name, allow_fallback):
            return _instance
        _instance, _load_error = None, None
        _requested = (model_name, allow_fallback)
        if model_name == FALLBACK_MODEL_ID:
            _instance = HashingEmbedder()
            return _instance
        try:
            _instance = SentenceTransformerEmbedder(model_name)
            log.info("Loaded embedding model %s", model_name)
        except Exception as exc:  # ImportError, OSError (no network), etc.
            _load_error = f"{type(exc).__name__}: {exc}"[:300]
            if not allow_fallback:
                raise RuntimeError(f"Could not load embedding model {model_name}: {_load_error}") from exc
            log.warning("Embedding model %s unavailable (%s); using %s", model_name, _load_error, FALLBACK_MODEL_ID)
            _instance = HashingEmbedder()
        return _instance


def embedder_status() -> dict:
    return {"model_id": _instance.model_id if _instance else None,
            "is_fallback": isinstance(_instance, HashingEmbedder), "load_error": _load_error}


def reset_embedder() -> None:
    """Used by tests."""
    global _instance, _load_error, _requested
    with _lock:
        _instance, _load_error = None, None
