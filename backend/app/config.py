"""Central configuration. Every value can be overridden by an environment variable
(prefix RAG_) or a .env file in the backend directory. Local settings only."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePath, PureWindowsPath

BACKEND_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (avoids an extra dependency). Existing env vars win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        if key.strip().startswith("RAG_"):
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(BACKEND_DIR / ".env")


WINDOWS_HOME = PureWindowsPath(r"D:\adaptive-rag")


def _windows_paths(home: PurePath) -> dict[str, str]:
    """Keep model files on the project drive, including libraries with separate cache settings."""
    cache = home / ".cache"
    hf = cache / "huggingface"
    return {key: str(value) for key, value in {
        "RAG_DATA_DIR": home / "backend" / "data",
        "XDG_CACHE_HOME": cache,
        "HF_HOME": hf,
        "HF_HUB_CACHE": hf / "hub",
        "HUGGINGFACE_HUB_CACHE": hf / "hub",
        "HF_XET_CACHE": hf / "xet",
        "HF_ASSETS_CACHE": hf / "assets",
        "SENTENCE_TRANSFORMERS_HOME": hf / "hub",
        "TORCH_HOME": cache / "torch",
    }.items()}


if os.name == "nt":
    # Set these before loading Chroma, Torch or sentence-transformers.
    # A test runner or a manual Python launch can still select a private data directory.
    default_paths = _windows_paths(WINDOWS_HOME)
    if os.environ.get("RAG_DATA_DIR"):
        default_paths.pop("RAG_DATA_DIR")
    os.environ.update(default_paths)


def _env(name: str, default, cast=str):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    if cast is bool:
        return raw.lower() in {"1", "true", "yes", "on"}
    return cast(raw)


@dataclass
class Settings:
    # Storage
    data_dir: Path = field(default_factory=lambda: Path(_env("RAG_DATA_DIR", str(BACKEND_DIR / "data"))))
    collection_name: str = field(default_factory=lambda: _env("RAG_COLLECTION", "chunks"))

    # Embeddings
    embedding_model: str = field(default_factory=lambda: _env("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    # If the sentence-transformers model cannot be loaded, fall back to a deterministic
    # hashing embedder instead of failing. The fallback is recorded as a different model id.
    allow_fallback_embedder: bool = field(default_factory=lambda: _env("RAG_ALLOW_FALLBACK_EMBEDDER", True, bool))

    # Chunking
    chunk_size: int = field(default_factory=lambda: _env("RAG_CHUNK_SIZE", 700, int))
    chunk_overlap: int = field(default_factory=lambda: _env("RAG_CHUNK_OVERLAP", 150, int))
    max_chunks_per_group: int = field(default_factory=lambda: _env("RAG_MAX_CHUNKS_PER_GROUP", 8, int))

    # Retrieval
    top_k: int = field(default_factory=lambda: _env("RAG_TOP_K", 5, int))
    neighbor_window: int = field(default_factory=lambda: _env("RAG_NEIGHBOR_WINDOW", 1, int))
    max_rounds: int = field(default_factory=lambda: _env("RAG_MAX_ROUNDS", 4, int))
    max_context_chars: int = field(default_factory=lambda: _env("RAG_MAX_CONTEXT_CHARS", 6000, int))
    max_hops: int = field(default_factory=lambda: _env("RAG_MAX_HOPS", 2, int))
    latency_budget_ms: int = field(default_factory=lambda: _env("RAG_LATENCY_BUDGET_MS", 4000, int))
    sufficiency_threshold: float = field(default_factory=lambda: _env("RAG_SUFFICIENCY_THRESHOLD", 0.6, float))
    direct_threshold: float = field(default_factory=lambda: _env("RAG_DIRECT_THRESHOLD", 0.85, float))
    rrf_k: int = field(default_factory=lambda: _env("RAG_RRF_K", 60, int))

    # Uploads
    max_upload_mb: int = field(default_factory=lambda: _env("RAG_MAX_UPLOAD_MB", 25, int))
    allowed_extensions: tuple = (
        ".pdf", ".txt", ".md", ".markdown", ".docx", ".pptx", ".xlsx", ".xls", ".csv",
        ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

    # OCR (images and scanned PDF pages). "auto" = OCR only pages/images that need it.
    # Engine "rapidocr" (pip only, works offline, no extra install) or "tesseract" (needs the
    # Tesseract program installed) or "none" to disable OCR.
    ocr_mode: str = field(default_factory=lambda: _env("RAG_OCR_MODE", "auto"))        # auto | always | off
    ocr_engine: str = field(default_factory=lambda: _env("RAG_OCR_ENGINE", "rapidocr"))  # rapidocr | tesseract
    ocr_dpi: int = field(default_factory=lambda: _env("RAG_OCR_DPI", 170, int))        # page render resolution
    ocr_max_side_px: int = field(default_factory=lambda: _env("RAG_OCR_MAX_SIDE_PX", 2200, int))
    ocr_min_page_chars: int = field(default_factory=lambda: _env("RAG_OCR_MIN_PAGE_CHARS", 40, int))
    ocr_max_pages: int = field(default_factory=lambda: _env("RAG_OCR_MAX_PAGES", 150, int))
    ocr_min_confidence: float = field(default_factory=lambda: _env("RAG_OCR_MIN_CONFIDENCE", 0.5, float))
    ocr_embedded_images: bool = field(default_factory=lambda: _env("RAG_OCR_EMBEDDED_IMAGES", False, bool))
    tesseract_lang: str = field(default_factory=lambda: _env("RAG_TESSERACT_LANG", "eng"))

    # Spreadsheets / tables (keeps indexing fast on small machines)
    max_sheet_rows: int = field(default_factory=lambda: _env("RAG_MAX_SHEET_ROWS", 5000, int))
    max_sheet_cols: int = field(default_factory=lambda: _env("RAG_MAX_SHEET_COLS", 40, int))

    # Retrieval quality
    reranker: str = field(default_factory=lambda: _env("RAG_RERANKER", "lexical"))  # lexical | cross-encoder | off
    reranker_model: str = field(default_factory=lambda: _env("RAG_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
    rerank_candidates: int = field(default_factory=lambda: _env("RAG_RERANK_CANDIDATES", 20, int))
    multi_query: bool = field(default_factory=lambda: _env("RAG_MULTI_QUERY", True, bool))
    mmr_lambda: float = field(default_factory=lambda: _env("RAG_MMR_LAMBDA", 0.75, float))
    per_doc_k: int = field(default_factory=lambda: _env("RAG_PER_DOC_K", 3, int))
    summary_max_sentences: int = field(default_factory=lambda: _env("RAG_SUMMARY_MAX_SENTENCES", 10, int))
    partial_answers: bool = field(default_factory=lambda: _env("RAG_PARTIAL_ANSWERS", True, bool))

    # Local LLM speed/safety knobs (Ollama)
    local_llm_num_ctx: int = field(default_factory=lambda: _env("RAG_LOCAL_LLM_NUM_CTX", 4096, int))
    local_llm_max_tokens: int = field(default_factory=lambda: _env("RAG_LOCAL_LLM_MAX_TOKENS", 450, int))
    local_llm_keep_alive: str = field(default_factory=lambda: _env("RAG_LOCAL_LLM_KEEP_ALIVE", "10m"))
    local_llm_timeout_s: float = field(default_factory=lambda: _env("RAG_LOCAL_LLM_TIMEOUT_S", 90.0, float))
    min_grounding: float = field(default_factory=lambda: _env("RAG_MIN_GROUNDING", 0.5, float))

    # Performance
    torch_threads: int = field(default_factory=lambda: _env("RAG_TORCH_THREADS", 0, int))  # 0 = auto
    embed_batch_size: int = field(default_factory=lambda: _env("RAG_EMBED_BATCH_SIZE", 16, int))

    # Optional local LLM (Ollama-compatible HTTP API). Disabled unless a model is named.
    local_llm_url: str = field(default_factory=lambda: _env("RAG_LOCAL_LLM_URL", "http://localhost:11434"))
    local_llm_model: str = field(default_factory=lambda: _env("RAG_LOCAL_LLM_MODEL", ""))

    ollama_fallback: bool = field(default_factory=lambda: _env("RAG_OLLAMA_FALLBACK", True, bool))

    # CORS (local development only by default)
    cors_origins: tuple = field(default_factory=lambda: tuple(
        o.strip() for o in _env("RAG_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()))

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "rag.sqlite3"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.uploads_dir, self.chroma_dir):
            d.mkdir(parents=True, exist_ok=True)

    def public_dict(self) -> dict:
        """Settings that are safe to show in the UI (no secrets)."""
        d = asdict(self)
        d = {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}
        d.pop("data_dir", None)
        d["local_llm_configured"] = bool(self.local_llm_model)
        return d


settings = Settings()
