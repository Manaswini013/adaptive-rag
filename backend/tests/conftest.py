"""Shared fixtures. Tests always use the deterministic fallback embedder and an
isolated temporary data directory, so they run offline and never touch app data."""
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from app.config import Settings  # noqa: E402
from app.embeddings import FALLBACK_MODEL_ID, reset_embedder  # noqa: E402

CORPUS = BACKEND / "eval" / "corpus"


def make_settings(path: Path) -> Settings:
    s = Settings()
    s.data_dir = path
    s.embedding_model = FALLBACK_MODEL_ID
    s.local_llm_model = ""
    return s


@pytest.fixture(scope="session", autouse=True)
def corpus():
    if not (CORPUS / "helios_project_report.pdf").exists():
        from eval import build_corpus
        build_corpus.main()
    return CORPUS


@pytest.fixture()
def fresh_engine(tmp_path, monkeypatch):
    from app.engine import RAGEngine
    reset_embedder()
    e = RAGEngine(make_settings(tmp_path / "data"))
    yield e
    e.close()


@pytest.fixture(scope="module")
def loaded_engine(tmp_path_factory):
    from app.engine import RAGEngine
    reset_embedder()
    e = RAGEngine(make_settings(tmp_path_factory.mktemp("loaded")))
    for f in sorted(CORPUS.iterdir()):
        e.add_document(f.name, f.read_bytes())
    yield e
    e.close()
