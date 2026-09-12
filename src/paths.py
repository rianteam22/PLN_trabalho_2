from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"

RAW = DATA / "raw"
RAW_SEARCH = RAW / "search"
RAW_RECORDS = RAW / "records"
RAW_FULLTEXT = RAW / "fulltext"
RAW_MANIFEST = RAW / "_manifest"

STAGING = DATA / "staging"

PROCESSED = DATA / "processed"
PROCESSED_REJECTED = PROCESSED / "_rejected"
PROCESSED_DEDUP = PROCESSED / "_dedup"
PROCESSED_PII = PROCESSED / "_pii"

CURATED = DATA / "curated"
CURATED_PRETRAIN = CURATED / "pretrain"
CURATED_SFT = CURATED / "sft"
CURATED_RAG = CURATED / "rag"
CURATED_BENCHMARKS = CURATED / "benchmarks"

DOCS = ROOT / "docs"

CHECKPOINT_DB = RAW_MANIFEST / "checkpoint.sqlite"

ALL_DIRS = [
    RAW_SEARCH, RAW_RECORDS, RAW_FULLTEXT, RAW_MANIFEST,
    STAGING,
    PROCESSED, PROCESSED_REJECTED, PROCESSED_DEDUP, PROCESSED_PII,
    CURATED_PRETRAIN, CURATED_SFT, CURATED_RAG, CURATED_BENCHMARKS,
]


def ensure_dirs() -> None:
    """Cria a árvore de camadas, se ainda não existir."""
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)
