"""Filesystem paths shared by all scripts. Parameters live in each script, not here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"  # original parquet shards from Hugging Face
VECTORS_PATH = DATA_DIR / "vectors.npy"  # (1M, 1536) float32, rows in shuffled order
CORPUS_PATH = DATA_DIR / "corpus.parquet"  # _id, title, text in the same row order

QUERIES_DIR = ROOT / "queries"
QUERIES_PATH = QUERIES_DIR / "queries.jsonl"  # id, type, topic, text
QUERY_VECTORS_PATH = QUERIES_DIR / "embeddings.npy"  # (1000, 1536) float32, row i = query id i
# Exact top-100 neighbour ids per query, one file per subset size (first N rows).
GROUND_TRUTH_PATHS = {
    10_000: QUERIES_DIR / "ground_truth_10k.npy",
    100_000: QUERIES_DIR / "ground_truth_100k.npy",
    1_000_000: QUERIES_DIR / "ground_truth_1m.npy",
}
