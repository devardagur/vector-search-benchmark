"""Download DBpedia 1M (OpenAI text-embedding-3-large, 1536 dims) and convert it.

Outputs:
    data/vectors.npy     (1_000_000, 1536) float32
    data/corpus.parquet  _id, title, text

Rows are stored in one fixed shuffled order (seed 42), so the first 10K / 100K rows
are random subsets and every smaller subset is contained in the larger ones.
Row index = point id in Qdrant = index used in the ground truth files.
"""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

from bench.config import CORPUS_PATH, RAW_DIR, VECTORS_PATH

DATASET = "Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M"
EMBEDDING_COLUMN = "text-embedding-3-large-1536-embedding"
TEXT_COLUMNS = ["_id", "title", "text"]
DIMS = 1536
SEED = 42


def download() -> list[Path]:
    """Fetch the parquet shards. Resumable: files already on disk are skipped."""
    snapshot_download(
        DATASET,
        repo_type="dataset",
        local_dir=RAW_DIR,
        allow_patterns="data/*.parquet",
    )
    return sorted((RAW_DIR / "data").glob("*.parquet"))


def shuffled_order(n: int) -> np.ndarray:
    """order[k] is the original row stored at position k."""
    return np.random.default_rng(SEED).permutation(n)


def write_vectors(shards: list[Path], order: np.ndarray) -> None:
    # Inverse of `order`: the destination position of each original row.
    position = np.empty_like(order)
    position[order] = np.arange(len(order))

    # Preallocated .npy on disk, so the 6 GB matrix never has to fit in RAM at once.
    out = np.lib.format.open_memmap(
        VECTORS_PATH, mode="w+", dtype=np.float32, shape=(len(order), DIMS)
    )
    start = 0
    for shard in shards:
        column = pq.read_table(shard, columns=[EMBEDDING_COLUMN])[EMBEDDING_COLUMN]
        # list<double> -> one flat array -> (rows, DIMS). The source is float64;
        # float32 halves the size and is what Qdrant stores anyway.
        vectors = column.combine_chunks().flatten().to_numpy().reshape(-1, DIMS)
        out[position[start : start + len(vectors)]] = vectors.astype(np.float32)
        start += len(vectors)
    out.flush()


def write_corpus(shards: list[Path], order: np.ndarray) -> None:
    table = pa.concat_tables(pq.read_table(s, columns=TEXT_COLUMNS) for s in shards)
    pq.write_table(table.take(order), CORPUS_PATH)


def main() -> None:
    shards = download()
    n = sum(pq.ParquetFile(s).metadata.num_rows for s in shards)
    order = shuffled_order(n)
    write_vectors(shards, order)
    write_corpus(shards, order)
    print(f"{n:,} rows -> {VECTORS_PATH.name}, {CORPUS_PATH.name}")


if __name__ == "__main__":
    main()
