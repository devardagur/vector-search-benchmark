"""Load corpus vectors, queries and ground truth; truncate to fewer dimensions.

Subsets are the first n rows of data/vectors.npy (rows are stored shuffled).
Lower dimensions are Matryoshka-style: keep the first d values, then L2-normalize.
"""

from collections.abc import Iterator

import numpy as np

from bench.config import GROUND_TRUTH_PATHS, QUERY_VECTORS_PATH, VECTORS_PATH

FULL_DIMS = 1536


def truncate(vectors: np.ndarray, dims: int) -> np.ndarray:
    """First `dims` values of each row, re-normalized to unit length (float32)."""
    v = np.asarray(vectors[:, :dims], dtype=np.float32)
    if dims == FULL_DIMS:
        return v  # stored vectors are already unit length
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def corpus_batches(
    n: int, dims: int = FULL_DIMS, batch_size: int = 1_000
) -> Iterator[tuple[range, np.ndarray]]:
    """(row ids, vectors) for the first n rows, one batch at a time.

    Reads from a memmap, so a 1M subset never has to be in memory at once.
    """
    vectors = np.load(VECTORS_PATH, mmap_mode="r")
    if n > len(vectors):
        raise ValueError(f"n={n:,} but only {len(vectors):,} vectors on disk")
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        yield range(start, stop), truncate(vectors[start:stop], dims)


def load_queries(dims: int = FULL_DIMS) -> np.ndarray:
    """(1000, dims) float32 query vectors; row i = query id i."""
    return truncate(np.load(QUERY_VECTORS_PATH), dims)


def load_ground_truth(n: int) -> np.ndarray:
    """(1000, 100) exact neighbour row ids for the first-n subset, best first."""
    return np.load(GROUND_TRUTH_PATHS[n])
