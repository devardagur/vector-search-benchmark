"""Exact nearest neighbours of every query, the reference for all recall numbers.

Outputs (one per subset size, rows = query ids, columns = neighbour rank):
    queries/ground_truth_10k.npy   (1000, 100) int32
    queries/ground_truth_100k.npy  (1000, 100) int32
    queries/ground_truth_1m.npy    (1000, 100) int32

Always uses the full 1536-dim vectors, also as the reference for the dimension experiment.
"""

import numpy as np

from bench.config import GROUND_TRUTH_PATHS, QUERY_VECTORS_PATH, VECTORS_PATH

K = 100  # recall is measured @10; 100 is kept for oversampling analysis at no extra cost
CHUNK_SIZE = 100_000  # 1000 queries x 100K scores = 400 MB per chunk


def exact_top_k(queries: np.ndarray, vectors: np.ndarray, k: int = K) -> np.ndarray:
    """Row ids of the k highest dot products per query, best first.

    Vectors are unit length, so dot product = cosine similarity.
    Works chunk by chunk so only one chunk of scores is in memory at a time.
    """
    n_queries = len(queries)
    best_ids = np.empty((n_queries, 0), dtype=np.int64)
    best_scores = np.empty((n_queries, 0), dtype=np.float32)

    for start in range(0, len(vectors), CHUNK_SIZE):
        chunk = np.asarray(vectors[start : start + CHUNK_SIZE])
        scores = queries @ chunk.T

        # Top k inside this chunk; argpartition finds them without sorting all scores.
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        top_scores = np.take_along_axis(scores, top, axis=1)

        # Merge with the best seen so far and keep k.
        ids = np.hstack([best_ids, top + start])
        all_scores = np.hstack([best_scores, top_scores])
        keep = np.argpartition(-all_scores, k - 1, axis=1)[:, :k]
        best_ids = np.take_along_axis(ids, keep, axis=1)
        best_scores = np.take_along_axis(all_scores, keep, axis=1)

    order = np.argsort(-best_scores, axis=1, kind="stable")
    return np.take_along_axis(best_ids, order, axis=1).astype(np.int32)


def main() -> None:
    queries = np.load(QUERY_VECTORS_PATH)
    vectors = np.load(VECTORS_PATH, mmap_mode="r")
    for n, path in GROUND_TRUTH_PATHS.items():
        ids = exact_top_k(queries, vectors[:n])  # subsets are the first n rows
        np.save(path, ids)
        print(f"{n:>9,}: {ids.shape} -> {path.name}")


if __name__ == "__main__":
    main()
