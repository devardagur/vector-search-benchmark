"""Embed the benchmark queries with the same model the dataset was built with.

Output:
    queries/embeddings.npy  (1000, 1536) float32, row i = query id i

Needs OPENAI_API_KEY. Run once; the result is committed so the benchmark
can be reproduced without an API key:
    uv run --env-file .env python -m prepare.embed_queries
"""

import json

import numpy as np
from openai import OpenAI

from bench.config import QUERIES_PATH, QUERY_VECTORS_PATH

MODEL = "text-embedding-3-large"
# The dataset vectors were made with dimensions=1536, so queries must use the same,
# otherwise they live in a different vector space and every distance is meaningless.
DIMS = 1536
BATCH_SIZE = 500  # the API accepts up to 2048 inputs per request


def load_queries() -> list[dict]:
    with open(QUERIES_PATH) as f:
        return [json.loads(line) for line in f]


def embed(texts: list[str]) -> np.ndarray:
    client = OpenAI()  # reads OPENAI_API_KEY from the environment
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        response = client.embeddings.create(
            model=MODEL, input=texts[start : start + BATCH_SIZE], dimensions=DIMS
        )
        # Results come back in input order, so row i stays query i.
        vectors.extend(item.embedding for item in response.data)
    return np.array(vectors, dtype=np.float32)


def main() -> None:
    queries = load_queries()
    # Row order must match query ids; ground truth and results rely on it.
    assert [q["id"] for q in queries] == list(range(len(queries)))
    vectors = embed([q["text"] for q in queries])
    np.save(QUERY_VECTORS_PATH, vectors)
    print(f"{vectors.shape} -> {QUERY_VECTORS_PATH.name}")


if __name__ == "__main__":
    main()
