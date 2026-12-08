"""E4 – Dimensions: do we need all 1536 dimensions, or are 1024 / 512 / 256 enough?

text-embedding-3-large is trained Matryoshka-style, so the first values carry the most
information. Each lower dimension keeps the first d values of every vector and
re-normalizes (bench.data.truncate); nothing is re-embedded. Queries are truncated the
same way. Recall is always measured against the exact 1536-dim ground truth.

Same build as E3's float32 baseline (1M, m=16, ef_construct=100, hnsw_ef=128, all in RAM),
so the only thing that changes is the number of dimensions.

Qdrant is restarted after each build and before searching, as in E3, so RAM shows only
what the config keeps in memory (see bench.qdrant.restart).

Resumable: rows already in the CSV are skipped, so a crash or Ctrl-C costs at most one
build. Delete the CSV to start over.

Output: results/e4_dimensions.csv (one row per dimension).
Run:    caffeinate -i uv run python -m experiments.e4_dimensions   (~45 min; keeps the Mac awake)
"""

import csv
import time

from bench import data, measure, qdrant
from bench.config import ROOT

N = 1_000_000
DIMS = [1536, 1024, 512, 256]
M = 16
EF_CONSTRUCT = 100
HNSW_EF = 128

OUT = ROOT / "results" / "e4_dimensions.csv"


def done_dims() -> set[int]:
    """Dimensions already measured."""
    if not OUT.exists():
        return set()
    with OUT.open() as f:
        return {int(r["dims"]) for r in csv.DictReader(f)}


def main() -> None:
    client = qdrant.connect()
    env = measure.environment(client)
    truth = data.load_ground_truth(N)  # always the 1536-dim ground truth
    done = done_dims()

    for dims in DIMS:
        if dims in done:
            print(f"{dims} dims: already measured, skipping", flush=True)
            continue

        print(f"{dims} dims: building ...", flush=True)
        build_s = qdrant.build(client, N, dims, m=M, ef_construct=EF_CONSTRUCT)
        print(f"  built in {build_s:.0f}s, restarting Qdrant ...", flush=True)
        client = qdrant.restart(N)  # drop build leftovers so RAM shows only the config's own

        start = time.perf_counter()
        queries = data.load_queries(dims)
        stats = measure.run_queries(client, queries, truth, measure.search_params(hnsw_ef=HNSW_EF))
        row = {
            "experiment": "e4_dimensions",
            "method": "hnsw",
            "n": N,
            "dims": dims,
            "m": M,
            "ef_construct": EF_CONSTRUCT,
            "hnsw_ef": HNSW_EF,
            "quantization": "none",
            "on_disk": False,
            **stats,
            "build_s": round(build_s, 1),
            "ram_mb": measure.ram_mb(),
            **env,
        }
        measure.append_row(OUT, row)
        print(f"  {stats} ({time.perf_counter() - start:.0f}s)", flush=True)

    client.delete_collection(qdrant.COLLECTION)
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
