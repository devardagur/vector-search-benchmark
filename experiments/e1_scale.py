"""E1 – Scale: how much faster is HNSW than brute force as the data grows?

For each size one collection is built with Qdrant's default HNSW parameters, then the
same collection is searched twice: through the HNSW graph and exhaustively (exact=True).

Output: results/e1_scale.csv (rewritten on every run, one row per size and method).
Run:    uv run python -m experiments.e1_scale
"""

import time

from bench import data, measure, qdrant
from bench.config import ROOT

SIZES = [10_000, 100_000, 1_000_000]
DIMS = 1536
M = 16  # Qdrant default
EF_CONSTRUCT = 100  # Qdrant default
METHODS = {
    "hnsw": measure.search_params(),  # default search ef (= ef_construct)
    "exact": measure.search_params(exact=True),
}

OUT = ROOT / "results" / "e1_scale.csv"


def main() -> None:
    OUT.unlink(missing_ok=True)
    client = qdrant.connect()
    env = measure.environment(client)
    queries = data.load_queries(DIMS)

    for n in SIZES:
        print(f"n={n:,}: building ...", flush=True)
        build_s = qdrant.build(client, n, DIMS, m=M, ef_construct=EF_CONSTRUCT)
        print(f"  built in {build_s:.0f}s", flush=True)
        truth = data.load_ground_truth(n)

        for method, params in METHODS.items():
            start = time.perf_counter()
            stats = measure.run_queries(client, queries, truth, params)
            row = {
                "experiment": "e1_scale",
                "method": method,
                "n": n,
                "dims": DIMS,
                "m": M,
                "ef_construct": EF_CONSTRUCT,
                "quantization": "none",
                "on_disk": False,
                **stats,
                "build_s": round(build_s, 1),
                "ram_mb": measure.ram_mb(),
                **env,
            }
            measure.append_row(OUT, row)
            print(f"  {method:5}: {stats} ({time.perf_counter() - start:.0f}s)", flush=True)

    client.delete_collection(qdrant.COLLECTION)
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
