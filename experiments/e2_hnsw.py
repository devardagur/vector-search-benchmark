"""E2 – HNSW parameters: how do m, ef_construct and hnsw_ef trade recall for speed?

One build knob is varied at a time around Qdrant's defaults (m=16, ef_construct=100,
the same build as E1). Each build is searched with every hnsw_ef value; hnsw_ef is a
search-time setting, so it needs no rebuild.

Resumable: rows already in the CSV are skipped, so a crash or Ctrl-C costs at most one
build. Delete the CSV to start over.

Output: results/e2_hnsw.csv (one row per build and hnsw_ef).
Run:    caffeinate -i uv run python -m experiments.e2_hnsw   (~1 h 40 min; keeps the Mac awake)
"""

import csv
import time

from bench import data, measure, qdrant
from bench.config import ROOT

N = 1_000_000
DIMS = 1536
BUILDS = [  # (m, ef_construct); Qdrant's default is (16, 100)
    (8, 100),
    (16, 100),
    (32, 100),
    (16, 64),
    (16, 256),
]
HNSW_EF_VALUES = [16, 32, 64, 128, 256, 512]

OUT = ROOT / "results" / "e2_hnsw.csv"


def done_rows() -> set[tuple[int, int, int]]:
    """(m, ef_construct, hnsw_ef) of rows already measured."""
    if not OUT.exists():
        return set()
    with OUT.open() as f:
        return {(int(r["m"]), int(r["ef_construct"]), int(r["hnsw_ef"])) for r in csv.DictReader(f)}


def main() -> None:
    client = qdrant.connect()
    env = measure.environment(client)
    queries = data.load_queries(DIMS)
    truth = data.load_ground_truth(N)
    done = done_rows()

    for m, ef_construct in BUILDS:
        todo = [ef for ef in HNSW_EF_VALUES if (m, ef_construct, ef) not in done]
        if not todo:
            print(f"m={m}, ef_construct={ef_construct}: already measured, skipping", flush=True)
            continue

        print(f"m={m}, ef_construct={ef_construct}: building ...", flush=True)
        build_s = qdrant.build(client, N, DIMS, m=m, ef_construct=ef_construct)
        print(f"  built in {build_s:.0f}s", flush=True)

        for hnsw_ef in todo:
            start = time.perf_counter()
            stats = measure.run_queries(
                client, queries, truth, measure.search_params(hnsw_ef=hnsw_ef)
            )
            row = {
                "experiment": "e2_hnsw",
                "method": "hnsw",
                "n": N,
                "dims": DIMS,
                "m": m,
                "ef_construct": ef_construct,
                "hnsw_ef": hnsw_ef,
                "quantization": "none",
                "on_disk": False,
                **stats,
                "build_s": round(build_s, 1),
                "ram_mb": measure.ram_mb(),
                **env,
            }
            measure.append_row(OUT, row)
            print(f"  hnsw_ef={hnsw_ef:3}: {stats} ({time.perf_counter() - start:.0f}s)", flush=True)

    client.delete_collection(qdrant.COLLECTION)
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
