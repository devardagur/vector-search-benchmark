"""E3 – Quantization and rescoring: how much RAM does compression save, and what does it cost?

Five steps of compression on the same 1M build (m=16, ef_construct=100, searched with
hnsw_ef=128, chosen in E2):

    float32       32 bit/dim, originals in RAM (baseline)
    float16       16 bit/dim, a smaller storage type: one copy, nothing to rescore
    int8           8 bit/dim  \
    binary_2bit    2 bit/dim   } quantized copy pinned in RAM, float32 originals on disk
    binary_1bit    1 bit/dim  /

Quantized configs are searched without rescoring and with rescoring at oversampling
1, 2 and 4. Both are search-time settings, so one build serves all four rows.

Qdrant is restarted after each build and before searching: pages written during a build
stay mapped and would inflate the RAM of on-disk configs (see bench.qdrant.restart).

Resumable: rows already in the CSV are skipped, so a crash or Ctrl-C costs at most one
build. Delete the CSV to start over.

Output: results/e3_quantization.csv (one row per config and search setting).
Run:    caffeinate -i uv run python -m experiments.e3_quantization   (~40 min plus restarts; keeps the Mac awake)
"""

import csv
import time

from qdrant_client import models

from bench import data, measure, qdrant
from bench.config import ROOT

N = 1_000_000
DIMS = 1536
M = 16
EF_CONSTRUCT = 100
HNSW_EF = 128

PINNED = models.Memory.PINNED  # quantized vectors: loaded into RAM and never evicted
CONFIGS = {  # name -> build settings for qdrant.build
    "none": {},  # float32 in RAM
    "float16": {"datatype": models.Datatype.FLOAT16},
    "int8": {
        "on_disk": True,
        "quantization": models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, memory=PINNED)
        ),
    },
    "binary_2bit": {
        "on_disk": True,
        "quantization": models.BinaryQuantization(
            binary=models.BinaryQuantizationConfig(
                encoding=models.BinaryQuantizationEncoding.TWO_BITS, memory=PINNED
            )
        ),
    },
    "binary_1bit": {
        "on_disk": True,
        "quantization": models.BinaryQuantization(
            binary=models.BinaryQuantizationConfig(
                encoding=models.BinaryQuantizationEncoding.ONE_BIT, memory=PINNED
            )
        ),
    },
}
# (rescore, oversampling) for quantized configs. Without rescoring the extra candidates
# are still ranked by the quantized score, so oversampling is only varied with rescoring.
QUANTIZED_SEARCHES = [(False, 1.0), (True, 1.0), (True, 2.0), (True, 4.0)]

OUT = ROOT / "results" / "e3_quantization.csv"


def searches(name: str) -> list[tuple[bool | None, float | None]]:
    """(rescore, oversampling) pairs for a config; (None, None) = no quantization settings."""
    return QUANTIZED_SEARCHES if "quantization" in CONFIGS[name] else [(None, None)]


def key(name: str, rescore: bool | None, oversampling: float | None) -> tuple[str, str, str]:
    """Row identity, spelled as it appears in the CSV."""
    return (
        name,
        "" if rescore is None else str(rescore),
        "" if oversampling is None else str(oversampling),
    )


def done_rows() -> set[tuple[str, str, str]]:
    """(quantization, rescore, oversampling) of rows already measured."""
    if not OUT.exists():
        return set()
    with OUT.open() as f:
        return {(r["quantization"], r["rescore"], r["oversampling"]) for r in csv.DictReader(f)}


def main() -> None:
    client = qdrant.connect()
    env = measure.environment(client)
    queries = data.load_queries(DIMS)
    truth = data.load_ground_truth(N)
    done = done_rows()

    for name, build_params in CONFIGS.items():
        todo = [s for s in searches(name) if key(name, *s) not in done]
        if not todo:
            print(f"{name}: already measured, skipping", flush=True)
            continue

        print(f"{name}: building ...", flush=True)
        build_s = qdrant.build(client, N, DIMS, m=M, ef_construct=EF_CONSTRUCT, **build_params)
        print(f"  built in {build_s:.0f}s, restarting Qdrant ...", flush=True)
        client = qdrant.restart(N)  # drop build leftovers so RAM shows only the config's own

        for rescore, oversampling in todo:
            start = time.perf_counter()
            params = measure.search_params(
                hnsw_ef=HNSW_EF, rescore=rescore, oversampling=oversampling
            )
            stats = measure.run_queries(client, queries, truth, params)
            row = {
                "experiment": "e3_quantization",
                "method": "hnsw",
                "n": N,
                "dims": DIMS,
                "m": M,
                "ef_construct": EF_CONSTRUCT,
                "hnsw_ef": HNSW_EF,
                "quantization": name,
                "on_disk": build_params.get("on_disk", False),
                "rescore": rescore,
                "oversampling": oversampling,
                **stats,
                "build_s": round(build_s, 1),
                "ram_mb": measure.ram_mb(),
                **env,
            }
            measure.append_row(OUT, row)
            label = f"rescore={rescore}, oversampling={oversampling}"
            print(f"  {label}: {stats} ({time.perf_counter() - start:.0f}s)", flush=True)

    client.delete_collection(qdrant.COLLECTION)
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
