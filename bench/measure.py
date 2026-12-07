"""Run the query set against the collection and turn it into one result row.

Protocol (PLAN.md): 1 warm-up pass, then 3 measured passes. Latency is client-side
per query; QPS is queries / wall time of a pass; recall@10 against exact top-10.
"""

import csv
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from bench.config import ROOT
from bench.qdrant import COLLECTION

K = 10
WARMUP_PASSES = 1
MEASURED_PASSES = 3

COLUMNS = [
    "experiment", "method", "n", "dims", "m", "ef_construct", "hnsw_ef", "quantization", "on_disk",
    "rescore", "oversampling", "recall_at_10", "p50_ms", "p95_ms", "p99_ms", "qps",
    "build_s", "ram_mb", "qdrant_version", "hardware",
]


def search_params(
    hnsw_ef: int | None = None,
    exact: bool = False,
    rescore: bool | None = None,
    oversampling: float | None = None,
) -> models.SearchParams:
    quantization = None
    if rescore is not None or oversampling is not None:
        quantization = models.QuantizationSearchParams(rescore=rescore, oversampling=oversampling)
    return models.SearchParams(hnsw_ef=hnsw_ef, exact=exact, quantization=quantization)


def search_pass(
    client: QdrantClient, queries: list[list[float]], params: models.SearchParams
) -> tuple[np.ndarray, np.ndarray, float]:
    """One pass over all queries: (found ids (q, K), latencies in ms (q,), wall seconds)."""
    found = np.full((len(queries), K), -1, dtype=np.int64)
    latencies = np.empty(len(queries))
    pass_start = time.perf_counter()
    for i, query in enumerate(queries):
        start = time.perf_counter()
        points = client.query_points(
            COLLECTION, query=query, limit=K, search_params=params, with_payload=False
        ).points
        latencies[i] = (time.perf_counter() - start) * 1000
        found[i, : len(points)] = [p.id for p in points]
    return found, latencies, time.perf_counter() - pass_start


def recall_at_k(found: np.ndarray, truth: np.ndarray, k: int = K) -> float:
    """Mean fraction of the exact top-k that appears in the returned top-k."""
    hits = [len(set(f[:k]) & set(t[:k])) for f, t in zip(found, truth)]
    return float(np.mean(hits)) / k


def run_queries(
    client: QdrantClient, queries: np.ndarray, truth: np.ndarray, params: models.SearchParams
) -> dict:
    """Warm-up, then measured passes; returns recall, latency percentiles and QPS."""
    as_lists = queries.tolist()  # convert once, outside the timed loop
    for _ in range(WARMUP_PASSES):
        search_pass(client, as_lists, params)

    latencies, qps, recalls = [], [], []
    for _ in range(MEASURED_PASSES):
        found, lat, wall_s = search_pass(client, as_lists, params)
        latencies.append(lat)
        qps.append(len(as_lists) / wall_s)
        recalls.append(recall_at_k(found, truth))

    all_lat = np.concatenate(latencies)
    return {
        "recall_at_10": round(float(np.mean(recalls)), 4),
        "p50_ms": round(float(np.percentile(all_lat, 50)), 3),
        "p95_ms": round(float(np.percentile(all_lat, 95)), 3),
        "p99_ms": round(float(np.percentile(all_lat, 99)), 3),
        "qps": round(float(np.mean(qps)), 1),
    }


def ram_mb() -> float:
    """Physical memory (Pss) of the Qdrant process inside its container, in MB.

    Not /metrics: its memory_* gauges cover only the allocator heap. Qdrant keeps vectors
    in memory-mapped files, which those gauges miss.
    Not VmRSS: Qdrant maps each vector file twice, and exact search touches the second
    mapping, so VmRSS counts the same pages twice (100K: 1.15 -> 1.75 GB after brute
    force, while Pss and docker stats stayed at ~1.15 GB). Pss counts each page once.
    """
    script = "grep ^Pss: $(grep -l ^qdrant$ /proc/[0-9]*/comm | sed s/comm/smaps_rollup/)"
    out = subprocess.run(
        ["docker", "compose", "exec", "-T", "qdrant", "sh", "-c", script],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    return round(int(out.split()[1]) / 1024, 1)  # Pss is reported in kB


def environment(client: QdrantClient) -> dict:
    """Qdrant server version and host hardware, recorded on every row."""
    chip = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
    ).stdout.strip() or platform.processor()
    mem_gb = int(
        subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout
        or 0
    ) // 2**30
    return {"qdrant_version": client.info().version, "hardware": f"{chip}, {mem_gb} GB"}


def append_row(path: Path, row: dict) -> None:
    """Append one result row; writes the header when the file is new. Missing columns stay empty."""
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="raise")
        if new:
            writer.writeheader()
        writer.writerow(row)
