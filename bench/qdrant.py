"""Create a collection, upload a subset and wait until indexing has finished."""

import subprocess
import time

from qdrant_client import QdrantClient, models

from bench.config import ROOT
from bench.data import FULL_DIMS, corpus_batches

COLLECTION = "bench"
# Qdrant only builds HNSW for segments above this size (default 10,000 KB). At 10K x 1536
# dims the segments stay below it and search would silently be brute force, so every
# segment is indexed: "HNSW" in the results always means a real graph.
INDEXING_THRESHOLD_KB = 1


def connect() -> QdrantClient:
    return QdrantClient(host="localhost", grpc_port=6334, prefer_grpc=True, timeout=600)


def create_collection(
    client: QdrantClient,
    dims: int = FULL_DIMS,
    m: int = 16,
    ef_construct: int = 100,
    on_disk: bool = False,
    quantization: models.QuantizationConfig | None = None,
    datatype: models.Datatype | None = None,
) -> None:
    """(Re)create the benchmark collection. Defaults are Qdrant's own HNSW defaults.

    on_disk keeps the original vectors on disk (memory=cold: loaded only when touched);
    otherwise Qdrant's default placement (memory=cached: preloaded into RAM).
    """
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(
            size=dims,
            distance=models.Distance.COSINE,
            memory=models.Memory.COLD if on_disk else None,
            datatype=datatype,
        ),
        hnsw_config=models.HnswConfigDiff(m=m, ef_construct=ef_construct),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=INDEXING_THRESHOLD_KB),
        quantization_config=quantization,
    )


def upload(client: QdrantClient, n: int, dims: int = FULL_DIMS) -> None:
    """Upload the first n rows; point id = row index."""
    for ids, vectors in corpus_batches(n, dims):
        client.upsert(
            COLLECTION,
            points=models.Batch(ids=list(ids), vectors=vectors.tolist()),
            wait=False,
        )


def wait_until_indexed(client: QdrantClient, n: int, poll_s: float = 1.0) -> None:
    """Block until all n points are stored, indexed and the collection is green."""
    while True:
        info = client.get_collection(COLLECTION)
        if (
            info.status == models.CollectionStatus.GREEN
            and info.points_count == n
            and info.indexed_vectors_count >= n
        ):
            return
        time.sleep(poll_s)


def restart(n: int, timeout_s: float = 300) -> QdrantClient:
    """Restart the Qdrant container and wait until the collection is green again.

    Pages written during a build stay mapped in the Qdrant process and count in Pss,
    so RAM read right after a build is too high for on-disk configs (100K binary 2-bit:
    765 MB after build, 500 MB after restart and search). A restart leaves only what the
    config itself keeps in memory. After a restart the collection reports grey until an
    update triggers the optimizers, so an empty update is sent to bring it back to green.
    """
    subprocess.run(
        ["docker", "compose", "restart", "qdrant"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            client = connect()
            client.get_collection(COLLECTION)
            break
        except Exception:
            if time.monotonic() > deadline:
                raise
            time.sleep(1)
    client.update_collection(COLLECTION, optimizers_config=models.OptimizersConfigDiff())
    wait_until_indexed(client, n)
    return client


def build(client: QdrantClient, n: int, dims: int = FULL_DIMS, **params) -> float:
    """Create, upload and index; returns build time in seconds (upload start -> indexed)."""
    create_collection(client, dims, **params)
    start = time.perf_counter()
    upload(client, n, dims)
    wait_until_indexed(client, n)
    return time.perf_counter() - start
