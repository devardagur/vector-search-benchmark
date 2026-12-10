# Vector Search Benchmark: tuning Qdrant on 1M OpenAI embeddings

Four questions almost every team runs into when vector search goes to production, answered
with measurements instead of rules of thumb: 1 million OpenAI `text-embedding-3-large`
vectors (1536 dims), one Qdrant server, one 16 GB laptop.

![Same RAM budget: quantization with rescoring keeps recall, cutting dimensions does not](results/memory_tradeoff.png)

## TL;DR

| Question | Short answer | Evidence (1M vectors) |
|:---|:---|:---|
| **1. Search gets slower as the data grows. How do I speed it up?** | Use an HNSW index. Its latency barely moves as the data grows. | 6.3 ms vs. 632.5 ms for brute force (**100× faster**), still finding 99.1% of the exact top 10 |
| **2. It's fast now, but I'm missing good results. How do I balance the two?** | Tune `hnsw_ef` first: it needs no rebuild. Qdrant's default build is a good start. | `hnsw_ef=128`: recall 0.992 at 147 QPS. `hnsw_ef=512`: 0.998, but only 52.5 QPS |
| **3. RAM is expensive. How do I use less?** | Store float16, or quantize to int8 and rescore. Binary works only with rescoring. | float32 6.1 GiB → float16 3.3 GiB → int8 + rescoring 2.0 GiB, **all at recall 0.99** |
| **4. Do I really need all 1536 dimensions?** | To keep the same results: yes. Cutting dimensions saves RAM, but quantization saves more and loses far less. | 512 dims: 2.4 GiB, recall 0.78. int8 + rescoring: 2.0 GiB, recall 0.99 |

**What I would do with these results** (this dataset, this hardware):

1. Start with HNSW and Qdrant's default build (`m=16`, `ef_construct=100`). Tune `hnsw_ef`
   at query time until recall is good enough.
2. Store vectors as **float16**: half the RAM, the same recall, faster queries. No downside measured.
3. Need more room? **int8 quantization with rescoring**: about a third of the RAM, the same
   recall, and queries 2.4× faster than float32.
4. **Binary quantization** only together with rescoring and oversampling ×2 or more.
5. **Don't cut dimensions to save RAM.** Quantize instead.

This compares configurations of **one engine (Qdrant)** on one dataset. It is not a comparison
of vector databases. Every number below comes from a CSV in [`results/`](results/).

**Recall@10**, used throughout: the share of the exact top 10 (computed by brute force over all
1536 dimensions) that a search returns. 0.99 means 99 of every 100 true top results are found.

---

## 1. Search gets slower as the data grows. How do I speed it up?

**Brute force compares the query with every vector, so it slows down with every vector you
add. An HNSW graph only visits a small neighbourhood, so its latency stays almost flat.**

![E1: brute force grows with the data, HNSW barely moves](results/e1_scale.png)

- 10K → 1M vectors: brute force goes from 9.1 ms to 632.5 ms per query; HNSW from 4.8 ms to 6.3 ms.
- At 1M, HNSW is about **100× faster** and still finds 99.1% of the exact top 10.
- The price is a small recall loss that grows with the data (0.9986 at 10K, 0.9914 at 1M),
  and a one-time build (15 min at 1M).

**Full table (E1)**

Qdrant's default HNSW build, searched through the graph and exhaustively (`exact=True`).

| Vectors | Method | Recall@10 | p50 ms | p99 ms | QPS | RAM MiB |
|:---|:---|---:|---:|---:|---:|---:|
| 10K | HNSW | 0.9986 | 4.848 | 6.005 | 205.0 | 394.0 |
| 10K | brute force | 1.0 | 9.097 | 10.104 | 109.1 | 392.2 |
| 100K | HNSW | 0.9943 | 6.179 | 7.583 | 161.8 | 974.4 |
| 100K | brute force | 1.0 | 93.761 | 95.404 | 10.7 | 1014.5 |
| 1M | HNSW | 0.9914 | 6.329 | 30.262 | 138.8 | 6427.1 |
| 1M | brute force | 1.0 | 632.547 | 800.538 | 1.6 | 6593.9 |

HNSW's p99 at 1M (30.3 ms) is less reliable than its median: similar 1M builds in E2–E4 gave
p99 values of 9.3–15.5 ms. Tail latency on a laptop is noisy.

## 2. It's fast now, but I'm missing good results. How do I balance the two?

**Three knobs, two kinds:** `m` and `ef_construct` shape the graph at build time;
`hnsw_ef` sets how much of the graph each query explores. More of either means more recall
and less speed.

![E2: more recall costs speed](results/e2_hnsw.png)

- **`hnsw_ef` is the main dial, and it is free to change.** On the default build it moves
  recall from 0.943 (312 QPS) to 0.998 (52.5 QPS), with no rebuild (table below).
- **Its returns shrink fast.** From 16 to 64, recall climbs 0.943 → 0.988. From 128 to 512 it
  gains only 0.005 more (0.992 → 0.998), while throughput drops from 147 to 52.5 QPS.
- **A better graph shifts the whole curve** towards more recall at the same speed, but it
  costs build time: `ef_construct=256` reaches 0.992 at 194.5 QPS, but builds in 34 instead
  of 14 minutes.
- **Smaller builds don't pay off:** `m=8` and `ef_construct=64` finish a few minutes sooner,
  but need a much larger `hnsw_ef` to reach 0.99 and end up slower (81.5–103 QPS vs. 147).
- RAM hardly changes between builds (within about 2%). The vectors dominate it, which is
  what question 3 is about.

**Chosen for questions 3 and 4:** the default build (`m=16`, `ef_construct=100`) searched with
`hnsw_ef=128` (recall 0.9922, 147 QPS).

**`hnsw_ef` on the default build (E2, `m=16`, `ef_construct=100`)**

| hnsw_ef | Recall@10 | p50 ms | p99 ms | QPS |
|---:|---:|---:|---:|---:|
| 16 | 0.9433 | 3.11 | 4.791 | 312.0 |
| 32 | 0.9737 | 3.873 | 7.107 | 245.5 |
| 64 | 0.9876 | 4.66 | 7.206 | 210.8 |
| 128 | 0.9922 | 6.801 | 9.314 | 147.2 |
| 256 | 0.9954 | 10.723 | 13.213 | 94.6 |
| 512 | 0.9975 | 18.173 | 42.547 | 52.5 |

**Build settings at `hnsw_ef=128` (E2; full grid of 30 rows in [`results/e2_hnsw.csv`](results/e2_hnsw.csv))**

1M vectors. One build knob varied at a time around the default (`m` ∈ {8, 16, 32},
`ef_construct` ∈ {64, 100, 256}), each build searched with `hnsw_ef` ∈ {16, …, 512}.

| m | ef_construct | Build min | Recall@10 (ef=128) | QPS (ef=128) | RAM MiB |
|---:|---:|---:|---:|---:|---:|
| 8 | 100 | 10.8 | 0.9772 | 202.0 | 6388.1 |
| 16 | 100 | 14.3 | 0.9922 | 147.2 | 6376.6 |
| 32 | 100 | 15.4 | 0.9956 | 118.9 | 6428.8 |
| 16 | 64 | 10.3 | 0.9865 | 164.0 | 6339.9 |
| 16 | 256 | 33.8 | 0.997 | 130.0 | 6484.3 |

The two faster builds pass 0.99 only at a larger `hnsw_ef`: `ef_construct=64` at
`hnsw_ef=256` (0.9919, 103 QPS) and `m=8` at `hnsw_ef=512` (0.9918, 81.5 QPS).

## 3. RAM is expensive. How do I use less?

**Store fewer bits per number.** 1M × 1536 float32 values take about 6.1 GB, and that is most
of what Qdrant holds in memory. Three ways to shrink it:

- **float16:** half the bits, one copy, nothing else changes.
- **Scalar (int8) / binary quantization:** a small compressed copy in RAM is used for the
  search; the full float32 originals move to disk.
- **Rescoring:** the best candidates from the compressed search are re-ranked with the
  originals from disk. **Oversampling** fetches extra candidates for that re-ranking.

![E3: quantization cuts RAM; rescoring wins the recall back](results/e3_quantization.png)

- **float16 is the easy win:** 6.1 → 3.3 GiB at the same recall (0.9918), and faster
  queries (4.8 vs. 7.0 ms).
- **int8 with rescoring** keeps recall (0.9926) in 2.0 GiB (up to 2.2 GiB while rescoring),
  about a third of float32. Without rescoring, recall drops to 0.977.
- **Binary alone is not enough:** it finds only 72–78% of the top 10. Rescoring with
  oversampling ×2–×4 brings it back to about 0.99, at 0.7–0.9 GiB before rescoring and up to
  1.4–1.7 GiB while rescoring.
- **Bonus: quantized search is faster.** int8 answers in 2.9 ms vs. 7.0 ms for float32. All
  quantized configs land at 2.5–2.9 ms, where the fixed cost of Docker and gRPC dominates, so
  the differences between them are noise.

**Full table (E3)**

1M vectors, `m=16`, `ef_construct=100`, `hnsw_ef=128`. Quantized configs keep the compressed
copy pinned in RAM and the float32 originals on disk.

| Config | Recall@10 | p50 ms | QPS | RAM MiB | Build min |
|:---|---:|---:|---:|---:|---:|
| float32 | 0.9915 | 6.978 | 141.9 | 6292.5 | 13.0 |
| float16 | 0.9918 | 4.797 | 209.1 | 3396.7 | 9.1 |
| int8, no rescore | 0.9771 | 2.898 | 337.4 | 2048.0 | 6.4 |
| int8, rescore x1 | 0.9926 | 2.87 | 340.1 | 2240.2 | 6.4 |
| int8, rescore x2 | 0.9926 | 2.767 | 356.2 | 2507.5 | 6.4 |
| int8, rescore x4 | 0.9926 | 2.665 | 368.2 | 2970.6 | 6.4 |
| binary 2-bit, no rescore | 0.7843 | 2.692 | 363.8 | 880.4 | 4.6 |
| binary 2-bit, rescore x1 | 0.9787 | 2.722 | 377.2 | 1148.2 | 4.6 |
| binary 2-bit, rescore x2 | 0.99 | 2.708 | 386.3 | 1425.5 | 4.6 |
| binary 2-bit, rescore x4 | 0.9914 | 2.583 | 374.8 | 1914.0 | 4.6 |
| binary 1-bit, no rescore | 0.7238 | 2.509 | 392.1 | 731.0 | 4.2 |
| binary 1-bit, rescore x1 | 0.9561 | 2.541 | 397.0 | 963.3 | 4.2 |
| binary 1-bit, rescore x2 | 0.9843 | 2.602 | 402.5 | 1233.3 | 4.2 |
| binary 1-bit, rescore x4 | 0.9898 | 2.599 | 392.0 | 1731.7 | 4.2 |

- **Read the RAM of rescored rows as an upper bound.** The search settings of one config were
  measured one after another, and rescoring pulls originals from disk into memory. The
  "no rescore" row is measured right after a restart and is the clean number.
- **Oversampling counts per segment**, see [Caveats](#caveats).

## 4. Do I really need all 1536 dimensions?

**`text-embedding-3-large` is trained Matryoshka-style: the first dimensions of a vector
are meant to work as a shorter embedding on their own.** So you can keep only the first 1024,
512 or 256 values of each vector, re-normalize, and search with that. Nothing is re-embedded.

![E4: fewer dimensions save RAM in proportion, but recall falls fast](results/e4_dimensions.png)

- **RAM falls in proportion, recall falls much faster:** 1024 / 512 / 256 dims find only
  89% / 78% / 64% of the full-dimension top 10.
- **At the same RAM, quantization wins by a wide margin** (chart at the top): 512 dims use
  2.4 GiB for recall 0.78; int8 with rescoring uses 2.0 GiB (up to 2.2) for recall 0.99.
- So if the goal is saving RAM while keeping the same results: keep all 1536 dimensions and
  quantize them.
- Truncated vectors may still be good enough for a task that does not need the same top 10
  as the full vectors. This benchmark measures agreement with the full vectors, not task
  quality (for example, answer quality in RAG).

**Full table (E4)**

1M vectors, same build and search settings as the E3 float32 baseline (the 1536 row is that
configuration, built and measured again). Recall is measured against the exact 1536-dim top 10.

| Dims | Recall@10 | p50 ms | QPS | RAM MiB | Build min |
|---:|---:|---:|---:|---:|---:|
| 1536 | 0.9927 | 6.984 | 138.3 | 6323.0 | 14.1 |
| 1024 | 0.8946 | 5.506 | 182.5 | 4352.6 | 10.1 |
| 512 | 0.7839 | 3.689 | 271.3 | 2453.0 | 6.2 |
| 256 | 0.6402 | 2.749 | 359.4 | 1501.4 | 4.0 |

These recall numbers combine two losses: the truncation itself, and the approximate HNSW
search on top of it. This benchmark does not separate the two.

---

## How it was measured

| Item | Choice |
|---|---|
| Hardware | Apple M1, 16 GB RAM; Qdrant in Docker Desktop with 10 GB memory |
| Engine | Qdrant `v1.20.3` (pinned in `docker-compose.yml`), `qdrant-client` 1.20 over gRPC |
| Dataset | [`Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M`](https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M), cosine distance |
| Subsets | 10K / 100K / 1M: the first N rows of one fixed shuffle (seed 42) |
| Queries | 1,000 search-style queries (keywords, questions, descriptions) written with an LLM, embedded with the same model ([`queries/`](queries/)) |
| Ground truth | Exact top-100 per query, computed in numpy, always at 1536 dims |

- Measure only after indexing has finished (collection green). Every segment gets an HNSW
  graph (`indexing_threshold` 1 KB), so "HNSW" never silently means brute force.
- One warm-up pass over all 1,000 queries, then three measured passes. A single client sends
  queries one after another.
- **Latency:** client-side, per query (p50 / p95 / p99). **QPS:** queries / wall time of a pass.
- **RAM:** physical memory (`Pss`) of the Qdrant process, read after the measured passes.
  Qdrant keeps vectors in memory-mapped files, which its own `/metrics` gauges miss.
- **Questions 3 and 4 restart Qdrant after each build**, before searching. Otherwise pages
  written during the build stay mapped and make on-disk configs look larger than they are.

Full protocol and decisions: [`PLAN.md`](PLAN.md).

## Caveats

- **Docker on macOS runs in a VM**, so absolute latencies are higher than on Linux.
  Relative comparisons hold.
- **Recall differences of about 0.001 are noise.** HNSW graphs differ slightly from build to
  build: the same float32 build gave 0.9922 (E2), 0.9915 (E3) and 0.9927 (E4).
- **RAM:** prose and charts use GiB, tables use MiB (the CSV column is named `ram_mb`). It is
  the Qdrant process's `Pss`, not a theoretical estimate. E1 and E2 were measured without the
  restart that E3 and E4 use, so their float32 numbers are slightly higher.
- **Oversampling counts per segment.** Qdrant splits a collection into segments, searches each
  separately and merges the results. With rescoring on, each segment returns
  `10 × oversampling` candidates, and all of them are re-ranked by exact score. So even ×1
  rescores 10 candidates *per segment*, which is why it already lifts recall so much. In a
  100K check with all points in one segment, rescore ×1 returned exactly the same top 10 as
  no rescoring. The segment count of the 1M collections was not recorded (Qdrant picks it
  from the CPU count by default), so the same settings can give different recall on a
  machine with a different segment count.
- **Single client, sequential queries.** Concurrent load is out of scope.

## Reproduce

Needs Docker Desktop (set to about 10–12 GB of memory), [`uv`](https://docs.astral.sh/uv/)
and about 30 GB of free disk.

**1. Get Qdrant and the data.** No API key is needed: the 1M document vectors come
pre-embedded from Hugging Face, and the 1,000 queries are committed in [`queries/`](queries/)
already embedded (`embeddings.npy`), together with their exact top-100 (`ground_truth_*.npy`).

```bash
docker compose up -d                          # Qdrant v1.20.3 (REST 6333, gRPC 6334)
uv sync
uv run python -m prepare.download_data        # ~9.5 GB download -> data/vectors.npy
```

**2. Run the experiments** (`caffeinate -i` keeps a Mac awake). Rough run times on the setup above:

```bash
caffeinate -i uv run python -m experiments.e1_scale          # question 1, ~1 h (1M brute force is slow)
caffeinate -i uv run python -m experiments.e2_hnsw           # question 2, ~2-2.5 h, resumable
caffeinate -i uv run python -m experiments.e3_quantization   # question 3, ~1 h, resumable
caffeinate -i uv run python -m experiments.e4_dimensions     # question 4, ~40 min, resumable
uv run python -m experiments.plots                           # figures + README tables
```

The resumable scripts skip rows already in their CSV. Delete a CSV to measure that experiment
again.

**Optional: rebuild the query files.** Only needed if you change the queries. The query texts
were written once with an LLM; no script regenerates them. Embedding needs an OpenAI key
(`cp .env.example .env`, then fill it in); the ground truth needs `data/vectors.npy`.

```bash
uv run --env-file .env python -m prepare.embed_queries   # queries.jsonl -> embeddings.npy
uv run python -m prepare.ground_truth                     # -> ground_truth_{10k,100k,1m}.npy
```

## Repository layout

```
bench/         shared code: paths, data loading, Qdrant build, measurement
prepare/       one-time data download, query embedding, ground truth
experiments/   e1–e4 (parameter grid at the top of each file) and plots.py
queries/       1,000 queries, their embeddings and exact ground truth (committed)
results/       one CSV and one PNG per experiment, plus memory_tradeoff.png
PLAN.md        scope, measurement protocol and decisions
```

## License

[MIT](LICENSE)
