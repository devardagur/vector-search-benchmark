# Plan: Vector Search Benchmark (Qdrant)

## Goal

Answer four practical questions about vector search with measured, reproducible numbers,
on a 16 GB Apple Silicon laptop:

1. **Scale** – Search slows down as data grows. How much faster is HNSW than brute force?
2. **Speed vs. accuracy** – How do `m`, `ef_construct` and `hnsw_ef` trade recall for speed?
3. **Memory** – How much RAM do scalar / binary quantization save, and what does rescoring win back?
4. **Dimensions** – Do we need all 1536 dimensions, or are 1024 / 512 / 256 enough?

This compares configurations of **one engine (Qdrant)**, not different databases.

## Fixed choices

| Item | Choice |
|---|---|
| Engine | Qdrant `v1.20.3` (Docker, telemetry off), `qdrant-client` 1.20 |
| Dataset | `Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M` |
| Embedding model | OpenAI `text-embedding-3-large`, 1536 dims |
| Distance | Cosine (vectors are normalized) |
| Queries | 1,000 generated queries, embedded with the same model |
| Ground truth | Exact top-100 neighbors, always computed at 1536 dims |
| Scale steps | 10K → 100K → 1M |
| Lower dimensions | Truncate 1536-dim vectors + re-normalize (Matryoshka); no re-embedding |
| Client | Single client, sequential queries, `qdrant-client` over gRPC |
| Tooling | Python + `uv`, `docker-compose`, matplotlib |
| Language | English everywhere (code, README, blog) |

## Repository layout

```
vector-search-benchmark/
├── README.md               # results summary, how to reproduce
├── PLAN.md                 # this file
├── CLAUDE.md               # working rules for Claude Code
├── pyproject.toml          # dependencies, locked in uv.lock
├── docker-compose.yml      # Qdrant, pinned version
├── .gitignore              # data/, qdrant_storage/, .venv/, .env
├── .env.example            # template for .env (OPENAI_API_KEY)
├── bench/                  # shared code (small modules, no framework)
│   ├── config.py           # paths only
│   ├── data.py             # load vectors, subsets, truncation
│   ├── qdrant.py           # create collection, upload, wait for index
│   └── measure.py          # run queries, recall, latency stats
├── prepare/                # run once, in order
│   ├── download_data.py
│   ├── embed_queries.py
│   └── ground_truth.py
├── experiments/            # parameter grid at the top of each file
│   ├── e1_scale.py
│   ├── e2_hnsw.py
│   ├── e3_quantization.py
│   ├── e4_dimensions.py
│   └── plots.py
├── queries/                # committed
│   ├── queries.jsonl       # id, text, type
│   ├── embeddings.npy      # 1000 x 1536 float32 (~6 MB)
│   └── ground_truth_{10k,100k,1m}.npy   # 1000 x 100 int32 (~400 KB each)
├── results/                # committed, per experiment: eN_name.csv + eN_name.png, plus memory_tradeoff.png
└── data/                   # NOT committed, downloaded dataset + .npy vectors
```

Conventions:

- Run everything as modules from the repo root, e.g.
  `uv run python -m prepare.download_data` or `uv run python -m experiments.e1_scale`.
  The repo root is then on the import path, so `import bench` works without packaging.
- Script names match experiment names (E1 → `e1_scale.py`).
- `bench/config.py` holds paths only; each experiment's parameter grid lives at the top of its own file.
- Running and plotting are separate: `plots.py` reads the CSVs, so figures can be redrawn without re-running.
  It also prints the README's Markdown tables from the CSVs, so no number is typed by hand.

## Data preparation

- Download the 26 parquet shards from Hugging Face (~9.5 GB) into `data/raw/`.
- Save vectors once as a single `float32` `.npy` file (1M × 1536 ≈ 6.1 GB), read with memmap;
  `_id`, `title`, `text` go to `data/corpus.parquet` in the same row order.
- Subsets: rows are stored in one fixed random permutation (seed 42), so 10K / 100K / 1M are
  simply the first N rows and smaller subsets are contained in larger ones.
  Row index = Qdrant point id = ground truth index.
- Lower dimensions: `v[:, :d]` then L2-normalize, computed on the fly.

## Queries

- 1,000 queries are generated with an LLM (Claude), written the way people search an
  encyclopedia, not copied from document text. Stored in `queries/queries.jsonl`
  as `{"id", "type", "topic", "text"}`, shuffled once (seed 42).
- Three types: `keyword` 400 (1–7 words, `"croatian painter"`), `question` 350
  (`"Who directed Psycho II?"`) and `descriptive` 250 (5–21 words, known-item style).
  Some are lowercase or have typos, as real queries do.
- Seven topics, weighted roughly like the corpus: person 280, place 220, work 150,
  science 130, organization 100, event 80, culture 40.
- Mix of specific long-tail entities (seen in a corpus sample) and broad, popular ones.
  Short, broad queries have many near-equal neighbours, which is what makes
  approximate search hard; documents reused as queries would make it look too easy.
- `prepare/embed_queries.py` embeds them with `text-embedding-3-large` (`dimensions=1536`).
  Needs `OPENAI_API_KEY`; ~12K tokens, well under one cent. Run once, results are committed,
  so others can reproduce without an API key.

## Ground truth

- Exact top-100 by dot product, computed in numpy in chunks (memory-safe on 16 GB).
- One file per subset size. Always uses 1536-dim vectors, also for the dimension experiment.
- Neighbours are crowded: at 1M the median score gap between the 10th and 11th neighbour
  is ~0.003 and about a quarter of queries have a gap below 0.001. Float32 rounding can
  swap such near-ties, so brute force in Qdrant may land just under recall 1.0.

## Measurement protocol (all experiments)

- Wait until the collection status is green (indexing finished) before measuring.
- 1 warm-up pass over all queries, then 3 measured passes.
- Latency: client-side `time.perf_counter()` per query → p50 / p95 / p99 in ms.
- QPS: queries / total wall time of a pass (single client).
- Recall@10: overlap of returned top-10 with ground-truth top-10.
- Build time: upload start → index green.
- RAM: physical memory (`Pss`, from `/proc/<pid>/smaps_rollup`) of the Qdrant process
  inside the container after the measured passes, plus a theoretical estimate.
  Not `/metrics`: its `memory_*` gauges cover only the allocator heap and miss the
  memory-mapped vector files (100K: heap 181 → 233 MB while 586 MB of vectors were loaded).
  Not `VmRSS`: Qdrant maps each vector file twice and exact search touches the second
  mapping, so VmRSS counts the same pages twice (100K: 1.15 → 1.75 GB after brute force,
  while Pss and `docker stats` stayed at ~1.15 GB).
- Indexing: `indexing_threshold` is set to 1 KB so every segment gets an HNSW graph.
  With Qdrant's default (10,000 KB) small segments, e.g. at 10K, stay unindexed and
  "HNSW" search would silently be brute force.
- Each result row records the Qdrant version and hardware.

### Result row (CSV columns)

`experiment, method, n, dims, m, ef_construct, hnsw_ef, quantization, on_disk, rescore, oversampling,
recall_at_10, p50_ms, p95_ms, p99_ms, qps, build_s, ram_mb, qdrant_version, hardware`

`method` is `hnsw` or `exact` (brute force); an empty `hnsw_ef` means Qdrant's default
(search ef = `ef_construct`).

## Experiments

### E1 – Scale: brute force vs. HNSW (question 1)

- Sizes: 10K, 100K, 1M.
- Configs: brute force (`exact=True`) vs. HNSW with Qdrant defaults.
- Figure: latency vs. dataset size, one line per method (recall shown as label).

### E2 – HNSW parameters (question 2)

- Size: **1M**, float32, all in RAM; same size as E3 and E4, so the chosen params carry over directly.
- Vary one build knob at a time around Qdrant's defaults (`m=16`, `ef_construct=100`, the E1 build):
  `m` ∈ {8, 16, 32} at `ef_construct=100`, and `ef_construct` ∈ {64, 100, 256} at `m=16`
  = 5 builds (~2–2.5 h estimated from E1's 15 min default 1M build).
- Each build searched with `hnsw_ef` ∈ {16, 32, 64, 128, 256, 512} = 30 result rows.
- Not a full grid: interactions (e.g. large `m` with small `ef_construct`) and `m=64`
  (a ~1.5–2 h build) are left out; the question is what each knob does relative to the default.
- The script is resumable: rows already in the CSV are skipped, so a crash costs at most one build.
- Pick for E3/E4: the cheapest build + `hnsw_ef` that reaches recall@10 ≥ 0.99.
- **Chosen (from `results/e2_hnsw.csv`): Qdrant's default build `m=16`, `ef_construct=100`,
  searched with `hnsw_ef=128`** (recall@10 0.9922, 147 QPS, 856 s build). The default build
  keeps E3/E4 builds short and leaves some recall margin for quantization and truncation.
  `16/256` at `hnsw_ef=64` is faster (0.9923, 195 QPS) but its build takes 2.4× longer;
  `32/100` at `hnsw_ef=64` sits exactly at 0.9900, too close to the threshold.
- Figures: recall vs. QPS curve per build (recall on a logit axis, since most points sit
  between 0.98 and 1.0); build time per build. RAM varies by only ~2%
  between builds, so it is reported in the table, not plotted.

### E3 – Quantization and rescoring (question 3)

- Size: 1M, HNSW params from E2: `m=16`, `ef_construct=100`, `hnsw_ef=128`.
- Five steps of compression (vector bytes per point; 1M × 1536 dims):

  | Config | Bits/dim | Vector size at 1M | vs. float32 | Originals |
  |---|---|---|---|---|
  | float32 (baseline) | 32 | ~6.1 GB | 1× | in RAM |
  | float16 (storage datatype) | 16 | ~3.1 GB | 2× | in RAM, only copy |
  | scalar int8 | 8 | ~1.5 GB | 4× | on disk |
  | binary 2-bit | 2 | ~0.4 GB | 16× | on disk |
  | binary 1-bit | 1 | ~0.2 GB | 32× | on disk |

  These are arithmetic, not measurements; the HNSW graph and Qdrant's own memory come on top.
- float16 is not quantization but a smaller storage type: a single copy, no rescoring.
  It answers "is halving precision enough?" It is recorded as `quantization=float16`.
- Quantized configs keep a second, compressed copy: quantized vectors pinned in RAM
  (`memory=pinned`), originals on disk (`memory=cold`). Quantization saves RAM, not disk.
- Quantized configs are searched with `rescore=off` (oversampling 1) and
  `rescore=on` × `oversampling` ∈ {1, 2, 4}. Without rescoring the extra candidates are
  still ranked by the quantized score, so oversampling is only varied with rescoring on.
- Oversampling is applied per segment: Qdrant searches each segment separately, each returns
  `limit × oversampling` candidates, and with rescoring the merge ranks all of them by exact
  score. So rescore ×1 already rescores 10 × (number of segments) candidates and raises recall.
  Checked at 100K, binary 1-bit, `hnsw_ef=128`, 300 queries: with 4 segments, recall 0.6837
  without rescoring vs. 0.9147 with rescore ×1 (top-10 set identical for 1% of queries);
  with all points in one segment, 0.6840 vs. 0.6840 (identical for 100%). The segment count
  of the 1M E3 collections was not recorded (Qdrant's default derives it from the CPU count).
- 5 builds, 2 + 3 × 4 = 14 result rows. Rescore and oversampling are search-time settings,
  so they need no rebuild. Resumable like E2.
- Qdrant is restarted after each build, before searching. Pages written during a build stay
  mapped in the Qdrant process and count in `Pss`, so on-disk configs would look bigger than
  they are (100K binary 2-bit: 765 MB right after build, 500 MB after restart and search).
  After a restart the collection reports grey until an (empty) collection update triggers
  the optimizers; the script sends one and waits for green. E1/E2 were measured without a
  restart, so their float32 RAM can differ slightly from E3's baseline.
- Rescoring reads originals from disk; the pages it touches enter the page cache and count
  in `Pss`, so measured RAM can grow with rescoring. Read the RAM column with that in mind.
- Left out: 1.5-bit binary, asymmetric query encoding, product quantization.
- Figure: two panels with one row per config. RAM bars (before rescoring, plus the rescoring
  upper bound in a lighter shade) and recall per search setting, each setting on its own
  sub-row and recall on a logit axis, since several settings land at almost the same recall. Latency is in the table only:
  all quantized configs land at 2.5–2.9 ms, where Docker/gRPC overhead dominates.

### E4 – Dimensions (question 4)

- Size: 1M, same HNSW params as E3 (`m=16`, `ef_construct=100`, `hnsw_ef=128`), float32.
- Dims: 1536, 1024, 512, 256. Recall measured against the 1536-dim ground truth.
- Figure: recall and RAM vs. dimensions.
- Combined figure `memory_tradeoff.png`: E3 (one point per config: the first search setting
  reaching recall 0.99, else its best) and E4 on one RAM-vs-recall chart. It answers "at the
  same RAM budget, compress the numbers or cut dimensions?" E3 points sit at the RAM measured
  before any rescoring, the same kind of number as E4's; the rescoring upper bound is in the
  labels. Otherwise binary 1-bit (shown at x4) would look bigger than binary 2-bit (at x2).

## Steps

Each step ends with something committed and checked before moving on.

| # | Step | Output | Done when |
|---|---|---|---|
| 0 | Repo setup | own `git init`, `pyproject.toml`, `uv.lock`, `docker-compose.yml`, `.gitignore`, `CLAUDE.md` | Qdrant runs, client connects |
| 1 | Data + queries + ground truth | `data/`, `queries/` (incl. ground truth) | Shapes correct, vectors normalized, ground truth matches a full sort |
| 2 | E1 scale | `results/e1_scale.csv` | RAM metric rises with loaded data; brute force recall ≈ 1.0 |
| 3 | E2 HNSW params | `results/e2_hnsw.csv` | 30 rows on 1M; recall rises and QPS falls with `hnsw_ef` |
| 4 | E3 quantization | `results/e3_quantization.csv` | 14 rows on 1M; RAM drop measured, not only estimated |
| 5 | E4 dimensions | `results/e4_dimensions.csv` | All 4 dims measured |
| 6 | Plots + README | `results/*.png`, README results | Reproducible from a clean clone |

## Constraints and risks

- **RAM (16 GB):** set Docker Desktop memory to ~10–12 GB. The float32 1M baseline is close to
  the limit; this is part of the story for E3.
- **Disk:** dataset download + `.npy` + Qdrant storage need roughly 25–30 GB of free space.
- **Time:** a 1M HNSW build takes ~15 min with defaults (E1) and longer with larger `m` /
  `ef_construct`; hence E2 varies one knob at a time instead of a full grid.
- **Docker on macOS:** runs in a VM, so absolute latencies are higher than on Linux.
  Relative comparisons stay valid; the README will say so.
- **On-disk vectors:** rescoring reads originals from disk; page cache affects latency.
  Warm-up pass handles this, and the README will note it.

## Out of scope

- Other vector databases, product quantization, concurrent load tests,
  filtered search, cloud hardware.
