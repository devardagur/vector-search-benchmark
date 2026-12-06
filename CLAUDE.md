# CLAUDE.md

Benchmark of vector search tuning in Qdrant (HNSW, quantization, embedding dimensions) on
DBpedia 1M with OpenAI `text-embedding-3-large` vectors. Public repo plus a blog post.

**Read `PLAN.md` first.** It is the source of truth for scope, experiments, measurement
protocol and step order. If a change affects the plan, update `PLAN.md` in the same change.

## Commands

```bash
docker compose up -d                          # start Qdrant (REST 6333, gRPC 6334)
uv sync                                       # install dependencies
uv run python -m prepare.download_data        # run any script as a module from repo root
uv run python -m experiments.e1_scale
```

## Rules

- Work step by step in the order of the plan's step table; finish and check one step before the next.
- Keep it simple: small modules, no framework, no abstractions beyond what a step needs.
- Add a dependency only in the step that needs it (`uv add ...`).
- Everything in English: code, comments, docs, commit messages.
- Run scripts as modules (`python -m ...`) from the repo root so `import bench` works.
- `bench/config.py` holds paths only; each experiment's parameter grid lives at the top of its file.
- Experiments write CSVs to `results/`; `experiments/plots.py` draws PNGs from those CSVs.
- Commit `queries/` and `results/`; never commit `data/`, `qdrant_storage/` or `.env`.
- Measure, don't estimate: every number in the README must come from a CSV in `results/`.

## Environment

- Apple Silicon, 16 GB RAM; Qdrant runs in Docker Desktop (set its memory to ~10–12 GB).
- Qdrant server version is pinned in `docker-compose.yml`; client version in `uv.lock`.
- `OPENAI_API_KEY` is only needed for `prepare.embed_queries`; copy `.env.example` to `.env`, fill it in and run with `uv run --env-file .env ...`.
