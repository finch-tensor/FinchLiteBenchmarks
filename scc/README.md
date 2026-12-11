# Full G-CARE aids run on the SCC

Runs all 780 aids subgraph-matching queries, each with every loop/logic orderer pair
(16 configurations) in scheduler and end-to-end mode. The work is split into 78 SGE
array tasks of 10 queries; each query runs in its own process with a 1-hour limit.

## What is in this zip

Unzip it at the root of `FinchLiteBenchmarks` (it overlays these paths):

- `scc/` - job script, batch runner, results summary.
- `src/finchlitebench/benchmarks/autoschedule/` - harness changes for G-CARE:
  `queries/gcare.py` (new), `queries/common.py` (`sparse_from_coords`),
  `spec.py` (`SPECS` lists), `initialization.py` (a failed configuration is skipped).
- `data/gcare/` - the aids graph, its 780 query files and their ground-truth counts
  (gitignored, so copy it over rather than relying on git).

## One-time setup

```bash
module load miniconda
conda activate ~/finch-env
pip install -e "path/to/finch-tensor-lite[julia]"
pip install -e path/to/FinchLiteBenchmarks --no-deps
pip install numpy matplotlib
python -c "import finch; from finch.compile_jl.julia import get_jl; get_jl()"
```

The last line installs Julia and Finch.jl; run it on a login node so jobs need no
downloads. Use the same Finch branch the benchmarks were tested on (`hn/loop-order-bnb`).

## Run

1. In `scc/run_gcare.sh`, set `#$ -P your_project` to your SCC project.
2. From the `scc/` folder:

```bash
mkdir -p logs
```

```bash
qsub run_gcare.sh
```

Settings live in the files: `BATCH_SIZE` and `QUERY_TIMEOUT` in `gcare_batch.py`
(keep `#$ -t 1-N` with N = ceil(780 / BATCH_SIZE)), and `QUERIES` in
`queries/gcare.py` to run a subset. To test first, submit one task:

```bash
qsub -t 1 run_gcare.sh
```

## Output

- One CSV per query: `src/finchlitebench/benchmarks/autoschedule/results/aids_*_raw.csv`.
  Rows are written after each configuration, so a timed-out query keeps what finished.
- Per-query logs in `scc/logs/<query>.log`; per-task status in `scc/logs/gcare_aids.o*`.
- Summary across all queries (wins and slowdown per orderer pair):

```bash
python summarize.py
```

This writes `scc/summary_end-to-end.{csv,png}` and `scc/summary_scheduler.{csv,png}`.
