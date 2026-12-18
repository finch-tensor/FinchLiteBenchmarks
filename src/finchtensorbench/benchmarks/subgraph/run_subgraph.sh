#!/usr/bin/env bash
# Run the subgraph-matching benchmark on a Slurm cluster, as a job array in
# which every task has a node to itself (sbatch --exclusive).
#
#   src/finchtensorbench/benchmarks/subgraph/run_subgraph.sh [options] [-- subgraph_matching args]
#   src/finchtensorbench/benchmarks/subgraph/run_subgraph.sh -d "dblp youtube" -c galley-lp -g \
#       -s "--account=ACCOUNT --qos=QOS --constraint=FEATURE"
#
#   -d "DATASETS"  datasets [dblp youtube]
#   -c "CONFIGS"   Crow's Nest scheduler configs [galley-lp]
#   -g             also run Galley.jl, on the same queries and nodes (needs Julia
#                  1.11: set JULIA, e.g. JULIA="julia +1.11")
#   -n N           array tasks per dataset; task I runs every Nth query from the
#                  Ith, so N = the number of queries gives one query per task [12]
#   -r RUNS        timed runs per query, for both systems [5]
#   -T SECONDS     per-query limit on the cold first call, and on the timed
#                  calls, for both systems [600]
#   -m GB          memory limit per query, for both systems [16]
#   -t TIME        Slurm time limit per array task [08:00:00]
#   -s "OPTIONS"   more sbatch options for every job: account, QOS or partition,
#                  and a --constraint so that every task gets the same node type
#   -a "ARGS"      more arguments for galley_jl_subgraph
#   -o DIR         where the run's directory goes [graph/subgraph_matching]
#   -- ARGS        more arguments for subgraph_matching
#
# Three jobs are submitted: a setup job (installs Julia, Finch.jl and Galley.jl
# and downloads the data, so the tasks don't race to), the array (one task per
# dataset and shard: Crow's Nest, then Galley.jl, each query run alone on the
# whole node), and a merge job once the array is done (merges the shards,
# checks that none is missing or cut short, compares the systems and plots).
# Everything goes in DIR/run_<time>/: config.sh and run_info.txt (what was run),
# slurm/ (job logs), shards/ (each task's CSVs, plans and logs), and the merged
# <dataset>.csv, <dataset>_galleyjl.csv and boxplot.png.
set -euo pipefail
command_line=$(printf "%q " "$0" "$@")

datasets="dblp youtube"
configs="galley-lp"
galley_jl=0
shards=12
runs=5
timeout=600
memory_gb=16
task_time=08:00:00
sbatch_options=""
galley_args=""
out_dir=graph/subgraph_matching

while getopts "d:c:gn:r:T:m:t:s:a:o:" opt; do
    case $opt in
        d) datasets=$OPTARG ;;
        c) configs=$OPTARG ;;
        g) galley_jl=1 ;;
        n) shards=$OPTARG ;;
        r) runs=$OPTARG ;;
        T) timeout=$OPTARG ;;
        m) memory_gb=$OPTARG ;;
        t) task_time=$OPTARG ;;
        s) sbatch_options=$OPTARG ;;
        a) galley_args=$OPTARG ;;
        o) out_dir=$OPTARG ;;
        *) sed -n '2,33p' "$0"; exit 2 ;;
    esac
done
shift $((OPTIND - 1))

command -v sbatch >/dev/null || { echo "sbatch not found: run this on a Slurm login node" >&2; exit 1; }
[[ $shards =~ ^[1-9][0-9]*$ ]] || { echo "-n must be a positive integer" >&2; exit 2; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$ROOT"
JOB="$ROOT/src/finchtensorbench/benchmarks/subgraph/subgraph_job.sh"
[[ $out_dir == /* ]] || out_dir="$ROOT/$out_dir"
RUN_DIR="$out_dir/run_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"/{slurm,shards,setup}

# The run's settings, which every job reads.
read -ra DATASETS <<< "$datasets"
read -ra CONFIGS <<< "$configs"
read -ra GALLEY_ARGS <<< "$galley_args"
FINCH_ARGS=("$@")
SHARDS=$shards RUNS=$runs TIMEOUT=$timeout MEMORY_GB=$memory_gb GALLEY_JL=$galley_jl
JULIA=${JULIA:-julia}
declare -p ROOT RUN_DIR DATASETS CONFIGS SHARDS RUNS TIMEOUT MEMORY_GB GALLEY_JL \
    JULIA FINCH_ARGS GALLEY_ARGS > "$RUN_DIR/config.sh"

# What was run, for VERSIONS.md and for anyone reading the results later.
{
    echo "submitted   $(date -Iseconds) from $(hostname)"
    echo "command     $command_line"
    echo "harness     $(git rev-parse HEAD)$(git diff --quiet HEAD || echo ' (with uncommitted changes)')"
    echo "pixi.lock   $(git hash-object pixi.lock)"
    echo "finch       $(sed -n '/name: finch-tensor$/{n;s/ *version: //p;q;}' pixi.lock)"
    echo "sbatch      --exclusive --mem=0 --time=$task_time $sbatch_options"
} > "$RUN_DIR/run_info.txt"

read -ra options <<< "$sbatch_options"
submit() { sbatch --parsable "${options[@]}" "$@" | cut -d';' -f1; }
tasks=$((${#DATASETS[@]} * shards))

setup=$(submit --job-name=subgraph-setup --time=02:00:00 \
    --output="$RUN_DIR/slurm/setup-%j.out" "$JOB" setup "$RUN_DIR/config.sh")
# Each task gets a whole node (--exclusive, and all its memory with --mem=0), so
# nothing else runs beside its queries.
array=$(submit --job-name=subgraph --array="0-$((tasks - 1))" \
    --exclusive --nodes=1 --ntasks=1 --mem=0 --time="$task_time" \
    --dependency="afterok:$setup" --output="$RUN_DIR/slurm/task-%A_%a.out" \
    "$JOB" task "$RUN_DIR/config.sh")
merge=$(submit --job-name=subgraph-merge --time=00:30:00 \
    --dependency="afterany:$array" --output="$RUN_DIR/slurm/merge-%j.out" \
    "$JOB" merge "$RUN_DIR/config.sh")

echo "setup $setup -> array $array ($tasks tasks: ${#DATASETS[@]} datasets x $shards shards) -> merge $merge"
echo "results in $RUN_DIR"
