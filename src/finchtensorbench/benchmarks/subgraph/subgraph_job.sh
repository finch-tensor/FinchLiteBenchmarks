#!/usr/bin/env bash
# The Slurm jobs that run_subgraph.sh submits; not meant to be run by hand.
#
#   subgraph_job.sh setup CONFIG   install Julia, Finch.jl and Galley.jl and download
#                                  the data, once, before any task starts
#   subgraph_job.sh task  CONFIG   one array task: one shard of one dataset, for
#                                  Crow's Nest and then Galley.jl, on the same node
#   subgraph_job.sh merge CONFIG   merge the shards, compare the systems and plot
#
# CONFIG is the run's config.sh, written by run_subgraph.sh.
set -uo pipefail

mode=$1
# shellcheck source=/dev/null
source "$2"
cd "$ROOT" || exit 1
export JULIA
run() { pixi run python -m "finchtensorbench.benchmarks.subgraph.$1" "${@:2}"; }
common=(--runs "$RUNS" --timeout "$TIMEOUT" --memory-limit-gb "$MEMORY_GB")

case $mode in
setup)
    # Everything the tasks would otherwise race to install, compile or
    # download, by running one query of each dataset on each system.
    set -e
    pixi install
    for dataset in "${DATASETS[@]}"; do
        run subgraph_matching --dataset "$dataset" --configs "${CONFIGS[@]}" \
            --limit 1 --runs 1 --timeout "$TIMEOUT" --memory-limit-gb "$MEMORY_GB" \
            --no-plans --output "$RUN_DIR/setup/$dataset.csv" "${FINCH_ARGS[@]}"
        if ((GALLEY_JL)); then
            run galley_jl_subgraph --dataset "$dataset" --limit 1 --runs 1 \
                --timeout "$TIMEOUT" --memory-limit-gb "$MEMORY_GB" \
                --output "$RUN_DIR/setup/${dataset}_galleyjl.csv" "${GALLEY_ARGS[@]}"
        fi
    done
    ;;
task)
    task=${SLURM_ARRAY_TASK_ID:?not an array task}
    dataset=${DATASETS[task / SHARDS]:?array task $task has no dataset}
    shard=$((task % SHARDS))
    tag=$(printf "s%0${#SHARDS}dof%d" "$shard" "$SHARDS")
    echo "task $task: $dataset shard $shard/$SHARDS on $(hostname), job ${SLURM_JOB_ID:-?}"
    status=0
    # Each system's .done marks a shard that ran to the end (and not, say, into
    # the time limit), so the merge can tell a complete shard from a cut one.
    out="$RUN_DIR/shards/${dataset}_$tag"
    if run subgraph_matching --dataset "$dataset" --configs "${CONFIGS[@]}" \
            --shard "$shard/$SHARDS" "${common[@]}" --output "$out.csv" "${FINCH_ARGS[@]}"; then
        touch "$out.done"
    else
        status=1
    fi
    if ((GALLEY_JL)); then
        out="$RUN_DIR/shards/${dataset}_galleyjl_$tag"
        if run galley_jl_subgraph --dataset "$dataset" --shard "$shard/$SHARDS" \
                "${common[@]}" --output "$out.csv" "${GALLEY_ARGS[@]}"; then
            touch "$out.done"
        else
            status=1
        fi
    fi
    exit "$status"
    ;;
merge)
    status=0
    run merge_subgraph "$RUN_DIR" || status=1
    if ((GALLEY_JL)); then
        for dataset in "${DATASETS[@]}"; do
            if [[ -f $RUN_DIR/$dataset.csv && -f $RUN_DIR/${dataset}_galleyjl.csv ]]; then
                run compare_subgraph "$RUN_DIR/$dataset.csv" \
                    "$RUN_DIR/${dataset}_galleyjl.csv" --baseline galley.jl || status=1
            fi
        done
    fi
    # Each dataset's Crow's Nest CSV, then its Galley.jl one.
    merged=()
    for dataset in "${DATASETS[@]}"; do
        for csv in "$RUN_DIR/$dataset.csv" "$RUN_DIR/${dataset}_galleyjl.csv"; do
            [[ -f $csv ]] && merged+=("$csv")
        done
    done
    if ((${#merged[@]})); then
        run plot_subgraph_matching "${merged[@]}" --out "$RUN_DIR/boxplot.png" || status=1
    fi
    exit "$status"
    ;;
*)
    echo "unknown mode: $mode (setup, task or merge)" >&2
    exit 2
    ;;
esac
