#!/usr/bin/env bash
#SBATCH -J crowsnest-subgraph
#SBATCH -A gts-wahrens6
#SBATCH -q inferno
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 03:00:00
#SBATCH -o logs/%x_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
export PYTHONUNBUFFERED=1

SG=finchtensorbench.benchmarks.subgraph

case $SLURM_ARRAY_TASK_ID in
  0) pixi run python -m $SG.subgraph_matching --dataset dblp    --configs galley-lp --jobs 4 --memory-limit-gb 16 --output-dir graph/subgraph_matching/dblp_crowsnest ;;
  1) pixi run python -m $SG.subgraph_matching --dataset youtube --configs galley-lp --jobs 4 --memory-limit-gb 16 --output-dir graph/subgraph_matching/youtube_crowsnest ;;
  2) pixi run python -m $SG.galley_jl_subgraph --dataset dblp    --julia "julia +1.11" --jobs 4 --memory-limit-gb 16 --out-dir graph/subgraph_matching/dblp_galleyjl ;;
  3) pixi run python -m $SG.galley_jl_subgraph --dataset youtube --julia "julia +1.11" --jobs 4 --memory-limit-gb 16 --out-dir graph/subgraph_matching/youtube_galleyjl ;;
esac
