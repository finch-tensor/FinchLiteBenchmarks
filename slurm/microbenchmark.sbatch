#!/usr/bin/env bash
#SBATCH -J crowsnest-micro
#SBATCH -A gts-wahrens6
#SBATCH -q inferno
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 06:00:00
#SBATCH -o logs/%x_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge

export THREADS=1
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

MB=src/finchtensorbench/benchmarks/microbenchmarks

case $SLURM_ARRAY_TASK_ID in
  0) srun --cpu-bind=cores pixi run -e default    python $MB/run_finch.py      --output graph/scripts/finch_result.csv ;;
  1) srun --cpu-bind=cores pixi run -e galley     python $MB/run_galley.py     --output graph/scripts/galley_result.csv ;;
  2) srun --cpu-bind=cores pixi run -e scorch     python $MB/run_scorch.py     --output graph/scripts/scorch_result.csv ;;
  3) srun --cpu-bind=cores pixi run -e sparseauto python $MB/run_sparseauto.py --output graph/scripts/sparseauto_result.csv ;;
  4) srun --cpu-bind=cores pixi run -e default    python -m finchtensorbench.benchmarks.stats_comparison ;;
esac
#!/usr/bin/env bash
#SBATCH -J crowsnest-micro
#SBATCH -A gts-wahrens6
#SBATCH -q inferno
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 06:00:00
#SBATCH -o logs/%x_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge

export THREADS=1
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

MB=src/finchtensorbench/benchmarks/microbenchmarks

case $SLURM_ARRAY_TASK_ID in
  0) srun --cpu-bind=cores pixi run -e default    python $MB/run_finch.py      --output graph/scripts/finch_result.csv ;;
  1) srun --cpu-bind=cores pixi run -e galley     python $MB/run_galley.py     --output graph/scripts/galley_result.csv ;;
  2) srun --cpu-bind=cores pixi run -e scorch     python $MB/run_scorch.py     --output graph/scripts/scorch_result.csv ;;
  3) srun --cpu-bind=cores pixi run -e sparseauto python $MB/run_sparseauto.py --output graph/scripts/sparseauto_result.csv ;;
  4) srun --cpu-bind=cores pixi run -e default    python -m finchtensorbench.benchmarks.stats_comparison ;;
esac
