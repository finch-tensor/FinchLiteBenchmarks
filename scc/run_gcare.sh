#!/bin/bash -l
# SGE array job: each task runs BATCH_SIZE G-CARE aids queries (see gcare_batch.py).
#$ -P your_project
#$ -N gcare_aids
#$ -t 1-78
#$ -l h_rt=48:00:00
#$ -pe omp 4
#$ -l mem_per_core=8G
#$ -j y
#$ -o logs/

module load miniconda
conda activate ~/finch-env
cd "$SGE_O_WORKDIR"
python gcare_batch.py
