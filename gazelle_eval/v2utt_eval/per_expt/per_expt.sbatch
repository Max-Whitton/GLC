#!/bin/bash
# Per-experiment v2utt vs v2utt_speech scores (per_expt.py) for one split on one CPU node:
#   sbatch --export=ALL,SPLIT=val_kid per_expt.sbatch   -> per_expt_<split>.csv
#SBATCH -J v2-per-expt
#SBATCH -p spr
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -A CDA26011
#SBATCH -o /work2/11913/maxwh/stampede3/runs/v2utt_eval/per_expt/%x-%j.out
export LD_LIBRARY_PATH=/opt/apps/python/3.12.11/lib:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
/work2/11913/maxwh/stampede3/envs/fixation/bin/python /work2/11913/maxwh/stampede3/runs/v2utt_eval/per_expt/per_expt.py 100 ${SPLIT:?set SPLIT}
