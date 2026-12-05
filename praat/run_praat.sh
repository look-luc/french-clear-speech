#!/bin/bash
#SBATCH --partition=amilan
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/projects/%u/french-clear-speech/logs/%j.log
#SBATCH --job-name=french_clear_speech
#SBATCH --account=ucb-general
#SBATCH --mail-type=END,FAIL

mkdir -p /scratch/alpine/$USER/audio/output

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export SCRATCH="${SCRATCH:-/scratch/alpine/$USER}"
export TMPDIR="${TMPDIR:-$SCRATCH/tmp}"
mkdir -p "$TMPDIR"

cd /projects/$USER/french-clear-speech

if [ -f .env ]; then
    set -a
    source .env
    set +a
fi

module purge
module load uv
uv sync

uv run python run_praat_dataset.py
