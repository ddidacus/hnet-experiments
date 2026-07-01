#!/bin/bash
#SBATCH --job-name=hnet_datagen
#SBATCH --output=experiments/hnet_datagen_%j.out
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --ntasks-per-node=1
#SBATCH --mem=32G
#SBATCH --partition=long
#SBATCH --time=12:00:00

source /network/scratch/d/diego.calanzone/diego_metacontroller/.venv/bin/activate

mkdir -p experiments

echo "=== Generating train dataset | job ${SLURM_JOB_ID} ==="
python generate_dataset.py --output_dir data/train --mode train --num_trajectories 3000000 --num_workers 6

echo "=== Generating test dataset ==="
python generate_dataset.py --output_dir data/test --mode test --num_trajectories 10000 --num_workers 6

echo "Finished with exit code $?"
