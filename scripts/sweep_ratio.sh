#!/bin/bash
#SBATCH --job-name=hnet_sweep
#SBATCH --output=experiments/hnet_ratio_%A_%a.out
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --ntasks-per-node=1
#SBATCH --mem=64G
#SBATCH --gres=gpu:80gb:1
#SBATCH --partition=long
#SBATCH --time=48:00:00

source /network/scratch/d/diego.calanzone/diego_metacontroller/.venv/bin/activate
export HF_HOME=/home/mila/d/diego.calanzone/scratch/cache

RATIO_VALUES=(1 2 4 8 12)
RATIO_N=${RATIO_VALUES[$SLURM_ARRAY_TASK_ID]}

EXPERIMENT_DIR="experiments/hnet_ratio_N${RATIO_N}"
mkdir -p "$EXPERIMENT_DIR"

echo "=== HNet ratio sweep | N=${RATIO_N} | job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID} ==="

python train.py \
    --train_data data/train \
    --eval_data data/test \
    --ratio_n "$RATIO_N" \
    --run_seed 42 \
    --batch_size 256 \
    --lr 6e-4 \
    --weight_decay 0.01 \
    --d_model 512 \
    --encoder_depth 2 \
    --main_depth 8 \
    --decoder_depth 2 \
    --n_heads 8 \
    --ratio_loss_weight 0.03 \
    --state_loss_weight 1e-3 \
    --action_loss_weight 1.0 \
    --max_grad_norm 1.0 \
    --warmup_steps 1000 \
    --lr_min_ratio 0.1 \
    --eval_steps 500 \
    --save_steps 2000 \
    --use_wandb \
    --wandb_project "hnet_trajectory" \
    --wandb_group "hnet_ratio_sweep" \
    --checkpoint_dir "$EXPERIMENT_DIR"

echo "Finished with exit code $?"
