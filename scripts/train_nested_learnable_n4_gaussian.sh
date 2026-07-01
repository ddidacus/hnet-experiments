#!/bin/bash
#SBATCH --job-name=hnet_nest_ln4_g
#SBATCH --output=experiments/hnet_nested_learnable_n4_gaussian_%j.out
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --ntasks-per-node=1
#SBATCH --mem=64G
#SBATCH --gres=gpu:80gb:1
#SBATCH --partition=long
#SBATCH --time=48:00:00

source /network/scratch/d/diego.calanzone/diego_metacontroller/.venv/bin/activate
export HF_HOME=/home/mila/d/diego.calanzone/scratch/cache

EXPERIMENT_DIR="experiments/hnet_nested_2lvl_learnable_N4_gaussian"
mkdir -p "$EXPERIMENT_DIR"

echo "=== HNet nested 2-level | learnable N (init=4) | Gaussian readout | job ${SLURM_JOB_ID} ==="

python train.py \
    --data_seed 42 \
    --ratio_n 4 \
    --learnable_ratio_n \
    --n_levels 2 \
    --run_seed 42 \
    --batch_size 256 \
    --lr 6e-4 \
    --weight_decay 0.01 \
    --d_model 512 \
    --encoder_depth 2 \
    --main_depth 8 \
    --decoder_depth 2 \
    --n_heads 8 \
    --total_steps 11000 \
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
    --wandb_group "hnet_gaussian_sweep" \
    --checkpoint_dir "$EXPERIMENT_DIR"

echo "Finished with exit code $?"
