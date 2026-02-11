#!/bin/bash
#SBATCH -J GRPO_7B
#SBATCH -p your_partition
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --output=grpo_7b.out

# Distributed training configuration
export PATH="$CONDA_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"

export OMP_NUM_THREADS=8
export NCCL_DEBUG=INFO
export NUM_GPUS=8
export NNODES=1
MASTER_ADDR=$(scontrol show hostname $SLURM_JOB_NODELIST | head -n1)
MASTER_PORT=$((RANDOM % 101 + 20000))

# DeepSpeed configuration (Zero2 for separate policy + ref models)
deepspeed=./rft/scripts/zero2_rft.json

# Model configuration
llm=Qwen/Qwen2.5-VL-7B-Instruct
sft_ckpt=./pretrain/vlm  # Path to your SFT checkpoint

# Training hyperparameters (10x lower LR than SFT)
lr=5e-7
batch_size=1
grad_accum_steps=16

# GRPO-specific
num_generations=4
kl_coeff=0.05
clip_range=0.2
temperature=0.7
max_new_tokens=4096

# Reward weights
vjepa2_reward_weight=1.0
format_reward_weight=0.5
voxel_reward_weight=0.5

# V-JEPA2 config
vjepa2_model_name=facebook/vjepa2
render_resolution=256
num_render_views=4

# Training entry point
entry_file=rft/train_grpo.py

# Dataset
prompt_file=./dataset/rft_prompts.json  # Your prompt-only JSON file

# Output configuration
run_name="grpo-7b-vjepa2"
output_dir=./output_grpo_7b

# Training arguments
args="
    --deepspeed ${deepspeed} \
    --model_name_or_path ${llm} \
    --sft_checkpoint ${sft_ckpt} \
    --tune_mm_vision False \
    --tune_mm_mlp True \
    --tune_mm_llm True \
    --bf16 \
    --prompt_file ${prompt_file} \
    --max_pixels 262144 \
    --min_pixels 65536 \
    --output_dir ${output_dir} \
    --num_train_epochs 3 \
    --per_device_train_batch_size ${batch_size} \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps ${grad_accum_steps} \
    --eval_strategy no \
    --save_strategy steps \
    --save_steps 100 \
    --save_total_limit 2 \
    --learning_rate ${lr} \
    --weight_decay 0 \
    --warmup_ratio 0.03 \
    --max_grad_norm 1 \
    --lr_scheduler_type cosine \
    --logging_steps 1 \
    --model_max_length 8192 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --run_name ${run_name} \
    --report_to wandb \
    --num_generations ${num_generations} \
    --kl_coeff ${kl_coeff} \
    --clip_range ${clip_range} \
    --temperature ${temperature} \
    --max_new_tokens ${max_new_tokens} \
    --vjepa2_reward_weight ${vjepa2_reward_weight} \
    --format_reward_weight ${format_reward_weight} \
    --voxel_reward_weight ${voxel_reward_weight} \
    --vjepa2_model_name ${vjepa2_model_name} \
    --render_resolution ${render_resolution} \
    --num_render_views ${num_render_views} \
    --rollout_batch_size 4 \
    --grpo_epochs 1"

# Launch training
torchrun --nproc_per_node=${NUM_GPUS} \
         --nnodes=${NNODES} \
         --master_addr=${MASTER_ADDR} \
         --master_port=${MASTER_PORT} \
         ${entry_file} ${args}
