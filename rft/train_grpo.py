"""Main entry point for GRPO reinforcement finetuning."""

import os
import sys
import logging
from pathlib import Path

import torch
import transformers

# Ensure project root is on path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "qwen-vl-finetune"))

from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoTokenizer,
    AutoProcessor,
)

from rft.argument import (
    RFTModelArguments,
    RFTDataArguments,
    GRPOArguments,
    RFTTrainingArguments,
)
from rft.data.prompt_dataset import PromptDataset
from rft.reward.composite import CompositeReward
from rft.trainer_grpo import GRPOTrainer

# Import set_model from the SFT training code
from qwenvl.train.train_qwen import set_model

local_rank = None


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def train():
    global local_rank

    parser = transformers.HfArgumentParser(
        (RFTModelArguments, RFTDataArguments, GRPOArguments, RFTTrainingArguments)
    )
    model_args, data_args, grpo_args, training_args = parser.parse_args_into_dataclasses()

    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        level=logging.INFO if local_rank in [-1, 0] else logging.WARN,
    )

    # Determine which checkpoint to load
    policy_path = model_args.sft_checkpoint or model_args.model_name_or_path

    rank0_print(f"Loading policy model from: {policy_path}")

    # Load policy model
    policy_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        policy_path,
        cache_dir=training_args.cache_dir,
        attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16 if training_args.bf16 else None,
    )
    policy_model.config.use_cache = False

    # Enable gradient checkpointing if requested
    if training_args.gradient_checkpointing:
        if hasattr(policy_model, "enable_input_require_grads"):
            policy_model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(_module, _input, output):
                output.requires_grad_(True)
            policy_model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    # Set trainable parameters using SFT utility
    set_model(model_args, policy_model)

    # Load frozen reference model
    rank0_print(f"Loading reference model from: {policy_path}")
    ref_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        policy_path,
        cache_dir=training_args.cache_dir,
        attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16 if training_args.bf16 else None,
    )
    ref_model.config.use_cache = False
    for p in ref_model.parameters():
        p.requires_grad = False
    ref_model.eval()

    # Load tokenizer and processor
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    processor = AutoProcessor.from_pretrained(
        model_args.model_name_or_path,
        min_pixels=data_args.min_pixels,
        max_pixels=data_args.max_pixels,
    )
    processor.image_processor.min_pixels = data_args.min_pixels
    processor.image_processor.max_pixels = data_args.max_pixels
    processor.image_processor.size["shortest_edge"] = data_args.min_pixels
    processor.image_processor.size["longest_edge"] = data_args.max_pixels

    # Build composite reward
    rank0_print("Building composite reward with V-JEPA2...")
    reward_fn = CompositeReward(
        format_weight=grpo_args.format_reward_weight,
        voxel_weight=grpo_args.voxel_reward_weight,
        vjepa2_weight=grpo_args.vjepa2_reward_weight,
        vjepa2_model_name=grpo_args.vjepa2_model_name,
        render_resolution=grpo_args.render_resolution,
        num_render_views=grpo_args.num_render_views,
    )

    # Build prompt dataset
    if data_args.prompt_file:
        train_dataset = PromptDataset(prompt_file=data_args.prompt_file)
    else:
        raise ValueError("--prompt_file is required for GRPO training")

    rank0_print(f"Training dataset: {len(train_dataset)} prompts")
    rank0_print(f"GRPO config: K={grpo_args.num_generations}, "
                f"kl_coeff={grpo_args.kl_coeff}, clip={grpo_args.clip_range}")

    # Create trainer and start training
    trainer = GRPOTrainer(
        policy_model=policy_model,
        ref_model=ref_model,
        reward_fn=reward_fn,
        processor=processor,
        tokenizer=tokenizer,
        grpo_args=grpo_args,
        training_args=training_args,
        train_dataset=train_dataset,
    )
    trainer.train()

    # Save final model
    rank0_print("Saving final model...")
    policy_model.save_pretrained(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)
    processor.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    train()
