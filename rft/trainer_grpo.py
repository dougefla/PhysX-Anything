"""GRPO Trainer for VLM reinforcement finetuning."""

import os
import sys
import math
import logging
from typing import Dict, List, Optional
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image

# Import monkey-patches from qwen-vl-finetune
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "qwen-vl-finetune"))

import qwenvl.train.trainer  # applies create_optimizer monkey-patch
from qwenvl.train.trainer import replace_qwen2_vl_attention_class

from rft.utils.generation import generate_full_completion
from rft.reward.composite import CompositeReward

logger = logging.getLogger(__name__)


class GRPOTrainer:
    """Group Relative Policy Optimization trainer for multi-turn VLM generation.

    Generates K completions per prompt, scores them with a composite reward,
    normalizes advantages within each group, and applies clipped policy gradient
    with KL penalty.
    """

    def __init__(
        self,
        policy_model,
        ref_model,
        reward_fn: CompositeReward,
        processor,
        tokenizer,
        grpo_args,
        training_args,
        train_dataset,
    ):
        self.policy_model = policy_model
        self.ref_model = ref_model
        self.reward_fn = reward_fn
        self.processor = processor
        self.tokenizer = tokenizer
        self.grpo_args = grpo_args
        self.training_args = training_args
        self.train_dataset = train_dataset

        self.device = policy_model.device
        self.global_step = 0

    def generate_completions(
        self, images: List[Image.Image], prompt_texts: List[str]
    ) -> List[List[Dict]]:
        """Generate K completions per prompt.

        Returns:
            List (batch) of List (K completions) of dicts with keys:
                basic_info, part_voxels, num_parts
        """
        self.policy_model.eval()
        all_completions = []
        for image, prompt_text in zip(images, prompt_texts):
            completions_k = []
            for _ in range(self.grpo_args.num_generations):
                completion = generate_full_completion(
                    self.policy_model,
                    self.processor,
                    image,
                    prompt_text,
                    temperature=self.grpo_args.temperature,
                    max_new_tokens=self.grpo_args.max_new_tokens,
                    max_parts=self.grpo_args.max_parts,
                )
                completions_k.append(completion)
            all_completions.append(completions_k)
        self.policy_model.train()
        return all_completions

    def compute_rewards(
        self, images: List[Image.Image], completions: List[List[Dict]]
    ) -> torch.Tensor:
        """Score all completions using the composite reward.

        Returns:
            (batch_size, K) tensor of rewards.
        """
        batch_size = len(completions)
        K = self.grpo_args.num_generations
        rewards = torch.zeros(batch_size, K, device=self.device)

        for i, (image, comps) in enumerate(zip(images, completions)):
            for k, comp in enumerate(comps):
                voxel_texts = [comp["part_voxels"].get(p, "") for p in range(comp["num_parts"])]
                reward = self.reward_fn.compute(image, comp["basic_info"], voxel_texts)
                rewards[i, k] = reward

        return rewards

    def compute_log_probs(
        self, model, input_ids: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """Compute per-token log probabilities for completion tokens.

        Args:
            model: The language model.
            input_ids: (1, seq_len) input token ids.
            labels: (1, seq_len) with -100 for prompt tokens, token ids for completion.

        Returns:
            (num_completion_tokens,) tensor of log probs.
        """
        with torch.no_grad() if not model.training else torch.enable_grad():
            outputs = model(input_ids=input_ids, labels=labels)
            logits = outputs.logits  # (1, seq_len, vocab_size)

        # Shift for autoregressive: predict token t from position t-1
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        # Extract only completion token positions (labels != -100)
        mask = shift_labels != -100
        if not mask.any():
            return torch.tensor(0.0, device=self.device)

        log_probs = F.log_softmax(shift_logits, dim=-1)
        token_log_probs = log_probs.gather(2, shift_labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        # Zero out non-completion tokens and extract
        completion_log_probs = token_log_probs * mask.float()
        return completion_log_probs[mask]

    def compute_kl_divergence(
        self, policy_logprobs: torch.Tensor, ref_logprobs: torch.Tensor
    ) -> torch.Tensor:
        """Token-level KL divergence: mean of (policy_lp - ref_lp)."""
        kl = policy_logprobs - ref_logprobs
        return kl.mean()

    def _tokenize_completion(self, image: Image.Image, prompt_text: str, completion: Dict):
        """Tokenize a full multi-turn completion into input_ids and labels.

        Labels are -100 for prompt/question tokens and token ids for assistant responses.
        """
        from qwen_vl_utils import process_vision_info

        # Build full message sequence
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt_text},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": completion["basic_info"]}],
            },
        ]
        # Add voxel turns
        for part_id in range(completion["num_parts"]):
            question = (
                f"Based on the structured description of l_{part_id}, generate its 3D voxel grid "
                f"in the following format (voxel grid=32, use numbers from 0 to 32767, "
                f"merge maximal consecutive runs: 199...216 -> 199-216): "
                f"184 198 199-216 230-237..."
            )
            messages.append({"role": "user", "content": [{"type": "text", "text": question}]})
            messages.append({
                "role": "assistant",
                "content": [{"type": "text", "text": completion["part_voxels"].get(part_id, "")}],
            })

        # Tokenize full conversation
        text_prompt = self.processor.apply_chat_template(messages, tokenize=False)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text_prompt],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        input_ids = inputs["input_ids"].to(self.device)

        # Build labels: mask everything except assistant content
        # For simplicity, tokenize just the user/system parts and mask them
        prompt_only_messages = [messages[0]]  # just user message
        prompt_text_only = self.processor.apply_chat_template(
            prompt_only_messages, tokenize=False, add_generation_prompt=True
        )
        prompt_inputs = self.processor(
            text=[prompt_text_only],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        prompt_len = prompt_inputs["input_ids"].shape[1]

        labels = input_ids.clone()
        labels[:, :prompt_len] = -100

        return input_ids, labels

    def training_step(self, batch) -> torch.Tensor:
        """Single GRPO training step.

        1. Generate K completions per prompt
        2. Score with composite reward
        3. Normalize advantages within each group
        4. Compute policy gradient with clipping + KL penalty
        """
        images = batch["images"]
        prompt_texts = batch["prompt_texts"]
        batch_size = len(images)
        K = self.grpo_args.num_generations

        # Step 1: Generate completions
        completions = self.generate_completions(images, prompt_texts)

        # Step 2: Compute rewards
        rewards = self.compute_rewards(images, completions)  # (B, K)

        # Step 3: Normalize advantages within group
        mean_r = rewards.mean(dim=1, keepdim=True)
        std_r = rewards.std(dim=1, keepdim=True).clamp(min=1e-8)
        advantages = (rewards - mean_r) / std_r  # (B, K)

        # Step 4: Compute policy gradient loss
        total_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        num_valid = 0

        for i in range(batch_size):
            for k in range(K):
                comp = completions[i][k]
                adv = advantages[i, k]

                # Tokenize the completion
                input_ids, labels = self._tokenize_completion(
                    images[i], prompt_texts[i], comp
                )

                # Truncate to model_max_length
                max_len = self.training_args.model_max_length
                if input_ids.shape[1] > max_len:
                    input_ids = input_ids[:, :max_len]
                    labels = labels[:, :max_len]

                # Policy log probs (with grad)
                self.policy_model.train()
                policy_outputs = self.policy_model(input_ids=input_ids, labels=labels)
                policy_logits = policy_outputs.logits[:, :-1, :]
                shift_labels = labels[:, 1:]
                mask = shift_labels != -100
                if not mask.any():
                    continue

                policy_log_probs = F.log_softmax(policy_logits, dim=-1)
                policy_token_lp = policy_log_probs.gather(
                    2, shift_labels.clamp(min=0).unsqueeze(-1)
                ).squeeze(-1)

                # Reference log probs (no grad)
                with torch.no_grad():
                    ref_outputs = self.ref_model(input_ids=input_ids, labels=labels)
                    ref_logits = ref_outputs.logits[:, :-1, :]
                    ref_log_probs = F.log_softmax(ref_logits, dim=-1)
                    ref_token_lp = ref_log_probs.gather(
                        2, shift_labels.clamp(min=0).unsqueeze(-1)
                    ).squeeze(-1)

                # Per-token ratio for clipping
                ratio = torch.exp(policy_token_lp - ref_token_lp.detach())
                clipped_ratio = ratio.clamp(
                    1.0 - self.grpo_args.clip_range,
                    1.0 + self.grpo_args.clip_range,
                )

                # Policy gradient: min of clipped and unclipped, weighted by advantage
                pg_loss = -torch.min(ratio * adv, clipped_ratio * adv)
                pg_loss = (pg_loss * mask.float()).sum() / mask.float().sum()

                # KL penalty
                kl = (policy_token_lp - ref_token_lp.detach()) * mask.float()
                kl_loss = self.grpo_args.kl_coeff * kl.sum() / mask.float().sum()

                total_loss = total_loss + pg_loss + kl_loss
                num_valid += 1

        if num_valid > 0:
            total_loss = total_loss / num_valid

        return total_loss

    def train(self):
        """Outer training loop with gradient accumulation, logging, and checkpointing."""
        replace_qwen2_vl_attention_class()

        dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.training_args.rollout_batch_size,
            shuffle=True,
            collate_fn=self._collate_fn,
            num_workers=0,
        )

        optimizer = torch.optim.AdamW(
            [p for p in self.policy_model.parameters() if p.requires_grad],
            lr=self.training_args.learning_rate,
            weight_decay=self.training_args.weight_decay,
        )

        grad_accum_steps = self.training_args.gradient_accumulation_steps
        max_steps = self.training_args.max_steps
        num_epochs = self.training_args.num_train_epochs

        self.policy_model.train()
        logger.info(f"Starting GRPO training: {num_epochs} epochs, grad_accum={grad_accum_steps}")

        for epoch in range(int(num_epochs)):
            for step, batch in enumerate(dataloader):
                for grpo_epoch in range(self.training_args.grpo_epochs):
                    loss = self.training_step(batch)
                    scaled_loss = loss / grad_accum_steps
                    scaled_loss.backward()

                    if (step + 1) % grad_accum_steps == 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.policy_model.parameters(),
                            self.training_args.max_grad_norm,
                        )
                        optimizer.step()
                        optimizer.zero_grad()
                        self.global_step += 1

                        if self.global_step % self.training_args.logging_steps == 0:
                            logger.info(
                                f"Step {self.global_step} | Epoch {epoch} | Loss {loss.item():.4f}"
                            )

                        if (
                            self.training_args.save_steps > 0
                            and self.global_step % self.training_args.save_steps == 0
                        ):
                            self._save_checkpoint()

                if max_steps > 0 and self.global_step >= max_steps:
                    break
            if max_steps > 0 and self.global_step >= max_steps:
                break

        self._save_checkpoint()
        logger.info("GRPO training complete.")

    def _save_checkpoint(self):
        """Save model checkpoint."""
        output_dir = os.path.join(
            self.training_args.output_dir, f"checkpoint-{self.global_step}"
        )
        os.makedirs(output_dir, exist_ok=True)
        self.policy_model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        logger.info(f"Checkpoint saved to {output_dir}")

    @staticmethod
    def _collate_fn(samples):
        """Collate PromptDataset samples into a batch dict."""
        return {
            "images": [s["image"] for s in samples],
            "prompt_texts": [s["prompt_text"] for s in samples],
            "sample_ids": [s["sample_id"] for s in samples],
        }
