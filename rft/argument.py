import transformers
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RFTModelArguments:
    model_name_or_path: Optional[str] = field(default="Qwen/Qwen2.5-VL-7B-Instruct")
    sft_checkpoint: Optional[str] = field(
        default=None,
        metadata={"help": "Path to SFT checkpoint to initialize policy and ref models"},
    )
    tune_mm_llm: bool = field(default=True)
    tune_mm_mlp: bool = field(default=True)
    tune_mm_vision: bool = field(default=False)


@dataclass
class RFTDataArguments:
    dataset_use: str = field(default="")
    max_pixels: int = field(default=262144)
    min_pixels: int = field(default=65536)
    prompt_file: Optional[str] = field(
        default=None,
        metadata={"help": "Path to JSON file with image paths and prompts"},
    )


@dataclass
class GRPOArguments:
    num_generations: int = field(default=4, metadata={"help": "Number of completions per prompt (K in GRPO)"})
    kl_coeff: float = field(default=0.05, metadata={"help": "KL penalty coefficient"})
    clip_range: float = field(default=0.2, metadata={"help": "PPO-style clipping range"})
    temperature: float = field(default=0.7, metadata={"help": "Sampling temperature for generation"})
    max_new_tokens: int = field(default=4096, metadata={"help": "Max new tokens per generation turn"})
    vjepa2_reward_weight: float = field(default=1.0)
    format_reward_weight: float = field(default=0.5)
    voxel_reward_weight: float = field(default=0.5)
    vjepa2_model_name: str = field(default="facebook/vjepa2")
    render_resolution: int = field(default=256)
    num_render_views: int = field(default=4)
    max_parts: int = field(default=10, metadata={"help": "Max number of parts to generate voxels for"})


@dataclass
class RFTTrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=8192,
        metadata={"help": "Maximum sequence length."},
    )
    mm_projector_lr: Optional[float] = None
    vision_tower_lr: Optional[float] = None
    grpo_epochs: int = field(default=1, metadata={"help": "Number of GRPO optimization epochs per batch"})
    rollout_batch_size: int = field(default=4, metadata={"help": "Number of prompts per rollout batch"})
