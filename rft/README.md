# RFT: Reinforcement Finetuning with V-JEPA2 Reward

GRPO (Group Relative Policy Optimization) training for PhysX-Anything's VLM (Qwen2.5-VL-7B), using a V-JEPA2 reward model to optimize 3D voxel output quality.

## Overview

The standard SFT pipeline trains the VLM with supervised pairs. This module adds a reinforcement finetuning stage that:

1. **Generates** K completions per prompt using the current policy
2. **Scores** each completion with a composite reward (format + voxel validity + V-JEPA2 semantic similarity)
3. **Optimizes** the policy with clipped policy gradient + KL penalty against a frozen reference model

## Folder Structure

```
rft/
├── train_grpo.py              # Main entry point
├── argument.py                # RFT + GRPO argument dataclasses
├── trainer_grpo.py            # GRPOTrainer (core training loop)
├── reward/
│   ├── vjepa2.py              # V-JEPA2 frozen feature extractor
│   ├── rule_based.py          # Format compliance + voxel validity
│   ├── composite.py           # Weighted reward orchestrator
│   └── voxel_renderer.py      # Voxel → multi-view images (matplotlib)
├── data/
│   └── prompt_dataset.py      # Prompt-only dataset (no GT answers)
├── utils/
│   ├── voxel_ops.py           # Voxel encode/decode utilities
│   └── generation.py          # Multi-turn VLM generation
└── scripts/
    ├── grpo_7b.sh             # Launch script
    └── zero2_rft.json         # DeepSpeed Zero2 config
```

## Reward Pipeline

The composite reward gates expensive V-JEPA2 scoring behind fast rule-based checks:

```
Input Image + Generated Text
        │
        ├── FormatReward (0-1): validates Name/Category/Dimension/Parts/Group_info
        ├── VoxelValidityReward (0-1): checks parseability, range [0,32768), valid xyz
        │
        └── [only if format > 0.5 AND voxel > 0.5]
            ├── VoxelRenderer: voxel coords → 4 multi-view images
            └── VJepa2Reward (0-1): cosine similarity between input image and rendered views

Final = (format_w × format + voxel_w × voxel + vjepa2_w × semantic) / total_weight
```

Default weights: `format=0.5, voxel=0.5, vjepa2=1.0`

## Quick Start

### 1. Prepare prompt data

Create a JSON file with image paths:

```json
[
    {"image": "path/to/image1.png"},
    {"image": "path/to/image2.png", "prompt": "optional custom prompt"}
]
```

### 2. Configure and launch

Edit `rft/scripts/grpo_7b.sh` to set:
- `sft_ckpt`: path to your SFT checkpoint
- `prompt_file`: path to your prompt JSON
- `output_dir`: where to save GRPO checkpoints

```bash
bash rft/scripts/grpo_7b.sh
```

### 3. Key hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lr` | 5e-7 | 10x lower than SFT |
| `num_generations` | 4 | Completions per prompt (K) |
| `kl_coeff` | 0.05 | KL penalty coefficient |
| `clip_range` | 0.2 | PPO-style clipping |
| `temperature` | 0.7 | Sampling temperature |
| `grad_accum_steps` | 16 | Gradient accumulation |

### 4. Dry run

```bash
# Test with minimal compute
bash rft/scripts/grpo_7b.sh  # add --max_steps 2 --num_generations 2
```

## Verification

```python
# Test rule-based rewards
from rft.reward.rule_based import FormatReward, VoxelValidityReward
fr = FormatReward()
print(fr.compute("Name: Chair\nCategory: Furniture\nDimension: 50*40*80\nParts:\nl_0: seat\nGroup_info:\ngroup_0: [l_0] (child); Type: E; Params: N/A"))

# Test voxel renderer
from rft.reward.voxel_renderer import VoxelRenderer
import numpy as np
renderer = VoxelRenderer()
coords = np.random.randint(0, 32, size=(100, 3))
views = renderer.render_multiview(coords, num_views=4, resolution=256)

# Test V-JEPA2 (requires model download)
from rft.reward.vjepa2 import VJepa2Reward
reward = VJepa2Reward(model_name="facebook/vjepa2")
```

## Dependencies

All dependencies are inherited from the base PhysX-Anything environment:
- `transformers`, `torch`, `deepspeed`
- `qwen_vl_utils` (from qwen-vl-finetune)
- `matplotlib`, `numpy`, `Pillow`
- V-JEPA2 model weights from HuggingFace (`facebook/vjepa2`)

## Architecture Notes

- **DeepSpeed Zero2** is used instead of Zero3 because policy and reference models are kept as separate instances (Zero3 sharding would interfere with the ref model)
- The trainer reuses `create_optimizer` and `replace_qwen2_vl_attention_class` from `qwen-vl-finetune` for differential LRs and flash attention support
- Generation is done in eval mode with `torch.no_grad()` implicit via `model.generate()`, then the same completions are re-tokenized for the training forward pass
