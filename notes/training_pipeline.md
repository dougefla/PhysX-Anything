# PhysX-Anything Training Pipeline

> Complete reference for the training pipeline — from raw 3D meshes to fine-tuned models.

---

## Overview

PhysX-Anything trains **two** models:

1. **Physical Property Predictor (VLM)** — fine-tunes Qwen2.5-VL-7B-Instruct to predict structured physical descriptions and per-part voxel coordinates from a single image.
2. **Physical Representation Decoder (ControlNet)** — trains a ControlNet branch on the TRELLIS sparse structure flow model, so that VLM-predicted voxel constraints guide 3D generation.

The pipeline has three major phases:

```
Phase A: Dataset Preparation (offline, CPU)
  Stage 1 → Stage 2 → Stage 3

Phase B: VLM Fine-tuning (GPU)
  Qwen2.5-VL SFT with DeepSpeed ZeRO-3

Phase C: ControlNet Decoder Training (GPU)
  Flow matching on TRELLIS sparse structure flow model + ControlNet
```

---

## Phase A: Dataset Preparation

### Stage 1 — Voxel Generation from Meshes

**Scripts**: `dataset/1voxel.py` (PhysXNet), `dataset/1voxel_mobility.py` (PhysX-Mobility)

Converts triangle meshes into multi-resolution voxel grids.

**Steps**:
1. Load per-part OBJ meshes for each object
2. Normalize all vertices into `[-0.5, 0.5]` cube
3. Apply a canonical transform: `M = Rotation(90deg, x-axis) @ Translation @ Scale`
4. Sample 81,920 points via Poisson-disk sampling
5. Build `VoxelGrid` at resolutions 16, 32, and 64
6. Transform joint parameters (types B, C, D, CB) into the new coordinate frame
7. Save per-part `.npy` voxel index files and updated JSON metadata

**Voxel encoding** (used throughout the pipeline):
```python
index = (x << 10) | (y << 5) | z   # 15-bit integer, range [0, 32767]
```

**Output**:
- `tmp/partseg/{object_id}/{16,32,64}/` — voxel arrays per resolution
- `tmp/finaljson/{object_id}.json` — normalized metadata with transformed coordinates

---

### Stage 2 — Structured Text Encoding

**Scripts**: `dataset/2encode_representation_32_finetune.py`, `dataset/2encode_representation_32_finetune_mobility.py`

Converts JSON metadata into human-readable structured descriptions.

**Output format** (one `.txt` per object):
```
Name: Desk Lamp
Category: Lighting
Dimension: 25*15*40
Parts:
l_0: base, high, Metal, 7800, 2.0e11, 0.3, heavy circular base for stability
l_1: arm, medium, Metal, 2700, 7.0e10, 0.33, adjustable connecting arm
l_2: shade, low, Fabric, 200, 1.0e8, 0.4, conical light diffuser
Group_info:
group_0: [l_0] (child); Type: E; Params: N/A
group_1: [l_1] (child); Type: C relative to group_0 (parent); Params: direction: [0,0,1], axis position (in voxel grid): [16,16,8], revolute range (degree): [-90,90]
group_2: [l_2] (child); Type: C relative to group_1 (parent); Params: direction: [1,0,0], axis position (in voxel grid): [16,16,35], revolute range (degree): [-45,45]
```

**Joint types**:
| Type | Meaning |
|------|---------|
| E | Fixed to the world |
| A | Free movement |
| B | Sliding (direction + range) |
| C | Revolute around axis (direction + position + range) |
| D | Hinge around point |
| CB | Combined revolute + sliding |

**Output**: `txt_rep_32_finetune/{object_id}.txt`

---

### Stage 3 — Training Data Generation

**Scripts**: `dataset/3generate_data_new_32_finetune.py`, `dataset/3generate_data_new_32_finetune_mobility.py`

Creates multi-turn conversation samples pairing rendered images with structured descriptions and voxel encodings.

**Per sample**: for each object, for each part, for each of 25 rendered views, a training sample is generated:

```json
{
  "id": "object_id_part_idx",
  "image": "object_id/000.png",
  "conversations": [
    {
      "from": "human",
      "value": "<image>\n[overall_prompt.txt content]"
    },
    {
      "from": "gpt",
      "value": "[full structured description from Stage 2]"
    },
    {
      "from": "human",
      "value": "Based on the structured description of l_0, generate its 3D voxel grid in the following format (voxel grid=32, use numbers from 0 to 32767, merge maximal consecutive runs: 199...216 -> 199-216): 184 198 199-216 230-237..."
    },
    {
      "from": "gpt",
      "value": "184 198 199-216 230-237 ..."
    }
  ],
  "data_source": "physx",
  "meshlength": 1523
}
```

**Two conversation turns teach the model**:
1. **Turn 1**: Image understanding → full object structure, parts, materials, joints
2. **Turn 2**: Per-part voxel coordinate generation in compact range notation

**Voxel range compression**: consecutive indices are merged (e.g., `199 200 201 ... 216` → `199-216`).

**Output**: `im_data_obj_sort_new_32_finetune_final/training_set_*.json`

---

### Prompt Template

**File**: `dataset/overall_prompt.txt`

```
Please analyze the given image of an object and output its structured description
in the following format (voxel grid=32):

Name: <object name>
Category: <object category>
Dimension: <physical dimensions in cm like 50*40*30>
Parts:
l_<id>: <part name>, <Affordance rank>, <Material Name>, <Density>,
         <Young's Modulus>, <Poisson's Ratio>, <basic description>
...
Group_info:
group_<id>: [l_<id>, ...] (child); Type: E/A/B/C/D/CB; Params: ...
...
Note: Five movement types: A (Move freely), B (Slide), C (Rotate around axis),
      D (Rotate around point), CB (Rotate and Slide), E (Fixed to the world).
```

---

## Phase B: VLM Fine-tuning

### Model Setup

**Base model**: `Qwen2.5-VL-7B-Instruct` loaded via `Qwen2_5_VLForConditionalGeneration`

**Selective fine-tuning** (defined in `train_qwen.py:70-92`):

| Component | Trainable | Rationale |
|---|---|---|
| `visual.blocks[0..31]` (ViT encoder) | Frozen | Reuse pretrained image features |
| `visual.merger` (projection MLP) | Tuned | Adapt vision → LLM embedding space |
| `model.layers[0..27]` (LLM backbone) | Tuned | Learn physics concepts + voxel generation |
| `lm_head` | Tuned | New output distribution |

### Data Loading

**File**: `qwenvl/data/data_qwen.py`

**`LazySupervisedDataset`** — lazy-loading dataset with retry logic:
1. Load JSON training samples on init (metadata only)
2. Per `__getitem__`: load image, tokenize conversation, compute 3D M-RoPE positions
3. Retry up to 3 times per sample, fall back to next sample on failure

**Image processing**:
- Resize to `[min_pixels, max_pixels]` = `[65536, 262144]` (i.e. ~256px to ~512px)
- Preprocess with `Qwen2VLImageProcessor` (normalize, pad)
- Compute `image_grid_thw` for M-RoPE position encoding

**Vision token injection**:
```
<image>  →  <|vision_start|> <|image_pad|> × (t×h×w) <|vision_end|>
```

**Loss masking**:
- User/system messages: `label = -100` (ignored in loss)
- Assistant responses: fully supervised (except first 3 tokens)

### Data Collation

Two modes:

1. **Standard** (`DataCollatorForSupervisedDataset`): pad sequences to batch max length
2. **Packed** (`FlattenedDataCollatorForSupervisedDataset`, enabled via `--data_flatten`): concatenate multiple samples into one sequence with cumulative length tracking — reduces padding waste and uses `flash_attn_varlen_func` for efficient attention

### Dataset Mixture

**File**: `qwenvl/data/__init__.py`

```python
PHYSXNET = {"annotation_path": "...", "data_path": "..."}
PHYSXMOBILITY = {"annotation_path": "...", "data_path": "..."}
```

**Usage in training script**: `--dataset_use physxnet%25,physxmobility%25`
- `%25` = sample 25% of each dataset
- Both datasets share identical conversation format

### Training Hyperparameters

**File**: `qwen-vl-finetune/scripts/sft_7b.sh`

| Parameter | Value |
|---|---|
| Epochs | 30 |
| Batch size (per GPU) | 1 |
| Gradient accumulation | 8 |
| Effective batch size (8 GPUs) | 64 |
| Learning rate | 2e-5 |
| LR scheduler | Cosine |
| Warmup ratio | 0.03 |
| Max gradient norm | 1.0 |
| Weight decay | 0 |
| Precision | bfloat16 |
| Max sequence length | 8192 |
| Gradient checkpointing | Enabled |
| Attention | Flash Attention 2 |
| Save frequency | Every 300 steps |
| Checkpoints kept | 1 |

### DeepSpeed ZeRO-3 Configuration

**File**: `qwen-vl-finetune/scripts/zero3.json`

```json
{
  "zero_optimization": {
    "stage": 3,
    "overlap_comm": true,
    "contiguous_gradients": true,
    "sub_group_size": 1e9,
    "stage3_max_live_parameters": 1e9,
    "stage3_max_reuse_distance": 1e9,
    "stage3_gather_16bit_weights_on_model_save": true
  }
}
```

### Multi-Node Training

**File**: `qwen-vl-finetune/scripts/sft_7b_multi_final.sh`

- 4 nodes x 8 GPUs = 32 GPUs
- SLURM-managed with `srun` + `torchrun`
- NCCL over InfiniBand (`mlx5_2..5`)
- Gradient accumulation = 4 (vs 8 on single node), epochs = 5

### Loss Function

Standard causal language modeling loss:

```
Loss = -1/N * sum( log P(token_i | token_{<i}) )
       for all token_i where label_i != -100
```

### Custom Trainer Patches

**File**: `qwenvl/train/trainer.py`

1. **Flash Attention override**: replaces standard attention with `flash_attn_varlen_func` for packed sequence support
2. **Causal mask bypass**: returns attention_mask directly (packed sequences handle masking via `cu_seqlens`)
3. **Per-component optimizer**: supports separate learning rates for merger (`mm_projector_lr`) and vision tower (`vision_tower_lr`)

---

## Phase C: ControlNet Decoder Training (Physical Representation Decoder)

The TRELLIS sparse structure flow model is extended with a **ControlNet** branch that learns to condition 3D generation on VLM-predicted voxel occupancy. The base flow model is frozen; only the ControlNet is trained.

### Architecture

**File**: `trellis/models/sparse_structure_flow.py`

Two new classes are added on top of the original `SparseStructureFlowModel`:

```
┌──────────────────────────────────────────────────────────────────┐
│            ControlledSparseStructureFlowModel                     │
│                                                                   │
│  ┌─────────────────────┐     ┌────────────────────────────────┐  │
│  │   ControlNet         │     │   Base Flow Model (FROZEN)     │  │
│  │   ├─ input_layer     │     │   ├─ input_layer               │  │
│  │   ├─ before_proj ◄── lower_voxel  ├─ blocks[0..N]          │  │
│  │   ├─ blocks[0..N]    │     │   ├─ out_layer                 │  │
│  │   └─ after_proj_list │───► │   └─ (control signals added    │  │
│  │       (zero-init)    │     │        at each block)           │  │
│  └─────────────────────┘     └────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
```

**ControlNet** (`trellis/models/sparse_structure_flow.py:378-550`):

- Mirrors the base flow model's transformer blocks
- **Input**: `lower_voxel` — the VLM-predicted voxel occupancy grid, encoded by the sparse structure encoder
- `before_proj`: **zero-initialized** linear projection that injects the voxel constraint into the hidden state at the input layer
- `blocks[0..N]`: `ModulatedTransformerCrossBlock` layers (same architecture as base model)
- `after_proj_list[0..N]`: **zero-initialized** linear projections that output per-block control signals
- Zero initialization ensures the ControlNet starts as identity (no effect), then gradually learns

**ControlledSparseStructureFlowModel** (`sparse_structure_flow.py:207-375`):

- Contains the frozen base flow model + the trainable ControlNet
- Forward pass:
  1. ControlNet processes `(x, t, cond, lower_voxel)` → produces a list of control tensors
  2. Base model runs its transformer blocks, adding control signals at each layer:
     ```python
     for block in self.blocks:
         h = h + controls.pop()   # inject ControlNet signal
         h = block(h, t_emb, cond)
     ```

### Training Setup

**File**: `trellis/trainers/base.py:96-108`

```python
if loadpretrain_denoiser:
    # 1. Load pretrained sparse structure flow weights
    pretrain = load_file('./pretrain/trellis/ckpts/ss_flow_img_dit_L_16l8_fp16.safetensors')
    self.models['denoiser'].load_state_dict(pretrain, strict=False)

    # 2. Initialize ControlNet from same pretrained weights (copy transformer blocks)
    self.models['denoiser'].controlnet.load_state_dict(pretrain, strict=False)
    self.models['denoiser'].controlnet.initialize_weights()  # re-zero the projections

    # 3. Freeze the entire base denoiser
    for name, param in self.models['denoiser'].named_parameters():
        param.requires_grad = False

    # 4. Unfreeze only ControlNet parameters
    for name, param in self.models['denoiser'].controlnet.named_parameters():
        param.requires_grad = True
```

**Key design**: the base flow model is loaded from `ss_flow_img_dit_L_16l8_fp16.safetensors` and **completely frozen**. The ControlNet blocks are initialized from the same weights (for stable training), then `before_proj` and `after_proj_list` are re-zeroed. Only ControlNet parameters receive gradients.

### Training Objective — Flow Matching

**File**: `trellis/trainers/flow_matching/flow_matching.py`

The ControlNet is trained with the standard **flow matching** objective:

1. **Diffusion process** (forward):
   ```
   x_t = (1 - t) * x_0 + (sigma_min + (1 - sigma_min) * t) * noise
   ```

2. **Target velocity**:
   ```
   v = (1 - sigma_min) * noise - x_0
   ```

3. **Loss**: MSE between predicted and target velocity
   ```
   L = MSE(model(x_t, t, cond, lower_voxel), v)
   ```

4. **Time sampling**: logit-normal distribution `t ~ sigmoid(N(mean=0, std=1))`

The `training_losses()` method (`flow_matching.py:144-185`) passes the `low` (voxel constraint) argument through to the denoiser, which routes it through the ControlNet.

### Inference Flow (how the trained ControlNet is used)

**File**: `trellis/pipelines/trellis_image_to_3d.py:324-358`

```python
def run_control(self, pointinput, image, ...):
    cond = self.get_cond([image])                            # DINOv2 image embedding
    low = self.models['sparse_structure_encoder'](pointinput) # encode voxel grid → latent
    coords = self.sample_sparse_structure_control(low, cond)  # ControlNet-guided sampling
    slat = self.sample_slat(cond, coords)                     # sample structured latent
    return self.decode_slat(slat, formats)                    # decode to mesh/gaussian/RF
```

The `FlowEulerSampler` (`trellis/pipelines/samplers/flow_euler.py`) was modified to accept and pass `low` through every Euler step:
```python
def _inference_model(self, model, x_t, t, cond=None, low=None, **kwargs):
    return model(x_t, t, cond, low, **kwargs)
```

### Training Infrastructure

**File**: `trellis/trainers/basic.py` (via `trellis/trainers/base.py`)

| Feature | Detail |
|---|---|
| Distributed training | DDP (multi-GPU) |
| FP16 mode | `inflat_all` (inflated fp32 master params) or AMP |
| EMA | Exponential Moving Average on model weights |
| Gradient clipping | Configurable |
| Optimizer | Adam/SGD (configurable) |
| LR scheduler | Configurable (step, cosine, etc.) |
| Logging | WandB (`project="urdf_geo_gen"`, `dataset="PhysXNet"`) |
| Checkpointing | Every `i_save` steps |
| Snapshot samples | Every `i_sample` steps |

### Additional Trainers in the Codebase

The `trellis/trainers/` directory also contains trainers for other components (from the original TRELLIS codebase), though only the flow matching trainer with ControlNet is used for PhysX-Anything:

| Trainer | File | Purpose |
|---|---|---|
| `SparseStructureVaeTrainer` | `vae/sparse_structure_vae.py` | Train sparse structure VAE (BCE/Dice + KL loss) |
| `SLatVaeGaussianTrainer` | `vae/structured_latent_vae_gaussian.py` | Train Gaussian splat decoder (L1 + SSIM + LPIPS + KL) |
| `SLatVaeMeshDecoderTrainer` | `vae/structured_latent_vae_mesh_dec.py` | Train mesh decoder (Depth + SSIM + LPIPS + TSDF) |
| `SLatVaeRadianceFieldDecoderTrainer` | `vae/structured_latent_vae_rf_dec.py` | Train radiance field decoder (L1 + SSIM + LPIPS) |
| `FlowMatchingTrainer` | `flow_matching/flow_matching.py` | Dense flow matching (used with ControlNet) |
| `SparseFlowMatchingTrainer` | `flow_matching/sparse_flow_matching.py` | Sparse flow matching on SparseTensors |
| `ImageConditioned*CFGTrainer` | `flow_matching/` + mixins | Adds DINOv2 conditioning + CFG |

---

## Training Launch Commands

**VLM Fine-tuning — Single-node (8 GPUs)**:
```bash
cd qwen-vl-finetune
bash scripts/sft_7b.sh
```

**VLM Fine-tuning — Multi-node (4 nodes, 32 GPUs)**:
```bash
cd qwen-vl-finetune
sbatch scripts/sft_7b_multi_final.sh
```

**ControlNet Decoder Training**: uses the TRELLIS trainer framework with `loadpretrain_denoiser=True` flag. The trainer is instantiated with a `ControlledSparseStructureFlowModel` as the denoiser and trained via `FlowMatchingTrainer.run()`.

---

## File Reference

| Component | Path |
|---|---|
| **Dataset Preparation** | |
| Voxel generation | `dataset/1voxel.py`, `dataset/1voxel_mobility.py` |
| Text encoding | `dataset/2encode_representation_32_finetune.py` |
| Training data gen | `dataset/3generate_data_new_32_finetune.py` |
| Prompt template | `dataset/overall_prompt.txt` |
| **VLM Fine-tuning** | |
| Dataset registry | `qwen-vl-finetune/qwenvl/data/__init__.py` |
| Data loading | `qwen-vl-finetune/qwenvl/data/data_qwen.py` |
| Packed data loading | `qwen-vl-finetune/qwenvl/data/data_qwen_packed.py` |
| 3D M-RoPE | `qwen-vl-finetune/qwenvl/data/rope2d.py` |
| Training arguments | `qwen-vl-finetune/qwenvl/train/argument.py` |
| Training entry point | `qwen-vl-finetune/qwenvl/train/train_qwen.py` |
| Trainer patches | `qwen-vl-finetune/qwenvl/train/trainer.py` |
| Single-node script | `qwen-vl-finetune/scripts/sft_7b.sh` |
| Multi-node script | `qwen-vl-finetune/scripts/sft_7b_multi_final.sh` |
| DeepSpeed config | `qwen-vl-finetune/scripts/zero3.json` |
| **ControlNet Decoder Training** | |
| ControlNet + Controlled flow model | `trellis/models/sparse_structure_flow.py` |
| Base trainer | `trellis/trainers/base.py` |
| Basic trainer (optimizer, EMA, etc.) | `trellis/trainers/basic.py` |
| Flow matching trainer | `trellis/trainers/flow_matching/flow_matching.py` |
| Sparse flow matching trainer | `trellis/trainers/flow_matching/sparse_flow_matching.py` |
| Image conditioning mixin (DINOv2) | `trellis/trainers/flow_matching/mixins/image_conditioned.py` |
| CFG mixin | `trellis/trainers/flow_matching/mixins/classifier_free_guidance.py` |
| VAE trainers | `trellis/trainers/vae/` |
| **Inference** | |
| Pipeline (run_control) | `trellis/pipelines/trellis_image_to_3d.py` |
| Flow Euler sampler (with `low`) | `trellis/pipelines/samplers/flow_euler.py` |
| Decoder inference script | `2_decoder.py` |
| **Pretrained Weights** | |
| VLM weights | `pretrain/vlm/` |
| Decoder weights (incl. ControlNet) | `pretrain/decoder/` |
| Base TRELLIS checkpoints | `pretrain/trellis/ckpts/` |
