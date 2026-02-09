# Qwen2.5-VL-7B-Instruct Model Structure

> Architecture reference for the vision-language model used in PhysX-Anything.
> Total size: ~16.6 GB (`bfloat16`). Config: `pretrain/vlm/config.json`.

---

## High-Level Architecture

`Qwen2_5_VLForConditionalGeneration` is a three-component model:

```
┌─────────────────────────────────────────────────────────┐
│              Qwen2_5_VLForConditionalGeneration          │
│                                                          │
│  ┌──────────────────────┐                                │
│  │   visual (ViT)       │  Vision Encoder                │
│  │   ├─ patch_embed     │  3D Patch Embedding            │
│  │   ├─ blocks[0..31]   │  32 Transformer Blocks         │
│  │   └─ merger          │  Spatial Merge → LLM dim       │
│  └──────────┬───────────┘                                │
│             │ visual tokens (dim=3584)                    │
│             ▼                                            │
│  ┌──────────────────────┐                                │
│  │   model (LLM)        │  Language Decoder              │
│  │   ├─ embed_tokens     │  Vocab=152064 → dim=3584      │
│  │   ├─ layers[0..27]   │  28 Transformer Layers         │
│  │   └─ norm            │  RMSNorm                       │
│  └──────────┬───────────┘                                │
│             │                                            │
│             ▼                                            │
│  ┌──────────────────────┐                                │
│  │   lm_head            │  dim=3584 → Vocab=152064       │
│  └──────────────────────┘                                │
└─────────────────────────────────────────────────────────┘
```

---

## 1. Vision Encoder (`visual`)

A **32-layer ViT** (Vision Transformer) that processes images/video into visual tokens.

| Parameter | Value |
|---|---|
| Depth | 32 blocks |
| Hidden size | 1280 |
| Attention heads | 16 |
| Intermediate (FFN) | 3420 |
| Patch size | 14 x 14 spatial, 2 temporal |
| Activation | SiLU |

### Each `visual.blocks[i]`

- `norm1` — LayerNorm
- `attn.qkv` — fused Q/K/V projection (1280 → 3840)
- `attn.proj` — output projection (1280 → 1280)
- `norm2` — LayerNorm
- `mlp.gate_proj` + `mlp.up_proj` + `mlp.down_proj` — SiLU-gated FFN (1280 → 3420 → 1280)

### Attention Pattern

Most blocks use **windowed attention** (`window_size=112`), but blocks at indices **[7, 15, 23, 31]** use **full global attention** (`fullatt_block_indexes`). This interleaves local and global context.

### Patch Embedding (`visual.patch_embed`)

- 3D convolution: `(3 channels, patch_size=14, temporal_patch_size=2)` → 1280 dims
- Images treated as single-frame video (t=1)

### Merger (`visual.merger`)

Bridges vision to LLM:

- `ln_q` — LayerNorm on visual features
- `mlp.0` — Linear (1280 × `spatial_merge_size²` = 5120 → 3584)
- `mlp.2` — Linear (3584 → 3584)
- Performs **2×2 spatial merging**: groups of 4 adjacent tokens are concatenated then projected, reducing token count by 4×

---

## 2. Language Model (`model`)

A **28-layer Qwen2.5 decoder** (causal transformer).

| Parameter | Value |
|---|---|
| Hidden size | 3584 |
| Layers | 28 |
| Attention heads (Q) | 28 |
| KV heads (GQA) | **4** |
| Intermediate (FFN) | 18944 |
| Vocab size | 152064 |
| Activation | SiLU |
| Norm | RMSNorm (eps=1e-6) |
| Sliding window | 32768 (configured but not actively used) |
| Max positions | 128000 |

### Each `model.layers[i]`

- `input_layernorm` — RMSNorm
- **Self-Attention (GQA):**
  - `self_attn.q_proj` — (3584 → 3584) with bias, 28 heads
  - `self_attn.k_proj` — (3584 → 512) with bias, **4 KV heads** (Grouped-Query Attention, 7:1 ratio)
  - `self_attn.v_proj` — (3584 → 512) with bias, 4 KV heads
  - `self_attn.o_proj` — (3584 → 3584), no bias
- `post_attention_layernorm` — RMSNorm
- **SwiGLU FFN:**
  - `mlp.gate_proj` — (3584 → 18944)
  - `mlp.up_proj` — (3584 → 18944)
  - `mlp.down_proj` — (18944 → 3584)

### Position Encoding — 3D M-RoPE

The model uses **Multimodal Rotary Position Embeddings** with 3 separate axes (implemented in `qwen-vl-finetune/qwenvl/data/rope2d.py`):

```
RoPE dimensions split: [16, 24, 24]  (total 64 = head_dim)
  - 16 dims → temporal axis (t)
  - 24 dims → height axis (h)
  - 24 dims → width axis (w)
```

- For **text tokens**: all 3 axes share the same sequential position ID (degenerates to 1D RoPE)
- For **image tokens**: positions are decomposed into (t, h, w) grid coordinates, giving the LLM native spatial awareness of 2D image layout
- `rope_theta = 1,000,000` (high frequency base for long-context support)

---

## 3. LM Head

- `lm_head` — Linear (3584 → 152064), **untied** from `embed_tokens` (`tie_word_embeddings: false`)

---

## 4. Special Tokens

| Token | ID | Purpose |
|---|---|---|
| `<\|vision_start\|>` | 151652 | Marks start of vision segment |
| `<\|vision_end\|>` | 151653 | Marks end of vision segment |
| `<\|vision_pad\|>` | 151654 | Padding within vision |
| `<\|image_pad\|>` | 151655 | Placeholder for image patch tokens |
| `<\|video_pad\|>` | 151656 | Placeholder for video patch tokens |

---

## 5. Fine-tuning Strategy in This Project

Defined in `qwen-vl-finetune/qwenvl/train/train_qwen.py:70-92`:

| Component | Trainable? |
|---|---|
| `visual.blocks[0..31]` (ViT) | **Frozen** |
| `visual.merger` (MLP bridge) | **Tuned** |
| `model.layers[0..27]` (LLM) | **Tuned** |
| `lm_head` | **Tuned** |

The trainer (`qwen-vl-finetune/qwenvl/train/trainer.py`) also supports:

- **Per-component learning rates** (`mm_projector_lr` for merger, `vision_tower_lr` for ViT)
- **Flash Attention 2** with variable-length packing (`flash_attn_varlen_func`) for efficient multi-sample batching
- Monkey-patched `_flash_attention_forward` and `_update_causal_mask` for packed-sequence training

---

## 6. Key Files

| Component | Path |
|---|---|
| Model config | `pretrain/vlm/config.json` |
| Model weights | `pretrain/vlm/model-0000{1-4}-of-00004.safetensors` |
| Weight index | `pretrain/vlm/model.safetensors.index.json` |
| Training entry | `qwen-vl-finetune/qwenvl/train/train_qwen.py` |
| Trainer patches | `qwen-vl-finetune/qwenvl/train/trainer.py` |
| 3D M-RoPE impl | `qwen-vl-finetune/qwenvl/data/rope2d.py` |
| Inference script | `1_vlm_demo.py` |
