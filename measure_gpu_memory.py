#!/usr/bin/env python3
"""
Measure GPU memory consumption for each part of the PhysX-Anything pipeline.
This helps determine batching possibilities.
"""

import os
os.environ['ATTN_BACKEND'] = 'xformers'
os.environ['SPCONV_ALGO'] = 'native'

import torch
import time
import gc
from PIL import Image
import numpy as np

def get_gpu_memory_mb(device=0):
    """Get current GPU memory usage in MB."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated(device) / 1024 / 1024
    return 0

def get_gpu_memory_reserved_mb(device=0):
    """Get reserved GPU memory in MB."""
    if torch.cuda.is_available():
        return torch.cuda.memory_reserved(device) / 1024 / 1024
    return 0

def get_gpu_max_memory_mb(device=0):
    """Get max GPU memory ever allocated in MB."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated(device) / 1024 / 1024
    return 0

def clear_memory():
    """Clear GPU memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

def format_memory(mb):
    """Format memory in human readable format."""
    if mb >= 1024:
        return f"{mb/1024:.2f} GB"
    return f"{mb:.2f} MB"

print("="*70)
print("GPU Memory Consumption Analysis for PhysX-Anything Pipeline")
print("="*70)

# Get GPU info
if torch.cuda.is_available():
    print(f"\nGPU: {torch.cuda.get_device_name(0)}")
    total_mem = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024 / 1024
    print(f"Total VRAM: {total_mem:.2f} GB")
else:
    print("No GPU available!")
    exit(1)

results = {}

# ============================================================
# Step 1: VLM Model Memory
# ============================================================
print("\n" + "="*70)
print("Step 1: VLM Model (Qwen2.5-VL-7B)")
print("="*70)

clear_memory()
mem_before = get_gpu_memory_mb()

print("Loading VLM model...")
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

vlm_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "./pretrain/vlm",
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
    device_map="auto",
)

mem_after_load = get_gpu_memory_mb()
print(f"  Model loaded: {format_memory(mem_after_load - mem_before)}")

# Test inference with different batch sizes
min_pixels = 65536
max_pixels = 262144
processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct",
                                          min_pixels=min_pixels, max_pixels=max_pixels)

# Create a test image
test_image = Image.open("./demo/0.png").convert("RGB").resize((512, 512))

print("\nTesting VLM inference memory usage:")
for batch_size in [1, 2, 4]:
    clear_memory()
    torch.cuda.reset_peak_memory_stats()

    messages_batch = []
    for _ in range(batch_size):
        messages_batch.append([{
            "role": "user",
            "content": [
                {"type": "image", "image": test_image},
                {"type": "text", "text": "Describe this object briefly."},
            ],
        }])

    try:
        texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in messages_batch]

        all_images = []
        for m in messages_batch:
            img_inputs, _ = process_vision_info(m)
            all_images.extend(img_inputs if img_inputs else [])

        inputs = processor(
            text=texts,
            images=all_images if all_images else None,
            padding=True,
            return_tensors="pt",
        ).to(vlm_model.device)

        with torch.no_grad():
            generated_ids = vlm_model.generate(**inputs, max_new_tokens=100, do_sample=False)

        peak_mem = get_gpu_max_memory_mb()
        print(f"  Batch size {batch_size}: Peak memory = {format_memory(peak_mem)}")
        results[f'vlm_batch_{batch_size}'] = peak_mem

    except torch.cuda.OutOfMemoryError:
        print(f"  Batch size {batch_size}: OUT OF MEMORY")
        results[f'vlm_batch_{batch_size}'] = "OOM"
        clear_memory()

# Clean up VLM model
del vlm_model
del processor
clear_memory()

# ============================================================
# Step 2: Decoder Model Memory
# ============================================================
print("\n" + "="*70)
print("Step 2: Decoder Model (Trellis)")
print("="*70)

clear_memory()
mem_before = get_gpu_memory_mb()

print("Loading Trellis pipeline...")
from trellis.pipelines import TrellisImageTo3DPipeline
from trellis.utils import postprocessing_utils

pipeline = TrellisImageTo3DPipeline.from_pretrained("./pretrain/decoder")
pipeline.cuda()

mem_after_load = get_gpu_memory_mb()
print(f"  Pipeline loaded: {format_memory(mem_after_load - mem_before)}")

# Test inference with single image
print("\nTesting Decoder inference memory usage:")

# Load test voxel data
test_coords = np.load("./test_demo/0/allind.npy")
size = 32
resolution = 64
test_coords = test_coords + 32 - size // 2

for batch_size in [1]:  # Decoder typically processes one image at a time
    clear_memory()
    torch.cuda.reset_peak_memory_stats()

    try:
        ss = torch.zeros(1, resolution, resolution, resolution, dtype=torch.long)
        ss[:, test_coords[:, 0], test_coords[:, 1], test_coords[:, 2]] = 1
        ss = ss.cuda().float().unsqueeze(0)

        outputs = pipeline.run_control(ss, test_image, seed=1)

        peak_mem = get_gpu_max_memory_mb()
        print(f"  Single image inference: Peak memory = {format_memory(peak_mem)}")
        results['decoder_single'] = peak_mem

        # Measure postprocessing
        clear_memory()
        torch.cuda.reset_peak_memory_stats()

        glb = postprocessing_utils.to_glb(
            outputs['gaussian'][0],
            outputs['mesh'][0],
            simplify=0.5,
            texture_size=1024,
        )

        peak_mem_post = get_gpu_max_memory_mb()
        print(f"  Postprocessing (GLB export): Peak memory = {format_memory(peak_mem_post)}")
        results['decoder_postprocess'] = peak_mem_post

    except torch.cuda.OutOfMemoryError:
        print(f"  OUT OF MEMORY")
        results['decoder_single'] = "OOM"

del pipeline
clear_memory()

# ============================================================
# Summary
# ============================================================
print("\n" + "="*70)
print("SUMMARY: GPU Memory Requirements")
print("="*70)

print(f"\n{'Component':<35} {'Peak Memory':>15}")
print("-"*50)

for key, value in results.items():
    if isinstance(value, (int, float)):
        print(f"{key:<35} {format_memory(value):>15}")
    else:
        print(f"{key:<35} {value:>15}")

# Calculate batching potential
print("\n" + "="*70)
print("BATCHING ANALYSIS")
print("="*70)

available_mem_gb = total_mem * 0.9  # 90% of total to be safe
print(f"\nAvailable GPU memory (90%): {available_mem_gb:.2f} GB")

if 'vlm_batch_1' in results and isinstance(results['vlm_batch_1'], (int, float)):
    vlm_single_gb = results['vlm_batch_1'] / 1024
    max_vlm_batch = int(available_mem_gb / vlm_single_gb)
    print(f"\nVLM Model:")
    print(f"  - Single inference: {vlm_single_gb:.2f} GB")
    print(f"  - Estimated max batch size: ~{max_vlm_batch} images")

if 'decoder_single' in results and isinstance(results['decoder_single'], (int, float)):
    decoder_single_gb = results['decoder_single'] / 1024
    max_decoder_batch = int(available_mem_gb / decoder_single_gb)
    print(f"\nDecoder Model:")
    print(f"  - Single inference: {decoder_single_gb:.2f} GB")
    print(f"  - Estimated max batch size: ~{max_decoder_batch} images")

print("\n" + "="*70)
print("RECOMMENDATIONS")
print("="*70)
print("""
1. VLM Batching: The Qwen2.5-VL model supports batched inference.
   - Current implementation processes images sequentially
   - Can batch multiple images for basic_info queries
   - Coordinate queries must remain sequential (depend on basic_info output)

2. Decoder Batching: Trellis pipeline processes one image at a time.
   - Could modify to batch multiple images if memory allows
   - Main bottleneck is diffusion sampling (25 steps x 2 stages)

3. Multi-GPU: With 4x L20X GPUs available:
   - Could distribute different images across GPUs
   - Or run VLM on one GPU, Decoder on another (pipeline parallelism)
""")
