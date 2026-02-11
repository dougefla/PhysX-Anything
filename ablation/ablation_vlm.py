"""
Ablation study for VLM inference performance.

Measures the individual and combined impact of three optimization factors:
  A) use_cache: true (KV caching during generation)
  B) attn_implementation: flash_attention_2 (instead of sdpa)
  C) max_new_tokens=4096 (instead of max_length=32768)

Runs 5 configurations across 2 model-load groups on the demo image.
"""

import argparse
import gc
import json
import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "qwen-vl-utils", "src"))

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info


# ---------------------------------------------------------------------------
# Helper functions (copied from 1_vlm_demo.py)
# ---------------------------------------------------------------------------

def voxel_encode(voxels: np.ndarray, size: int = 32) -> np.ndarray:
    voxels = np.asarray(voxels, dtype=np.int64)
    assert voxels.ndim == 2 and voxels.shape[1] == 3, "voxels shape should be (N,3)"
    assert size == 32, "size=32"
    if (voxels < 0).any() or (voxels >= size).any():
        raise ValueError("xyz should be within [0, 32).")
    x, y, z = voxels[:, 0], voxels[:, 1], voxels[:, 2]
    return (x << 10) | (y << 5) | z


def voxel_decode(indices: np.ndarray, size: int = 32) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64).ravel()
    assert size == 32, "size=32"
    if (indices < 0).any() or (indices >= size**3).any():
        indices = indices.clip(0, size**3 - 1)
        print("index should be within [0, 32768).")
    x = (indices >> 10) & 31
    y = (indices >> 5) & 31
    z = indices & 31
    return np.stack([x, y, z], axis=1)


def dash_str_to_ints(s: str) -> np.ndarray:
    if not s.strip():
        return np.array([], dtype=np.int64)
    out = []
    for token in s.split():
        if "-" in token:
            a, b = map(int, token.split("-"))
            if a > b:
                a, b = b, a
            out.extend(range(a, b + 1))
        else:
            out.append(int(token))
    return np.array(sorted(set(out)), dtype=np.int64)


def addmessage(message, before, after):
    answer = {"role": "assistant", "content": [{"type": "text", "text": before}]}
    question = {"role": "user", "content": [{"type": "text", "text": after}]}
    newmessage = message.copy()
    newmessage.append(answer)
    newmessage.append(question)
    return newmessage


# ---------------------------------------------------------------------------
# Processor (module-level, loaded once)
# ---------------------------------------------------------------------------
processor = None


def load_processor():
    global processor
    min_pixels = 65536
    max_pixels = 262144
    processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    processor.image_processor.min_pixels = min_pixels
    processor.image_processor.max_pixels = max_pixels
    processor.image_processor.size["shortest_edge"] = min_pixels
    processor.image_processor.size["longest_edge"] = max_pixels


# ---------------------------------------------------------------------------
# Timed generate
# ---------------------------------------------------------------------------

def timed_generate(model, messages, use_cache, use_max_new_tokens):
    """Run generation and return (output_text, num_new_tokens, elapsed_seconds)."""
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)
    input_len = inputs.input_ids.shape[1]

    # Set use_cache on model config
    model.config.use_cache = use_cache

    gen_kwargs = dict(do_sample=False, temperature=0)
    if use_max_new_tokens:
        gen_kwargs["max_new_tokens"] = 4096
    else:
        gen_kwargs["max_length"] = 32768

    torch.cuda.synchronize()
    t0 = time.time()
    generated_ids = model.generate(**inputs, **gen_kwargs)
    torch.cuda.synchronize()
    elapsed = time.time() - t0

    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    num_new_tokens = generated_ids_trimmed[0].shape[0]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return output_text[0], num_new_tokens, elapsed


# ---------------------------------------------------------------------------
# Run single configuration
# ---------------------------------------------------------------------------

def run_single_config(model, image, prompt_text, config):
    """
    Run the full VLM inference (basic_info + coord rounds) for one config.

    config dict keys:
        name, use_cache, use_max_new_tokens

    Returns dict with timing and output details.
    """
    name = config["name"]
    use_cache = config["use_cache"]
    use_max_new_tokens = config["use_max_new_tokens"]

    print(f"\n{'='*60}", flush=True)
    print(f"  Config: {name}", flush=True)
    print(f"  use_cache={use_cache}  use_max_new_tokens={use_max_new_tokens}", flush=True)
    print(f"{'='*60}", flush=True)

    # Reset peak memory tracking
    torch.cuda.reset_peak_memory_stats()

    rounds = []
    total_start = time.time()

    # --- Round 0: basic_info ---
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]

    basic_output, basic_tokens, basic_time = timed_generate(
        model, messages, use_cache, use_max_new_tokens
    )
    rounds.append({
        "round": "basic_info",
        "time_s": basic_time,
        "tokens": basic_tokens,
        "output": basic_output,
    })
    print(f"  [basic_info] {basic_time:.2f}s  tokens={basic_tokens}", flush=True)

    # --- Determine number of parts ---
    index = 0
    while f"l_{index}" in basic_output:
        index += 1
    print(f"  Detected {index} parts", flush=True)

    # --- Coordinate rounds ---
    for part in range(index):
        question = (
            f"Based on the structured description of l_{part}, generate its "
            f"3D voxel grid in the following format (voxel grid=32, use numbers "
            f"from 0 to 32767, merge maximal consecutive runs: 199...216 -> "
            f"199-216): 184 198 199-216 230-237..."
        )
        messages_round = addmessage(messages, basic_output, question)

        coord_output, coord_tokens, coord_time = timed_generate(
            model, messages_round, use_cache, use_max_new_tokens
        )
        rounds.append({
            "round": f"coord_{part}",
            "time_s": coord_time,
            "tokens": coord_tokens,
            "output": coord_output,
        })
        print(f"  [coord_{part}] {coord_time:.2f}s  tokens={coord_tokens}", flush=True)

    total_time = time.time() - total_start
    peak_mem_gb = torch.cuda.max_memory_allocated() / (1024**3)

    result = {
        "config_name": name,
        "use_cache": use_cache,
        "use_max_new_tokens": use_max_new_tokens,
        "total_time_s": total_time,
        "peak_memory_gb": round(peak_mem_gb, 2),
        "num_rounds": len(rounds),
        "rounds": rounds,
    }
    print(f"  TOTAL: {total_time:.2f}s  peak_mem={peak_mem_gb:.2f}GB", flush=True)
    return result


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(ckpt, attn_impl, gpu_id=None):
    device_map = f"cuda:{gpu_id}" if gpu_id is not None else "auto"
    print(f"\n>>> Loading model with attn_implementation={attn_impl}, device_map={device_map} ...", flush=True)
    t0 = time.time()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        ckpt,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        device_map=device_map,
    )
    elapsed = time.time() - t0
    print(f">>> Model loaded in {elapsed:.1f}s", flush=True)
    return model


def unload_model(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(">>> Model unloaded, GPU cache cleared", flush=True)


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def print_summary_table(all_results):
    """Print a comparison table of all configs."""
    baseline_time = all_results[0]["total_time_s"]

    print("\n")
    print("=" * 90)
    print("  ABLATION RESULTS SUMMARY")
    print("=" * 90)
    header = f"{'Config':<25} {'Total(s)':>10} {'Speedup':>10} {'Peak Mem(GB)':>14} {'Rounds':>8}"
    print(header)
    print("-" * 90)
    for r in all_results:
        speedup = baseline_time / r["total_time_s"] if r["total_time_s"] > 0 else 0
        print(
            f"{r['config_name']:<25} {r['total_time_s']:>10.2f} "
            f"{speedup:>9.2f}x {r['peak_memory_gb']:>14.2f} {r['num_rounds']:>8}"
        )
    print("-" * 90)

    # Per-round breakdown
    print("\n  PER-ROUND TIMING (seconds)")
    print("-" * 90)
    # Build round names from baseline
    round_names = [rd["round"] for rd in all_results[0]["rounds"]]
    header_parts = f"{'Config':<25}"
    for rn in round_names:
        header_parts += f" {rn:>12}"
    print(header_parts)
    print("-" * 90)
    for r in all_results:
        row = f"{r['config_name']:<25}"
        for rd in r["rounds"]:
            row += f" {rd['time_s']:>12.2f}"
        print(row)
    print("-" * 90)


def check_consistency(all_results):
    """Check if outputs match baseline (greedy decoding should be deterministic)."""
    baseline = all_results[0]
    baseline_outputs = {rd["round"]: rd["output"] for rd in baseline["rounds"]}

    print("\n  OUTPUT CONSISTENCY CHECK (vs baseline)")
    print("-" * 90)
    for r in all_results[1:]:
        mismatches = []
        for rd in r["rounds"]:
            bl_out = baseline_outputs.get(rd["round"], "")
            if rd["output"] != bl_out:
                mismatches.append(rd["round"])
        status = "PASS" if not mismatches else f"MISMATCH in: {', '.join(mismatches)}"
        print(f"  {r['config_name']:<25} {status}")
    print("-" * 90)


def format_results_text(all_results):
    """Return a formatted text summary."""
    lines = []
    baseline_time = all_results[0]["total_time_s"]

    lines.append("ABLATION STUDY: VLM INFERENCE PERFORMANCE")
    lines.append("=" * 60)
    lines.append("")

    for r in all_results:
        speedup = baseline_time / r["total_time_s"] if r["total_time_s"] > 0 else 0
        lines.append(f"Config: {r['config_name']}")
        lines.append(f"  use_cache={r['use_cache']}  use_max_new_tokens={r['use_max_new_tokens']}")
        lines.append(f"  attn_impl={r.get('attn_impl', 'sdpa')}")
        lines.append(f"  Total time: {r['total_time_s']:.2f}s  Speedup: {speedup:.2f}x")
        lines.append(f"  Peak memory: {r['peak_memory_gb']:.2f} GB")
        lines.append(f"  Rounds:")
        for rd in r["rounds"]:
            lines.append(f"    {rd['round']}: {rd['time_s']:.2f}s  tokens={rd['tokens']}")
        lines.append("")

    # Consistency
    baseline_outputs = {rd["round"]: rd["output"] for rd in all_results[0]["rounds"]}
    lines.append("OUTPUT CONSISTENCY (vs baseline):")
    for r in all_results[1:]:
        mismatches = []
        for rd in r["rounds"]:
            if rd["output"] != baseline_outputs.get(rd["round"], ""):
                mismatches.append(rd["round"])
        status = "PASS" if not mismatches else f"MISMATCH: {', '.join(mismatches)}"
        lines.append(f"  {r['config_name']}: {status}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Ablation study for VLM inference")
    parser.add_argument("--demo_path", type=str, default=os.path.join(PROJECT_ROOT, "demo"))
    parser.add_argument("--ckpt", type=str, default=os.path.join(PROJECT_ROOT, "pretrain/vlm"))
    parser.add_argument("--output_dir", type=str, default=os.path.join(os.path.dirname(__file__), "results"))
    parser.add_argument("--skip_group1", action="store_true",
                        help="Skip Group 1 (sdpa) and load results from prior run")
    parser.add_argument("--gpu", type=int, default=None,
                        help="Use a single GPU by ID (e.g. --gpu 0). Default: auto (all GPUs)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load processor once
    load_processor()

    # Load image
    demo_files = sorted([f for f in os.listdir(args.demo_path) if f.endswith(".png")])
    if not demo_files:
        raise FileNotFoundError(f"No .png files found in {args.demo_path}")
    image_path = os.path.join(args.demo_path, demo_files[0])
    print(f"Using image: {image_path}")
    input_image = Image.open(image_path)
    im_resized = input_image.resize((512, 512), Image.LANCZOS).convert("RGB")

    # Load prompt
    with open(os.path.join(PROJECT_ROOT, "dataset/overall_prompt.txt"), "r", encoding="utf-8") as f:
        prompt_text = f.read()

    all_results = []

    # ===================================================================
    # Group 1: Model loaded with sdpa
    # ===================================================================
    if args.skip_group1:
        prior_raw = os.path.join(args.output_dir, "group1_results.json")
        if os.path.exists(prior_raw):
            print(f"\n>>> Loading Group 1 results from {prior_raw}", flush=True)
            with open(prior_raw) as f:
                all_results = json.load(f)
            print(f">>> Loaded {len(all_results)} configs from prior run", flush=True)
        else:
            print(">>> ERROR: --skip_group1 but no prior results found!", flush=True)
            return
    else:
        print("\n" + "#" * 60, flush=True)
        print("  GROUP 1: attn_implementation = sdpa", flush=True)
        print("#" * 60, flush=True)

        model = load_model(args.ckpt, "sdpa", gpu_id=args.gpu)

        group1_configs = [
            {"name": "Baseline",       "use_cache": False, "use_max_new_tokens": False},
            {"name": "+A (use_cache)",  "use_cache": True,  "use_max_new_tokens": False},
            {"name": "+C (max_new_tok)","use_cache": False, "use_max_new_tokens": True},
        ]

        for cfg in group1_configs:
            result = run_single_config(model, im_resized, prompt_text, cfg)
            result["attn_impl"] = "sdpa"
            all_results.append(result)

        unload_model(model)

        # Save Group 1 results for potential resume
        g1_path = os.path.join(args.output_dir, "group1_results.json")
        with open(g1_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f">>> Group 1 results saved to {g1_path}", flush=True)

    # ===================================================================
    # Group 2: Model loaded with flash_attention_2 (fallback to eager)
    # ===================================================================
    group2_attn = "flash_attention_2"
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        print("\n>>> flash_attn not installed, falling back to eager attention",
              flush=True)
        group2_attn = "eager"

    print("\n" + "#" * 60, flush=True)
    print(f"  GROUP 2: attn_implementation = {group2_attn}", flush=True)
    print("#" * 60, flush=True)

    model = load_model(args.ckpt, group2_attn, gpu_id=args.gpu)

    group2_configs = [
        {"name": f"+B ({group2_attn})", "use_cache": False, "use_max_new_tokens": False},
        {"name": "+A+B+C (all)",        "use_cache": True,  "use_max_new_tokens": True},
    ]

    for cfg in group2_configs:
        result = run_single_config(model, im_resized, prompt_text, cfg)
        result["attn_impl"] = group2_attn
        all_results.append(result)

    unload_model(model)

    # ===================================================================
    # Print results
    # ===================================================================
    print_summary_table(all_results)
    check_consistency(all_results)

    # Save JSON
    # Strip raw outputs from JSON to keep file size manageable
    json_results = []
    for r in all_results:
        jr = dict(r)
        jr["rounds"] = [
            {k: v for k, v in rd.items() if k != "output"} for rd in r["rounds"]
        ]
        # Store just output lengths for reference
        jr["output_lengths"] = {
            rd["round"]: len(rd["output"]) for rd in r["rounds"]
        }
        json_results.append(jr)

    json_path = os.path.join(args.output_dir, "results.json")
    with open(json_path, "w") as f:
        json.dump(json_results, f, indent=2)
    print(f"\nJSON results saved to: {json_path}")

    # Save formatted text
    txt_path = os.path.join(args.output_dir, "results.txt")
    with open(txt_path, "w") as f:
        f.write(format_results_text(all_results))
    print(f"Text results saved to: {txt_path}")

    # Also save raw outputs for consistency analysis
    outputs_path = os.path.join(args.output_dir, "raw_outputs.json")
    raw_outputs = {}
    for r in all_results:
        raw_outputs[r["config_name"]] = {
            rd["round"]: rd["output"] for rd in r["rounds"]
        }
    with open(outputs_path, "w") as f:
        json.dump(raw_outputs, f, indent=2)
    print(f"Raw outputs saved to: {outputs_path}")


if __name__ == "__main__":
    main()
