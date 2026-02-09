#!/usr/bin/env python3
"""
Test script to measure time consumption for each part of the PhysX-Anything pipeline.

Pipeline Steps:
1. VLM Demo (1_vlm_demo.py) - VLM-based image analysis and voxel generation
2. Decoder (2_decoder.py) - 3D mesh generation using Trellis
3. Split (3_split.py) - Mesh segmentation based on voxel labels
4. SimReady Generation (4_simready_gen.py) - URDF/MJCF generation

Usage:
    python test_time_consumption.py --demo_path ./demo --output_path ./output/test_timing
"""

import os
import time
import argparse
import subprocess
import sys
from datetime import datetime

def format_time(seconds):
    """Format seconds to human-readable string."""
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = seconds // 60
        secs = seconds % 60
        return f"{int(minutes)}m {secs:.2f}s"
    else:
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        secs = seconds % 60
        return f"{int(hours)}h {int(minutes)}m {secs:.2f}s"

def run_step(step_name, command, env=None):
    """Run a pipeline step and measure its execution time."""
    print(f"\n{'='*60}")
    print(f"Starting: {step_name}")
    print(f"Command: {' '.join(command)}")
    print(f"{'='*60}")

    start_time = time.time()

    try:
        result = subprocess.run(
            command,
            env=env or os.environ.copy(),
            capture_output=False,
            text=True
        )
        elapsed = time.time() - start_time

        status = "SUCCESS" if result.returncode == 0 else f"FAILED (code: {result.returncode})"
        print(f"\n[{step_name}] {status} - Time: {format_time(elapsed)}")

        return {
            'step': step_name,
            'elapsed': elapsed,
            'success': result.returncode == 0,
            'returncode': result.returncode
        }
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"\n[{step_name}] ERROR: {str(e)} - Time: {format_time(elapsed)}")
        return {
            'step': step_name,
            'elapsed': elapsed,
            'success': False,
            'error': str(e)
        }

def main():
    parser = argparse.ArgumentParser(description="Test time consumption for PhysX-Anything pipeline")
    parser.add_argument("--demo_path", type=str, default="./demo", help="Input images directory")
    parser.add_argument("--output_path", type=str, default="./output/test_timing", help="Output directory")
    parser.add_argument("--vlm_ckpt", type=str, default="./pretrain/vlm", help="VLM checkpoint path")
    parser.add_argument("--decoder_ckpt", type=str, default="./pretrain/decoder", help="Decoder checkpoint path")
    parser.add_argument("--skip_vlm", action="store_true", help="Skip VLM step (use existing VLM output)")
    parser.add_argument("--skip_decoder", action="store_true", help="Skip decoder step")
    parser.add_argument("--skip_split", action="store_true", help="Skip split step")
    parser.add_argument("--skip_simready", action="store_true", help="Skip SimReady generation step")
    parser.add_argument("--voxel_define", type=int, default=32, help="Voxel resolution")
    parser.add_argument("--fixed_base", type=int, default=0, help="Whether to fix base in MJCF")
    parser.add_argument("--deformable", type=int, default=0, help="Whether to use deformable objects")
    parser.add_argument("--process", type=int, default=0, help="Whether to use postprocessing")
    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_path, exist_ok=True)

    print("\n" + "="*70)
    print("PhysX-Anything Pipeline Time Consumption Test")
    print("="*70)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Input path: {args.demo_path}")
    print(f"Output path: {args.output_path}")
    print("="*70)

    results = []
    total_start = time.time()

    # Step 1: VLM Demo
    if not args.skip_vlm:
        result = run_step(
            "Step 1: VLM Demo",
            [
                "python", "1_vlm_demo.py",
                "--demo_path", args.demo_path,
                "--output_path", args.output_path,
                "--save_part_ply", "True",
                "--remove_bg", "False",
                "--ckpt", args.vlm_ckpt
            ]
        )
        results.append(result)
    else:
        print("\n[Skipped] Step 1: VLM Demo")

    # Step 2: Decoder
    if not args.skip_decoder:
        result = run_step(
            "Step 2: Decoder",
            [
                "python", "2_decoder.py",
                "--demo_path", args.demo_path,
                "--vlm_output_path", args.output_path,
                "--ckpt", args.decoder_ckpt
            ]
        )
        results.append(result)
    else:
        print("\n[Skipped] Step 2: Decoder")

    # Step 3: Split
    if not args.skip_split:
        result = run_step(
            "Step 3: Split (Mesh Segmentation)",
            [
                "python", "3_split.py",
                "--basepath", args.output_path
            ]
        )
        results.append(result)
    else:
        print("\n[Skipped] Step 3: Split")

    # Step 4: SimReady Generation
    if not args.skip_simready:
        result = run_step(
            "Step 4: SimReady Generation (URDF/MJCF)",
            [
                "python", "4_simready_gen.py",
                "--voxel_define", str(args.voxel_define),
                "--basepath", args.output_path,
                "--process", str(args.process),
                "--fixed_base", str(args.fixed_base),
                "--deformable", str(args.deformable)
            ]
        )
        results.append(result)
    else:
        print("\n[Skipped] Step 4: SimReady Generation")

    total_elapsed = time.time() - total_start

    # Print summary
    print("\n" + "="*70)
    print("TIME CONSUMPTION SUMMARY")
    print("="*70)
    print(f"{'Step':<45} {'Time':>15} {'Status':>10}")
    print("-"*70)

    for r in results:
        status = "OK" if r.get('success', False) else "FAILED"
        print(f"{r['step']:<45} {format_time(r['elapsed']):>15} {status:>10}")

    print("-"*70)
    print(f"{'TOTAL':<45} {format_time(total_elapsed):>15}")
    print("="*70)

    # Calculate percentages
    if results:
        print("\nTime Distribution:")
        print("-"*40)
        for r in results:
            percentage = (r['elapsed'] / total_elapsed) * 100 if total_elapsed > 0 else 0
            bar_length = int(percentage / 2)
            bar = "█" * bar_length + "░" * (50 - bar_length)
            print(f"{r['step'].split(':')[1].strip()[:20]:<20} {bar} {percentage:>5.1f}%")

    # Save results to file
    results_file = os.path.join(args.output_path, "timing_results.txt")
    with open(results_file, 'w') as f:
        f.write(f"PhysX-Anything Pipeline Time Consumption Report\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Input: {args.demo_path}\n")
        f.write(f"Output: {args.output_path}\n")
        f.write("="*60 + "\n\n")

        for r in results:
            status = "SUCCESS" if r.get('success', False) else "FAILED"
            f.write(f"{r['step']}: {format_time(r['elapsed'])} ({status})\n")

        f.write(f"\nTotal time: {format_time(total_elapsed)}\n")

    print(f"\nResults saved to: {results_file}")
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Return non-zero if any step failed
    failed_steps = [r for r in results if not r.get('success', False)]
    if failed_steps:
        print(f"\nWarning: {len(failed_steps)} step(s) failed")
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
