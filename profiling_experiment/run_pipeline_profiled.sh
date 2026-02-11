#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
# Change to parent directory (project root)
cd "$SCRIPT_DIR/.."

# Activate conda environment
source /mnt/workspace/fulian/miniforge3/etc/profile.d/conda.sh
conda activate physx-anything

# Add project root to PYTHONPATH so trellis module can be imported
export PYTHONPATH="$(pwd):$PYTHONPATH"

# ============================================
# Configuration - Modify these paths as needed
# ============================================

DATA_NAME="single"
INPUT_PATH="./data/$DATA_NAME"                              # Input images directory
OUTPUT_PATH="./output/$DATA_NAME"                        # Output directory for all intermediate results
VIDEO_PATH="./evaluation_video_physxanything"   # Output directory for rendered videos
PROFILE_OUTPUT="./profiling_experiment/profiling_results.json"  # Profiling output file

# VLM settings
VLM_CKPT="./pretrain/vlm"
SAVE_PART_PLY=True
REMOVE_BG=False

# Decoder settings
DECODER_CKPT="./pretrain/decoder"

# SimReady settings
VOXEL_DEFINE=32
PROCESS=0
FIXED_BASE=0
DEFORMABLE=0

# ============================================
# Pipeline Execution with Profiling
# ============================================

echo "================================================"
echo "Starting Profiled Pipeline Execution"
echo "================================================"
echo ""

# Reset GPU memory stats before starting
if command -v nvidia-smi &> /dev/null; then
    echo "GPU Information:"
    nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader
    echo ""
fi

echo "Starting Step 1: VLM Demo (Profiled)..."
python profiling_experiment/1_vlm_demo_profiled.py \
    --demo_path "$INPUT_PATH" \
    --output_path "$OUTPUT_PATH" \
    --save_part_ply "$SAVE_PART_PLY" \
    --remove_bg "$REMOVE_BG" \
    --ckpt "$VLM_CKPT" \
    --profile_output "$PROFILE_OUTPUT"

echo ""
echo "Starting Step 2: Decoder (Profiled)..."
python profiling_experiment/2_decoder_profiled.py \
    --demo_path "$INPUT_PATH" \
    --vlm_output_path "$OUTPUT_PATH" \
    --ckpt "$DECODER_CKPT" \
    --profile_output "$PROFILE_OUTPUT"

echo ""
echo "Starting Step 3: Split (Profiled)..."
python profiling_experiment/3_split_profiled.py \
    --basepath "$OUTPUT_PATH" \
    --profile_output "$PROFILE_OUTPUT"

echo ""
echo "Starting Step 4: SimReady Generation..."
echo "Note: Using original script (no GPU operations)"
python 4_simready_gen.py \
    --voxel_define "$VOXEL_DEFINE" \
    --basepath "$OUTPUT_PATH" \
    --process "$PROCESS" \
    --fixed_base "$FIXED_BASE" \
    --deformable "$DEFORMABLE"

# echo "Starting Step 5: Render URDF..."
# python render_urdf.py \
#     --basepath "$OUTPUT_PATH" \
#     --savepath "$VIDEO_PATH"

echo ""
echo "================================================"
echo "All steps completed successfully!"
echo "================================================"
echo ""
echo "Profiling results saved to: $PROFILE_OUTPUT"
echo ""

# Generate profiling report
if [ -f "$PROFILE_OUTPUT" ]; then
    echo "Generating profiling report..."
    python -c "
import json
import sys

with open('$PROFILE_OUTPUT', 'r') as f:
    data = json.load(f)

print('\n' + '='*70)
print('PROFILING REPORT - PIPELINE EXECUTION')
print('='*70)

total_time = 0
for step_name, step_data in data.items():
    if 'duration_seconds' in step_data:
        duration = step_data['duration_seconds']
        total_time += duration

        print(f'\n{step_name}:')
        print(f'  Duration: {duration:.2f}s ({duration/60:.2f} min)')

        # GPU Memory
        if step_data.get('gpu_memory'):
            gpu_mem = step_data['gpu_memory']
            for key in sorted(gpu_mem.keys()):
                if 'peak_allocated' in key:
                    print(f'  {key}: {gpu_mem[key]:.2f} MB ({gpu_mem[key]/1024:.2f} GB)')

        # CPU Memory
        if 'cpu_memory_mb' in step_data:
            print(f'  CPU Memory: {step_data[\"cpu_memory_mb\"]:.2f} MB ({step_data[\"cpu_memory_mb\"]/1024:.2f} GB)')

        # Top 5 substeps by duration
        if step_data.get('substeps'):
            substeps = [(name, data['duration_seconds'])
                       for name, data in step_data['substeps'].items()]
            substeps.sort(key=lambda x: x[1], reverse=True)

            print(f'  Top Substeps:')
            for name, duration in substeps[:5]:
                print(f'    {name}: {duration:.2f}s')

print(f'\n' + '='*70)
print(f'TOTAL PIPELINE TIME: {total_time:.2f}s ({total_time/60:.2f} min)')
print('='*70)
"
fi

echo ""
echo "To view detailed profiling data:"
echo "  cat $PROFILE_OUTPUT | python -m json.tool"
