#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

# ============================================
# Configuration - Modify these paths as needed
# ============================================

DATA_NAME="output_birefnet_final"
INPUT_PATH="./data/$DATA_NAME"                              # Input images directory
OUTPUT_PATH="./output/$DATA_NAME"                        # Output directory for all intermediate results
VIDEO_PATH="./evaluation_video_physxanything"   # Output directory for rendered videos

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
# Pipeline Execution
# ============================================

# echo "Starting Step 1: VLM Demo..."
# python 1_vlm_demo.py \
#     --demo_path "$INPUT_PATH" \
#     --output_path "$OUTPUT_PATH" \
#     --save_part_ply "$SAVE_PART_PLY" \
#     --remove_bg "$REMOVE_BG" \
#     --ckpt "$VLM_CKPT"

echo "Starting Step 2: Decoder..."
python 2_decoder.py \
    --demo_path "$INPUT_PATH" \
    --vlm_output_path "$OUTPUT_PATH" \
    --ckpt "$DECODER_CKPT"

echo "Starting Step 3: Split..."
python 3_split.py \
    --basepath "$OUTPUT_PATH"

echo "Starting Step 4: SimReady Generation..."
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

echo "All steps completed successfully!"
