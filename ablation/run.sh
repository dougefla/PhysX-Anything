#!/bin/bash
# Ablation study for VLM inference performance.
#
# Usage:
#   bash ablation/run.sh                  # Run all (Group 1 + Group 2)
#   bash ablation/run.sh --skip_group1    # Run Group 2 only (loads Group 1 from prior results)
#
# Group 1 (sdpa): Baseline, +A (use_cache), +C (max_new_tokens)
# Group 2 (flash_attention_2): +B (flash_attn), +A+B+C (all)

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CONDA_ENV="/mnt/workspace/fulian/miniforge3/envs/physx-anything"
PYTHON="${CONDA_ENV}/bin/python"

if [ ! -f "${PYTHON}" ]; then
    echo "ERROR: Python not found at ${PYTHON}"
    echo "Please ensure the physx-anything conda environment exists."
    exit 1
fi

echo "Using Python: ${PYTHON}"
echo "Script dir: ${SCRIPT_DIR}"
echo ""

exec ${PYTHON} -u "${SCRIPT_DIR}/ablation_vlm.py" "$@"
