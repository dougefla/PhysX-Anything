# Pipeline Profiling Experiment

This directory contains profiling-enabled versions of the pipeline scripts to evaluate time consumption and GPU memory usage during the PhysX-Anything pipeline execution.

## Directory Structure

```
profiling_experiment/
├── profiling.py                 # Core profiling utilities
├── visualize_profiling.py       # Visualization and reporting tool
├── 1_vlm_demo_profiled.py      # Profiled VLM script
├── 2_decoder_profiled.py       # Profiled decoder script
├── 3_split_profiled.py         # Profiled mesh splitting script
├── run_pipeline_profiled.sh    # Main execution script
├── PROFILING_README.md         # This file
└── profiling_results.json      # Output (generated after run)
```

## Files Overview

### Profiling Infrastructure
- **`profiling.py`**: Core profiling utilities for tracking time and GPU/CPU memory
- **`visualize_profiling.py`**: Script to generate detailed reports and visualizations

### Profiled Pipeline Scripts
- **`1_vlm_demo_profiled.py`**: VLM inference with profiling hooks
- **`2_decoder_profiled.py`**: 3D decoder with profiling hooks
- **`3_split_profiled.py`**: Mesh splitting with profiling hooks
- **`run_pipeline_profiled.sh`**: Shell script to run the entire profiled pipeline

## Quick Start

### Run the Profiled Pipeline

```bash
# From the profiling_experiment directory
cd profiling_experiment
./run_pipeline_profiled.sh

# Or from the project root
./profiling_experiment/run_pipeline_profiled.sh
```

This will:
1. Execute all pipeline steps (1_vlm_demo → 2_decoder → 3_split → 4_simready_gen)
2. Track timing and GPU memory for each step
3. Save results to `profiling_results.json`
4. Print a summary report at the end

### Customize Configuration

Edit the configuration section in `run_pipeline_profiled.sh`:

```bash
DATA_NAME="single"
INPUT_PATH="./data/$DATA_NAME"
OUTPUT_PATH="./output/$DATA_NAME"
PROFILE_OUTPUT="./profiling_experiment/profiling_results.json"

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
```

## Viewing Results

### Detailed Text Report

```bash
cd profiling_experiment
python visualize_profiling.py --input profiling_results.json --no-plot
```

### Generate Visualization Plots

```bash
cd profiling_experiment
python visualize_profiling.py --input profiling_results.json --output profiling_charts.png
```

This generates:
- Execution time by step (bar chart)
- Time distribution (pie chart)
- Peak GPU memory usage (bar chart)
- Sequential timeline view

### View Raw JSON

```bash
cat profiling_results.json | python -m json.tool
```

## What is Measured

### Per Step Metrics

1. **Duration**: Total execution time in seconds
2. **GPU Memory**:
   - Initial allocated memory
   - Final allocated memory
   - Peak allocated memory
   - Peak reserved memory
   - Memory delta (change during step)
3. **CPU Memory**: RSS memory usage
4. **Substep Breakdown**: Timing for key operations within each step

### Example Substeps Tracked

#### Step 1 (VLM Demo)
- `model_loading`: Time to load the VLM model
- `image_{idx}_{name}_processing`: Image preprocessing
- `image_{idx}_{name}_basic_inference`: Basic description generation
- `image_{idx}_{name}_part_{part}_inference`: Per-part voxel generation

#### Step 2 (Decoder)
- `pipeline_loading`: Decoder model loading
- `image_{idx}_{name}_preprocessing`: Voxel grid preparation
- `image_{idx}_{name}_decoder_inference`: 3D reconstruction inference
- `image_{idx}_{name}_postprocessing`: GLB generation

#### Step 3 (Split)
- `mesh_{idx}_{name}_split`: Mesh segmentation process

## Expected Output Structure

```json
{
  "1_vlm_demo": {
    "start_time": 1234567890.123,
    "end_time": 1234567990.456,
    "duration_seconds": 100.333,
    "gpu_memory": {
      "gpu_0_initial_allocated_mb": 512.5,
      "gpu_0_final_allocated_mb": 8192.3,
      "gpu_0_peak_allocated_mb": 10240.7,
      "gpu_0_peak_reserved_mb": 12288.0
    },
    "cpu_memory_mb": 4096.5,
    "substeps": {
      "model_loading": {
        "duration_seconds": 15.2,
        "gpu_memory_before": {...},
        "gpu_memory_after": {...}
      },
      ...
    }
  },
  "2_decoder": {...},
  "3_split": {...}
}
```

## Profiling Different Attention Backends

The profiling scripts use the attention backend configured in each script. To compare:

### Flash Attention (Current Default)
```python
# In 2_decoder_profiled.py
os.environ['ATTN_BACKEND'] = 'flash-attn'
```

### XFormers
```python
# In 2_decoder_profiled.py
os.environ['ATTN_BACKEND'] = 'xformers'
```

Run the pipeline with each backend and compare the `profiling_results.json` files.

## Comparing Results

To compare two profiling runs:

```bash
# Run 1: Flash Attention
./run_pipeline_profiled.sh
mv profiling_results.json profiling_flash_attn.json

# Edit 2_decoder_profiled.py to use xformers
# Then run again
./run_pipeline_profiled.sh
mv profiling_results.json profiling_xformers.json

# Compare
python visualize_profiling.py --input profiling_flash_attn.json --output charts_flash.png
python visualize_profiling.py --input profiling_xformers.json --output charts_xformers.png
```

## Notes

1. **GPU Memory Tracking**: Requires PyTorch with CUDA support
2. **Step 4 (simready_gen)**: Currently uses the original script as it has no GPU operations
3. **First Run**: May be slower due to model compilation and caching
4. **Determinism**: Results may vary slightly between runs due to system load

## Troubleshooting

### ImportError for profiling module
```bash
# Make sure you're running from the project root
cd /mnt/workspace/fulian/work/PhysX-Anything
python 1_vlm_demo_profiled.py ...
```

### CUDA Out of Memory
- Reduce batch size or image resolution in the scripts
- Monitor with: `watch -n 0.5 nvidia-smi`

### Missing matplotlib for visualization
```bash
pip install matplotlib
```

## Integration with Original Pipeline

The profiled scripts are standalone and don't modify the original pipeline. You can:

1. Run original pipeline: `./run_pipeline.sh`
2. Run profiled pipeline: `./run_pipeline_profiled.sh`

Both produce the same output, but the profiled version also generates `profiling_results.json`.
