# Profiling Experiment Guide

This project includes a comprehensive profiling experiment to measure performance metrics across the PhysX-Anything pipeline.

## Location

All profiling-related code is in the **`profiling_experiment/`** directory.

## Quick Start

```bash
# Run the profiled pipeline
./profiling_experiment/run_pipeline_profiled.sh

# View detailed results
cd profiling_experiment
python visualize_profiling.py
```

## What's Included

### Core Files
- **profiling.py** - Profiling utilities (time, GPU/CPU memory tracking)
- **visualize_profiling.py** - Report generation and visualization

### Profiled Scripts
- **1_vlm_demo_profiled.py** - VLM with flash-attn enabled
- **2_decoder_profiled.py** - 3D decoder with flash-attn
- **3_split_profiled.py** - Mesh segmentation

### Automation
- **run_pipeline_profiled.sh** - Execute full pipeline with profiling
- **README.md** - Quick reference
- **PROFILING_README.md** - Complete documentation

## Measured Metrics

For each pipeline step (1_vlm_demo, 2_decoder, 3_split):

✅ **Execution Time**
- Total duration
- Per-substep breakdown (e.g., model loading, inference, postprocessing)

✅ **GPU Memory**
- Initial allocated memory
- Peak allocated memory
- Final allocated memory
- Memory delta

✅ **CPU Memory**
- Process RSS memory usage

## Example Output

```json
{
  "1_vlm_demo": {
    "duration_seconds": 125.3,
    "gpu_memory": {
      "gpu_0_peak_allocated_mb": 8192.5
    },
    "substeps": {
      "model_loading": {"duration_seconds": 15.2},
      "image_0_demo.png_basic_inference": {"duration_seconds": 45.1}
    }
  }
}
```

## Comparing Flash-Attn vs XFormers

The scripts are currently configured with **flash-attn**. To compare with xformers:

1. Edit `profiling_experiment/2_decoder_profiled.py`:
   ```python
   os.environ['ATTN_BACKEND'] = 'xformers'  # Change from 'flash-attn'
   ```

2. Run the pipeline:
   ```bash
   ./profiling_experiment/run_pipeline_profiled.sh
   mv profiling_experiment/profiling_results.json profiling_xformers.json
   ```

3. Change back to flash-attn and run again for comparison

## Documentation

See **`profiling_experiment/PROFILING_README.md`** for:
- Detailed usage instructions
- Configuration options
- Output format specification
- Troubleshooting guide

## Notes

- The profiling scripts are **standalone** and don't modify original pipeline code
- Results are saved to `profiling_experiment/profiling_results.json`
- Visualizations can be generated as PNG charts
- All profiling code is isolated in the `profiling_experiment/` folder
