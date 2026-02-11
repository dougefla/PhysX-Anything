# Profiling Experiment

This folder contains tools for profiling the PhysX-Anything pipeline to measure time consumption and GPU memory usage.

## Quick Start

```bash
# Run the profiled pipeline
./run_pipeline_profiled.sh

# View results
python visualize_profiling.py
```

## Files

- **profiling.py** - Core profiling utilities
- **1_vlm_demo_profiled.py** - Profiled VLM script
- **2_decoder_profiled.py** - Profiled decoder script (flash-attn enabled)
- **3_split_profiled.py** - Profiled mesh splitting script
- **run_pipeline_profiled.sh** - Main execution script
- **visualize_profiling.py** - Visualization and reporting
- **PROFILING_README.md** - Detailed documentation

## What Gets Measured

For each pipeline step:
- ⏱️ Execution time (total and per substep)
- 🖥️ GPU memory (peak, allocated, reserved)
- 💾 CPU memory usage
- 📊 Detailed breakdowns by operation

## Output

Results are saved to `profiling_results.json` with:
- Duration metrics for each step
- GPU memory snapshots (initial, peak, final)
- Timing for key substeps (model loading, inference, etc.)

See **PROFILING_README.md** for complete documentation.
