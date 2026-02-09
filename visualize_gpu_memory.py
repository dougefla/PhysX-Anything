#!/usr/bin/env python3
"""
Visualize GPU memory consumption and batching potential.
"""

import matplotlib.pyplot as plt
import numpy as np

# GPU Memory Data (from measurement)
total_gpu_mem_gb = 139.81  # L20X GPU
available_mem_gb = total_gpu_mem_gb * 0.9  # 90% safe threshold

# Memory consumption data
components = {
    'VLM Model Load': 15.45,
    'VLM Batch 1': 15.77,
    'VLM Batch 2': 16.51,
    'VLM Batch 4': 19.40,
    'Decoder Load': 6.56,
    'Decoder Inference': 47.68,
    'Decoder + Postprocess': 50.87,
}

# Create figure
fig = plt.figure(figsize=(16, 12))
fig.suptitle('GPU Memory Analysis for PhysX-Anything Pipeline\n(NVIDIA L20X - 140GB VRAM)',
             fontsize=16, fontweight='bold')

# 1. Memory consumption bar chart
ax1 = fig.add_subplot(2, 2, 1)
names = list(components.keys())
values = list(components.values())
colors = ['#3498db', '#3498db', '#3498db', '#3498db', '#e74c3c', '#e74c3c', '#e74c3c']
bars = ax1.barh(names, values, color=colors, edgecolor='black', linewidth=0.5)
ax1.axvline(x=available_mem_gb, color='green', linestyle='--', linewidth=2, label=f'Safe Limit ({available_mem_gb:.0f}GB)')
ax1.axvline(x=total_gpu_mem_gb, color='red', linestyle='--', linewidth=2, label=f'Total VRAM ({total_gpu_mem_gb:.0f}GB)')
ax1.set_xlabel('GPU Memory (GB)', fontsize=11)
ax1.set_title('Memory Consumption by Component', fontsize=12, fontweight='bold')
ax1.legend(loc='lower right')
ax1.set_xlim(0, 160)

for bar, val in zip(bars, values):
    ax1.text(val + 2, bar.get_y() + bar.get_height()/2, f'{val:.1f}GB',
             va='center', fontsize=9, fontweight='bold')

# 2. Batching scaling for VLM
ax2 = fig.add_subplot(2, 2, 2)
batch_sizes = [1, 2, 4, 8, 16]
vlm_mem_actual = [15.77, 16.51, 19.40]
# Estimate for larger batches (linear extrapolation from observed data)
mem_per_additional = (19.40 - 15.77) / 3  # ~1.21 GB per additional image
vlm_mem_estimated = vlm_mem_actual + [15.77 + mem_per_additional * (b-1) for b in [8, 16]]

ax2.plot(batch_sizes, vlm_mem_estimated, 'b-o', linewidth=2, markersize=8, label='VLM Memory')
ax2.axhline(y=available_mem_gb, color='green', linestyle='--', linewidth=2, label=f'Safe Limit')
ax2.fill_between(batch_sizes, vlm_mem_estimated, alpha=0.3)
ax2.set_xlabel('Batch Size', fontsize=11)
ax2.set_ylabel('GPU Memory (GB)', fontsize=11)
ax2.set_title('VLM Memory Scaling with Batch Size', fontsize=12, fontweight='bold')
ax2.legend()
ax2.set_xticks(batch_sizes)
ax2.grid(True, alpha=0.3)
ax2.set_ylim(0, 150)

# Annotate max batch
max_batch_vlm = int((available_mem_gb - 15.77) / mem_per_additional) + 1
ax2.annotate(f'Max safe batch: ~{max_batch_vlm}',
             xy=(max_batch_vlm, available_mem_gb), xytext=(max_batch_vlm+2, available_mem_gb+10),
             arrowprops=dict(arrowstyle='->', color='green'),
             fontsize=10, color='green', fontweight='bold')

# 3. Multi-GPU distribution strategy
ax3 = fig.add_subplot(2, 2, 3)
ax3.axis('off')

strategy_text = """
MULTI-GPU BATCHING STRATEGIES (4x L20X GPUs)

Strategy 1: Data Parallelism (Recommended)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Run same model on all 4 GPUs
• Process 4 images in parallel
• VLM: ~4x speedup (4 images × 17min → ~17min total)
• Decoder: ~4x speedup (4 images × 4min → ~4min total)
• Total: ~21min → ~5min for 4 images

Strategy 2: Pipeline Parallelism
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• GPU 0-1: VLM model (process images continuously)
• GPU 2-3: Decoder model (process as VLM finishes)
• Better for streaming large batches
• Reduces idle time between stages

Strategy 3: Batch + Multi-GPU Hybrid
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Each GPU: batch size 4 for VLM
• 4 GPUs × 4 batch = 16 images parallel
• Memory per GPU: ~20GB (safe margin: 120GB free)
• Estimated throughput: ~16 images / 20min
"""

ax3.text(0.05, 0.95, strategy_text, transform=ax3.transAxes, fontsize=10,
         verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.8))
ax3.set_title('Multi-GPU Strategies', fontsize=12, fontweight='bold', pad=20)

# 4. Throughput comparison
ax4 = fig.add_subplot(2, 2, 4)
scenarios = ['Current\n(Sequential)', 'Batch=4\n(1 GPU)', 'Data Parallel\n(4 GPUs)', 'Hybrid\n(4 GPUs, Batch=4)']
# Time per image in minutes
times_per_image = [21.2, 21.2/2, 21.2/4, 21.2/8]  # rough estimates
throughput = [60/t for t in times_per_image]  # images per hour

colors = ['#e74c3c', '#f39c12', '#27ae60', '#2ecc71']
bars = ax4.bar(scenarios, throughput, color=colors, edgecolor='black', linewidth=0.5)
ax4.set_ylabel('Throughput (images/hour)', fontsize=11)
ax4.set_title('Estimated Throughput Comparison', fontsize=12, fontweight='bold')
ax4.grid(axis='y', alpha=0.3)

for bar, t in zip(bars, throughput):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{t:.1f}', ha='center', fontsize=11, fontweight='bold')

# Add improvement labels
ax4.text(0.5, throughput[0] + 2, '1x', ha='center', fontsize=9, color='gray')
ax4.text(1.5, throughput[1] + 2, f'{throughput[1]/throughput[0]:.1f}x', ha='center', fontsize=9, color='gray')
ax4.text(2.5, throughput[2] + 2, f'{throughput[2]/throughput[0]:.1f}x', ha='center', fontsize=9, color='gray')
ax4.text(3.5, throughput[3] + 2, f'{throughput[3]/throughput[0]:.1f}x', ha='center', fontsize=9, color='gray')

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('./test_demo/gpu_memory_analysis.png', dpi=150, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.savefig('./output/timing_test_full/gpu_memory_analysis.png', dpi=150, bbox_inches='tight',
            facecolor='white', edgecolor='none')
print("Saved GPU memory analysis to:")
print("  - ./test_demo/gpu_memory_analysis.png")
print("  - ./output/timing_test_full/gpu_memory_analysis.png")

plt.show()
