#!/usr/bin/env python3
"""
Visualize the time consumption results from the PhysX-Anything pipeline.
"""

import matplotlib.pyplot as plt
import numpy as np

# Timing data from the test (1 image)
steps = [
    "Step 1: VLM Demo\n(Qwen2.5-VL)",
    "Step 2: Decoder\n(Trellis 3D)",
    "Step 3: Split\n(Mesh Segmentation)",
    "Step 4: SimReady\n(URDF/MJCF)"
]

short_names = ["VLM Demo", "Decoder", "Split", "SimReady"]

# Times in seconds
times_seconds = [17*60 + 1.11, 3*60 + 59.51, 9.42, 2.80]  # [1021.11, 239.51, 9.42, 2.80]
total_time = sum(times_seconds)

# Calculate percentages
percentages = [t / total_time * 100 for t in times_seconds]

# Colors
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']

# Create figure with multiple subplots
fig = plt.figure(figsize=(16, 10))
fig.suptitle('PhysX-Anything Pipeline Time Consumption Analysis\n(Single Image Test)',
             fontsize=16, fontweight='bold', y=0.98)

# 1. Horizontal Bar Chart
ax1 = fig.add_subplot(2, 2, 1)
y_pos = np.arange(len(steps))
bars = ax1.barh(y_pos, times_seconds, color=colors, edgecolor='black', linewidth=0.5)
ax1.set_yticks(y_pos)
ax1.set_yticklabels(steps, fontsize=10)
ax1.set_xlabel('Time (seconds)', fontsize=11)
ax1.set_title('Time per Step (seconds)', fontsize=12, fontweight='bold')
ax1.invert_yaxis()

# Add time labels on bars
for i, (bar, t) in enumerate(zip(bars, times_seconds)):
    if t >= 60:
        label = f'{int(t//60)}m {t%60:.1f}s'
    else:
        label = f'{t:.2f}s'
    ax1.text(bar.get_width() + 10, bar.get_y() + bar.get_height()/2,
             label, va='center', fontsize=10, fontweight='bold')

ax1.set_xlim(0, max(times_seconds) * 1.15)
ax1.grid(axis='x', alpha=0.3)

# 2. Pie Chart
ax2 = fig.add_subplot(2, 2, 2)
explode = (0.05, 0.02, 0.02, 0.02)
wedges, texts, autotexts = ax2.pie(times_seconds, explode=explode, colors=colors,
                                    autopct=lambda pct: f'{pct:.1f}%' if pct > 2 else '',
                                    startangle=90, pctdistance=0.75)
ax2.set_title('Time Distribution (%)', fontsize=12, fontweight='bold')

# Add legend
ax2.legend(wedges, short_names, title="Steps", loc="center left",
           bbox_to_anchor=(1, 0, 0.5, 1), fontsize=10)

# 3. Log Scale Bar Chart (to show small values)
ax3 = fig.add_subplot(2, 2, 3)
x_pos = np.arange(len(short_names))
bars3 = ax3.bar(x_pos, times_seconds, color=colors, edgecolor='black', linewidth=0.5)
ax3.set_xticks(x_pos)
ax3.set_xticklabels(short_names, fontsize=10)
ax3.set_ylabel('Time (seconds, log scale)', fontsize=11)
ax3.set_title('Time Comparison (Log Scale)', fontsize=12, fontweight='bold')
ax3.set_yscale('log')
ax3.grid(axis='y', alpha=0.3)

# Add value labels
for bar, t in zip(bars3, times_seconds):
    if t >= 60:
        label = f'{int(t//60)}m {t%60:.1f}s'
    else:
        label = f'{t:.2f}s'
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.1,
             label, ha='center', fontsize=9, fontweight='bold')

# 4. Summary Table
ax4 = fig.add_subplot(2, 2, 4)
ax4.axis('off')

# Create table data
table_data = [
    ['Step', 'Time', 'Percentage', 'Description'],
    ['VLM Demo', f'{int(times_seconds[0]//60)}m {times_seconds[0]%60:.1f}s', f'{percentages[0]:.1f}%', 'Vision-Language Model inference'],
    ['Decoder', f'{int(times_seconds[1]//60)}m {times_seconds[1]%60:.1f}s', f'{percentages[1]:.1f}%', '3D mesh generation (Trellis)'],
    ['Split', f'{times_seconds[2]:.2f}s', f'{percentages[2]:.1f}%', 'Mesh segmentation'],
    ['SimReady', f'{times_seconds[3]:.2f}s', f'{percentages[3]:.1f}%', 'URDF/MJCF generation'],
    ['', '', '', ''],
    ['TOTAL', f'{int(total_time//60)}m {total_time%60:.1f}s', '100%', '']
]

# Create table
table = ax4.table(cellText=table_data, loc='center', cellLoc='center',
                  colWidths=[0.2, 0.2, 0.15, 0.4])
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.8)

# Style header row
for j in range(4):
    table[(0, j)].set_facecolor('#2C3E50')
    table[(0, j)].set_text_props(color='white', fontweight='bold')

# Style total row
for j in range(4):
    table[(6, j)].set_facecolor('#ECF0F1')
    table[(6, j)].set_text_props(fontweight='bold')

# Color code step rows
for i in range(1, 5):
    table[(i, 0)].set_facecolor(colors[i-1] + '40')  # Add alpha

ax4.set_title('Summary Table', fontsize=12, fontweight='bold', pad=20)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('./output/timing_test_full/timing_visualization.png', dpi=150, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.savefig('./test_demo/timing_visualization.png', dpi=150, bbox_inches='tight',
            facecolor='white', edgecolor='none')
print("Saved visualization to:")
print("  - ./output/timing_test_full/timing_visualization.png")
print("  - ./test_demo/timing_visualization.png")

plt.show()
