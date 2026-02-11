"""
Visualize profiling results from the pipeline execution.
"""
import json
import argparse
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List


def load_profiling_data(file_path: str) -> Dict:
    """Load profiling data from JSON file."""
    with open(file_path, 'r') as f:
        return json.load(f)


def generate_text_report(data: Dict):
    """Generate a detailed text report."""
    print("\n" + "="*80)
    print("DETAILED PROFILING REPORT")
    print("="*80)

    total_time = 0
    step_times = []

    for step_name, step_data in data.items():
        if 'duration_seconds' not in step_data:
            continue

        duration = step_data['duration_seconds']
        total_time += duration
        step_times.append((step_name, duration))

        print(f"\n{'='*80}")
        print(f"STEP: {step_name}")
        print(f"{'='*80}")
        print(f"Duration: {duration:.2f}s ({duration/60:.2f} min)")

        # GPU Memory Statistics
        if step_data.get('gpu_memory'):
            print(f"\nGPU Memory Usage:")
            gpu_mem = step_data['gpu_memory']

            # Group by GPU
            gpus = set()
            for key in gpu_mem.keys():
                if key.startswith('gpu_'):
                    gpu_id = key.split('_')[1]
                    gpus.add(gpu_id)

            for gpu_id in sorted(gpus):
                print(f"\n  GPU {gpu_id}:")
                initial_alloc = gpu_mem.get(f'gpu_{gpu_id}_initial_allocated_mb', 0)
                final_alloc = gpu_mem.get(f'gpu_{gpu_id}_final_allocated_mb', 0)
                peak_alloc = gpu_mem.get(f'gpu_{gpu_id}_peak_allocated_mb', 0)
                peak_reserved = gpu_mem.get(f'gpu_{gpu_id}_peak_reserved_mb', 0)

                print(f"    Initial Allocated: {initial_alloc:.2f} MB ({initial_alloc/1024:.2f} GB)")
                print(f"    Final Allocated:   {final_alloc:.2f} MB ({final_alloc/1024:.2f} GB)")
                print(f"    Peak Allocated:    {peak_alloc:.2f} MB ({peak_alloc/1024:.2f} GB)")
                print(f"    Peak Reserved:     {peak_reserved:.2f} MB ({peak_reserved/1024:.2f} GB)")
                print(f"    Memory Delta:      {final_alloc - initial_alloc:+.2f} MB")

        # CPU Memory
        if 'cpu_memory_mb' in step_data:
            cpu_mem = step_data['cpu_memory_mb']
            print(f"\nCPU Memory: {cpu_mem:.2f} MB ({cpu_mem/1024:.2f} GB)")

        # Substeps
        if step_data.get('substeps'):
            print(f"\nSubsteps ({len(step_data['substeps'])} total):")

            substeps = [(name, data['duration_seconds'])
                       for name, data in step_data['substeps'].items()]
            substeps.sort(key=lambda x: x[1], reverse=True)

            print(f"\n  {'Substep':<50} {'Duration (s)':>12} {'% of Step':>10}")
            print(f"  {'-'*50} {'-'*12} {'-'*10}")

            for name, sub_duration in substeps:
                percentage = (sub_duration / duration) * 100
                print(f"  {name:<50} {sub_duration:>12.2f} {percentage:>9.1f}%")

    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")

    print(f"\nStep Breakdown:")
    print(f"  {'Step':<30} {'Duration (s)':>12} {'% of Total':>12}")
    print(f"  {'-'*30} {'-'*12} {'-'*12}")

    for step_name, duration in step_times:
        percentage = (duration / total_time) * 100
        print(f"  {step_name:<30} {duration:>12.2f} {percentage:>11.1f}%")

    print(f"\n{'='*80}")
    print(f"TOTAL PIPELINE TIME: {total_time:.2f}s ({total_time/60:.2f} min)")
    print(f"{'='*80}\n")


def plot_profiling_data(data: Dict, output_file: str = None):
    """Generate visualization plots for profiling data."""
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend

    step_names = []
    step_durations = []
    step_peak_memory = []

    for step_name, step_data in data.items():
        if 'duration_seconds' not in step_data:
            continue

        step_names.append(step_name.replace('_', ' ').title())
        step_durations.append(step_data['duration_seconds'])

        # Get peak GPU memory
        peak_mem = 0
        if step_data.get('gpu_memory'):
            for key, value in step_data['gpu_memory'].items():
                if 'peak_allocated' in key:
                    peak_mem = max(peak_mem, value)
        step_peak_memory.append(peak_mem / 1024)  # Convert to GB

    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Pipeline Profiling Results', fontsize=16, fontweight='bold')

    # 1. Duration by step (bar chart)
    ax1 = axes[0, 0]
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(step_names)))
    bars = ax1.bar(step_names, step_durations, color=colors)
    ax1.set_ylabel('Duration (seconds)', fontsize=11)
    ax1.set_title('Execution Time by Step', fontsize=12, fontweight='bold')
    ax1.tick_params(axis='x', rotation=45)

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}s',
                ha='center', va='bottom', fontsize=9)

    # 2. Duration percentage (pie chart)
    ax2 = axes[0, 1]
    ax2.pie(step_durations, labels=step_names, autopct='%1.1f%%',
            startangle=90, colors=colors)
    ax2.set_title('Time Distribution', fontsize=12, fontweight='bold')

    # 3. Peak GPU memory by step
    ax3 = axes[1, 0]
    bars = ax3.bar(step_names, step_peak_memory, color=colors)
    ax3.set_ylabel('Peak GPU Memory (GB)', fontsize=11)
    ax3.set_title('Peak GPU Memory Usage by Step', fontsize=12, fontweight='bold')
    ax3.tick_params(axis='x', rotation=45)

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}GB',
                    ha='center', va='bottom', fontsize=9)

    # 4. Timeline view
    ax4 = axes[1, 1]
    cumulative_time = 0
    timeline_data = []

    for step_name, duration in zip(step_names, step_durations):
        timeline_data.append((step_name, cumulative_time, duration))
        cumulative_time += duration

    for i, (name, start, duration) in enumerate(timeline_data):
        ax4.barh(i, duration, left=start, color=colors[i], edgecolor='black', linewidth=1)
        # Add label in the middle of the bar
        ax4.text(start + duration/2, i, f'{duration:.1f}s',
                ha='center', va='center', fontsize=9, fontweight='bold')

    ax4.set_yticks(range(len(step_names)))
    ax4.set_yticklabels(step_names)
    ax4.set_xlabel('Time (seconds)', fontsize=11)
    ax4.set_title('Sequential Timeline', fontsize=12, fontweight='bold')
    ax4.set_xlim(0, cumulative_time * 1.05)

    plt.tight_layout()

    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"\nVisualization saved to: {output_file}")
    else:
        plt.savefig('profiling_visualization.png', dpi=150, bbox_inches='tight')
        print(f"\nVisualization saved to: profiling_visualization.png")

    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Visualize profiling results')
    parser.add_argument('--input', type=str, default='./profiling_results.json',
                       help='Path to profiling JSON file')
    parser.add_argument('--output', type=str, default='profiling_visualization.png',
                       help='Path to save visualization plot')
    parser.add_argument('--no-plot', action='store_true',
                       help='Skip plot generation (text report only)')
    args = parser.parse_args()

    # Load data
    data = load_profiling_data(args.input)

    # Generate text report
    generate_text_report(data)

    # Generate plots
    if not args.no_plot:
        try:
            plot_profiling_data(data, args.output)
        except Exception as e:
            print(f"\nWarning: Could not generate plots: {e}")
            print("Text report is still available above.")


if __name__ == '__main__':
    main()
