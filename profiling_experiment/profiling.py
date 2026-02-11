"""
Profiling utilities for tracking time consumption and GPU memory usage.
"""
import time
import torch
import json
import os
from contextlib import contextmanager
from typing import Dict, Optional
import psutil


class ProfilerStats:
    """Statistics collector for profiling."""

    def __init__(self):
        self.stats = {}
        self.current_step = None
        self.step_start_time = None

    def start_step(self, step_name: str):
        """Start timing a step."""
        self.current_step = step_name
        self.step_start_time = time.time()

        # Initialize stats for this step
        self.stats[step_name] = {
            'start_time': self.step_start_time,
            'substeps': {},
            'gpu_memory': {}
        }

        # Record initial GPU memory if available
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                self.stats[step_name]['gpu_memory'][f'gpu_{i}_initial_allocated_mb'] = (
                    torch.cuda.memory_allocated(i) / 1024**2
                )
                self.stats[step_name]['gpu_memory'][f'gpu_{i}_initial_reserved_mb'] = (
                    torch.cuda.memory_reserved(i) / 1024**2
                )

    def end_step(self):
        """End timing the current step."""
        if self.current_step is None:
            return

        end_time = time.time()
        self.stats[self.current_step]['end_time'] = end_time
        self.stats[self.current_step]['duration_seconds'] = (
            end_time - self.step_start_time
        )

        # Record final GPU memory if available
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                self.stats[self.current_step]['gpu_memory'][f'gpu_{i}_final_allocated_mb'] = (
                    torch.cuda.memory_allocated(i) / 1024**2
                )
                self.stats[self.current_step]['gpu_memory'][f'gpu_{i}_final_reserved_mb'] = (
                    torch.cuda.memory_reserved(i) / 1024**2
                )
                self.stats[self.current_step]['gpu_memory'][f'gpu_{i}_peak_allocated_mb'] = (
                    torch.cuda.max_memory_allocated(i) / 1024**2
                )
                self.stats[self.current_step]['gpu_memory'][f'gpu_{i}_peak_reserved_mb'] = (
                    torch.cuda.max_memory_reserved(i) / 1024**2
                )

        # Record CPU memory
        process = psutil.Process()
        mem_info = process.memory_info()
        self.stats[self.current_step]['cpu_memory_mb'] = mem_info.rss / 1024**2

        self.current_step = None
        self.step_start_time = None

    @contextmanager
    def profile_substep(self, substep_name: str):
        """Context manager for profiling a substep."""
        if self.current_step is None:
            yield
            return

        start_time = time.time()

        # Record GPU memory before substep
        gpu_mem_before = {}
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                gpu_mem_before[f'gpu_{i}_allocated_mb'] = (
                    torch.cuda.memory_allocated(i) / 1024**2
                )

        yield

        end_time = time.time()
        duration = end_time - start_time

        # Record GPU memory after substep
        gpu_mem_after = {}
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                gpu_mem_after[f'gpu_{i}_allocated_mb'] = (
                    torch.cuda.memory_allocated(i) / 1024**2
                )

        # Store substep stats
        self.stats[self.current_step]['substeps'][substep_name] = {
            'duration_seconds': duration,
            'gpu_memory_before': gpu_mem_before,
            'gpu_memory_after': gpu_mem_after
        }

    def save(self, output_path: str):
        """Save profiling stats to JSON file."""
        with open(output_path, 'w') as f:
            json.dump(self.stats, f, indent=2)

    def print_summary(self):
        """Print a summary of profiling stats."""
        print("\n" + "="*60)
        print("PROFILING SUMMARY")
        print("="*60)

        for step_name, step_data in self.stats.items():
            if 'duration_seconds' not in step_data:
                continue

            print(f"\n{step_name}:")
            print(f"  Duration: {step_data['duration_seconds']:.2f}s")

            if step_data.get('gpu_memory'):
                print(f"  GPU Memory:")
                for key, value in step_data['gpu_memory'].items():
                    if 'peak' in key:
                        print(f"    {key}: {value:.2f} MB")

            if step_data.get('cpu_memory_mb'):
                print(f"  CPU Memory: {step_data['cpu_memory_mb']:.2f} MB")

            if step_data.get('substeps'):
                print(f"  Substeps:")
                for substep_name, substep_data in step_data['substeps'].items():
                    print(f"    {substep_name}: {substep_data['duration_seconds']:.2f}s")

        print("\n" + "="*60)


# Global profiler instance
_profiler = None

def get_profiler() -> ProfilerStats:
    """Get the global profiler instance."""
    global _profiler
    if _profiler is None:
        _profiler = ProfilerStats()
    return _profiler

def reset_profiler():
    """Reset the global profiler."""
    global _profiler
    _profiler = ProfilerStats()
