#!/usr/bin/env python3
"""
plot_multiply_bt.py - B 预转置补充实验图表
生成: figures/multiply_bt_experiment.png
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(script_dir, '..')
csv_path = os.path.join(project_root, 'results', 'multiply_bt_experiment.csv')
fig_dir = os.path.join(project_root, 'figures')
os.makedirs(fig_dir, exist_ok=True)

df = pd.read_csv(csv_path)

styles = {
    'multiply':              {'color': '#7f7f7f', 'marker': 'o', 'linestyle': '-'},
    'multiply_optimized':    {'color': '#1f77b4', 'marker': 's', 'linestyle': '-'},
    'multiply_optimized_bt': {'color': '#d62728', 'marker': '^', 'linestyle': '--'},
}

labels = {
    'multiply':              'multiply (baseline i-k-j)',
    'multiply_optimized':    'multiply_optimized (blocked GEMM)',
    'multiply_optimized_bt': 'multiply_optimized_bt (B transpose + blocked)',
}

sizes = [512, 1024, 2048]
procs = [1, 4, 8, 16]

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)
fig.suptitle('B Pre-Transpose Experiment - Parallel Runtime', fontsize=14, y=1.02)

for idx, N in enumerate(sizes):
    ax = axes[idx]
    for algo in ['multiply', 'multiply_optimized', 'multiply_optimized_bt']:
        subset = df[(df['algorithm'] == algo) & (df['matrix_size'] == N)]
        subset = subset.sort_values('processes')
        ax.plot(subset['processes'], subset['parallel_time'],
                label=labels[algo], **styles[algo])

    ax.set_xlabel('Processes')
    ax.set_ylabel('Parallel Time (seconds)')
    ax.set_title(f'N = {N}')
    ax.set_xticks(procs)
    ax.grid(True, alpha=0.3)
    if N >= 1024:
        ax.set_yscale('log')

axes[0].legend(loc='upper right', fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'multiply_bt_experiment.png'), dpi=150, bbox_inches='tight')
plt.close()
print("[PLOT] figures/multiply_bt_experiment.png saved.")

# 性能对比摘要
print("\n=== multiply_optimized vs multiply_optimized_bt (N=2048) ===")
print(f"{'Procs':>6} {'optimized(s)':>14} {'bt(s)':>10} {'Diff':>8}")
for np in procs:
    opt_row = df[(df['algorithm'] == 'multiply_optimized') & (df['matrix_size'] == 2048) & (df['processes'] == np)]
    bt_row = df[(df['algorithm'] == 'multiply_optimized_bt') & (df['matrix_size'] == 2048) & (df['processes'] == np)]
    if not opt_row.empty and not bt_row.empty:
        ot = opt_row['parallel_time'].values[0]
        bt = bt_row['parallel_time'].values[0]
        diff = (bt - ot) / ot * 100
        sign = "+" if diff > 0 else ""
        print(f"{np:>6} {ot:>14.4f} {bt:>10.4f} {sign}{diff:>6.1f}%")

print("\n=== multiply_optimized vs multiply_optimized_bt (N=1024) ===")
print(f"{'Procs':>6} {'optimized(s)':>14} {'bt(s)':>10} {'Diff':>8}")
for np in procs:
    opt_row = df[(df['algorithm'] == 'multiply_optimized') & (df['matrix_size'] == 1024) & (df['processes'] == np)]
    bt_row = df[(df['algorithm'] == 'multiply_optimized_bt') & (df['matrix_size'] == 1024) & (df['processes'] == np)]
    if not opt_row.empty and not bt_row.empty:
        ot = opt_row['parallel_time'].values[0]
        bt = bt_row['parallel_time'].values[0]
        diff = (bt - ot) / ot * 100
        sign = "+" if diff > 0 else ""
        print(f"{np:>6} {ot:>14.4f} {bt:>10.4f} {sign}{diff:>6.1f}%")
