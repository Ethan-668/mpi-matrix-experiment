#!/usr/bin/env python3
"""
plot_multiply_extensions.py - 矩阵乘法扩展优化实验图表
生成:
  figures/multiply_extensions_speedup.png
  figures/multiply_extensions_runtime.png
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# 读取数据
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(script_dir, '..')
csv_path = os.path.join(project_root, 'results', 'multiply_extensions.csv')
fig_dir = os.path.join(project_root, 'figures')
os.makedirs(fig_dir, exist_ok=True)

df = pd.read_csv(csv_path)

# 定义算法分组和样式
algo_pairs = [
    ('multiply', 'multiply_optimized', 'Multiply'),
    ('block_multiply', 'block_multiply_optimized', 'Block Multiply'),
]

styles = {
    'multiply':                   {'color': '#1f77b4', 'marker': 'o', 'linestyle': '-'},
    'multiply_optimized':         {'color': '#1f77b4', 'marker': 's', 'linestyle': '--'},
    'block_multiply':             {'color': '#d62728', 'marker': 'o', 'linestyle': '-'},
    'block_multiply_optimized':   {'color': '#d62728', 'marker': 's', 'linestyle': '--'},
}

labels = {
    'multiply':                   'multiply (baseline)',
    'multiply_optimized':         'multiply_optimized (blocked GEMM)',
    'block_multiply':             'block_multiply (baseline)',
    'block_multiply_optimized':   'block_multiply_optimized (subcomm + blocked GEMM)',
}

sizes = [512, 1024, 2048]
procs = [1, 2, 4, 8, 16]

# ============================================================
# 图 1: Speedup 对比 (每个规模一个子图)
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)
fig.suptitle('Matrix Multiply Extensions - Speedup vs Processes', fontsize=14, y=1.02)

for idx, N in enumerate(sizes):
    ax = axes[idx]
    for algo in ['multiply', 'multiply_optimized', 'block_multiply', 'block_multiply_optimized']:
        subset = df[(df['algorithm'] == algo) & (df['matrix_size'] == N)]
        subset = subset.sort_values('processes')
        ax.plot(subset['processes'], subset['speedup'],
                label=labels[algo], **styles[algo])

    # 理想加速比参考线
    ax.plot(procs, procs, 'k:', alpha=0.3, label='Ideal')
    ax.set_xlabel('Processes')
    ax.set_ylabel('Speedup')
    ax.set_title(f'N = {N}')
    ax.set_xticks(procs)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.5, 17)

axes[0].legend(loc='upper left', fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'multiply_extensions_speedup.png'), dpi=150, bbox_inches='tight')
plt.close()
print("[PLOT] figures/multiply_extensions_speedup.png saved.")

# ============================================================
# 图 2: Runtime 对比 (每个规模一个子图)
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)
fig.suptitle('Matrix Multiply Extensions - Parallel Runtime vs Processes', fontsize=14, y=1.02)

for idx, N in enumerate(sizes):
    ax = axes[idx]
    for algo in ['multiply', 'multiply_optimized', 'block_multiply', 'block_multiply_optimized']:
        subset = df[(df['algorithm'] == algo) & (df['matrix_size'] == N)]
        subset = subset.sort_values('processes')
        ax.plot(subset['processes'], subset['parallel_time'],
                label=labels[algo], **styles[algo])

    ax.set_xlabel('Processes')
    ax.set_ylabel('Parallel Time (seconds)')
    ax.set_title(f'N = {N}')
    ax.set_xticks(procs)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.5, 17)
    ax.set_yscale('log')

axes[0].legend(loc='upper right', fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'multiply_extensions_runtime.png'), dpi=150, bbox_inches='tight')
plt.close()
print("[PLOT] figures/multiply_extensions_runtime.png saved.")

# ============================================================
# 性能对比摘要
# ============================================================
print("\n" + "=" * 60)
print("性能对比摘要")
print("=" * 60)

for base, opt, name in algo_pairs:
    print(f"\n--- {name}: {base} vs {opt} ---")
    print(f"{'N':>6} {'Procs':>6} {'Base(s)':>10} {'Opt(s)':>10} {'Improvement':>12}")
    for N in sizes:
        for np in procs:
            base_row = df[(df['algorithm'] == base) & (df['matrix_size'] == N) & (df['processes'] == np)]
            opt_row = df[(df['algorithm'] == opt) & (df['matrix_size'] == N) & (df['processes'] == np)]
            if not base_row.empty and not opt_row.empty:
                bt = base_row['parallel_time'].values[0]
                ot = opt_row['parallel_time'].values[0]
                improvement = (bt - ot) / bt * 100
                print(f"{N:>6} {np:>6} {bt:>10.4f} {ot:>10.4f} {improvement:>10.1f}%")
