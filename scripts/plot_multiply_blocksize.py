#!/usr/bin/env python3
"""
plot_multiply_blocksize.py - Block Size 敏感性实验图表
生成: figures/multiply_blocksize_sensitivity.png
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(script_dir, '..')
csv_path = os.path.join(project_root, 'results', 'multiply_blocksize_sensitivity.csv')
fig_dir = os.path.join(project_root, 'figures')
os.makedirs(fig_dir, exist_ok=True)

df = pd.read_csv(csv_path)

styles = {
    'blk32':  {'color': '#2ca02c', 'marker': 'o', 'linestyle': '-'},
    'blk64':  {'color': '#1f77b4', 'marker': 's', 'linestyle': '-'},
    'blk128': {'color': '#d62728', 'marker': '^', 'linestyle': '-'},
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Block Size Sensitivity (N=2048)', fontsize=14, y=1.02)

procs = [4, 8, 16]

for note, style in styles.items():
    subset = df[df['notes'] == note].sort_values('processes')
    ax1.plot(subset['processes'], subset['parallel_time'],
             label=f'BLK={note[3:]}', **style)
    ax2.plot(subset['processes'], subset['speedup'],
             label=f'BLK={note[3:]}', **style)

ax1.set_xlabel('Processes')
ax1.set_ylabel('Parallel Time (seconds)')
ax1.set_title('Parallel Runtime')
ax1.set_xticks(procs)
ax1.grid(True, alpha=0.3)
ax1.legend()

ax2.plot(procs, procs, 'k:', alpha=0.3, label='Ideal')
ax2.set_xlabel('Processes')
ax2.set_ylabel('Speedup')
ax2.set_title('Speedup')
ax2.set_xticks(procs)
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'multiply_blocksize_sensitivity.png'), dpi=150, bbox_inches='tight')
plt.close()
print("[PLOT] figures/multiply_blocksize_sensitivity.png saved.")

# 打印摘要
print("\n=== Block Size 敏感性对比 (N=2048) ===")
print(f"{'BLK':>5} {'Procs':>6} {'Time(s)':>10} {'Speedup':>8}")
for _, row in df.sort_values(['notes', 'processes']).iterrows():
    print(f"{row['notes']:>5} {row['processes']:>6} {row['parallel_time']:>10.4f} {row['speedup']:>8.2f}")
