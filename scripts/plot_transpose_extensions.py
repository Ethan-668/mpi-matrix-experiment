#!/usr/bin/env python3
"""
矩阵转置扩展实验可视化脚本
读取 results/transpose_extensions.csv
生成 figures/transpose_extensions_speedup.png
     figures/transpose_extensions_runtime.png
"""

import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# 尝试使用中文字体，如果不可用则使用英文标签
try:
    from matplotlib.font_manager import FontProperties
    import subprocess
    result = subprocess.run(['fc-list', ':lang=zh'], capture_output=True, text=True)
    if result.stdout.strip():
        plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'DejaVu Sans']
        USE_CHINESE = True
    else:
        USE_CHINESE = False
except Exception:
    USE_CHINESE = False

plt.rcParams['axes.unicode_minus'] = False


def main():
    csv_path = "results/transpose_extensions.csv"
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found. Run run_transpose_extensions.sh first.")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    os.makedirs("figures", exist_ok=True)

    algorithms = df['algorithm'].unique()
    sizes = sorted(df['matrix_size'].unique())

    # 样式
    style_map = {
        'transpose': {
            'color': '#1f77b4', 'marker': 'o',
            'label': 'transpose (original)' if not USE_CHINESE else 'transpose (原始)'
        },
        'transpose_optimized': {
            'color': '#ff7f0e', 'marker': 's',
            'label': 'transpose_optimized (cache-blocking)'
        },
        'transpose_blocked': {
            'color': '#2ca02c', 'marker': '^',
            'label': 'transpose_blocked (2D block exchange)'
        },
    }

    # ============================================================
    # 图1: Speedup 对比
    # ============================================================
    fig, axes = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 4.5), sharey=True)
    if len(sizes) == 1:
        axes = [axes]

    for idx, N in enumerate(sizes):
        ax = axes[idx]
        for algo in ['transpose', 'transpose_optimized', 'transpose_blocked']:
            if algo not in algorithms:
                continue
            subset = df[(df['algorithm'] == algo) & (df['matrix_size'] == N)]
            if subset.empty:
                continue
            style = style_map[algo]
            ax.plot(subset['processes'], subset['speedup'],
                    color=style['color'], marker=style['marker'],
                    label=style['label'], linewidth=1.5, markersize=6)

        ax.set_xlabel('Processes')
        ax.set_title(f'N = {N}')
        ax.set_xticks([1, 2, 4, 8, 16])
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.set_ylabel('Speedup')

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle('Matrix Transpose Extension - Speedup Comparison', y=1.08, fontsize=13)
    plt.tight_layout()
    fig.savefig("figures/transpose_extensions_speedup.png", dpi=150, bbox_inches='tight')
    print("Generated: figures/transpose_extensions_speedup.png")
    plt.close()

    # ============================================================
    # 图2: Runtime 对比
    # ============================================================
    fig, axes = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 4.5), sharey=False)
    if len(sizes) == 1:
        axes = [axes]

    for idx, N in enumerate(sizes):
        ax = axes[idx]
        for algo in ['transpose', 'transpose_optimized', 'transpose_blocked']:
            if algo not in algorithms:
                continue
            subset = df[(df['algorithm'] == algo) & (df['matrix_size'] == N)]
            if subset.empty:
                continue
            style = style_map[algo]
            ax.plot(subset['processes'], subset['parallel_time'],
                    color=style['color'], marker=style['marker'],
                    label=style['label'], linewidth=1.5, markersize=6)

        ax.set_xlabel('Processes')
        ax.set_title(f'N = {N}')
        ax.set_xticks([1, 2, 4, 8, 16])
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.set_ylabel('Parallel Time (seconds)')

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle('Matrix Transpose Extension - Parallel Runtime Comparison', y=1.08, fontsize=13)
    plt.tight_layout()
    fig.savefig("figures/transpose_extensions_runtime.png", dpi=150, bbox_inches='tight')
    print("Generated: figures/transpose_extensions_runtime.png")
    plt.close()


if __name__ == "__main__":
    main()
