#!/usr/bin/env python3
"""
plot_results.py - MPI 矩阵运算实验性能可视化脚本

读取 results/performance.csv，生成以下图表到 figures/ 目录：
  1. runtime_comparison.png    - 串行/并行运行时间对比
  2. speedup_comparison.png    - 加速比曲线
  3. efficiency_comparison.png - 并行效率曲线
  4. multiply_vs_block.png     - 普通乘法 vs 分块乘法对比
  5. algorithm_characteristics.png - 算法特征柱状图
"""

import os
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 非交互式后端，适合服务器环境
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ============================================================
# 路径设置
# ============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
CSV_PATH = os.path.join(PROJECT_ROOT, 'results', 'performance.csv')
FIGURES_DIR = os.path.join(PROJECT_ROOT, 'figures')

# ============================================================
# 数据加载与校验
# ============================================================

def load_data():
    if not os.path.exists(CSV_PATH):
        print(f"[ERROR] CSV not found: {CSV_PATH}")
        sys.exit(1)

    df = pd.read_csv(CSV_PATH)

    required_cols = ['algorithm', 'matrix_size', 'processes',
                     'serial_time', 'parallel_time', 'speedup',
                     'efficiency', 'correct']
    for col in required_cols:
        if col not in df.columns:
            print(f"[ERROR] Missing column: {col}")
            sys.exit(1)

    failed = df[df['correct'] == 'FAILED']
    if len(failed) > 0:
        print(f"[WARNING] {len(failed)} FAILED records found:")
        print(failed[['algorithm', 'matrix_size', 'processes', 'correct']])
    else:
        print(f"[OK] All {len(df)} records: PASSED")

    print(f"[OK] Loaded {len(df)} rows from {CSV_PATH}")
    return df

# ============================================================
# 图表样式配置
# ============================================================

ALGO_COLORS = {
    'add':           '#2196F3',   # 蓝
    'transpose':     '#FF9800',   # 橙
    'multiply':      '#4CAF50',   # 绿
    'block_multiply':'#F44336',   # 红
}

ALGO_LABELS = {
    'add':           'Matrix Add',
    'transpose':     'Transpose',
    'multiply':      'Multiply (1D)',
    'block_multiply':'Block Multiply (2D)',
}

ALGO_MARKERS = {
    'add':           'o',
    'transpose':     's',
    'multiply':      '^',
    'block_multiply':'D',
}

PROCESSES = [1, 2, 4, 8, 16]
SIZES = [512, 1024, 2048]
ALGORITHMS = ['add', 'transpose', 'multiply', 'block_multiply']

def setup_style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 11,
        'axes.titlesize': 13,
        'axes.labelsize': 11,
        'legend.fontsize': 10,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'figure.dpi': 100,
        'savefig.dpi': 300,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'lines.linewidth': 2.0,
        'lines.markersize': 7,
    })

# ============================================================
# 图表 1: runtime_comparison.png
# 固定 processes=8，展示四个算法在三个规模下的串行/并行时间
# ============================================================

def plot_runtime_comparison(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)
    fig.suptitle('Runtime Comparison: Serial vs Parallel (Processes=8)',
                 fontsize=14, fontweight='bold', y=1.02)

    for ax_idx, N in enumerate(SIZES):
        ax = axes[ax_idx]
        sub = df[(df['processes'] == 8) & (df['matrix_size'] == N)]

        x = np.arange(len(ALGORITHMS))
        width = 0.35

        serial_vals = []
        parallel_vals = []
        for algo in ALGORITHMS:
            row = sub[sub['algorithm'] == algo]
            if len(row) > 0:
                serial_vals.append(row['serial_time'].values[0])
                parallel_vals.append(row['parallel_time'].values[0])
            else:
                serial_vals.append(0)
                parallel_vals.append(0)

        bars1 = ax.bar(x - width/2, serial_vals, width,
                       label='Serial', color='#90A4AE', alpha=0.85, edgecolor='white')
        bars2 = ax.bar(x + width/2, parallel_vals, width,
                       label='Parallel (P=8)', color='#42A5F5', alpha=0.85, edgecolor='white')

        ax.set_title(f'N = {N}')
        ax.set_xlabel('Algorithm')
        ax.set_ylabel('Runtime (seconds)')
        ax.set_xticks(x)
        ax.set_xticklabels(['Add', 'Transpose', 'Multiply', 'Block\nMultiply'],
                           fontsize=9)
        ax.legend(fontsize=9)
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))

        # 在柱子上标注数值（仅乘法类，因为加法/转置数值太小）
        for bar in bars2:
            h = bar.get_height()
            if h > 0.05:
                ax.text(bar.get_x() + bar.get_width()/2., h * 1.02,
                        f'{h:.2f}s', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, 'runtime_comparison.png')
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {out}")

# ============================================================
# 图表 2: speedup_comparison.png
# 固定 N=2048，展示四个算法的加速比曲线
# ============================================================

def plot_speedup_comparison(df):
    fig, ax = plt.subplots(figsize=(9, 6))

    N = 2048
    sub = df[df['matrix_size'] == N]

    # 理想线性加速比参考线
    ax.plot(PROCESSES, PROCESSES, 'k--', linewidth=1.5, alpha=0.5,
            label='Ideal Linear Speedup', zorder=1)

    for algo in ALGORITHMS:
        algo_data = sub[sub['algorithm'] == algo].sort_values('processes')
        if len(algo_data) == 0:
            continue
        ax.plot(algo_data['processes'], algo_data['speedup'],
                color=ALGO_COLORS[algo],
                marker=ALGO_MARKERS[algo],
                label=ALGO_LABELS[algo],
                zorder=2)

    ax.set_title(f'Speedup vs. Number of Processes (N={N})',
                 fontweight='bold')
    ax.set_xlabel('Number of Processes')
    ax.set_ylabel('Speedup (T_serial / T_parallel)')
    ax.set_xticks(PROCESSES)
    ax.set_xticklabels([str(p) for p in PROCESSES])
    ax.legend(loc='upper left')
    ax.set_xlim(0.5, 17)
    ax.set_ylim(bottom=0)

    # 标注 8→16 进程的效率下降区域
    ax.axvline(x=8, color='gray', linestyle=':', alpha=0.5, linewidth=1)
    ax.text(8.2, ax.get_ylim()[1] * 0.95, 'Physical\nCores Full',
            fontsize=8, color='gray', va='top')

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, 'speedup_comparison.png')
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {out}")

# ============================================================
# 图表 3: efficiency_comparison.png
# 固定 N=2048，展示四个算法的并行效率曲线
# ============================================================

def plot_efficiency_comparison(df):
    fig, ax = plt.subplots(figsize=(9, 6))

    N = 2048
    sub = df[df['matrix_size'] == N]

    # 理想效率参考线
    ax.axhline(y=1.0, color='k', linestyle='--', linewidth=1.5, alpha=0.5,
               label='Ideal Efficiency = 1.0')

    for algo in ALGORITHMS:
        algo_data = sub[sub['algorithm'] == algo].sort_values('processes')
        if len(algo_data) == 0:
            continue
        ax.plot(algo_data['processes'], algo_data['efficiency'],
                color=ALGO_COLORS[algo],
                marker=ALGO_MARKERS[algo],
                label=ALGO_LABELS[algo])

    ax.set_title(f'Parallel Efficiency vs. Number of Processes (N={N})',
                 fontweight='bold')
    ax.set_xlabel('Number of Processes')
    ax.set_ylabel('Efficiency (Speedup / Processes)')
    ax.set_xticks(PROCESSES)
    ax.set_xticklabels([str(p) for p in PROCESSES])
    ax.legend(loc='upper right')
    ax.set_xlim(0.5, 17)
    ax.set_ylim(bottom=0)

    # 标注超线程区域
    ax.axvspan(8, 16, alpha=0.05, color='orange', label='Hyper-threading region')
    ax.text(11, ax.get_ylim()[1] * 0.92, 'Hyper-\nthreading',
            fontsize=8, color='darkorange', ha='center', va='top')

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, 'efficiency_comparison.png')
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {out}")

# ============================================================
# 图表 4: multiply_vs_block.png
# 普通乘法 vs 分块乘法对比（加速比 + 并行时间）
# ============================================================

def plot_multiply_vs_block(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Multiply vs Block Multiply: Performance Comparison',
                 fontsize=14, fontweight='bold')

    mul_df = df[df['algorithm'] == 'multiply']
    blk_df = df[df['algorithm'] == 'block_multiply']

    # 左图：加速比对比（固定 N=2048）
    ax = axes[0]
    N = 2048
    m = mul_df[mul_df['matrix_size'] == N].sort_values('processes')
    b = blk_df[blk_df['matrix_size'] == N].sort_values('processes')

    ax.plot(m['processes'], m['speedup'],
            color=ALGO_COLORS['multiply'], marker=ALGO_MARKERS['multiply'],
            label='Multiply (1D, Bcast B)')
    ax.plot(b['processes'], b['speedup'],
            color=ALGO_COLORS['block_multiply'], marker=ALGO_MARKERS['block_multiply'],
            label='Block Multiply (2D, B col-block)')
    ax.plot(PROCESSES, PROCESSES, 'k--', linewidth=1.2, alpha=0.4, label='Ideal')

    ax.set_title(f'Speedup Comparison (N={N})')
    ax.set_xlabel('Number of Processes')
    ax.set_ylabel('Speedup')
    ax.set_xticks(PROCESSES)
    ax.legend()
    ax.set_xlim(0.5, 17)
    ax.set_ylim(bottom=0)

    # 右图：并行时间对比（三个规模，固定 processes=8）
    ax = axes[1]
    P = 8
    x = np.arange(len(SIZES))
    width = 0.35

    m_times = []
    b_times = []
    for N in SIZES:
        mr = mul_df[(mul_df['matrix_size'] == N) & (mul_df['processes'] == P)]
        br = blk_df[(blk_df['matrix_size'] == N) & (blk_df['processes'] == P)]
        m_times.append(mr['parallel_time'].values[0] if len(mr) > 0 else 0)
        b_times.append(br['parallel_time'].values[0] if len(br) > 0 else 0)

    bars1 = ax.bar(x - width/2, m_times, width,
                   label='Multiply (1D)', color=ALGO_COLORS['multiply'],
                   alpha=0.85, edgecolor='white')
    bars2 = ax.bar(x + width/2, b_times, width,
                   label='Block Multiply (2D)', color=ALGO_COLORS['block_multiply'],
                   alpha=0.85, edgecolor='white')

    ax.set_title(f'Parallel Runtime Comparison (P={P})')
    ax.set_xlabel('Matrix Size N')
    ax.set_ylabel('Parallel Runtime (seconds)')
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in SIZES])
    ax.legend()

    for bar in bars1 + bars2:
        h = bar.get_height()
        if h > 0.05:
            ax.text(bar.get_x() + bar.get_width()/2., h * 1.01,
                    f'{h:.2f}s', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, 'multiply_vs_block.png')
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {out}")

# ============================================================
# 图表 5: algorithm_characteristics.png
# 固定 N=2048, P=8，四个算法加速比柱状图
# ============================================================

def plot_algorithm_characteristics(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Algorithm Characteristics at N=2048, P=8',
                 fontsize=14, fontweight='bold')

    N, P = 2048, 8
    sub = df[(df['matrix_size'] == N) & (df['processes'] == P)]

    speedups = []
    efficiencies = []
    colors = []
    labels = []

    for algo in ALGORITHMS:
        row = sub[sub['algorithm'] == algo]
        if len(row) > 0:
            speedups.append(row['speedup'].values[0])
            efficiencies.append(row['efficiency'].values[0])
            colors.append(ALGO_COLORS[algo])
            labels.append(ALGO_LABELS[algo])

    x = np.arange(len(labels))

    # 左图：加速比柱状图
    ax = axes[0]
    bars = ax.bar(x, speedups, color=colors, alpha=0.85, edgecolor='white', width=0.5)
    ax.axhline(y=P, color='k', linestyle='--', linewidth=1.5, alpha=0.5,
               label=f'Ideal Speedup = {P}')
    ax.set_title(f'Speedup (N={N}, P={P})')
    ax.set_xlabel('Algorithm')
    ax.set_ylabel('Speedup')
    ax.set_xticks(x)
    ax.set_xticklabels(['Add', 'Transpose', 'Multiply', 'Block\nMultiply'], fontsize=10)
    ax.legend()

    for bar, val in zip(bars, speedups):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.05,
                f'{val:.2f}x', ha='center', va='bottom', fontweight='bold', fontsize=10)

    # 右图：并行效率柱状图
    ax = axes[1]
    bars = ax.bar(x, efficiencies, color=colors, alpha=0.85, edgecolor='white', width=0.5)
    ax.axhline(y=1.0, color='k', linestyle='--', linewidth=1.5, alpha=0.5,
               label='Ideal Efficiency = 1.0')
    ax.set_title(f'Parallel Efficiency (N={N}, P={P})')
    ax.set_xlabel('Algorithm')
    ax.set_ylabel('Efficiency (Speedup / P)')
    ax.set_xticks(x)
    ax.set_xticklabels(['Add', 'Transpose', 'Multiply', 'Block\nMultiply'], fontsize=10)
    ax.legend()

    for bar, val in zip(bars, efficiencies):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                f'{val:.2f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

    # 添加算法特征注释
    char_notes = [
        'Comm.\ndominated',
        'Data\nredistrib.',
        'Compute\nintensive',
        '2D output\npartition',
    ]
    for i, note in enumerate(char_notes):
        axes[0].text(i, 0.15, note, ha='center', va='bottom',
                     fontsize=7.5, color='white', fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.2', facecolor=colors[i], alpha=0.7))

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, 'algorithm_characteristics.png')
    plt.savefig(out, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {out}")

# ============================================================
# 主函数
# ============================================================

def main():
    print("=" * 50)
    print(" MPI Matrix Experiment - Plot Results")
    print("=" * 50)

    # 创建 figures 目录
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # 加载数据
    df = load_data()

    # 设置图表样式
    setup_style()

    print("\n[PLOTTING] Generating figures...")

    plot_runtime_comparison(df)
    plot_speedup_comparison(df)
    plot_efficiency_comparison(df)
    plot_multiply_vs_block(df)
    plot_algorithm_characteristics(df)

    print("\n" + "=" * 50)
    print(" All figures saved to: figures/")
    print("=" * 50)
    print("  runtime_comparison.png")
    print("  speedup_comparison.png")
    print("  efficiency_comparison.png")
    print("  multiply_vs_block.png")
    print("  algorithm_characteristics.png")

if __name__ == '__main__':
    main()
