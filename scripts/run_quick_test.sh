#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# run_quick_test.sh - 快速功能验证脚本
# 测试内容: 四个算法 × N=512 × 4 进程, 共 4 次运行
# ============================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

echo "============================================"
echo " MPI 矩阵运算实验 - Quick Test"
echo " 算法: add, transpose, multiply, block_multiply"
echo " 规模: N=512, 进程数: 4"
echo "============================================"
echo ""

# 步骤 1: 编译
echo "[COMPILE] mpicxx -std=c++17 -O2 -Iinclude src/*.cpp ..."
mpicxx -std=c++17 -O2 -Iinclude -o mpi_matrix_experiment src/*.cpp
echo "[COMPILE] Done."
echo ""

# 步骤 2: 创建 results 目录
mkdir -p results

# 步骤 3: 重建 CSV 表头
printf "algorithm,matrix_size,processes,grid_shape,serial_time,parallel_time,speedup,efficiency,correct,notes\n" \
    > results/performance.csv
echo "[CSV] Header written to results/performance.csv"
echo ""

# 步骤 4: 运行四个算法
ALGORITHMS=("add" "transpose" "multiply" "block_multiply")
N=512
NP=4
TOTAL=${#ALGORITHMS[@]}
COUNT=0

for algo in "${ALGORITHMS[@]}"; do
    COUNT=$((COUNT + 1))
    echo "--------------------------------------------"
    echo "[RUN ${COUNT}/${TOTAL}] algorithm=${algo}, N=${N}, processes=${NP}"
    echo "--------------------------------------------"
    mpirun --allow-run-as-root -np ${NP} ./mpi_matrix_experiment "${algo}" "${N}"
    echo ""
done

echo "============================================"
echo " Quick test finished."
echo " CSV saved to results/performance.csv."
echo " Expected: ${TOTAL} data rows."
echo "============================================"
