#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# run_all.sh - 正式 benchmark 脚本
# 测试内容: 4 算法 × 3 规模 × 5 进程数 = 60 次运行
# 预计耗时: 较长（multiply/block_multiply 的 2048 规模约需数分钟）
# ============================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

echo "============================================"
echo " MPI 矩阵运算实验 - Full Benchmark"
echo " 算法: add, transpose, multiply, block_multiply"
echo " 规模: 512, 1024, 2048"
echo " 进程数: 1, 2, 4, 8, 16"
echo " 总运行次数: 60"
echo ""
echo " 注意: 本测试可能耗时较长（30-60 分钟）"
echo " multiply/block_multiply 的 2048 规模串行约需 6-8 秒"
echo " 建议先运行 run_quick_test.sh 确认功能正常"
echo "============================================"
echo ""

# 步骤 1: 编译
echo "[COMPILE] mpicxx -std=c++17 -O2 -Iinclude src/*.cpp ..."
mpicxx -std=c++17 -O2 -Iinclude -o mpi_matrix_experiment src/*.cpp
echo "[COMPILE] Done."
echo ""

# 步骤 2: 创建 results 目录
mkdir -p results

# 步骤 3: 重建 CSV（写入表头，清空旧数据）
printf "algorithm,matrix_size,processes,grid_shape,serial_time,parallel_time,speedup,efficiency,correct,notes\n" \
    > results/performance.csv
echo "[CSV] Header written to results/performance.csv"
echo ""

# 步骤 4: 定义测试矩阵
ALGORITHMS=("add" "transpose" "multiply" "block_multiply")
SIZES=(512 1024 2048)
PROCESSES=(1 2 4 8 16)

TOTAL_RUNS=$(( ${#ALGORITHMS[@]} * ${#SIZES[@]} * ${#PROCESSES[@]} ))
COUNT=0
FAILED=0

echo "[START] Beginning full benchmark at $(date)"
echo ""

# 步骤 5: 三重循环
for algo in "${ALGORITHMS[@]}"; do
    for N in "${SIZES[@]}"; do
        for NP in "${PROCESSES[@]}"; do
            COUNT=$((COUNT + 1))
            echo "--------------------------------------------"
            echo "[RUN ${COUNT}/${TOTAL_RUNS}] algorithm=${algo}, N=${N}, processes=${NP}"
            echo "--------------------------------------------"

            # 16 进程需要 --use-hwthread-cpus
            if [ "${NP}" -eq 16 ]; then
                mpirun --allow-run-as-root --use-hwthread-cpus -np 16 \
                    ./mpi_matrix_experiment "${algo}" "${N}"
            else
                mpirun --allow-run-as-root -np "${NP}" \
                    ./mpi_matrix_experiment "${algo}" "${N}"
            fi

            echo ""
        done
    done
done

echo "============================================"
echo " Full benchmark finished at $(date)"
echo " CSV saved to results/performance.csv"
echo " Total runs: ${COUNT}"
echo ""
echo " 查看结果:"
echo "   cat results/performance.csv"
echo "   python3 scripts/plot_results.py"
echo "============================================"
