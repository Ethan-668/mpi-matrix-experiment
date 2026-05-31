#!/bin/bash
# ============================================================
# 矩阵转置扩展实验测试脚本
# 测试: transpose, transpose_optimized, transpose_blocked
# ============================================================

set -e

cd "$(dirname "$0")/.."

# 编译
echo "=========================================="
echo "编译 mpi_matrix_experiment..."
echo "=========================================="
mpicxx -std=c++17 -O2 -Iinclude -o mpi_matrix_experiment src/*.cpp
echo "编译成功"
echo ""

# 创建输出目录
mkdir -p results figures

# 清除旧的扩展实验 CSV
CSV="results/transpose_extensions.csv"
rm -f "$CSV"

# 测试参数
SIZES="512 1024 2048"
PROCS="1 2 4 8 16"
SQUARE_PROCS="1 4 16"

# MPI 运行参数
MPI_OPTS="--allow-run-as-root --oversubscribe"

echo "=========================================="
echo "开始矩阵转置扩展实验"
echo "=========================================="
echo ""

# 1. 原始 transpose
echo "--- Algorithm: transpose ---"
for N in $SIZES; do
    for P in $PROCS; do
        echo "[RUN] transpose  N=$N  P=$P"
        mpirun $MPI_OPTS -np $P ./mpi_matrix_experiment transpose $N
        echo ""
    done
done

# 2. transpose_optimized
echo "--- Algorithm: transpose_optimized ---"
for N in $SIZES; do
    for P in $PROCS; do
        echo "[RUN] transpose_optimized  N=$N  P=$P"
        mpirun $MPI_OPTS -np $P ./mpi_matrix_experiment transpose_optimized $N
        echo ""
    done
done

# 3. transpose_blocked (只支持完全平方数进程)
echo "--- Algorithm: transpose_blocked ---"
for N in $SIZES; do
    for P in $PROCS; do
        # 检查是否为完全平方数
        SQRT=$(echo "sqrt($P)" | bc)
        if [ $((SQRT * SQRT)) -eq $P ]; then
            echo "[RUN] transpose_blocked  N=$N  P=$P"
            mpirun $MPI_OPTS -np $P ./mpi_matrix_experiment transpose_blocked $N
            echo ""
        else
            echo "[SKIP] transpose_blocked requires square process count. (P=$P skipped)"
            echo ""
        fi
    done
done

echo "=========================================="
echo "实验完成"
echo "CSV 输出: $CSV"
echo "=========================================="
