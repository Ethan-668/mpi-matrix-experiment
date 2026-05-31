#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# run_multiply_extensions.sh - 矩阵乘法扩展优化实验
# 测试算法: multiply, multiply_optimized, block_multiply, block_multiply_optimized
# 测试规模: 512, 1024, 2048
# 测试进程数: 1, 2, 4, 8, 16
# ============================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

echo "============================================"
echo " MPI 矩阵乘法扩展优化实验"
echo " 算法: multiply, multiply_optimized,"
echo "       block_multiply, block_multiply_optimized"
echo " 规模: 512, 1024, 2048"
echo " 进程数: 1, 2, 4, 8, 16"
echo "============================================"
echo ""

# 步骤 1: 编译
echo "[COMPILE] mpicxx -std=c++17 -O2 -Iinclude src/*.cpp ..."
mpicxx -std=c++17 -O2 -Iinclude -o mpi_matrix_experiment src/*.cpp
echo "[COMPILE] Done."
echo ""

# 步骤 2: 创建 results 目录
mkdir -p results

# 步骤 3: 备份 performance.csv (原版算法会写入该文件，运行后恢复)
PERF_CSV="results/performance.csv"
if [ -f "$PERF_CSV" ]; then
    cp "$PERF_CSV" "${PERF_CSV}.bak"
fi

# 步骤 4: 重建 multiply_extensions.csv 表头
CSV="results/multiply_extensions.csv"
printf "algorithm,matrix_size,processes,grid_shape,serial_time,parallel_time,speedup,efficiency,correct,notes\n" \
    > "$CSV"
echo "[CSV] Header written to $CSV"
echo ""

# 解析程序输出并追加到 CSV 的函数
parse_and_append() {
    local output="$1"
    local notes="$2"

    local algo=$(echo "$output" | grep "^Algorithm:" | awk '{print $2}')
    local mat_size=$(echo "$output" | grep "^Matrix Size:" | awk '{print $3}')
    local procs=$(echo "$output" | grep "^Processes:" | awk '{print $2}')
    local grid=$(echo "$output" | grep "^Grid Shape:" | awk '{print $3}')
    local serial=$(echo "$output" | grep "^Serial Time:" | awk '{print $3}')
    local parallel=$(echo "$output" | grep "^Parallel Time:" | awk '{print $3}')
    local speedup=$(echo "$output" | grep "^Speedup:" | awk '{print $2}')
    local eff=$(echo "$output" | grep "^Efficiency:" | awk '{print $2}')
    local correct=$(echo "$output" | grep "^Correctness:" | awk '{print $2}')

    printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n" \
        "$algo" "$mat_size" "$procs" "$grid" "$serial" "$parallel" "$speedup" "$eff" "$correct" "$notes" \
        >> "$CSV"
}

# 步骤 4: 运行测试
ALGORITHMS=("multiply" "multiply_optimized" "block_multiply" "block_multiply_optimized")
SIZES=(512 1024 2048)
PROCS=(1 2 4 8 16)

TOTAL=$(( ${#ALGORITHMS[@]} * ${#SIZES[@]} * ${#PROCS[@]} ))
COUNT=0

for algo in "${ALGORITHMS[@]}"; do
    # 确定 notes
    case "$algo" in
        multiply)                    notes="baseline" ;;
        multiply_optimized)          notes="blocked_gemm" ;;
        block_multiply)              notes="baseline_2d" ;;
        block_multiply_optimized)    notes="subcomm_bcast_blocked_gemm" ;;
    esac

    for N in "${SIZES[@]}"; do
        for NP in "${PROCS[@]}"; do
            COUNT=$((COUNT + 1))
            echo "--------------------------------------------"
            echo "[RUN ${COUNT}/${TOTAL}] algorithm=${algo}, N=${N}, processes=${NP}"
            echo "--------------------------------------------"
            OUTPUT=$(mpirun --allow-run-as-root --oversubscribe -np ${NP} ./mpi_matrix_experiment "${algo}" "${N}" 2>&1)
            echo "$OUTPUT"
            parse_and_append "$OUTPUT" "$notes"
            echo ""
        done
    done
done

# 步骤 5: 恢复 performance.csv (原版算法运行时会追加数据)
if [ -f "${PERF_CSV}.bak" ]; then
    mv "${PERF_CSV}.bak" "$PERF_CSV"
    echo "[RESTORE] performance.csv restored to original state."
fi

# 步骤 6: 去重 (optimized 版本程序内部也会写入 CSV，与脚本解析重复)
TMPFILE=$(mktemp)
head -1 "$CSV" > "$TMPFILE"
awk -F, 'NR>1' "$CSV" | sort -t, -k1,1 -k2,2n -k3,3n -u >> "$TMPFILE"
mv "$TMPFILE" "$CSV"

echo "============================================"
echo " 矩阵乘法扩展实验完成"
echo " CSV saved to $CSV"
echo " Expected: ${TOTAL} data rows + 1 header"
echo "============================================"
