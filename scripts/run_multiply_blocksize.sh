#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# run_multiply_blocksize.sh - Block Size 敏感性实验
# 测试: multiply_optimized_blk32, blk64, blk128
# 规模: 2048, 进程数: 4, 8, 16
# ============================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

echo "============================================"
echo " Block Size 敏感性实验"
echo " 算法: multiply_optimized_blk32/blk64/blk128"
echo " 规模: 2048, 进程数: 4, 8, 16"
echo "============================================"
echo ""

# 编译
echo "[COMPILE] mpicxx -std=c++17 -O2 -Iinclude src/*.cpp ..."
mpicxx -std=c++17 -O2 -Iinclude -o mpi_matrix_experiment src/*.cpp
echo "[COMPILE] Done."
echo ""

mkdir -p results

# 备份 performance.csv
PERF_CSV="results/performance.csv"
if [ -f "$PERF_CSV" ]; then
    cp "$PERF_CSV" "${PERF_CSV}.bak"
fi

# 写 CSV 表头
CSV="results/multiply_blocksize_sensitivity.csv"
printf "algorithm,matrix_size,processes,grid_shape,serial_time,parallel_time,speedup,efficiency,correct,notes\n" \
    > "$CSV"

# 解析输出函数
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

# 运行测试
ALGORITHMS=("multiply_optimized_blk32" "multiply_optimized_blk64" "multiply_optimized_blk128")
NOTES=("blk32" "blk64" "blk128")
N=2048
PROCS=(4 8 16)

TOTAL=$(( ${#ALGORITHMS[@]} * ${#PROCS[@]} ))
COUNT=0

for i in "${!ALGORITHMS[@]}"; do
    algo="${ALGORITHMS[$i]}"
    note="${NOTES[$i]}"
    for NP in "${PROCS[@]}"; do
        COUNT=$((COUNT + 1))
        echo "--------------------------------------------"
        echo "[RUN ${COUNT}/${TOTAL}] ${algo}, N=${N}, processes=${NP}"
        echo "--------------------------------------------"
        OUTPUT=$(mpirun --allow-run-as-root --oversubscribe -np ${NP} ./mpi_matrix_experiment "${algo}" "${N}" 2>&1)
        echo "$OUTPUT"
        parse_and_append "$OUTPUT" "$note"
        echo ""
    done
done

# 恢复 performance.csv
if [ -f "${PERF_CSV}.bak" ]; then
    mv "${PERF_CSV}.bak" "$PERF_CSV"
fi

echo "============================================"
echo " Block Size 敏感性实验完成"
echo " CSV: $CSV (${TOTAL} data rows)"
echo "============================================"
