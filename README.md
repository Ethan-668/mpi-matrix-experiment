# MPI Matrix Experiment

MPI 矩阵运算实验 — 《并行计算》课程实验一

## 实验环境

| 项目 | 配置 |
|------|------|
| 服务器 | 华为云 ECS |
| 操作系统 | Ubuntu 22.04 Server 64bit |
| CPU | 16 vCPUs（8 physical cores × 2 threads） |
| 内存 | 约 32 GB |
| 编译器 | g++ 11.4.0 |
| MPI | OpenMPI 4.1.2 |
| Python | 3.10.12 |
| 开发方式 | VS Code Remote-SSH |

## 工程结构

```
mpi_matrix_experiment/
├── src/
│   └── mpi_matrix_experiment.cpp   # 主程序（四个算法 + 串行 + 并行 + 校验 + 计时）
├── scripts/
│   ├── run_quick_test.sh           # 快速功能验证脚本
│   ├── run_all.sh                  # 正式 benchmark 脚本
│   └── plot_results.py             # 可视化脚本
├── results/
│   └── performance.csv             # 性能数据（由 run_all.sh 生成）
├── figures/
│   ├── runtime_comparison.png
│   ├── speedup_comparison.png
│   ├── efficiency_comparison.png
│   ├── multiply_vs_block.png
│   └── algorithm_characteristics.png
├── docs/
│   └── report_material.md          # 实验报告和 PPT 素材
├── TaskBackground.md               # 实验需求文档
└── README.md
```

## 编译

```bash
cd /root/mpi_matrix_experiment
mpic++ -std=c++17 -O2 -o mpi_matrix_experiment src/mpi_matrix_experiment.cpp
```

## 单次运行

```bash
# 矩阵加法，4 进程，N=512
mpirun --allow-run-as-root -np 4 ./mpi_matrix_experiment add 512

# 矩阵转置，4 进程，N=512
mpirun --allow-run-as-root -np 4 ./mpi_matrix_experiment transpose 512

# 普通矩阵乘法，4 进程，N=512
mpirun --allow-run-as-root -np 4 ./mpi_matrix_experiment multiply 512

# 分块矩阵乘法，4 进程，N=512
mpirun --allow-run-as-root -np 4 ./mpi_matrix_experiment block_multiply 512
```

### 16 进程运行（需要 --use-hwthread-cpus）

```bash
mpirun --allow-run-as-root --use-hwthread-cpus -np 16 ./mpi_matrix_experiment multiply 512
```

> **说明**：OpenMPI 默认按物理核心识别 slot。本服务器有 8 个物理核心、16 个逻辑 vCPU（超线程）。
> 运行 16 进程时必须加 `--use-hwthread-cpus`，否则 OpenMPI 会报 slot 不足的错误。

## 快速功能验证

```bash
./scripts/run_quick_test.sh
```

运行 4 个算法，N=512，P=4，共 4 次。用于验证编译和功能正确，预计耗时 < 30 秒。

## 完整 Benchmark

```bash
./scripts/run_all.sh
```

运行 4 算法 × 3 规模（512/1024/2048）× 5 进程数（1/2/4/8/16）= 60 次测试。
结果自动写入 `results/performance.csv`。预计耗时 2-5 分钟。

## 生成图表

```bash
python3 scripts/plot_results.py
```

读取 `results/performance.csv`，生成以下图表到 `figures/`：

| 图表文件 | 内容 |
|---------|------|
| `runtime_comparison.png` | 串行/并行运行时间对比（P=8，三个规模） |
| `speedup_comparison.png` | 加速比曲线（N=2048，1-16 进程） |
| `efficiency_comparison.png` | 并行效率曲线（N=2048，1-16 进程） |
| `multiply_vs_block.png` | 普通乘法 vs 分块乘法对比 |
| `algorithm_characteristics.png` | 四个算法特征柱状图（N=2048，P=8） |

## CSV 字段说明

| 字段 | 说明 |
|------|------|
| algorithm | 算法名称：add / transpose / multiply / block_multiply |
| matrix_size | 矩阵维度 N（方阵 N×N） |
| processes | MPI 进程数 |
| grid_shape | 二维进程网格形状（仅 block_multiply 填写，其余为 NA） |
| serial_time | 串行运行时间（秒） |
| parallel_time | 并行运行时间（秒），含通信开销 |
| speedup | serial_time / parallel_time |
| efficiency | speedup / processes |
| correct | 正确性校验结果：PASSED / FAILED |
| notes | physical_core_test（≤8 进程）/ hyperthread_test（16 进程） |

## 四个算法简介

### 矩阵加法（add）
C = A + B。A、B 按行划分，使用 `MPI_Scatterv` 分发，各进程本地逐元素相加，`MPI_Gatherv` 汇总结果。通信主导型任务，加速比通常 < 1。

### 矩阵转置（transpose）
B = Aᵀ。A 按行分发，转置导致数据需要跨进程重新分布。使用 `MPI_Alltoallv` 全交换通信，发送前手动打包非连续列数据，接收后重组为转置行块。

### 普通矩阵乘法（multiply）
C = A × B，一维按行划分。A 按行分发（`MPI_Scatterv`），B 完整广播给所有进程（`MPI_Bcast`），各进程计算 C 的对应行块，`MPI_Gatherv` 汇总。计算密集型任务，加速效果显著。

### 分块矩阵乘法（block_multiply）
C = A × B，二维输出分块。使用 `MPI_Dims_create` + `MPI_Cart_create` 建立 pr×pc 二维进程网格，进程 (i,j) 负责 C 的一个二维子块。rank 0 向各进程发送 A 行块和手动打包的 B 列块（B 列在行主序中不连续），各进程独立计算局部 C 子块后回传 rank 0 组装。**不是 Cannon 算法，也不是严格 SUMMA，而是二维输出分块乘法。**

## 注意事项

1. 运行前必须先编译，不能直接运行 `.cpp` 文件
2. `run_all.sh` 可能耗时数分钟，2048 规模的乘法串行约需 6-8 秒
3. 所有结果以 `Correctness: PASSED` 为准
4. `block_multiply` 不是 Cannon，也不是严格 SUMMA，是二维输出分块乘法
5. 16 进程必须使用 `--use-hwthread-cpus`，否则 OpenMPI 报 slot 不足
6. 不要删除 `results/performance.csv` 和 `figures/`，它们是实验数据和图表
