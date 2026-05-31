# 实验一：MPI 矩阵运算实验

实验报告素材文档

---

## （一）实验目的

通过 MPI 实现矩阵加法、矩阵转置、普通矩阵乘法和分块矩阵乘法四种并行算法，掌握以下并行计算基本方法：

- **数据划分**：如何将矩阵按行、按列、按块分配给多个进程
- **任务分配**：不同 MPI 进程分别负责哪些数据和计算任务
- **通信机制**：Scatterv、Gatherv、Bcast、Alltoallv、Send/Recv 的适用场景
- **局部计算**：每个进程如何只计算自己负责的部分
- **结果汇总**：局部结果如何合并为完整结果
- **性能评估**：加速比、并行效率、可扩展性分析

---

## （二）设计要求

### 基本信息

| 项目 | 内容 |
|------|------|
| 实验名称 | 实验一：MPI 矩阵运算实验 |
| 实验类型 | 综合 |
| 实验平台 | 华为云 ECS + Ubuntu 22.04 + OpenMPI 4.1.2 |
| 测试规模 | 512、1024、2048 |
| 进程数 | 1、2、4、8、16 |
| 输出内容 | CSV 数据和 5 张性能图表 |

### 实验环境

| 项目 | 配置 |
|------|------|
| 服务器 | 华为云 ECS |
| 操作系统 | Ubuntu 22.04 Server 64bit |
| CPU | 16 vCPUs（8 个物理核心，每核心 2 个硬件线程） |
| 内存 | 约 32 GB |
| 编译器 | g++ 11.4.0 |
| MPI 实现 | OpenMPI 4.1.2 |
| Python | 3.10.12（用于可视化） |
| 开发方式 | VS Code Remote-SSH |

### 实验内容

本实验实现四个 MPI 并行矩阵运算算法，每个算法均包含：

1. 串行版本（用于正确性校验和性能基准）
2. MPI 并行版本
3. 正确性校验（double 误差允许 1e-6）
4. 运行时间统计（MPI_Wtime）
5. 加速比和并行效率计算
6. CSV 结果导出

### 性能测试设计

| 维度 | 取值 |
|------|------|
| 矩阵规模 | 512、1024、2048 |
| 进程数 | 1、2、4、8、16 |
| 算法 | add、transpose、multiply、block_multiply |
| 总测试次数 | 4 × 3 × 5 = 60 次 |

测试分类：

- **主测试**（1/2/4/8 进程）：体现物理核心并行效果
- **扩展测试**（16 进程）：体现逻辑 vCPU / 超线程下的扩展效果

性能指标：

| 指标 | 计算方式 | 含义 |
|------|---------|------|
| serial_time | MPI_Wtime 计时 | rank 0 串行执行时间 |
| parallel_time | MPI_Barrier + MPI_Wtime | 含分发、计算、汇总的完整并行时间 |
| speedup | serial_time / parallel_time | 并行相对串行的加速倍数 |
| efficiency | speedup / processes | 每个进程的资源利用率 |

---

## （三）实验原理

### 3.0 MPI 并行计算基本原理

MPI（Message Passing Interface）是一种多进程消息传递并行编程模型，适用于分布式内存系统。其核心思想是：多个独立进程通过显式消息传递进行协作计算。

基本概念：

- 每个进程通过 `rank`（编号）区分身份，通过 `size` 获取进程总数
- rank 0 通常作为主进程，负责矩阵初始化、数据分发、结果汇总和输出
- 其他进程作为工作进程，负责接收数据、执行局部计算、返回结果

本实验的并行计算流程遵循以下模式：

1. 数据分发：rank 0 将矩阵数据按划分策略分发给各进程
2. 局部计算：每个进程独立计算自己负责的部分
3. 进程通信：必要时进程间交换中间数据
4. 结果汇总：各进程将局部结果发回 rank 0 组装为完整结果

本实验涉及的主要 MPI 函数：

| 函数 | 用途 |
|------|------|
| MPI_Scatterv | 不等长数据分发（一对多） |
| MPI_Gatherv | 不等长数据汇总（多对一） |
| MPI_Bcast | 广播完整数据（一对多） |
| MPI_Alltoallv | 全对全不等长数据交换 |
| MPI_Dims_create | 自动确定多维网格维度 |
| MPI_Cart_create | 建立笛卡尔拓扑通信域 |
| MPI_Send / MPI_Recv | 点对点消息传递 |

---

### 3.1 矩阵加法（C = A + B）

**并行思想**：数据划分 + 局部独立计算

**数据划分方式**：
- N 行矩阵按进程数 p 均匀划分
- 前 `N % p` 个进程各分 `N/p + 1` 行，其余分 `N/p` 行
- 体现负载均衡处理

**通信流程**：
```
rank 0 生成 A[N×N], B[N×N]
    ↓ MPI_Scatterv（分发 A 行块，不等长）
    ↓ MPI_Scatterv（分发 B 行块，不等长）
各进程：local_C = local_A + local_B（逐元素，无进程间依赖）
    ↓ MPI_Gatherv（汇总 C 行块）
rank 0 校验
```

**使用的 MPI 函数**：

| 函数 | 原因 |
|------|------|
| MPI_Scatterv | 行数不整除时各进程接收长度不同，需要不等长分发 |
| MPI_Gatherv | 对应不等长汇总 |

**特点**：计算量 O(N²)，通信量也是 O(N²)，计算/通信比 ≈ 1，通信开销主导，加速比通常 < 1。

---

### 3.2 矩阵转置（B = Aᵀ）

**并行思想**：数据重分布 + 全交换通信

**数据划分方式**：
- 输入 A 按行划分，进程 i 持有 A 的第 i 个行块
- 转置后，原来的"行"变成"列"，数据需要跨进程重新分布
- 本质是全对全（All-to-All）数据交换

**通信流程**：
```
rank 0 生成 A[N×N]
    ↓ MPI_Scatterv（按行分发 A）
各进程：将 local_A 中属于不同目标进程的列范围手动打包
    ↓ MPI_Alltoallv（全交换：每个进程向每个进程发送对应列块）
各进程：将收到的数据重组为转置后的局部行块
    ↓ MPI_Gatherv（汇总到 rank 0）
rank 0 校验 B[i][j] == A[j][i]
```

**打包逻辑**（关键）：
- 发送给目标进程 t 的数据：`local_A` 中列范围 `[row_displs[t], row_displs[t]+row_counts[t])` 的元素
- B 的列在行主序内存中不连续，必须手动打包成连续数组

**使用的 MPI 函数**：

| 函数 | 原因 |
|------|------|
| MPI_Scatterv | 按行分发输入矩阵 |
| MPI_Alltoallv | 转置本质是全对全数据重分布 |
| MPI_Gatherv | 汇总最终结果 |

**特点**：矩阵转置几乎不包含复杂浮点运算，主要开销来自数据打包、全交换通信、接收端重组和内存访问，因此整体表现为通信和内存访问主导。Alltoallv 属于通信开销较大的集合通信模式，因为每个进程都可能与其他所有进程交换不同长度的数据。

---

### 3.3 普通矩阵乘法（C = A × B，一维按行划分）

**并行思想**：一维数据划分 + 广播通信 + 计算密集型并行

**数据划分方式**：
- A 按行划分，进程 i 持有 A 的第 i 个行块（rows_i × N）
- B 完整广播给所有进程（每个进程持有完整 B[N×N]）
- 进程 i 计算 C 的对应行块：`C_rows = A_rows × B`

**通信流程**：
```
rank 0 生成 A[N×N], B[N×N]
    ↓ MPI_Scatterv（分发 A 行块）
    ↓ MPI_Bcast（广播完整 B 给所有进程）
各进程：local_C = local_A × B（i-k-j 循环，cache 友好）
    ↓ MPI_Gatherv（汇总 C 行块）
rank 0 校验
```

**局部乘法循环顺序**（i-k-j，cache 友好）：
```cpp
for (int i = 0; i < rows; i++)
    for (int k = 0; k < N; k++) {
        double aik = A_local[i*N + k];
        for (int j = 0; j < N; j++)
            C_local[i*N + j] += aik * B[k*N + j];
    }
```

**使用的 MPI 函数**：

| 函数 | 原因 |
|------|------|
| MPI_Scatterv | A 按行不等长分发 |
| MPI_Bcast | 每个进程需要完整 B 才能计算乘法 |
| MPI_Gatherv | 汇总 C 行块 |

**特点**：计算量 O(N³/p)，通信量 O(N²)（广播 B），计算/通信比 = O(N/p)。N 越大，通信占比越小，加速比越接近线性。局限：每个进程必须持有完整 B，内存不可扩展。

---

### 3.4 分块矩阵乘法（C = A × B，二维输出分块）

> **算法定位**：二维进程网格下的输出分块矩阵乘法。不是 Cannon 算法，也不是严格 SUMMA 算法，而是课程实验中适合实现和讲解的二维输出划分方案。

**并行思想**：二维进程拓扑 + 二维输出划分 + 内存可扩展性

**进程网格**：

| 进程数 | 网格 pr×pc | 说明 |
|--------|-----------|------|
| 1 | 1×1 | 退化为串行 |
| 2 | 2×1 | 矩形网格 |
| 4 | 2×2 | 正方形网格 |
| 8 | 4×2 | 矩形网格 |
| 16 | 4×4 | 正方形网格 |

**数据划分方式**：
- 进程 (i,j) 负责 C 的一个二维子块 C_ij，大小 rows_i × cols_j
- 计算 C_ij 需要：A 的第 i 行块（rows_i × N）和 B 的第 j 列块（N × cols_j）
- 行划分：N 行按 pr 划分；列划分：N 列按 pc 划分

**通信流程**：
```
rank 0 生成 A[N×N], B[N×N]
    ↓ MPI_Cart_create 建立二维笛卡尔拓扑
    ↓ MPI_Cart_coords 获取每个进程坐标 (i,j)
    ↓ rank 0 向进程 (i,j) 发送 A 行块（连续内存，直接 MPI_Send）
    ↓ rank 0 向进程 (i,j) 发送 B 列块（手动打包后 MPI_Send）
各进程：local_C = A_row_block × B_col_block（i-k-j 循环）
    ↓ 各进程将 local_C 发回 rank 0（MPI_Send）
rank 0 按坐标 (i,j) 将子块写回完整 C（按行逐段拷贝）
rank 0 校验
```

**B 列块打包**（关键）：
```cpp
// B 的列在行主序中不连续，必须手动打包
for (int r = 0; r < N; r++)
    for (int c = 0; c < cols_j; c++)
        packed_B[r * cols_j + c] = B[r * N + col_start + c];
```

**C 子块写回**（关键）：
```cpp
// local_C 是连续子块，但完整 C 每行长度为 N，不能整块 memcpy
for (int r = 0; r < rows_i; r++)
    for (int c = 0; c < cols_j; c++)
        C[(row_start + r) * N + col_start + c] = local_C[r * cols_j + c];
```

**使用的 MPI 函数**：

| 函数 | 原因 |
|------|------|
| MPI_Dims_create | 自动确定最优二维网格维度 |
| MPI_Cart_create | 建立二维笛卡尔拓扑（reorder=0） |
| MPI_Cart_coords | 获取进程在网格中的坐标 (i,j) |
| MPI_Send / MPI_Recv | 分发 A 行块和打包后的 B 列块 |

**与普通乘法的对比**：

| 对比维度 | 普通乘法（一维） | 分块乘法（二维） |
|---------|----------------|----------------|
| 划分方式 | A 按行，B 不划分 | A 按行块，B 按列块 |
| 每进程持有 B | 完整 N×N | 列块 N×(N/pc) |
| 进程拓扑 | 一维线性 | 二维网格 |
| 通信方式 | Bcast（一对多广播） | Send/Recv（点对点） |
| 内存可扩展性 | 受限（B 不可分） | 更好（B 按列分割） |

---

## （四）实验（仿真）结果

### 4.1 测试方案与结果数据说明

本实验在华为云 ECS 服务器（16 vCPUs，8 物理核心，每核心 2 个硬件线程）上完成全部测试。测试分为主实验、转置扩展实验、矩阵乘法扩展实验和补充消融实验四个部分，各部分数据独立存储，互不覆盖。

主实验数据存储于 results/performance.csv，包含 add、transpose、multiply、block_multiply 四种基础算法的测试结果。测试矩阵规模为 512、1024、2048，进程数为 1、2、4、8、16，共计 60 条测试数据。所有测试均通过正确性校验（Correctness: PASSED），即并行计算结果与串行基准的逐元素误差不超过 1e-6。

转置扩展实验数据存储于 results/transpose_extensions.csv，矩阵乘法扩展实验数据存储于 results/multiply_extensions.csv，补充消融实验数据分别存储于 results/multiply_blocksize_sensitivity.csv 和 results/multiply_bt_experiment.csv。各扩展实验的正确性校验同样全部通过。

### 4.2 四类基础算法实验结果

**矩阵加法（add）**

矩阵加法的加速比在所有测试条件下均小于 1，最高仅约 0.61（N=1024，8 进程）。随进程数增加，加速比未见明显提升，并行效率从单进程的约 0.57 持续下降至 16 进程的约 0.03。该结果表明，矩阵加法的计算量为 O(N²)，与 Scatterv/Gatherv 的通信量同阶，MPI 通信和数据搬运的固定开销完全淹没了并行计算的收益。矩阵加法是典型的通信主导型任务，不适合在当前实验框架下通过增加进程数获得加速。

**矩阵转置（transpose）**

矩阵转置在小规模（N=512）下加速比低于或接近 1，随矩阵规模增大逐渐体现并行收益。N=2048 时，8 进程加速比约 1.17，16 进程加速比约 1.77，为转置算法的最高值。转置操作的本质是数据重分布，计算量仅为 O(N²)，性能主要受 Alltoallv 集合通信和 pack/unpack 内存操作的影响。大规模矩阵下数据量增大，Alltoallv 的并行传输优势开始显现，但整体加速比仍远低于理想线性加速。

**普通矩阵乘法（multiply）**

矩阵乘法是计算密集型任务，O(N³) 的计算量远大于 O(N²) 的通信量，并行加速效果显著。N=2048 时，2 进程加速比 1.73，4 进程 3.12，8 进程 5.35，16 进程 8.61。并行效率在 8 进程以内保持在 0.67 以上，16 进程时降至 0.54，反映了从物理核心扩展到硬件线程时的效率损失。单进程时加速比约 0.95（略低于 1），这是因为并行版本包含 MPI 初始化、Bcast 广播 B 矩阵等固定开销。

**分块矩阵乘法（block_multiply）**

分块矩阵乘法采用二维进程网格划分输出矩阵 C，每个进程只持有所需的 A 行块和 B 列块。整体加速比优于普通乘法：N=2048 时，4 进程加速比 3.61，8 进程 5.62，16 进程 9.42，为全部基础算法测试中的最高值。N=1024、8 进程时 block_multiply 加速比 5.72，而 multiply 为 4.28，二维划分的内存可扩展性优势较为明显。部分测试中出现效率略超 1.0 的现象（如 N=2048、1 进程时效率 1.09），可能与局部数据规模减小后缓存命中率提高、数据访问模式变化等因素有关。

**物理核心与硬件线程的对比**

从 8 进程扩展到 16 进程时，multiply 加速比从 5.35 提升到 8.61，block_multiply 从 5.62 提升到 9.42，加速比仍有增长。但并行效率明显下降：multiply 从 67% 降至 54%，block_multiply 从 70% 降至 59%。这说明硬件线程/超线程对计算密集型任务有一定收益，但由于共享物理核心的执行资源，其并行效率低于独立物理核心。

### 4.3 转置扩展优化实验结果

转置扩展实验在原始 transpose 基础上新增了 transpose_optimized（cache-blocking 优化 pack/unpack）和 transpose_blocked（二维块划分 + Sendrecv 交换）两种算法。数据来自 results/transpose_extensions.csv，测试规模为 512、1024、2048，进程数为 1、2、4、8、16（transpose_blocked 仅在完全平方数进程下运行）。

transpose_optimized 在 N=1024 和 N=2048 的少进程场景下提升明显。以 N=2048、1 进程为例，原始 transpose 并行时间约 0.0951s，transpose_optimized 降至约 0.0476s，时间减少约 49.9%。该提升来源于 cache-blocking 将 pack 阶段的 stride-N 列访问限制在 32×32 的小 tile 内，使工作集落入 L1 cache，同时 self-copy 优化避免了本进程数据经过 MPI 通信栈的往返拷贝。随进程数增加，通信时间占比上升，cache-blocking 的边际收益逐渐减小。

transpose_blocked 在当前实现下多数情况下慢于原始 transpose。例如 N=2048、4 进程时并行时间比原版高约 49%，16 进程时高约 46%。二维块划分提供了更规则的通信拓扑——每个进程只需与对称位置进程交换数据（Sendrecv），理论上通信关系更简单。但由于本实验仍采用 rank 0 中心化分发与汇总，额外的二维块打包和集中通信开销抵消了理论优势。该结果说明优化效果受数据初始分布和汇总方式的综合影响，通信拓扑的改善需要配合去中心化的数据分布才能充分发挥。

### 4.4 矩阵乘法扩展优化实验结果

矩阵乘法扩展实验新增了 multiply_optimized（cache-blocking GEMM）和 block_multiply_optimized（子通信器分发 + cache-blocking GEMM）两种优化算法。数据来自 results/multiply_extensions.csv，包含 multiply、multiply_optimized、block_multiply、block_multiply_optimized 四种算法各 15 条数据，共 60 条，全部 Correctness: PASSED。

multiply_optimized 在大规模矩阵下效果显著。N=2048、16 进程时并行时间从原版的约 0.785s 降至约 0.383s，提升约 51%；8 进程时从约 1.191s 降至约 0.615s，提升约 48%；即使在单进程下也有约 34% 的提升。该优化仅改变局部矩阵乘法的内存访问模式（从朴素循环改为 64×64 分块），通信流程完全不变，因此提升完全来自 cache 利用率的改善。N=512 时矩阵较小（约 2MB），工作集可能落入 L3 cache，cache-blocking 的额外循环控制开销可能抵消收益，优化效果接近零。

block_multiply_optimized 在 N=2048、多进程下提升明显。8 进程时并行时间从原版的约 1.274s 降至约 0.700s，提升约 45%；16 进程时从约 0.774s 降至约 0.439s，提升约 43%。该优化通过子通信器将串行分发转为并行广播（16 进程 4×4 网格时从 30 次串行 Send 减少为 6 次串行 Send + 8 次并行 Bcast），同时局部计算使用 cache-blocking GEMM，通信和计算双重优化叠加效果显著。

N=512、16 进程下 block_multiply_optimized 比原版慢约 30%。小规模任务下每个进程计算量较小（每进程仅计算 128×128 的 C 子块），子通信器创建、Bcast 和同步等固定开销占比升高，因此优化版反而可能变慢。

### 4.5 补充消融实验结果

**Block Size 敏感性实验**

为分析 cache-blocking 中块大小对性能的影响，本实验在 N=2048、进程数 4/8/16 条件下分别测试了 BLK=32、64、128 三种配置。数据来自 results/multiply_blocksize_sensitivity.csv，共 9 条数据。

实验结果显示三种块大小的性能差异整体小于 5%。BLK=128 在本实验服务器上略优（16 进程时并行时间 0.412s，而 BLK=32 为 0.444s，BLK=64 为 0.454s），可能因为循环控制开销更少且 128×128 的工作集仍在 L2/L3 cache 容纳范围内。BLK=64 是稳定的中间选择，在不同硬件上的适应性可能更好。该结果说明在 32~128 范围内，cache-blocking 的性能对块大小不特别敏感，选择 BLK=64 作为默认值是合理的。

**B 预转置实验**

为验证改变 B 矩阵数据布局是否能进一步提升性能，本实验新增 multiply_optimized_bt 算法，在 Bcast 广播 B 之后先执行本地转置 B→BT，再使用 BT 参与局部计算。数据来自 results/multiply_bt_experiment.csv，对比 multiply、multiply_optimized、multiply_optimized_bt 三种算法，测试规模 512/1024/2048，进程数 1/4/8/16，共 36 条数据。

实验结果显示 multiply_optimized_bt 在所有测试条件下均慢于 multiply_optimized。N=2048 时，BT 版本比 optimized 版本慢约 36%~42%（例如 16 进程时 0.531s vs 0.378s）。分析原因：原 multiply_optimized 的 i-k-j 循环中，内层 j 循环访问 B[k\*N+j] 本身已经是行连续访问，原版本已具有较好的 B 访问局部性；B 预转置引入了额外 O(N²) 的本地转置开销；BT 版本采用点积式 inner-k reduction，编译器向量化效果不一定优于原 i-k-j 版本。因此 B 预转置在当前 cache-blocking + i-k-j 组合下没有带来收益。该结果说明并非所有看似合理的数据布局优化都会提升性能，必须结合实际内存访问模式和实验结果判断。

### 4.6 图表结果说明

本实验共生成 11 张图表，其中主实验 5 张、转置扩展 2 张、矩阵乘法扩展 2 张、补充消融 2 张。以下说明各图表支撑的结论。

**figures/runtime_comparison.png**（运行时间对比图）：固定 8 进程，展示三个矩阵规模下四种基础算法的串行时间与并行时间对比。该图直观体现了 add/transpose 的运行时间极短（毫秒级），而 multiply/block_multiply 的运行时间较长（秒级），并行后时间明显缩短，说明计算密集型任务的并行收益远大于通信密集型任务。

**figures/speedup_comparison.png**（加速比对比图）：固定 N=2048，横轴为进程数 1→16，展示四种算法的加速比曲线与理想线性加速参考线。该图清晰展示了 add 曲线贴近零轴、transpose 缓慢爬升、multiply/block_multiply 明显上升但低于理想线的特征，8 进程后加速比增长放缓反映了硬件线程的效率限制。

**figures/efficiency_comparison.png**（并行效率对比图）：固定 N=2048，展示四种算法的并行效率随进程数的变化。add/transpose 效率极低（<0.2），multiply/block_multiply 效率随进程数增加而下降，8→16 进程区间效率下降明显，体现了 Amdahl 定律和硬件线程的资源共享限制。

**figures/multiply_vs_block.png**（两种乘法对比图）：左图为 N=2048 下两种乘法的加速比曲线对比，右图为 8 进程下三个规模的并行时间柱状图对比。该图说明 block_multiply 在多进程下加速比优于 multiply，体现了二维划分的内存可扩展性优势。

**figures/algorithm_characteristics.png**（算法特征总览图）：固定 N=2048、8 进程，以柱状图展示四种算法的加速比和效率，并标注各算法的计算特征（通信主导、数据重分布、计算密集、二维输出划分）。该图提供了一张图内对比四种算法并行特征差异的全局视角。

**figures/transpose_extensions_speedup.png 和 transpose_extensions_runtime.png**：分别展示三种转置算法的加速比和运行时间随进程数的变化，支撑 transpose_optimized 在少进程大规模下的优势和 transpose_blocked 的额外开销分析。

**figures/multiply_extensions_speedup.png 和 multiply_extensions_runtime.png**：分别展示四种矩阵乘法算法的加速比和运行时间对比，支撑 multiply_optimized 和 block_multiply_optimized 在大规模下的性能提升结论。

**figures/multiply_blocksize_sensitivity.png**：展示 BLK=32/64/128 在 N=2048 下的运行时间和加速比对比，支撑块大小敏感性分析。

**figures/multiply_bt_experiment.png**：展示 multiply、multiply_optimized、multiply_optimized_bt 三种算法的运行时间对比，支撑 B 预转置未带来收益的结论。

### 4.7 本节小结

四个基础算法均正确运行，全部测试通过正确性校验。矩阵加法和矩阵转置体现了通信密集型和内存访问主导型任务的并行限制——当计算量与通信量同阶时，增加进程数无法有效提升性能。矩阵乘法类任务体现了计算密集型任务的并行优势——O(N³) 的计算量压制了 O(N²) 的通信开销，使加速比随进程数增加而显著提升。

转置扩展实验和矩阵乘法扩展实验进一步说明，cache-blocking、二维进程网格和子通信器广播等优化方法在特定场景下（大规模矩阵、多进程）能够显著提升性能，但其效果受矩阵规模、通信方式和硬件资源的综合影响。补充消融实验说明优化参数（块大小）和数据布局（B 预转置）并非越复杂越好，需要结合实际内存访问模式、编译器行为和实测结果进行判断。

---

## （五）结果分析与心得体会

### 实验结论

1. **不同矩阵运算的并行效果差异显著**：矩阵加法（通信主导）加速比 < 1，矩阵乘法（计算密集）加速比可达 8 以上，说明并行加速效果取决于计算/通信比。

2. **MPI 集合通信适用于不同场景**：Scatterv/Gatherv 适合不等长数据分发汇总；Bcast 适合广播只读数据；Alltoallv 适合全对全数据重分布，但开销最大。

3. **二维进程拓扑有助于表达复杂数据划分**：分块乘法通过 MPI_Cart_create 建立二维网格，使进程坐标与 C 子块自然对应，代码结构清晰，可解释性强。

4. **进程数增加并不一定线性加速**：受 Amdahl 定律约束，串行部分（初始化、分发、汇总）限制了加速比上限；通信开销随进程数增加而增大。

5. **物理核心与逻辑 vCPU 的差异影响并行效率**：8→16 进程（物理核→超线程）加速比有提升，但效率明显下降，说明超线程对计算密集型任务的收益有限。

6. **负载均衡处理是并行程序的基础**：当矩阵规模不能整除进程数时，通过"前 rem 个进程多分一行"的策略保证负载均衡，Scatterv/Gatherv 的不等长参数支持这种设计。

### 后续可改进方向

1. **分块乘法通信优化**：当前采用 rank 0 中心化点对点分发，可改为行通信域/列通信域广播，降低 rank 0 的通信瓶颈
2. **更标准的 SUMMA 实现**：在方阵进程网格（pr=pc）下可实现标准 SUMMA 的面板广播迭代
3. **MPI 派生数据类型**：可用 MPI_Type_vector 定义列向量类型，避免手动打包 B 列块
4. **更大规模测试**：可增加 N=4096 的扩展测试，观察更大规模下的性能变化
5. **与 OpenMP 对比**：可实现 OpenMP 版本，对比共享内存并行与分布式内存并行的性能差异

### 心得体会

通过本次实验，深入理解了 MPI 并行编程的核心思想：数据划分决定通信模式，通信模式决定并行效率。四个算法从简单到复杂，分别体现了不同的并行特征：

- 矩阵加法让我认识到并非所有任务都适合并行化，通信开销可能完全淹没计算收益
- 矩阵转置让我理解了 Alltoallv 全交换通信的适用场景和开销特征
- 普通矩阵乘法让我体会到计算密集型任务的并行优势，以及 cache 友好的循环顺序对性能的影响
- 分块矩阵乘法让我掌握了二维进程拓扑的建立方法，以及非连续内存数据的手动打包技巧

实验中也认识到，并行加速效果取决于计算/通信比、通信开销、同步开销、负载均衡和硬件资源等多种因素，不能简单地认为"并行一定更快"。

---

## （六）附录：实验源代码

### Scatterv 行划分参数计算

```cpp
// 前 rem 个进程分 base+1 行，其余分 base 行
int base = N / size, rem = N % size;
for (int i = 0; i < size; i++) {
    row_counts[i] = (i < rem) ? (base + 1) : base;
    sendcounts[i] = row_counts[i] * N;  // 元素数
    displs[i] = row_displs[i] * N;      // 偏移量
}
MPI_Scatterv(A, sendcounts.data(), displs.data(), MPI_DOUBLE,
             local_A.data(), my_rows * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
```

### Alltoallv 打包（转置）

```cpp
// 发给进程 t 的数据：local_A 中列范围 [row_displs[t], row_displs[t]+row_counts[t]) 的元素
for (int t = 0; t < size; t++) {
    int col_start = row_displs[t], col_count = row_counts[t];
    for (int i = 0; i < my_rows; i++)
        for (int j = 0; j < col_count; j++)
            sendbuf[pos++] = local_A[i * N + col_start + j];
}
MPI_Alltoallv(sendbuf.data(), a2a_sendcounts.data(), a2a_sdispls.data(), MPI_DOUBLE,
              recvbuf.data(), a2a_recvcounts.data(), a2a_rdispls.data(), MPI_DOUBLE,
              MPI_COMM_WORLD);
```

### 二维进程网格建立（分块乘法）

```cpp
int dims[2] = {0, 0};
MPI_Dims_create(size, 2, dims);  // 自动确定 pr × pc
int periods[2] = {0, 0};
MPI_Comm cart_comm;
MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart_comm);  // reorder=0
int my_coords[2];
MPI_Cart_coords(cart_comm, rank, 2, my_coords);  // 获取 (i,j) 坐标
```

### B 列块手动打包（分块乘法）

```cpp
// B 的列在行主序中不连续，必须手动打包
std::vector<double> packed_B(N * p_cols);
for (int r = 0; r < N; r++)
    for (int c = 0; c < p_cols; c++)
        packed_B[r * p_cols + c] = B[r * N + p_col_start + c];
MPI_Send(packed_B.data(), N * p_cols, MPI_DOUBLE, p, 200, cart_comm);
```

### 局部块乘法（i-k-j cache 友好）

```cpp
// C_block(rows x cols) = A_row(rows x N) * B_col(N x cols)
for (int i = 0; i < rows; i++)
    for (int k = 0; k < N; k++) {
        double aik = A_row[i * N + k];
        for (int j = 0; j < cols; j++)
            C_block[i * cols + j] += aik * B_col[k * cols + j];
    }
```

### C 子块按行写回完整矩阵

```cpp
// local_C 是连续子块，但完整 C 每行长度为 N
for (int r = 0; r < rows_i; r++)
    for (int c = 0; c < cols_j; c++)
        C[(row_start + r) * N + col_start + c] = local_C[r * cols_j + c];
```

---

## （七）矩阵转置扩展优化实验

### 实验目的

在原始 transpose 算法基础上，新增两种优化方案进行对比实验，探索不同通信方式和内存访问模式对矩阵转置并行性能的影响。

### 三种算法对比

| 算法 | 划分方式 | 通信方式 | 核心优化点 |
|------|---------|---------|-----------|
| transpose（原始） | 一维按行划分 | Scatterv → Alltoallv → Gatherv | 教学版，展示全交换通信 |
| transpose_optimized | 一维按行划分 | Scatterv → Alltoallv → Gatherv | cache-blocking pack/unpack + self-copy |
| transpose_blocked | 二维块划分（q×q 网格） | Send/Recv 分发 → Sendrecv 成对交换 → Send/Recv 汇总 | 二维块通信，对角块本地保留 |

### 算法一：transpose（原始）

按行划分 + Alltoallv 全交换。

通信流程：
1. Rank 0 通过 Scatterv 将 A 的行块分发给各进程
2. 各进程将本地行块按目标进程的列范围打包到 sendbuf
3. MPI_Alltoallv 完成全交换
4. 各进程从 recvbuf 解包并转置写入 local_B
5. Gatherv 汇总到 rank 0

特点：通信流程完整，适合展示 MPI 数据重分布过程。pack/unpack 阶段存在 stride-N 的列方向跳跃访问，当 N 较大时 cache miss 严重。

### 算法二：transpose_optimized（cache-blocking 优化）

保留原 transpose 的完整通信流程（Scatterv → Alltoallv → Gatherv），仅优化 pack/unpack 阶段的内存访问模式。

优化点：
1. **Cache-blocking pack**：将 pack 循环分为 32×32 的小块，使每次访问的数据量控制在 L1 cache 容量内，避免大步长跳跃导致的 cache miss
2. **Cache-blocking unpack**：同样对 unpack 阶段分块处理
3. **Self-copy 优化**：当目标进程就是自身（t == rank）时，直接本地转置写入 local_B，将该部分的 Alltoallv sendcount/recvcount 设为 0

核心代码（cache-blocking pack）：

```cpp
constexpr int BLOCK = 32;
for (int t = 0; t < size; t++) {
    if (t == rank) continue;  // self-copy 跳过
    int col_start = row_displs[t];
    int col_count = row_counts[t];
    int base_pos = a2a_sdispls[t];
    for (int ii = 0; ii < my_rows; ii += BLOCK) {
        int i_end = (ii + BLOCK < my_rows) ? ii + BLOCK : my_rows;
        for (int jj = 0; jj < col_count; jj += BLOCK) {
            int j_end = (jj + BLOCK < col_count) ? jj + BLOCK : col_count;
            for (int i = ii; i < i_end; i++)
                for (int j = jj; j < j_end; j++)
                    sendbuf[base_pos + i * col_count + j] = local_A[i * N + col_start + j];
        }
    }
}
```

### 算法三：transpose_blocked（二维块划分 + 成对交换）

使用 q×q 方形进程网格（仅支持完全平方数进程：1、4、16），将矩阵划分为二维块。

通信流程：
1. Rank 0 将 A 按二维块逐行打包，通过 MPI_Send 分发给各进程
2. 每个进程对本地块做局部转置
3. 对角块（i == j）本地保留；非对角块与对称位置进程 (j,i) 通过 MPI_Sendrecv 成对交换
4. Rank 0 通过 MPI_Recv 收集所有结果块，按二维坐标组装完整 B

核心代码（成对交换）：

```cpp
if (my_row == my_col) {
    // 对角块: 本地保留
    final_block = transposed_block;
} else {
    // 非对角块: 与进程 (my_col, my_row) 交换
    int partner_coords[2] = {my_col, my_row};
    int partner_rank;
    MPI_Cart_rank(cart_comm, partner_coords, &partner_rank);
    MPI_Sendrecv(transposed_block.data(), my_bcols * my_brows, MPI_DOUBLE,
                 partner_rank, 200,
                 final_block.data(), recv_size, MPI_DOUBLE,
                 partner_rank, 200, cart_comm, MPI_STATUS_IGNORE);
}
```

### 测试配置

| 项目 | 配置 |
|------|------|
| 矩阵规模 | 512、1024、2048 |
| 进程数 | 1、2、4、8、16（transpose_blocked 仅 1、4、16） |
| 输出 CSV | results/transpose_extensions.csv |
| 输出图表 | figures/transpose_extensions_speedup.png、figures/transpose_extensions_runtime.png |

### 实验结果

#### transpose_optimized 相比原 transpose 的性能变化

| 矩阵规模 | 进程数 | 原始并行时间 | 优化后并行时间 | 时间减少比例 |
|----------|--------|-------------|--------------|-------------|
| 1024 | 1 | 0.0228s | 0.0108s | **52.7%** |
| 1024 | 2 | 0.0133s | 0.0097s | **26.9%** |
| 1024 | 4 | 0.0084s | 0.0076s | 9.7% |
| 2048 | 1 | 0.0951s | 0.0476s | **49.9%** |
| 2048 | 2 | 0.0552s | 0.0418s | **24.3%** |
| 2048 | 4 | 0.0370s | 0.0328s | 11.3% |
| 2048 | 8 | 0.0284s | 0.0260s | 8.5% |

主要结论：
- 单进程和少进程时优化效果最显著（时间减少 25%~53%），因为此时 pack/unpack 处理的数据量最大，cache-blocking 收益最高
- 多进程时每个进程处理的数据量减小，cache-blocking 的边际收益递减
- 16 进程时优化效果接近持平，因为每进程的 tile 已经足够小，原始访问模式的 cache miss 也不严重

#### transpose_blocked 相比原 transpose 的性能变化

| 矩阵规模 | 进程数 | 原始并行时间 | 2D块并行时间 | 时间变化 |
|----------|--------|-------------|-------------|---------|
| 1024 | 4 | 0.0084s | 0.0111s | +32% |
| 1024 | 16 | 0.0058s | 0.0080s | +37% |
| 2048 | 4 | 0.0370s | 0.0552s | +49% |
| 2048 | 16 | 0.0233s | 0.0341s | +46% |

transpose_blocked 在当前实现中并行时间高于原始 transpose，原因分析见下文。

### 结果图说明

- **figures/transpose_extensions_speedup.png**：展示三种转置算法在不同矩阵规模下，随进程数增加的加速比变化。transpose_optimized 在少进程时加速比明显高于原始版本；transpose_blocked 仅有 1、4、16 三个数据点（2、8 进程因非完全平方数被跳过）。
- **figures/transpose_extensions_runtime.png**：展示三种算法的实际并行运行时间。可以直观看到 transpose_optimized 在大矩阵少进程时的时间优势，以及 transpose_blocked 的额外开销。

### 性能分析与结论

**transpose_optimized 为什么更有效：**

1. Cache-blocking 将 pack 阶段的 stride-N 列访问（N=2048 时每次跳 16KB）限制在 32×32 的小 tile 内，使工作集完全落入 L1 cache（32KB），消除了绝大部分 cache miss
2. Self-copy 优化避免了本进程数据经过 MPI 通信栈的往返拷贝，减少了 Alltoallv 的数据量
3. 通信流程不变，优化完全在计算侧，不引入额外复杂性

**transpose_blocked 为什么没有明显更快：**

二维块转置展示了更规则的通信思想——每个进程只需与一个对称位置进程交换数据（点对点 Sendrecv），而非参与全体进程的 Alltoallv。理论上通信关系更简单、更规则。

但由于本实验仍采用 rank 0 中心化分发和汇总，额外打包与集中通信开销限制了性能表现：

1. **Rank 0 串行分发/汇总瓶颈**：rank 0 需要逐个进程打包二维块并 Send，收集时也逐个 Recv 并按行写回。这两个阶段是串行的，进程数越多开销越大
2. **二维块打包开销**：二维块在行主序矩阵中不连续，分发和汇总时都需要逐行拷贝，而原始 transpose 的行块是连续内存，Scatterv/Gatherv 可以直接操作
3. **Sendrecv 交换阶段本身很快**，但被前后的中心化分发/汇总所掩盖

**总体结论：**

矩阵转置是内存带宽受限的操作，优化效果取决于通信方式、内存访问模式、数据初始分布和汇总方式的综合影响。在单节点共享内存环境下：

- cache-blocking 优化 pack/unpack 是最直接有效的手段，能在不改变通信模式的前提下显著减少运行时间
- 二维块划分提供了更规则的通信拓扑，适合多节点分布式场景，但在单节点 + rank 0 中心化分发/汇总的实验框架下，其通信优势被额外的打包和串行分发开销所抵消
- 两种优化方案从不同角度展示了并行矩阵转置的设计思路，具有互补的教学价值

---

## （八）矩阵乘法扩展优化实验

### 实验概述

本扩展实验在不修改原有 multiply 和 block_multiply 算法的前提下，新增两个优化算法：

| 算法 | 定位 |
|------|------|
| multiply_optimized | 保留原 multiply 通信流程，只优化局部矩阵乘法 |
| block_multiply_optimized | 保留二维进程网格和输出分块思想，优化分发方式和局部计算 |

### multiply_optimized 算法设计

**通信流程（与原 multiply 完全相同）：**

```
Scatterv 分发 A 行块 → Bcast 广播完整 B → 局部计算 → Gatherv 汇总 C
```

**优化点：**

局部矩阵乘法从朴素 i-k-j 循环改为 cache-blocking GEMM（块大小 BLK=64）。

朴素循环中，内层循环每次切换 k 值时需要访问 B 的不同行，当 N=2048 时 B 整体 32MB 远超 L2 cache，导致大量 cache miss。cache-blocking 将计算分为 64×64 的小块，使 A、B、C 的工作集（约 96KB）落入 L2 cache，同一 B 子块被 A 的多行复用，避免反复从内存加载。

**数据流：**

- 每个进程持有：A 的 my_rows 行（Scatterv 接收）+ 完整 B（Bcast 接收）
- 每个进程计算：local_C(my_rows × N) = local_A(my_rows × N) × B(N × N)
- 计算完成后 Gatherv 汇总 C 行块到 rank 0

### block_multiply_optimized 算法设计

**保留的核心思想：**

- 二维进程网格（pr × pc）
- 每个进程负责 C 的一个二维子块
- 每个进程只持有自己需要的 A 行块和 B 列块（不持有完整 A 或完整 B）

**优化点 1：子通信器分发**

原 block_multiply 中 rank 0 逐进程串行 Send A 行块和 B 列块（16 进程时需要 30 次串行 Send）。优化后：

1. 创建 row_comm（同一网格行的进程，color=grid_row）和 col_comm（同一网格列的进程，color=grid_col）
2. rank 0 将 A 行块发送给各网格行的行首进程（grid_col==0 的进程），共 pr-1 次 Send
3. 行首进程在 row_comm 内 Bcast A 行块给同行所有进程
4. rank 0 将 B 列块打包后发送给各网格列的列首进程（grid_row==0 的进程），共 pc-1 次 Send
5. 列首进程在 col_comm 内 Bcast B 列块给同列所有进程

16 进程 4×4 网格时：原版 30 次串行 Send → 优化后 6 次串行 Send + 8 次并行 Bcast。

**优化点 2：cache-blocking GEMM**

局部计算 local_C(my_rows × my_cols) = local_A_row(my_rows × N) × local_B_col(N × my_cols) 使用与 multiply_optimized 相同的分块策略。

**C 子块汇总：**

保留原 block_multiply 的方式——各进程 Send C 子块回 rank 0，rank 0 按二维坐标组装完整 C。

### 扩展实验数据说明

| 项目 | 内容 |
|------|------|
| 数据文件 | results/multiply_extensions.csv |
| 总行数 | 61 行（1 行表头 + 60 条数据） |
| 每个算法 | 15 条数据 |
| 算法列表 | multiply、multiply_optimized、block_multiply、block_multiply_optimized |
| 测试规模 | 512、1024、2048 |
| 测试进程数 | 1、2、4、8、16 |
| 正确性 | 全部 Correctness: PASSED |

注意：本扩展实验数据独立于主实验，不写入 results/performance.csv。

### 结果图说明

- **figures/multiply_extensions_speedup.png**：展示四种矩阵乘法算法在不同规模下，随进程数增加的加速比变化。每个规模一个子图，可直观对比 baseline 与 optimized 版本的加速比差异。
- **figures/multiply_extensions_runtime.png**：展示四种算法的实际并行运行时间（对数坐标）。可直观看到优化版本在大规模下的时间优势。

### 性能分析

**multiply_optimized 相比 multiply 的提升：**

| 矩阵规模 | 进程数 | multiply 并行时间 | multiply_optimized 并行时间 | 提升幅度 |
|----------|--------|------------------|---------------------------|---------|
| 2048 | 16 | 0.785s | 0.383s | 51% |
| 2048 | 8 | 1.191s | 0.615s | 48% |
| 2048 | 4 | 2.036s | 1.175s | 42% |
| 2048 | 2 | 3.710s | 2.295s | 38% |
| 2048 | 1 | 6.888s | 4.577s | 34% |
| 1024 | 16 | 0.090s | 0.049s | 45% |
| 1024 | 8 | 0.124s | 0.080s | 36% |
| 512 | 4 | 0.020s | 0.020s | ~0% |

**block_multiply_optimized 相比 block_multiply 的提升：**

| 矩阵规模 | 进程数 | block_multiply 并行时间 | block_multiply_optimized 并行时间 | 提升幅度 |
|----------|--------|------------------------|----------------------------------|---------|
| 2048 | 8 | 1.274s | 0.700s | 45% |
| 2048 | 16 | 0.774s | 0.439s | 43% |
| 2048 | 4 | 1.908s | 1.345s | 30% |
| 2048 | 2 | 3.706s | 2.635s | 29% |
| 2048 | 1 | 6.928s | 5.278s | 24% |
| 1024 | 4 | 0.214s | 0.176s | 18% |
| 512 | 16 | 0.011s | 0.015s | -30% |

### 结果分析

**优化效果显著的场景：**

- multiply_optimized 在 N=2048 下全面优于原版，8~16 进程时提升约 48%~51%。原因是 N=2048 时 B 矩阵 32MB 远超 L2 cache，cache-blocking 将工作集控制在 96KB 内，大幅减少 cache miss。
- block_multiply_optimized 在 N=2048、多进程下提升约 43%~45%。子通信器并行分发减少了进程等待时间，cache-blocking GEMM 减少了局部计算的 cache miss，两者叠加效果显著。

**优化效果不明显的场景：**

- N=512 时矩阵较小（A 和 B 各约 2MB），整体工作集可能落入 L3 cache，cache-blocking 的额外循环控制开销可能抵消收益，因此优化效果接近零。
- N=1024、少进程（1~2 进程）时，通信量小、计算量适中，优化收益有限。

**优化反而变慢的场景：**

- N=512、16 进程下 block_multiply_optimized 比原版慢约 30%。16 进程使用硬件线程/超线程资源，小规模任务下每个进程计算量较小（每进程仅计算 128×128 的 C 子块），子通信器创建、Bcast 和同步等固定开销占比上升，因此优化版反而可能变慢。

### 总结结论

1. **multiply_optimized** 证明 cache-blocking GEMM 对大规模计算密集型矩阵乘法有效。在通信流程完全不变的前提下，仅优化局部计算的内存访问模式，即可获得 34%~51% 的性能提升。

2. **block_multiply_optimized** 证明"子通信器分发 + cache-blocking GEMM"在大规模、多进程下有效。子通信器将串行分发转为并行广播，减少了进程空闲等待时间；cache-blocking 进一步优化了局部计算效率。

3. **优化并不总是对所有规模有效**。小规模下矩阵可能已经落入 cache，blocking 无优势；进程数多但计算量小时，通信器创建和同步的固定开销可能超过收益。

4. **并行优化需要同时考虑多个因素**：计算量（决定 cache-blocking 是否有效）、通信方式（决定分发优化是否有效）、缓存利用率（决定 blocking 粒度）、进程数（决定通信开销占比）和硬件资源（物理核心 vs 硬件线程）。

### 主实验与扩展实验的区分

| 实验 | 数据文件 | 图表 |
|------|---------|------|
| 主实验 | results/performance.csv | figures/ 下原有 5 张图（speedup_comparison、runtime_comparison、efficiency_comparison、multiply_vs_block、algorithm_characteristics） |
| 转置扩展实验 | results/transpose_extensions.csv | figures/transpose_extensions_speedup.png、figures/transpose_extensions_runtime.png |
| 矩阵乘法扩展实验 | results/multiply_extensions.csv | figures/multiply_extensions_speedup.png、figures/multiply_extensions_runtime.png |

三组实验数据独立存储，互不覆盖。主实验结论以 performance.csv 为准，扩展实验结论以各自 CSV 为准。

### 补充消融实验：Block Size 敏感性与 B 预转置对比

**实验目的：**

- 分析 cache-blocking 中 BLK 大小对 multiply_optimized 性能的影响
- 验证 B 预转置是否能进一步提升局部矩阵乘法性能
- 该实验属于补充消融实验，不改变主实验结论

#### Block Size 敏感性实验

数据文件：results/multiply_blocksize_sensitivity.csv（1 表头 + 9 条数据）

图表：figures/multiply_blocksize_sensitivity.png

测试条件：N=2048，进程数 4、8、16，BLK=32、64、128。全部 Correctness: PASSED。

| BLK | 4 进程 | 8 进程 | 16 进程 |
|-----|--------|--------|---------|
| 32 | 1.364s | 0.705s | 0.444s |
| 64 | 1.340s | 0.678s | 0.454s |
| 128 | 1.307s | 0.675s | 0.412s |

**分析：**

- BLK=32、64、128 的性能差异整体小于 5%，说明在 32~128 范围内 cache-blocking 的性能对 BLK 不特别敏感
- BLK=128 在本实验服务器上略优，可能因为循环控制开销更少（块数更少），且 128×128 的工作集仍在 L2/L3 cache 容纳范围内
- BLK=64 是稳定的中间选择，在不同硬件上的适应性可能更好
- 不能说 BLK=128 是理论最优，只能说在本实验测试条件下略优

#### B 预转置实验

数据文件：results/multiply_bt_experiment.csv（1 表头 + 36 条数据）

图表：figures/multiply_bt_experiment.png

对比算法：multiply（baseline）、multiply_optimized（blocked GEMM）、multiply_optimized_bt（B 转置 + blocked GEMM）

测试规模：512、1024、2048。进程数：1、4、8、16。全部 Correctness: PASSED。

multiply_optimized 与 multiply_optimized_bt 在 N=2048 下的对比：

| 进程数 | multiply_optimized | multiply_optimized_bt | 结果 |
|--------|-------------------|----------------------|------|
| 1 | 4.546s | 6.447s | BT 更慢约 42% |
| 4 | 1.156s | 1.638s | BT 更慢约 42% |
| 8 | 0.632s | 0.859s | BT 更慢约 36% |
| 16 | 0.378s | 0.531s | BT 更慢约 41% |

**分析：**

- multiply_optimized_bt 在所有测试条件下均慢于 multiply_optimized，提升幅度为负
- 原 multiply_optimized 的 i-k-j 循环中，内层 j 循环访问 B[k\*N+j] 本身是行连续访问，因此原版本已经具有较好的 B 访问局部性
- B 预转置引入了额外 O(N²) 的本地转置开销（N=2048 时约 32MB 数据搬运）
- BT 版本采用点积式 inner-k reduction（`sum += A[i][k] * BT[j][k]`），编译器向量化效果不一定优于原 i-k-j 版本的 scatter-store 模式
- 因此 B 预转置在当前 cache-blocking + i-k-j 组合下没有带来收益

#### 补充实验结论

1. Block Size 敏感性实验说明 BLK=64 是合理稳定的选择，但不是唯一最优。在 32~128 范围内性能差异很小，实际选择可根据目标硬件的 cache 大小调整。

2. B 预转置实验说明并不是所有看似合理的数据布局优化都会提升性能。原 i-k-j 循环已经对 B 有行连续访问，预转置反而改变了编译器友好的访问模式。

3. 本实验进一步证明，性能优化必须结合实际内存访问模式、编译器优化行为和实测结果判断，不能仅凭理论推断。

4. 该补充实验作为消融分析，不改变主实验和扩展实验的核心结论。后续报告中应将其作为补充分析材料。

