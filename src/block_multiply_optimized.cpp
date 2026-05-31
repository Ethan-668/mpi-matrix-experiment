#include "block_multiply_optimized.h"
#include "matrix_utils.h"
#include <mpi.h>
#include <cstdio>
#include <vector>
#include <algorithm>

// Cache-blocking 局部块乘法:
// C_block(rows x cols) = A_row(rows x N) * B_col(N x cols)
static void local_block_multiply_opt(const double* A_row, const double* B_col,
                                     double* C_block, int rows, int N, int cols) {
    constexpr int BLK = 64;
    for (int i = 0; i < rows * cols; i++) C_block[i] = 0.0;

    for (int ii = 0; ii < rows; ii += BLK) {
        int i_end = std::min(ii + BLK, rows);
        for (int kk = 0; kk < N; kk += BLK) {
            int k_end = std::min(kk + BLK, N);
            for (int jj = 0; jj < cols; jj += BLK) {
                int j_end = std::min(jj + BLK, cols);
                for (int i = ii; i < i_end; i++) {
                    for (int k = kk; k < k_end; k++) {
                        double aik = A_row[i * N + k];
                        for (int j = jj; j < j_end; j++) {
                            C_block[i * cols + j] += aik * B_col[k * cols + j];
                        }
                    }
                }
            }
        }
    }
}

void run_block_multiply_optimized(int N, int rank, int size) {
    double* A = nullptr;
    double* B = nullptr;
    double* C_serial = nullptr;
    double* C_parallel = nullptr;
    double serial_time = 0.0, parallel_time = 0.0;

    // ----------------------------------------------------------
    // 步骤 1: rank 0 初始化矩阵并执行串行乘法
    // ----------------------------------------------------------
    if (rank == 0) {
        A = new double[N * N];
        B = new double[N * N];
        C_serial = new double[N * N];
        C_parallel = new double[N * N];
        init_matrix(A, N, 42);
        init_matrix(B, N, 137);

        double t0 = MPI_Wtime();
        serial_matrix_multiply(A, B, C_serial, N);
        double t1 = MPI_Wtime();
        serial_time = t1 - t0;
    }

    // ----------------------------------------------------------
    // 步骤 2: 并行计时开始, 建立二维进程网格和子通信器
    // ----------------------------------------------------------
    MPI_Barrier(MPI_COMM_WORLD);
    double par_start = MPI_Wtime();

    int dims[2] = {0, 0};
    MPI_Dims_create(size, 2, dims);
    int pr = dims[0];  // 网格行数
    int pc = dims[1];  // 网格列数

    int periods[2] = {0, 0};
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart_comm);

    int my_coords[2];
    MPI_Cart_coords(cart_comm, rank, 2, my_coords);
    int my_grid_row = my_coords[0];
    int my_grid_col = my_coords[1];

    char grid_shape[32];
    sprintf(grid_shape, "%dx%d", pr, pc);

    // 创建子通信器
    // row_comm: 同一网格行的进程 (color=grid_row, key=grid_col)
    MPI_Comm row_comm;
    MPI_Comm_split(cart_comm, my_grid_row, my_grid_col, &row_comm);

    // col_comm: 同一网格列的进程 (color=grid_col, key=grid_row)
    MPI_Comm col_comm;
    MPI_Comm_split(cart_comm, my_grid_col, my_grid_row, &col_comm);

    // ----------------------------------------------------------
    // 步骤 3: 计算行划分和列划分
    // ----------------------------------------------------------
    int base_rows = N / pr;
    int rem_rows = N % pr;
    std::vector<int> row_sizes(pr), row_starts(pr);
    for (int i = 0; i < pr; i++) {
        row_sizes[i] = (i < rem_rows) ? (base_rows + 1) : base_rows;
    }
    row_starts[0] = 0;
    for (int i = 1; i < pr; i++) {
        row_starts[i] = row_starts[i - 1] + row_sizes[i - 1];
    }

    int base_cols = N / pc;
    int rem_cols = N % pc;
    std::vector<int> col_sizes(pc), col_starts(pc);
    for (int j = 0; j < pc; j++) {
        col_sizes[j] = (j < rem_cols) ? (base_cols + 1) : base_cols;
    }
    col_starts[0] = 0;
    for (int j = 1; j < pc; j++) {
        col_starts[j] = col_starts[j - 1] + col_sizes[j - 1];
    }

    int my_rows_count = row_sizes[my_grid_row];
    int my_cols_count = col_sizes[my_grid_col];

    // ----------------------------------------------------------
    // 步骤 4: 分发 A 行块 (rank 0 → 行首进程 → row_comm Bcast)
    // ----------------------------------------------------------
    // 同一网格行的所有进程需要相同的 A 行块 (my_rows_count × N)
    std::vector<double> local_A_row(my_rows_count * N);

    if (my_grid_col == 0) {
        // 行首进程: 从 rank 0 接收 A 行块
        if (rank == 0) {
            // rank 0 自己是 grid_row==0 的行首进程，直接复制
            for (int r = 0; r < my_rows_count; r++) {
                for (int c = 0; c < N; c++) {
                    local_A_row[r * N + c] = A[r * N + c];
                }
            }
            // 发送给其他行首进程 (grid_row=1..pr-1, grid_col=0)
            for (int i = 1; i < pr; i++) {
                int target_coords[2] = {i, 0};
                int target_rank;
                MPI_Cart_rank(cart_comm, target_coords, &target_rank);
                MPI_Send(A + row_starts[i] * N, row_sizes[i] * N, MPI_DOUBLE,
                         target_rank, 100, cart_comm);
            }
        } else {
            // 非 rank 0 的行首进程: 接收 A 行块
            MPI_Recv(local_A_row.data(), my_rows_count * N, MPI_DOUBLE,
                     0, 100, cart_comm, MPI_STATUS_IGNORE);
        }
    }

    // 行首进程在 row_comm 内广播 A 行块给同行所有进程
    MPI_Bcast(local_A_row.data(), my_rows_count * N, MPI_DOUBLE, 0, row_comm);

    // ----------------------------------------------------------
    // 步骤 5: 分发 B 列块 (rank 0 → 列首进程 → col_comm Bcast)
    // ----------------------------------------------------------
    // 同一网格列的所有进程需要相同的 B 列块 (N × my_cols_count)
    std::vector<double> local_B_col(N * my_cols_count);

    if (my_grid_row == 0) {
        // 列首进程: 从 rank 0 接收 B 列块
        if (rank == 0) {
            // rank 0 自己是 grid_col==0 的列首进程，打包自己的列块
            int col_start = col_starts[0];
            int col_count = col_sizes[0];
            for (int r = 0; r < N; r++) {
                for (int c = 0; c < col_count; c++) {
                    local_B_col[r * col_count + c] = B[r * N + col_start + c];
                }
            }
            // 打包并发送给其他列首进程 (grid_row=0, grid_col=1..pc-1)
            for (int j = 1; j < pc; j++) {
                int target_coords[2] = {0, j};
                int target_rank;
                MPI_Cart_rank(cart_comm, target_coords, &target_rank);

                int p_col_start = col_starts[j];
                int p_col_count = col_sizes[j];
                std::vector<double> packed_B(N * p_col_count);
                for (int r = 0; r < N; r++) {
                    for (int c = 0; c < p_col_count; c++) {
                        packed_B[r * p_col_count + c] = B[r * N + p_col_start + c];
                    }
                }
                MPI_Send(packed_B.data(), N * p_col_count, MPI_DOUBLE,
                         target_rank, 200, cart_comm);
            }
        } else {
            // 非 rank 0 的列首进程: 接收 B 列块
            MPI_Recv(local_B_col.data(), N * my_cols_count, MPI_DOUBLE,
                     0, 200, cart_comm, MPI_STATUS_IGNORE);
        }
    }

    // 列首进程在 col_comm 内广播 B 列块给同列所有进程
    MPI_Bcast(local_B_col.data(), N * my_cols_count, MPI_DOUBLE, 0, col_comm);

    // ----------------------------------------------------------
    // 步骤 6: 局部块乘法 (cache-blocking GEMM)
    // ----------------------------------------------------------
    std::vector<double> local_C(my_rows_count * my_cols_count);
    local_block_multiply_opt(local_A_row.data(), local_B_col.data(),
                             local_C.data(), my_rows_count, N, my_cols_count);

    // ----------------------------------------------------------
    // 步骤 7: C 子块汇总 (Send/Recv, rank 0 按坐标组装)
    // ----------------------------------------------------------
    if (rank == 0) {
        // 放置 rank 0 自己的结果
        int my_row_start = row_starts[my_grid_row];
        int my_col_start = col_starts[my_grid_col];
        for (int r = 0; r < my_rows_count; r++) {
            for (int c = 0; c < my_cols_count; c++) {
                C_parallel[(my_row_start + r) * N + (my_col_start + c)] =
                    local_C[r * my_cols_count + c];
            }
        }
        // 接收其他进程的结果
        for (int p = 1; p < size; p++) {
            int p_coords[2];
            MPI_Cart_coords(cart_comm, p, 2, p_coords);
            int p_gr = p_coords[0];
            int p_gc = p_coords[1];
            int p_rows = row_sizes[p_gr];
            int p_cols = col_sizes[p_gc];
            int p_row_st = row_starts[p_gr];
            int p_col_st = col_starts[p_gc];

            std::vector<double> recv_buf(p_rows * p_cols);
            MPI_Recv(recv_buf.data(), p_rows * p_cols, MPI_DOUBLE,
                     p, 300, cart_comm, MPI_STATUS_IGNORE);
            for (int r = 0; r < p_rows; r++) {
                for (int c = 0; c < p_cols; c++) {
                    C_parallel[(p_row_st + r) * N + (p_col_st + c)] =
                        recv_buf[r * p_cols + c];
                }
            }
        }
    } else {
        MPI_Send(local_C.data(), my_rows_count * my_cols_count,
                 MPI_DOUBLE, 0, 300, cart_comm);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double par_end = MPI_Wtime();
    parallel_time = par_end - par_start;

    // ----------------------------------------------------------
    // 步骤 8: rank 0 校验并输出结果
    // ----------------------------------------------------------
    if (rank == 0) {
        bool correct = verify_result(C_serial, C_parallel, N * N);
        double speedup = (parallel_time > 0) ? serial_time / parallel_time : 0.0;
        double efficiency = (size > 0) ? speedup / size : 0.0;

        print_result("block_multiply_optimized", N, size, grid_shape,
                     serial_time, parallel_time, speedup, efficiency, correct);
        write_csv_ext("results/multiply_extensions.csv",
                      "block_multiply_optimized", N, size, grid_shape,
                      serial_time, parallel_time, speedup, efficiency, correct,
                      "subcomm_bcast_blocked_gemm");

        delete[] A; delete[] B; delete[] C_serial; delete[] C_parallel;
    }

    MPI_Comm_free(&row_comm);
    MPI_Comm_free(&col_comm);
    MPI_Comm_free(&cart_comm);
}
