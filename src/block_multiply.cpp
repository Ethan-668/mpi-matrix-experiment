#include "block_multiply.h"
#include "matrix_utils.h"
#include <mpi.h>
#include <cstdio>
#include <vector>

// 局部块乘法: C(rows x cols) = A_row(rows x N) * B_col(N x cols)
static void local_block_multiply(const double* A_row, const double* B_col,
                                 double* C_block, int rows, int N, int cols) {
    for (int i = 0; i < rows * cols; i++) C_block[i] = 0.0;
    for (int i = 0; i < rows; i++) {
        for (int k = 0; k < N; k++) {
            double aik = A_row[i * N + k];
            for (int j = 0; j < cols; j++) {
                C_block[i * cols + j] += aik * B_col[k * cols + j];
            }
        }
    }
}

void run_block_multiply(int N, int rank, int size) {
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
    // 步骤 2: 并行计时开始, 建立二维进程网格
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

    // 构造 grid_shape 字符串
    char grid_shape[32];
    sprintf(grid_shape, "%dx%d", pr, pc);

    // ----------------------------------------------------------
    // 步骤 3: 计算行划分和列划分
    // ----------------------------------------------------------
    // 行划分: N 行按 pr 个网格行划分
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

    // 列划分: N 列按 pc 个网格列划分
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
    int my_row_start = row_starts[my_grid_row];
    int my_col_start = col_starts[my_grid_col];

    // ----------------------------------------------------------
    // 步骤 4: rank 0 分发 A 行块和 B 列块给各进程
    // ----------------------------------------------------------
    std::vector<double> local_A_row(my_rows_count * N);
    std::vector<double> local_B_col(N * my_cols_count);
    std::vector<double> local_C(my_rows_count * my_cols_count);

    if (rank == 0) {
        // rank 0 自己的数据
        int r0_row_start = row_starts[my_grid_row];
        int r0_col_start = col_starts[my_grid_col];
        int r0_rows = row_sizes[my_grid_row];
        int r0_cols = col_sizes[my_grid_col];

        // 复制 A 行块给自己
        for (int r = 0; r < r0_rows; r++) {
            for (int c = 0; c < N; c++) {
                local_A_row[r * N + c] = A[(r0_row_start + r) * N + c];
            }
        }
        // 打包 B 列块给自己
        for (int r = 0; r < N; r++) {
            for (int c = 0; c < r0_cols; c++) {
                local_B_col[r * r0_cols + c] = B[r * N + r0_col_start + c];
            }
        }

        // 发送给其他进程
        for (int p = 1; p < size; p++) {
            int p_coords[2];
            MPI_Cart_coords(cart_comm, p, 2, p_coords);
            int p_grid_row = p_coords[0];
            int p_grid_col = p_coords[1];
            int p_rows = row_sizes[p_grid_row];
            int p_cols = col_sizes[p_grid_col];
            int p_row_start = row_starts[p_grid_row];
            int p_col_start = col_starts[p_grid_col];

            // 发送 A 行块 (连续内存)
            MPI_Send(A + p_row_start * N, p_rows * N, MPI_DOUBLE,
                     p, 100, cart_comm);

            // 打包并发送 B 列块 (非连续内存)
            std::vector<double> packed_B(N * p_cols);
            for (int r = 0; r < N; r++) {
                for (int c = 0; c < p_cols; c++) {
                    packed_B[r * p_cols + c] = B[r * N + p_col_start + c];
                }
            }
            MPI_Send(packed_B.data(), N * p_cols, MPI_DOUBLE,
                     p, 200, cart_comm);
        }
    } else {
        // 非 rank 0 进程接收数据
        MPI_Recv(local_A_row.data(), my_rows_count * N, MPI_DOUBLE,
                 0, 100, cart_comm, MPI_STATUS_IGNORE);
        MPI_Recv(local_B_col.data(), N * my_cols_count, MPI_DOUBLE,
                 0, 200, cart_comm, MPI_STATUS_IGNORE);
    }

    // ----------------------------------------------------------
    // 步骤 5: 局部块乘法
    // ----------------------------------------------------------
    local_block_multiply(local_A_row.data(), local_B_col.data(),
                         local_C.data(), my_rows_count, N, my_cols_count);

    // ----------------------------------------------------------
    // 步骤 6: 各进程将 local_C 发回 rank 0, rank 0 组装完整 C
    // ----------------------------------------------------------
    if (rank == 0) {
        // 放置 rank 0 自己的结果
        for (int r = 0; r < my_rows_count; r++) {
            for (int c = 0; c < my_cols_count; c++) {
                int gr = my_row_start + r;
                int gc = my_col_start + c;
                C_parallel[gr * N + gc] = local_C[r * my_cols_count + c];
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
            // 按行写回完整 C
            for (int r = 0; r < p_rows; r++) {
                int gr = p_row_st + r;
                for (int c = 0; c < p_cols; c++) {
                    int gc = p_col_st + c;
                    C_parallel[gr * N + gc] = recv_buf[r * p_cols + c];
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
    // 步骤 7: rank 0 校验并输出结果
    // ----------------------------------------------------------
    if (rank == 0) {
        bool correct = verify_result(C_serial, C_parallel, N * N);
        double speedup = (parallel_time > 0) ? serial_time / parallel_time : 0.0;
        double efficiency = (size > 0) ? speedup / size : 0.0;

        print_result("block_multiply", N, size, grid_shape,
                     serial_time, parallel_time, speedup, efficiency, correct);
        const char* notes = (size <= 8) ? "physical_core_test" : "hyperthread_test";
        write_csv("block_multiply", N, size, grid_shape,
                  serial_time, parallel_time, speedup, efficiency, correct, notes);

        delete[] A; delete[] B; delete[] C_serial; delete[] C_parallel;
    }

    MPI_Comm_free(&cart_comm);
}
