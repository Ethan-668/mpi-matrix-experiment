#include "transpose_blocked.h"
#include "matrix_utils.h"
#include <mpi.h>
#include <cstdio>
#include <cmath>
#include <vector>

void run_matrix_transpose_blocked(int N, int rank, int size) {
    // 检查进程数是否为完全平方数
    int q = (int)round(sqrt((double)size));
    if (q * q != size) {
        if (rank == 0) {
            printf("transpose_blocked requires a square number of processes.\n");
        }
        return;
    }

    double* A = nullptr;
    double* B_serial = nullptr;
    double* B_parallel = nullptr;
    double serial_time = 0.0, parallel_time = 0.0;

    // 步骤 1: rank 0 初始化并串行转置
    if (rank == 0) {
        A = new double[N * N];
        B_serial = new double[N * N];
        B_parallel = new double[N * N];
        init_matrix(A, N, 42);

        double t0 = MPI_Wtime();
        serial_matrix_transpose(A, B_serial, N);
        double t1 = MPI_Wtime();
        serial_time = t1 - t0;
    }

    // 步骤 2: 建立 q x q 笛卡尔网格
    int dims[2] = {q, q};
    int periods[2] = {0, 0};
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart_comm);

    int my_coords[2];
    MPI_Cart_coords(cart_comm, rank, 2, my_coords);
    int my_row = my_coords[0];  // 网格行坐标
    int my_col = my_coords[1];  // 网格列坐标

    char grid_shape[32];
    sprintf(grid_shape, "%dx%d", q, q);

    // 步骤 3: 计算二维块划分
    int base_brows = N / q;
    int rem_brows = N % q;
    int base_bcols = N / q;
    int rem_bcols = N % q;

    std::vector<int> block_rows(q), block_row_starts(q);
    std::vector<int> block_cols(q), block_col_starts(q);
    for (int i = 0; i < q; i++) {
        block_rows[i] = (i < rem_brows) ? (base_brows + 1) : base_brows;
        block_cols[i] = (i < rem_bcols) ? (base_bcols + 1) : base_bcols;
    }
    block_row_starts[0] = 0;
    block_col_starts[0] = 0;
    for (int i = 1; i < q; i++) {
        block_row_starts[i] = block_row_starts[i - 1] + block_rows[i - 1];
        block_col_starts[i] = block_col_starts[i - 1] + block_cols[i - 1];
    }

    int my_brows = block_rows[my_row];
    int my_bcols = block_cols[my_col];
    int my_block_size = my_brows * my_bcols;

    // 步骤 4: 并行计时开始
    MPI_Barrier(MPI_COMM_WORLD);
    double par_start = MPI_Wtime();

    // 步骤 5: rank 0 分发二维块
    std::vector<double> local_block(my_block_size);

    if (rank == 0) {
        // 提取自己的块 A(0,0)
        int r0 = block_row_starts[my_row];
        int c0 = block_col_starts[my_col];
        for (int i = 0; i < my_brows; i++) {
            for (int j = 0; j < my_bcols; j++) {
                local_block[i * my_bcols + j] = A[(r0 + i) * N + (c0 + j)];
            }
        }
        // 发送其他进程的块
        for (int p = 1; p < size; p++) {
            int p_coords[2];
            MPI_Cart_coords(cart_comm, p, 2, p_coords);
            int pr = p_coords[0];
            int pc = p_coords[1];
            int p_brows = block_rows[pr];
            int p_bcols = block_cols[pc];
            int p_r0 = block_row_starts[pr];
            int p_c0 = block_col_starts[pc];

            std::vector<double> send_block(p_brows * p_bcols);
            for (int i = 0; i < p_brows; i++) {
                for (int j = 0; j < p_bcols; j++) {
                    send_block[i * p_bcols + j] = A[(p_r0 + i) * N + (p_c0 + j)];
                }
            }
            MPI_Send(send_block.data(), p_brows * p_bcols, MPI_DOUBLE,
                     p, 100, cart_comm);
        }
    } else {
        MPI_Recv(local_block.data(), my_block_size, MPI_DOUBLE,
                 0, 100, cart_comm, MPI_STATUS_IGNORE);
    }

    // 步骤 6: 本地块转置
    // local_block 是 my_brows x my_bcols，转置后变为 my_bcols x my_brows
    std::vector<double> transposed_block(my_block_size);
    for (int i = 0; i < my_brows; i++) {
        for (int j = 0; j < my_bcols; j++) {
            transposed_block[j * my_brows + i] = local_block[i * my_bcols + j];
        }
    }

    // 步骤 7: 成对交换
    std::vector<double> final_block;
    if (my_row == my_col) {
        // 对角块: 本地保留，转置后大小 my_bcols x my_brows
        final_block = transposed_block;
    } else {
        // 非对角块: 与进程 (my_col, my_row) 交换
        int partner_coords[2] = {my_col, my_row};
        int partner_rank;
        MPI_Cart_rank(cart_comm, partner_coords, &partner_rank);

        // 我发送 transposed_block (大小 my_bcols * my_brows)
        // 我接收对方的 transposed_block (大小 block_cols[my_row] * block_rows[my_col])
        int recv_size = block_cols[my_row] * block_rows[my_col];
        final_block.resize(recv_size);

        MPI_Sendrecv(transposed_block.data(), my_bcols * my_brows, MPI_DOUBLE,
                     partner_rank, 200,
                     final_block.data(), recv_size, MPI_DOUBLE,
                     partner_rank, 200,
                     cart_comm, MPI_STATUS_IGNORE);
    }

    // 步骤 8: rank 0 收集所有结果块并组装 B
    int final_rows = block_cols[my_row];   // B 的第 my_row 行块的行数
    int final_cols = block_rows[my_col];   // B 的第 my_col 列块的列数

    if (rank == 0) {
        // 放置自己的块
        int b_r0 = block_col_starts[my_row];  // B 的行偏移 = A 的列偏移
        int b_c0 = block_row_starts[my_col];  // B 的列偏移 = A 的行偏移
        for (int i = 0; i < final_rows; i++) {
            for (int j = 0; j < final_cols; j++) {
                B_parallel[(b_r0 + i) * N + (b_c0 + j)] = final_block[i * final_cols + j];
            }
        }
        // 接收其他进程的块
        for (int p = 1; p < size; p++) {
            int p_coords[2];
            MPI_Cart_coords(cart_comm, p, 2, p_coords);
            int p_grid_row = p_coords[0];
            int p_grid_col = p_coords[1];

            int p_final_rows = block_cols[p_grid_row];
            int p_final_cols = block_rows[p_grid_col];
            int p_b_r0 = block_col_starts[p_grid_row];
            int p_b_c0 = block_row_starts[p_grid_col];

            std::vector<double> recv_buf(p_final_rows * p_final_cols);
            MPI_Recv(recv_buf.data(), p_final_rows * p_final_cols, MPI_DOUBLE,
                     p, 300, cart_comm, MPI_STATUS_IGNORE);

            for (int i = 0; i < p_final_rows; i++) {
                for (int j = 0; j < p_final_cols; j++) {
                    B_parallel[(p_b_r0 + i) * N + (p_b_c0 + j)] = recv_buf[i * p_final_cols + j];
                }
            }
        }
    } else {
        MPI_Send(final_block.data(), final_rows * final_cols, MPI_DOUBLE,
                 0, 300, cart_comm);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double par_end = MPI_Wtime();
    parallel_time = par_end - par_start;

    // 步骤 9: 校验输出
    if (rank == 0) {
        bool correct = verify_result(B_serial, B_parallel, N * N);
        double speedup = (parallel_time > 0) ? serial_time / parallel_time : 0.0;
        double efficiency = (size > 0) ? speedup / size : 0.0;

        print_result("transpose_blocked", N, size, grid_shape,
                     serial_time, parallel_time, speedup, efficiency, correct);
        write_csv("transpose_blocked", N, size, grid_shape,
                  serial_time, parallel_time, speedup, efficiency, correct, "blocked_2d_exchange");
        write_csv_ext("results/transpose_extensions.csv",
                      "transpose_blocked", N, size, grid_shape,
                      serial_time, parallel_time, speedup, efficiency, correct, "blocked_2d_exchange");

        delete[] A; delete[] B_serial; delete[] B_parallel;
    }

    MPI_Comm_free(&cart_comm);
}
