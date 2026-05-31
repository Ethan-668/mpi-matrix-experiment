#include "transpose_optimized.h"
#include "matrix_utils.h"
#include <mpi.h>
#include <vector>

void run_matrix_transpose_optimized(int N, int rank, int size) {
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

    // 步骤 2: 计算行划分
    std::vector<int> row_counts, row_displs;
    compute_row_distribution(N, size, row_counts, row_displs);
    int my_rows = row_counts[rank];

    std::vector<int> scatter_counts(size), scatter_displs(size);
    for (int i = 0; i < size; i++) {
        scatter_counts[i] = row_counts[i] * N;
        scatter_displs[i] = row_displs[i] * N;
    }
    int my_elements = my_rows * N;

    std::vector<double> local_A(my_elements);

    // 步骤 3: 并行计时开始
    MPI_Barrier(MPI_COMM_WORLD);
    double par_start = MPI_Wtime();

    MPI_Scatterv(A, scatter_counts.data(), scatter_displs.data(), MPI_DOUBLE,
                 local_A.data(), my_elements, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // 步骤 4: 计算 Alltoallv 参数 (self-copy 部分设为 0)
    std::vector<int> a2a_sendcounts(size), a2a_sdispls(size);
    std::vector<int> a2a_recvcounts(size), a2a_rdispls(size);

    int total_send = 0;
    for (int t = 0; t < size; t++) {
        if (t == rank) {
            a2a_sendcounts[t] = 0;  // self-copy 不走 Alltoallv
        } else {
            a2a_sendcounts[t] = my_rows * row_counts[t];
        }
        a2a_sdispls[t] = total_send;
        total_send += a2a_sendcounts[t];
    }
    int total_recv = 0;
    for (int s = 0; s < size; s++) {
        if (s == rank) {
            a2a_recvcounts[s] = 0;  // self-copy 不走 Alltoallv
        } else {
            a2a_recvcounts[s] = row_counts[s] * my_rows;
        }
        a2a_rdispls[s] = total_recv;
        total_recv += a2a_recvcounts[s];
    }

    // 步骤 5: cache-blocking pack (跳过 self)
    constexpr int BLOCK = 32;
    std::vector<double> sendbuf(total_send);
    for (int t = 0; t < size; t++) {
        if (t == rank) continue;
        int col_start = row_displs[t];
        int col_count = row_counts[t];
        int base_pos = a2a_sdispls[t];
        for (int ii = 0; ii < my_rows; ii += BLOCK) {
            int i_end = (ii + BLOCK < my_rows) ? ii + BLOCK : my_rows;
            for (int jj = 0; jj < col_count; jj += BLOCK) {
                int j_end = (jj + BLOCK < col_count) ? jj + BLOCK : col_count;
                for (int i = ii; i < i_end; i++) {
                    for (int j = jj; j < j_end; j++) {
                        sendbuf[base_pos + i * col_count + j] = local_A[i * N + col_start + j];
                    }
                }
            }
        }
    }

    // 步骤 6: self-copy — 直接本地转置写入 local_B
    std::vector<double> local_B(my_rows * N, 0.0);
    {
        int col_start = row_displs[rank];
        int col_count = row_counts[rank];  // == my_rows
        for (int ii = 0; ii < my_rows; ii += BLOCK) {
            int i_end = (ii + BLOCK < my_rows) ? ii + BLOCK : my_rows;
            for (int jj = 0; jj < col_count; jj += BLOCK) {
                int j_end = (jj + BLOCK < col_count) ? jj + BLOCK : col_count;
                for (int i = ii; i < i_end; i++) {
                    for (int j = jj; j < j_end; j++) {
                        local_B[j * N + col_start + i] = local_A[i * N + col_start + j];
                    }
                }
            }
        }
    }

    // 步骤 7: Alltoallv 全交换
    std::vector<double> recvbuf(total_recv);
    MPI_Alltoallv(sendbuf.data(), a2a_sendcounts.data(), a2a_sdispls.data(), MPI_DOUBLE,
                  recvbuf.data(), a2a_recvcounts.data(), a2a_rdispls.data(), MPI_DOUBLE,
                  MPI_COMM_WORLD);

    // 步骤 8: cache-blocking unpack (跳过 self)
    for (int s = 0; s < size; s++) {
        if (s == rank) continue;
        int src_rows = row_counts[s];
        int src_start = row_displs[s];
        int base_offset = a2a_rdispls[s];
        for (int ii = 0; ii < src_rows; ii += BLOCK) {
            int i_end = (ii + BLOCK < src_rows) ? ii + BLOCK : src_rows;
            for (int jj = 0; jj < my_rows; jj += BLOCK) {
                int j_end = (jj + BLOCK < my_rows) ? jj + BLOCK : my_rows;
                for (int i = ii; i < i_end; i++) {
                    for (int j = jj; j < j_end; j++) {
                        local_B[j * N + src_start + i] = recvbuf[base_offset + i * my_rows + j];
                    }
                }
            }
        }
    }

    // 步骤 9: Gatherv 汇总
    MPI_Gatherv(local_B.data(), my_rows * N, MPI_DOUBLE,
                B_parallel, scatter_counts.data(), scatter_displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double par_end = MPI_Wtime();
    parallel_time = par_end - par_start;

    // 步骤 10: 校验输出
    if (rank == 0) {
        bool correct = verify_result(B_serial, B_parallel, N * N);
        double speedup = (parallel_time > 0) ? serial_time / parallel_time : 0.0;
        double efficiency = (size > 0) ? speedup / size : 0.0;

        print_result("transpose_optimized", N, size, "NA",
                     serial_time, parallel_time, speedup, efficiency, correct);
        write_csv("transpose_optimized", N, size, "NA",
                  serial_time, parallel_time, speedup, efficiency, correct, "blocked_pack");
        write_csv_ext("results/transpose_extensions.csv",
                      "transpose_optimized", N, size, "NA",
                      serial_time, parallel_time, speedup, efficiency, correct, "blocked_pack");

        delete[] A; delete[] B_serial; delete[] B_parallel;
    }
}
