#include "multiply_optimized_blk.h"
#include "matrix_utils.h"
#include <mpi.h>
#include <vector>
#include <algorithm>

// 参数化 cache-blocking 局部矩阵乘法
static void local_matrix_multiply_blk(const double* A_local, const double* B,
                                      double* C_local, int rows, int N, int BLK) {
    for (int i = 0; i < rows * N; i++) C_local[i] = 0.0;

    for (int ii = 0; ii < rows; ii += BLK) {
        int i_end = std::min(ii + BLK, rows);
        for (int kk = 0; kk < N; kk += BLK) {
            int k_end = std::min(kk + BLK, N);
            for (int jj = 0; jj < N; jj += BLK) {
                int j_end = std::min(jj + BLK, N);
                for (int i = ii; i < i_end; i++) {
                    for (int k = kk; k < k_end; k++) {
                        double aik = A_local[i * N + k];
                        for (int j = jj; j < j_end; j++) {
                            C_local[i * N + j] += aik * B[k * N + j];
                        }
                    }
                }
            }
        }
    }
}

void run_matrix_multiply_optimized_blk(int N, int rank, int size, int blk_size,
                                       const char* algo_name, const char* notes) {
    double* A = nullptr;
    double* C_serial = nullptr;
    double* C_parallel = nullptr;
    double serial_time = 0.0, parallel_time = 0.0;

    std::vector<double> B(N * N);

    if (rank == 0) {
        A = new double[N * N];
        C_serial = new double[N * N];
        C_parallel = new double[N * N];
        init_matrix(A, N, 42);
        init_matrix(B.data(), N, 137);

        double t0 = MPI_Wtime();
        serial_matrix_multiply(A, B.data(), C_serial, N);
        double t1 = MPI_Wtime();
        serial_time = t1 - t0;
    }

    // 计算行划分
    std::vector<int> row_counts, row_displs;
    compute_row_distribution(N, size, row_counts, row_displs);
    int my_rows = row_counts[rank];

    std::vector<int> sendcounts(size), displs(size);
    for (int i = 0; i < size; i++) {
        sendcounts[i] = row_counts[i] * N;
        displs[i] = row_displs[i] * N;
    }
    int my_A_elements = my_rows * N;
    int my_C_elements = my_rows * N;

    std::vector<double> local_A(my_A_elements);
    std::vector<double> local_C(my_C_elements);

    MPI_Barrier(MPI_COMM_WORLD);
    double par_start = MPI_Wtime();

    // Scatterv 分发 A 行块
    MPI_Scatterv(A, sendcounts.data(), displs.data(), MPI_DOUBLE,
                 local_A.data(), my_A_elements, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Bcast 广播完整 B
    MPI_Bcast(B.data(), N * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // 局部矩阵乘法 (参数化 BLK)
    local_matrix_multiply_blk(local_A.data(), B.data(), local_C.data(), my_rows, N, blk_size);

    // Gatherv 汇总 C
    MPI_Gatherv(local_C.data(), my_C_elements, MPI_DOUBLE,
                C_parallel, sendcounts.data(), displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double par_end = MPI_Wtime();
    parallel_time = par_end - par_start;

    if (rank == 0) {
        bool correct = verify_result(C_serial, C_parallel, N * N);
        double speedup = (parallel_time > 0) ? serial_time / parallel_time : 0.0;
        double efficiency = (size > 0) ? speedup / size : 0.0;

        print_result(algo_name, N, size, "NA", serial_time, parallel_time,
                     speedup, efficiency, correct);

        delete[] A; delete[] C_serial; delete[] C_parallel;
    }
}
