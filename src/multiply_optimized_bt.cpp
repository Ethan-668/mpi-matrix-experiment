#include "multiply_optimized_bt.h"
#include "matrix_utils.h"
#include <mpi.h>
#include <vector>
#include <algorithm>

// 本地转置 B(N×N) → BT(N×N)
static void local_transpose(const double* B, double* BT, int N) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            BT[j * N + i] = B[i * N + j];
        }
    }
}

// Cache-blocking 局部矩阵乘法，使用预转置的 BT
// C_local(rows × N) = A_local(rows × N) × B(N × N)
// 其中 BT[j*N + k] = B[k*N + j]
// 计算: C[i][j] = sum_k A[i][k] * BT[j][k]
static void local_matrix_multiply_bt(const double* A_local, const double* BT,
                                     double* C_local, int rows, int N) {
    constexpr int BLK = 64;
    for (int i = 0; i < rows * N; i++) C_local[i] = 0.0;

    for (int ii = 0; ii < rows; ii += BLK) {
        int i_end = std::min(ii + BLK, rows);
        for (int jj = 0; jj < N; jj += BLK) {
            int j_end = std::min(jj + BLK, N);
            for (int kk = 0; kk < N; kk += BLK) {
                int k_end = std::min(kk + BLK, N);
                for (int i = ii; i < i_end; i++) {
                    for (int j = jj; j < j_end; j++) {
                        double sum = 0.0;
                        for (int k = kk; k < k_end; k++) {
                            sum += A_local[i * N + k] * BT[j * N + k];
                        }
                        C_local[i * N + j] += sum;
                    }
                }
            }
        }
    }
}

void run_matrix_multiply_optimized_bt(int N, int rank, int size) {
    double* A = nullptr;
    double* C_serial = nullptr;
    double* C_parallel = nullptr;
    double serial_time = 0.0, parallel_time = 0.0;

    std::vector<double> B(N * N);
    std::vector<double> BT(N * N);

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

    // 本地转置 B → BT（计入 parallel_time）
    local_transpose(B.data(), BT.data(), N);

    // 局部矩阵乘法 (使用 BT，cache-blocking)
    local_matrix_multiply_bt(local_A.data(), BT.data(), local_C.data(), my_rows, N);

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

        print_result("multiply_optimized_bt", N, size, "NA", serial_time, parallel_time,
                     speedup, efficiency, correct);

        delete[] A; delete[] C_serial; delete[] C_parallel;
    }
}
