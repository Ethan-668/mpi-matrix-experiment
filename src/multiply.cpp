#include "multiply.h"
#include "matrix_utils.h"
#include <mpi.h>
#include <vector>

void run_matrix_multiply(int N, int rank, int size) {
    double* A = nullptr;
    double* C_serial = nullptr;
    double* C_parallel = nullptr;
    double serial_time = 0.0, parallel_time = 0.0;

    // B 需要所有进程都持有完整副本
    std::vector<double> B(N * N);

    // ----------------------------------------------------------
    // 步骤 1: rank 0 初始化矩阵并执行串行乘法
    // ----------------------------------------------------------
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

    // ----------------------------------------------------------
    // 步骤 2: 计算行划分
    // ----------------------------------------------------------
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

    // ----------------------------------------------------------
    // 步骤 3: 并行计时开始
    // ----------------------------------------------------------
    MPI_Barrier(MPI_COMM_WORLD);
    double par_start = MPI_Wtime();

    // 分发 A 的行块
    MPI_Scatterv(A, sendcounts.data(), displs.data(), MPI_DOUBLE,
                 local_A.data(), my_A_elements, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // 广播完整 B 给所有进程
    MPI_Bcast(B.data(), N * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // ----------------------------------------------------------
    // 步骤 4: 局部矩阵乘法
    // ----------------------------------------------------------
    local_matrix_multiply(local_A.data(), B.data(), local_C.data(), my_rows, N);

    // ----------------------------------------------------------
    // 步骤 5: 汇总 C 行块到 rank 0
    // ----------------------------------------------------------
    MPI_Gatherv(local_C.data(), my_C_elements, MPI_DOUBLE,
                C_parallel, sendcounts.data(), displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double par_end = MPI_Wtime();
    parallel_time = par_end - par_start;

    // ----------------------------------------------------------
    // 步骤 6: rank 0 校验并输出结果
    // ----------------------------------------------------------
    if (rank == 0) {
        bool correct = verify_result(C_serial, C_parallel, N * N);
        double speedup = (parallel_time > 0) ? serial_time / parallel_time : 0.0;
        double efficiency = (size > 0) ? speedup / size : 0.0;

        print_result("multiply", N, size, "NA", serial_time, parallel_time,
                     speedup, efficiency, correct);
        const char* notes = (size <= 8) ? "physical_core_test" : "hyperthread_test";
        write_csv("multiply", N, size, "NA", serial_time, parallel_time,
                  speedup, efficiency, correct, notes);

        delete[] A; delete[] C_serial; delete[] C_parallel;
    }
}
