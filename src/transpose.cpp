#include "transpose.h"
#include "matrix_utils.h"
#include <mpi.h>
#include <vector>

void run_matrix_transpose(int N, int rank, int size) {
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

    // 步骤 4: 打包 sendbuf 用于 Alltoallv
    std::vector<int> a2a_sendcounts(size), a2a_sdispls(size);
    std::vector<int> a2a_recvcounts(size), a2a_rdispls(size);

    int total_send = 0;
    for (int t = 0; t < size; t++) {
        a2a_sendcounts[t] = my_rows * row_counts[t];
        a2a_sdispls[t] = total_send;
        total_send += a2a_sendcounts[t];
    }
    int total_recv = 0;
    for (int s = 0; s < size; s++) {
        a2a_recvcounts[s] = row_counts[s] * my_rows;
        a2a_rdispls[s] = total_recv;
        total_recv += a2a_recvcounts[s];
    }

    // 打包: 按目标进程顺序, 每个目标内按本地行优先
    std::vector<double> sendbuf(total_send);
    int pos = 0;
    for (int t = 0; t < size; t++) {
        int col_start = row_displs[t];
        int col_count = row_counts[t];
        for (int i = 0; i < my_rows; i++) {
            for (int j = 0; j < col_count; j++) {
                sendbuf[pos++] = local_A[i * N + col_start + j];
            }
        }
    }

    std::vector<double> recvbuf(total_recv);

    // 步骤 5: Alltoallv 全交换
    MPI_Alltoallv(sendbuf.data(), a2a_sendcounts.data(), a2a_sdispls.data(), MPI_DOUBLE,
                  recvbuf.data(), a2a_recvcounts.data(), a2a_rdispls.data(), MPI_DOUBLE,
                  MPI_COMM_WORLD);

    // 步骤 6: 解包重组为 local_B (转置后的本地行块)
    std::vector<double> local_B(my_rows * N);
    for (int s = 0; s < size; s++) {
        int src_rows = row_counts[s];
        int src_start = row_displs[s];
        int base_offset = a2a_rdispls[s];
        for (int i = 0; i < src_rows; i++) {
            for (int j = 0; j < my_rows; j++) {
                local_B[j * N + src_start + i] = recvbuf[base_offset + i * my_rows + j];
            }
        }
    }

    // 步骤 7: Gatherv 汇总
    MPI_Gatherv(local_B.data(), my_rows * N, MPI_DOUBLE,
                B_parallel, scatter_counts.data(), scatter_displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double par_end = MPI_Wtime();
    parallel_time = par_end - par_start;

    // 步骤 8: 校验输出
    if (rank == 0) {
        bool correct = verify_result(B_serial, B_parallel, N * N);
        double speedup = (parallel_time > 0) ? serial_time / parallel_time : 0.0;
        double efficiency = (size > 0) ? speedup / size : 0.0;

        print_result("transpose", N, size, "NA", serial_time, parallel_time,
                     speedup, efficiency, correct);
        const char* notes = (size <= 8) ? "physical_core_test" : "hyperthread_test";
        write_csv("transpose", N, size, "NA", serial_time, parallel_time,
                  speedup, efficiency, correct, notes);
        write_csv_ext("results/transpose_extensions.csv",
                      "transpose", N, size, "NA",
                      serial_time, parallel_time, speedup, efficiency, correct, notes);

        delete[] A; delete[] B_serial; delete[] B_parallel;
    }
}
