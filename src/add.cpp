#include "add.h"
#include "matrix_utils.h"
#include <mpi.h>
#include <vector>

void run_matrix_add(int N, int rank, int size) {
    double* A = nullptr;
    double* B = nullptr;
    double* C_serial = nullptr;
    double* C_parallel = nullptr;
    double serial_time = 0.0, parallel_time = 0.0;

    if (rank == 0) {
        A = new double[N * N];
        B = new double[N * N];
        C_serial = new double[N * N];
        C_parallel = new double[N * N];
        init_matrix(A, N, 42);
        init_matrix(B, N, 137);

        double t0 = MPI_Wtime();
        serial_matrix_add(A, B, C_serial, N);
        double t1 = MPI_Wtime();
        serial_time = t1 - t0;
    }

    std::vector<int> row_counts, row_displs;
    compute_row_distribution(N, size, row_counts, row_displs);
    int my_rows = row_counts[rank];

    std::vector<int> sendcounts(size), displs(size);
    for (int i = 0; i < size; i++) {
        sendcounts[i] = row_counts[i] * N;
        displs[i] = row_displs[i] * N;
    }
    int my_elements = my_rows * N;

    std::vector<double> local_A(my_elements);
    std::vector<double> local_B(my_elements);
    std::vector<double> local_C(my_elements);

    MPI_Barrier(MPI_COMM_WORLD);
    double par_start = MPI_Wtime();

    MPI_Scatterv(A, sendcounts.data(), displs.data(), MPI_DOUBLE,
                 local_A.data(), my_elements, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(B, sendcounts.data(), displs.data(), MPI_DOUBLE,
                 local_B.data(), my_elements, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    for (int i = 0; i < my_elements; i++) {
        local_C[i] = local_A[i] + local_B[i];
    }

    MPI_Gatherv(local_C.data(), my_elements, MPI_DOUBLE,
                C_parallel, sendcounts.data(), displs.data(), MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double par_end = MPI_Wtime();
    parallel_time = par_end - par_start;

    if (rank == 0) {
        bool correct = verify_result(C_serial, C_parallel, N * N);
        double speedup = (parallel_time > 0) ? serial_time / parallel_time : 0.0;
        double efficiency = (size > 0) ? speedup / size : 0.0;

        print_result("add", N, size, "NA", serial_time, parallel_time,
                     speedup, efficiency, correct);
        const char* notes = (size <= 8) ? "physical_core_test" : "hyperthread_test";
        write_csv("add", N, size, "NA", serial_time, parallel_time,
                  speedup, efficiency, correct, notes);

        delete[] A; delete[] B; delete[] C_serial; delete[] C_parallel;
    }
}
