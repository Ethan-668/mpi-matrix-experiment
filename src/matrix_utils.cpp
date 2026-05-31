#include "matrix_utils.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <sys/stat.h>

void init_matrix(double* mat, int N, unsigned int seed) {
    srand(seed);
    for (int i = 0; i < N * N; i++) {
        mat[i] = (double)rand() / RAND_MAX * 10.0 - 5.0;
    }
}

void serial_matrix_add(const double* A, const double* B, double* C, int N) {
    for (int i = 0; i < N * N; i++) {
        C[i] = A[i] + B[i];
    }
}

void serial_matrix_transpose(const double* A, double* B, int N) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            B[j * N + i] = A[i * N + j];
        }
    }
}

// 串行矩阵乘法: C = A * B, 使用 i-k-j 循环顺序 (cache 友好)
void serial_matrix_multiply(const double* A, const double* B, double* C, int N) {
    for (int i = 0; i < N * N; i++) C[i] = 0.0;
    for (int i = 0; i < N; i++) {
        for (int k = 0; k < N; k++) {
            double aik = A[i * N + k];
            for (int j = 0; j < N; j++) {
                C[i * N + j] += aik * B[k * N + j];
            }
        }
    }
}

// 局部矩阵乘法: C(rows x N) = A_local(rows x N) * B(N x N)
void local_matrix_multiply(const double* A_local, const double* B,
                           double* C_local, int rows, int N) {
    for (int i = 0; i < rows * N; i++) C_local[i] = 0.0;
    for (int i = 0; i < rows; i++) {
        for (int k = 0; k < N; k++) {
            double aik = A_local[i * N + k];
            for (int j = 0; j < N; j++) {
                C_local[i * N + j] += aik * B[k * N + j];
            }
        }
    }
}

bool verify_result(const double* expected, const double* actual, int total) {
    for (int i = 0; i < total; i++) {
        if (fabs(expected[i] - actual[i]) > 1e-6) return false;
    }
    return true;
}

void compute_row_distribution(int N, int size,
                              std::vector<int>& row_counts,
                              std::vector<int>& row_displs) {
    int base = N / size;
    int rem = N % size;
    row_counts.resize(size);
    row_displs.resize(size);
    for (int i = 0; i < size; i++) {
        row_counts[i] = (i < rem) ? (base + 1) : base;
    }
    row_displs[0] = 0;
    for (int i = 1; i < size; i++) {
        row_displs[i] = row_displs[i - 1] + row_counts[i - 1];
    }
}

bool file_exists(const char* path) {
    struct stat st;
    return (stat(path, &st) == 0);
}

void write_csv(const char* algorithm, int matrix_size, int processes,
               const char* grid_shape, double serial_time, double parallel_time,
               double speedup, double efficiency, bool correct, const char* notes) {
    const char* csv_path = "results/performance.csv";
    if (!file_exists(csv_path)) {
        FILE* f = fopen(csv_path, "w");
        if (f) {
            fprintf(f, "algorithm,matrix_size,processes,grid_shape,serial_time,parallel_time,speedup,efficiency,correct,notes\n");
            fclose(f);
        }
    }
    FILE* f = fopen(csv_path, "a");
    if (f) {
        fprintf(f, "%s,%d,%d,%s,%.6f,%.6f,%.2f,%.4f,%s,%s\n",
                algorithm, matrix_size, processes, grid_shape,
                serial_time, parallel_time, speedup, efficiency,
                correct ? "PASSED" : "FAILED", notes);
        fclose(f);
    }
}

void write_csv_ext(const char* csv_path, const char* algorithm, int matrix_size,
                   int processes, const char* grid_shape, double serial_time,
                   double parallel_time, double speedup, double efficiency,
                   bool correct, const char* notes) {
    if (!file_exists(csv_path)) {
        FILE* f = fopen(csv_path, "w");
        if (f) {
            fprintf(f, "algorithm,matrix_size,processes,grid_shape,serial_time,parallel_time,speedup,efficiency,correct,notes\n");
            fclose(f);
        }
    }
    FILE* f = fopen(csv_path, "a");
    if (f) {
        fprintf(f, "%s,%d,%d,%s,%.6f,%.6f,%.2f,%.4f,%s,%s\n",
                algorithm, matrix_size, processes, grid_shape,
                serial_time, parallel_time, speedup, efficiency,
                correct ? "PASSED" : "FAILED", notes);
        fclose(f);
    }
}

void print_result(const char* algorithm, int N, int size, const char* grid_shape,
                  double serial_time, double parallel_time,
                  double speedup, double efficiency, bool correct) {
    printf("Algorithm: %s\n", algorithm);
    printf("Matrix Size: %d\n", N);
    printf("Processes: %d\n", size);
    printf("Grid Shape: %s\n", grid_shape);
    printf("Serial Time: %.6f seconds\n", serial_time);
    printf("Parallel Time: %.6f seconds\n", parallel_time);
    printf("Speedup: %.2f\n", speedup);
    printf("Efficiency: %.4f\n", efficiency);
    printf("Correctness: %s\n", correct ? "PASSED" : "FAILED");
}
