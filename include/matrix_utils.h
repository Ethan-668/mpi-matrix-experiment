#ifndef MATRIX_UTILS_H
#define MATRIX_UTILS_H

#include <vector>

// 矩阵初始化
void init_matrix(double* mat, int N, unsigned int seed);

// 串行矩阵加法
void serial_matrix_add(const double* A, const double* B, double* C, int N);

// 串行矩阵转置
void serial_matrix_transpose(const double* A, double* B, int N);

// 串行矩阵乘法 (i-k-j cache 友好)
void serial_matrix_multiply(const double* A, const double* B, double* C, int N);

// 局部矩阵乘法: C(rows x N) = A_local(rows x N) * B(N x N)
void local_matrix_multiply(const double* A_local, const double* B,
                           double* C_local, int rows, int N);

// 正确性校验
bool verify_result(const double* expected, const double* actual, int total);

// 计算行划分
void compute_row_distribution(int N, int size,
                              std::vector<int>& row_counts,
                              std::vector<int>& row_displs);

// 文件存在检查
bool file_exists(const char* path);

// 写入 results/performance.csv
void write_csv(const char* algorithm, int matrix_size, int processes,
               const char* grid_shape, double serial_time, double parallel_time,
               double speedup, double efficiency, bool correct, const char* notes);

// 写入指定路径的 CSV
void write_csv_ext(const char* csv_path, const char* algorithm, int matrix_size,
                   int processes, const char* grid_shape, double serial_time,
                   double parallel_time, double speedup, double efficiency,
                   bool correct, const char* notes);

// 打印结果
void print_result(const char* algorithm, int N, int size, const char* grid_shape,
                  double serial_time, double parallel_time,
                  double speedup, double efficiency, bool correct);

#endif // MATRIX_UTILS_H
