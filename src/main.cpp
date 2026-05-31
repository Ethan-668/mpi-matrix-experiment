#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "add.h"
#include "transpose.h"
#include "transpose_optimized.h"
#include "transpose_blocked.h"
#include "multiply.h"
#include "multiply_optimized.h"
#include "block_multiply.h"
#include "block_multiply_optimized.h"
#include "multiply_optimized_blk.h"
#include "multiply_optimized_bt.h"

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 3) {
        if (rank == 0) {
            printf("Usage: ./mpi_matrix_experiment <algorithm> <matrix_size>\n");
            printf("  algorithm: add | transpose | transpose_optimized | transpose_blocked | multiply | multiply_optimized | block_multiply\n");
            printf("  matrix_size: 256 | 512 | 1024 | 2048\n");
        }
        MPI_Finalize();
        return 1;
    }

    std::string algorithm = argv[1];
    int N = atoi(argv[2]);

    if (N <= 0) {
        if (rank == 0) {
            printf("Error: matrix_size must be a positive integer.\n");
        }
        MPI_Finalize();
        return 1;
    }

    if (algorithm == "add") {
        run_matrix_add(N, rank, size);
    } else if (algorithm == "transpose") {
        run_matrix_transpose(N, rank, size);
    } else if (algorithm == "transpose_optimized") {
        run_matrix_transpose_optimized(N, rank, size);
    } else if (algorithm == "transpose_blocked") {
        run_matrix_transpose_blocked(N, rank, size);
    } else if (algorithm == "multiply") {
        run_matrix_multiply(N, rank, size);
    } else if (algorithm == "multiply_optimized") {
        run_matrix_multiply_optimized(N, rank, size);
    } else if (algorithm == "block_multiply") {
        run_block_multiply(N, rank, size);
    } else if (algorithm == "block_multiply_optimized") {
        run_block_multiply_optimized(N, rank, size);
    } else if (algorithm == "multiply_optimized_blk32") {
        run_matrix_multiply_optimized_blk(N, rank, size, 32, "multiply_optimized_blk32", "blk32");
    } else if (algorithm == "multiply_optimized_blk64") {
        run_matrix_multiply_optimized_blk(N, rank, size, 64, "multiply_optimized_blk64", "blk64");
    } else if (algorithm == "multiply_optimized_blk128") {
        run_matrix_multiply_optimized_blk(N, rank, size, 128, "multiply_optimized_blk128", "blk128");
    } else if (algorithm == "multiply_optimized_bt") {
        run_matrix_multiply_optimized_bt(N, rank, size);
    } else {
        if (rank == 0) {
            printf("Unknown algorithm: %s\n", algorithm.c_str());
            printf("Available: add | transpose | transpose_optimized | transpose_blocked | multiply | multiply_optimized | block_multiply | block_multiply_optimized\n");
        }
    }

    MPI_Finalize();
    return 0;
}
