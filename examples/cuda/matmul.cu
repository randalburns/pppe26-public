// matmul.cu -- C = A * B on the GPU, five ways, and cuBLAS. After Simon Boehm,
// "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance"
// (siboehm.com/articles/22/CUDA-MMM).
//
//   ./matmul [N, default 4096; a multiple of 128]
//
// Square matrices of floats, stored by rows: element (r, c) is at [r*N + c].
//   1 naive      one thread per element of C; a warp's threads are in one column
//   2 coalesced  the same, with a warp's threads along one row
//   3 shared     a block copies 32x32 tiles of A and B into shared memory
//   4 tile_1d    each thread computes 8 elements of C, a short column
//   5 tile_2d    each thread computes 64 elements of C, an 8x8 square
//   cublas       NVIDIA's library
// The output gives the best time of 5 runs, GFLOP/s (2 N^3 operations), and
// the largest relative error over 64 elements checked on the CPU.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime.h>

// ---- 1: one thread, one element. threadIdx.x picks the ROW -------------------
__global__ void naive(int N, const float *A, const float *B, float *C) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;    // neighbours in a warp: rows r, r+1, r+2, ...
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    float sum = 0;
    for (int k = 0; k < N; k++) sum += A[row * N + k] * B[k * N + col];
    C[row * N + col] = sum;
}

// ---- 2: threadIdx.x picks the COLUMN -----------------------------------------
__global__ void coalesced(int N, const float *A, const float *B, float *C) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;    // neighbours in a warp: columns c, c+1, c+2, ...
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    float sum = 0;
    for (int k = 0; k < N; k++) sum += A[row * N + k] * B[k * N + col];
    C[row * N + col] = sum;
}

// ---- 3: tiles in shared memory -----------------------------------------------
#define TILE 32
__global__ void shared(int N, const float *A, const float *B, float *C) {
    __shared__ float As[TILE][TILE], Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty, col = blockIdx.x * TILE + tx;
    float sum = 0;
    for (int k0 = 0; k0 < N; k0 += TILE) {              // walk the tiles along row and column
        As[ty][tx] = A[row * N + k0 + tx];              // each thread loads one element of each tile
        Bs[ty][tx] = B[(k0 + ty) * N + col];
        __syncthreads();                                // the tiles are complete
        for (int k = 0; k < TILE; k++) sum += As[ty][k] * Bs[k][tx];
        __syncthreads();                                // everyone is done with them
    }
    C[row * N + col] = sum;
}

// ---- 4: each thread computes TM elements of C: a column of 8 ------------------
// A block computes a BM x BN tile of C with BM*BN/TM threads. It steps through
// k in slices of BK: a BM x BK piece of A and a BK x BN piece of B.
namespace t1 { const int BM = 64, BN = 64, BK = 8, TM = 8; }
__global__ void tile_1d(int N, const float *A, const float *B, float *C) {
    using namespace t1;
    __shared__ float As[BM * BK], Bs[BK * BN];
    int t = threadIdx.x;
    int myCol = t % BN, myRow = t / BN;                 // my elements: rows myRow*TM .. +TM-1, column myCol
    A += blockIdx.y * BM * N;                           // the block's strip of A,
    B += blockIdx.x * BN;                               // its strip of B,
    C += blockIdx.y * BM * N + blockIdx.x * BN;         // and its tile of C
    float sum[TM] = {0};                                // TM running sums, in registers
    for (int k0 = 0; k0 < N; k0 += BK) {
        As[t] = A[(t / BK) * N + k0 + t % BK];          // 512 threads load 512 elements of each
        Bs[t] = B[(k0 + t / BN) * N + t % BN];
        __syncthreads();
        for (int k = 0; k < BK; k++) {
            float b = Bs[k * BN + myCol];               // one load of B serves TM products
            for (int r = 0; r < TM; r++) sum[r] += As[(myRow * TM + r) * BK + k] * b;
        }
        __syncthreads();
    }
    for (int r = 0; r < TM; r++) C[(myRow * TM + r) * N + myCol] = sum[r];
}

// ---- 5: each thread computes TM x TN elements of C: an 8x8 square ---------------
namespace t2 { const int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8, THREADS = BM * BN / (TM * TN); }
__global__ void tile_2d(int N, const float *A, const float *B, float *C) {
    using namespace t2;
    __shared__ float As[BM * BK], Bs[BK * BN];
    int t = threadIdx.x;
    int myCol = t % (BN / TN), myRow = t / (BN / TN);   // my square: rows myRow*TM.., columns myCol*TN..
    A += blockIdx.y * BM * N;
    B += blockIdx.x * BN;
    C += blockIdx.y * BM * N + blockIdx.x * BN;
    float sum[TM * TN] = {0}, a[TM], b[TN];             // all in registers
    for (int k0 = 0; k0 < N; k0 += BK) {
        for (int r = t / BK; r < BM; r += THREADS / BK) // 256 threads load 1024 elements of each
            As[r * BK + t % BK] = A[r * N + k0 + t % BK];
        for (int r = t / BN; r < BK; r += THREADS / BN)
            Bs[r * BN + t % BN] = B[(k0 + r) * N + t % BN];
        __syncthreads();
        for (int k = 0; k < BK; k++) {
            for (int i = 0; i < TM; i++) a[i] = As[(myRow * TM + i) * BK + k];  // 8 loads of A,
            for (int j = 0; j < TN; j++) b[j] = Bs[k * BN + myCol * TN + j];    // 8 loads of B,
            for (int i = 0; i < TM; i++)
                for (int j = 0; j < TN; j++) sum[i * TN + j] += a[i] * b[j];    // 64 multiply-adds
        }
        __syncthreads();
    }
    for (int i = 0; i < TM; i++)
        for (int j = 0; j < TN; j++) C[(myRow * TM + i) * N + myCol * TN + j] = sum[i * TN + j];
}

static double now() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char **argv) {
    int N = argc > 1 ? atoi(argv[1]) : 4096;
    if (N % 128) { printf("N must be a multiple of 128\n"); return 1; }
    size_t bytes = (size_t)N * N * sizeof(float);
    float *A = (float *)malloc(bytes), *B = (float *)malloc(bytes), *C = (float *)malloc(bytes), *dA, *dB, *dC;
    unsigned r = 12345;
    for (size_t i = 0; i < (size_t)N * N; i++) {
        r = r * 1664525u + 1013904223u; A[i] = (r >> 8) * (1.0f / 16777216) - 0.5f;
        r = r * 1664525u + 1013904223u; B[i] = (r >> 8) * (1.0f / 16777216) - 0.5f;
    }
    cudaMalloc(&dA, bytes); cudaMalloc(&dB, bytes); cudaMalloc(&dC, bytes);

    double t = now();
    cudaMemcpy(dA, A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B, bytes, cudaMemcpyHostToDevice);
    double to_device = now() - t;

    cublasHandle_t blas;
    cublasCreate(&blas);
    const float one = 1, zero = 0;
    double flops = 2.0 * N * N * N, from_device = 0;

    const char *names[] = {"1_naive", "2_coalesced", "3_shared", "4_tile_1d", "5_tile_2d", "cublas"};
    printf("version,ms,GFLOP_per_s,max_rel_error\n");
    for (int v = 0; v < 6; v++) {
        double best = 1e30;
        for (int rep = 0; rep < 6; rep++) {             // run 0 is the warm-up
            cudaMemset(dC, 0, bytes);
            cudaDeviceSynchronize();
            double t0 = now();
            if (v == 0) naive<<<dim3(N / 32, N / 32), dim3(32, 32)>>>(N, dA, dB, dC);
            if (v == 1) coalesced<<<dim3(N / 32, N / 32), dim3(32, 32)>>>(N, dA, dB, dC);
            if (v == 2) shared<<<dim3(N / TILE, N / TILE), dim3(TILE, TILE)>>>(N, dA, dB, dC);
            if (v == 3) tile_1d<<<dim3(N / t1::BN, N / t1::BM), t1::BM * t1::BN / t1::TM>>>(N, dA, dB, dC);
            if (v == 4) tile_2d<<<dim3(N / t2::BN, N / t2::BM), t2::THREADS>>>(N, dA, dB, dC);
            // cuBLAS stores by columns. By rows, C = A B is the same memory as C' = B' A'.
            if (v == 5) cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &one, dB, N, dA, N, &zero, dC, N);
            cudaDeviceSynchronize();
            double ms = now() - t0;
            if (rep > 0 && ms < best) best = ms;
        }
        t = now();
        cudaMemcpy(C, dC, bytes, cudaMemcpyDeviceToHost);
        from_device = now() - t;
        double worst = 0;                               // check 64 elements against the CPU
        for (int s = 0; s < 64; s++) {
            int row = (s * 2654435761u >> 7) % N, col = (s * 40503u + 17) % N;
            double want = 0;
            for (int k = 0; k < N; k++) want += (double)A[(size_t)row * N + k] * B[(size_t)k * N + col];
            double err = fabs(C[(size_t)row * N + col] - want) / (fabs(want) + 1e-3);
            if (err > worst) worst = err;
        }
        printf("%s,%.2f,%.0f,%.1e\n", names[v], best, flops / best / 1e6, worst);
    }
    printf("to_device,%.2f,,\nfrom_device,%.2f,,\n", to_device, from_device);
    return 0;
}
