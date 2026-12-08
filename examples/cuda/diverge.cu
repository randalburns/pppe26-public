// diverge.cu -- what a branch costs when the threads of a warp disagree.
//
//   ./diverge
//
// Each thread does one of two jobs, chosen by a flag for its element. Both
// jobs are 256 steps of arithmetic in a register. The kernel and the work are
// the same in every run; only the order of the flags changes:
//   all_a, all_b   every thread does the same job
//   grouped        the first half of the array does job A, the second half B:
//                  the 32 threads of a warp agree
//   alternating    even elements do A, odd elements do B: every warp is split
// A warp runs one instruction at a time for all its threads. When they
// disagree it runs job A with half the threads idle, then job B with the
// other half idle.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

__global__ void work(const int *flag, float *x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    if (flag[i]) {
        for (int k = 0; k < 256; k++) v = v * 0.999f + 0.25f;       // job A: multiply-add
    } else {
        for (int k = 0; k < 256; k++) v = sqrtf(v + 1.0f);          // job B: square root
    }
    x[i] = v;
}

static double now() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
    const int n = 1 << 24, THREADS = 256, REPS = 10;
    int *flag = (int *)malloc(n * sizeof(int)), *dflag;
    float *dx;
    cudaMalloc(&dflag, n * sizeof(int));
    cudaMalloc(&dx, n * sizeof(float));
    cudaMemset(dx, 0, n * sizeof(float));

    const char *names[] = {"all_a", "all_b", "grouped", "alternating"};
    printf("flags,ms\n");
    for (int p = 0; p < 4; p++) {
        for (int i = 0; i < n; i++) flag[i] = p == 0 ? 1 : p == 1 ? 0 : p == 2 ? i < n / 2 : i % 2 == 0;
        cudaMemcpy(dflag, flag, n * sizeof(int), cudaMemcpyHostToDevice);
        double best = 1e30;
        for (int r = 0; r < REPS + 1; r++) {                        // run 0 is the warm-up
            double t = now();
            work<<<(n + THREADS - 1) / THREADS, THREADS>>>(dflag, dx, n);
            cudaDeviceSynchronize();
            t = now() - t;
            if (r > 0 && t < best) best = t;
        }
        printf("%s,%.2f\n", names[p], best);
    }
    return 0;
}
