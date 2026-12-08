// saxpy.cu -- the first kernel, and what it costs to reach it.
//
//   ./saxpy
//
// y = a*x + y on the GPU takes four steps: copy x and y to the device, run
// the kernel, copy y back. This program times each step for arrays of 2^12
// to 2^26 floats, next to the same loop on one CPU core. Every time is the
// best of 10.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// The kernel: one thread computes one element.
__global__ void saxpy(float a, const float *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;      // which element is mine?
    if (i < n) y[i] = a * x[i] + y[i];                  // the grid may be larger than n
}

__attribute__((noinline)) static void saxpy_cpu(float a, const float *x, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = a * x[i] + y[i];
}

static double now() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
    const int THREADS = 256, REPS = 10;
    printf("log2N,MB,to_device_ms,kernel_ms,from_device_ms,gpu_total_ms,cpu_ms\n");
    for (int lg = 12; lg <= 26; lg += 2) {
        int n = 1 << lg;
        size_t bytes = n * sizeof(float);
        float *x = (float *)malloc(bytes), *y = (float *)malloc(bytes), *dx, *dy;
        for (int i = 0; i < n; i++) { x[i] = 1.0f; y[i] = 2.0f; }
        cudaMalloc(&dx, bytes);
        cudaMalloc(&dy, bytes);

        double to = 1e30, kern = 1e30, from = 1e30, cpu = 1e30;
        for (int r = 0; r < REPS + 1; r++) {            // run 0 is the warm-up
            double t0 = now();
            cudaMemcpy(dx, x, bytes, cudaMemcpyHostToDevice);
            cudaMemcpy(dy, y, bytes, cudaMemcpyHostToDevice);
            double t1 = now();
            saxpy<<<(n + THREADS - 1) / THREADS, THREADS>>>(2.0f, dx, dy, n);
            cudaDeviceSynchronize();                    // a launch returns at once: wait for the kernel
            double t2 = now();
            cudaMemcpy(y, dy, bytes, cudaMemcpyDeviceToHost);
            double t3 = now();
            if (y[n / 2] != 4.0f) { printf("wrong answer\n"); return 1; }
            for (int i = 0; i < n; i++) y[i] = 2.0f;
            double t4 = now();
            saxpy_cpu(2.0f, x, y, n);
            double t5 = now();
            for (int i = 0; i < n; i++) y[i] = 2.0f;
            if (r == 0) continue;
            if (t1 - t0 < to) to = t1 - t0;
            if (t2 - t1 < kern) kern = t2 - t1;
            if (t3 - t2 < from) from = t3 - t2;
            if (t5 - t4 < cpu) cpu = t5 - t4;
        }
        printf("%d,%.3f,%.4f,%.4f,%.4f,%.4f,%.4f\n", lg, bytes * 2 / 1048576.0, to, kern, from, to + kern + from, cpu);
        cudaFree(dx); cudaFree(dy); free(x); free(y);
    }
    return 0;
}
