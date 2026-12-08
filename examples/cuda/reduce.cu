// reduce.cu -- sum an array on the GPU, six ways. After Mark Harris,
// "Optimizing Parallel Reduction in CUDA" (NVIDIA, 2007).
//
//   ./reduce [log2 of the elements, default 24]
//
// Each block loads its elements into shared memory, sums them as a tree, and
// writes one number. The kernel is launched again on the block sums until
// one number is left. The versions differ only in how a block does its tree:
//   1 modulo      thread t is active at stride s if t % 2s == 0
//   2 strided     threads 0, 1, 2, ... are active and reach index 2s*t
//   3 sequential  threads 0 .. s-1 are active and add the element s above
//   4 two_loads   as 3, but each thread adds two elements as it loads them
//   5 shuffle     as 4, but the last 32 values are summed in registers
//   6 many_loads  as 5, but each thread first sums many elements by itself
// The output gives the best time of 20 runs and the answer.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define THREADS 256             // threads in a block
#define BLOCKS6 1024            // blocks in version 6

// ---- 1: interleaved addressing, with a modulo test -------------------------
__global__ void modulo(const unsigned *in, unsigned *out, unsigned n) {
    __shared__ unsigned s[THREADS];
    unsigned t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
    s[t] = i < n ? in[i] : 0;
    __syncthreads();
    for (unsigned stride = 1; stride < blockDim.x; stride *= 2) {
        if (t % (2 * stride) == 0) s[t] += s[t + stride];      // active threads are spread out
        __syncthreads();
    }
    if (t == 0) out[blockIdx.x] = s[0];
}

// ---- 2: interleaved addressing, with the active threads packed together ---------
__global__ void strided(const unsigned *in, unsigned *out, unsigned n) {
    __shared__ unsigned s[THREADS];
    unsigned t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
    s[t] = i < n ? in[i] : 0;
    __syncthreads();
    for (unsigned stride = 1; stride < blockDim.x; stride *= 2) {
        unsigned k = 2 * stride * t;                            // threads 0, 1, 2, ... are active
        if (k < blockDim.x) s[k] += s[k + stride];
        __syncthreads();
    }
    if (t == 0) out[blockIdx.x] = s[0];
}

// ---- 3: sequential addressing -----------------------------------------------------
__global__ void sequential(const unsigned *in, unsigned *out, unsigned n) {
    __shared__ unsigned s[THREADS];
    unsigned t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
    s[t] = i < n ? in[i] : 0;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (t < stride) s[t] += s[t + stride];                  // the active threads and their data are packed
        __syncthreads();
    }
    if (t == 0) out[blockIdx.x] = s[0];
}

// ---- 4: the first add happens during the load: half as many blocks ----------------
__global__ void two_loads(const unsigned *in, unsigned *out, unsigned n) {
    __shared__ unsigned s[THREADS];
    unsigned t = threadIdx.x, i = blockIdx.x * blockDim.x * 2 + t;
    unsigned v = i < n ? in[i] : 0;
    if (i + blockDim.x < n) v += in[i + blockDim.x];
    s[t] = v;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (t < stride) s[t] += s[t + stride];
        __syncthreads();
    }
    if (t == 0) out[blockIdx.x] = s[0];
}

// The end of the tree for versions 5 and 6. Shared memory and barriers down
// to 32 values, one in each thread of the first warp. Then the warp sums its
// own 32 registers: each thread reads the register of the thread `stride`
// above it. No memory and no barrier.
__device__ void finish(unsigned v, unsigned *s, unsigned *out) {
    unsigned t = threadIdx.x;
    s[t] = v;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride >= 32; stride >>= 1) {
        if (t < stride) s[t] = v = v + s[t + stride];
        __syncthreads();
    }
    if (t < 32) {
        for (unsigned stride = 16; stride > 0; stride >>= 1)
            v += __shfl_down_sync(0xffffffff, v, stride);
        if (t == 0) out[blockIdx.x] = v;
    }
}

// ---- 5: the last warp sums in registers --------------------------------------------
__global__ void shuffle(const unsigned *in, unsigned *out, unsigned n) {
    __shared__ unsigned s[THREADS];
    unsigned i = blockIdx.x * blockDim.x * 2 + threadIdx.x;
    unsigned v = i < n ? in[i] : 0;
    if (i + blockDim.x < n) v += in[i + blockDim.x];
    finish(v, s, out);
}

// ---- 6: each thread sums many elements before the tree starts -------------------
__global__ void many_loads(const unsigned *in, unsigned *out, unsigned n) {
    __shared__ unsigned s[THREADS];
    unsigned v = 0;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        v += in[i];                                             // a serial sum, in a register
    finish(v, s, out);
}

typedef void (*kernel)(const unsigned *, unsigned *, unsigned);
struct version { const char *name; kernel k; unsigned per_block; };  // elements a block consumes; 0: a fixed grid

// Sum n elements of d: launch the kernel, then again on the block sums.
static unsigned reduce(version v, unsigned *d, unsigned *a, unsigned *b, unsigned n) {
    const unsigned *in = d;
    unsigned *out = a;
    while (n > 1) {
        unsigned blocks = v.per_block ? (n + v.per_block - 1) / v.per_block
                                      : (n + THREADS - 1) / THREADS < BLOCKS6 ? (n + THREADS - 1) / THREADS : BLOCKS6;
        v.k<<<blocks, THREADS>>>(in, out, n);
        in = out;
        out = out == a ? b : a;
        n = blocks;
    }
    unsigned sum;
    cudaMemcpy(&sum, in, sizeof sum, cudaMemcpyDeviceToHost);   // waits for the kernels
    return sum;
}

static double now() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

__attribute__((noinline)) static unsigned sum_cpu(const unsigned *x, unsigned n) {
    unsigned s = 0;
    for (unsigned i = 0; i < n; i++) s += x[i];
    return s;
}

int main(int argc, char **argv) {
    int lg = argc > 1 ? atoi(argv[1]) : 24;
    unsigned n = 1u << lg;
    size_t bytes = n * sizeof(unsigned);
    unsigned *x = (unsigned *)malloc(bytes), *d, *a, *b;
    for (unsigned i = 0; i < n; i++) x[i] = (i * 2654435761u) >> 24;   // 0..255
    cudaMalloc(&d, bytes);
    cudaMalloc(&a, bytes / THREADS + 4096);
    cudaMalloc(&b, bytes / THREADS + 4096);

    const int REPS = 20;
    double cpu = 1e30, copy = 1e30;
    unsigned want = 0;
    for (int r = 0; r < REPS + 1; r++) {
        double t = now();
        want = sum_cpu(x, n);
        t = now() - t;
        if (r > 0 && t < cpu) cpu = t;
        t = now();
        cudaMemcpy(d, x, bytes, cudaMemcpyHostToDevice);
        t = now() - t;
        if (r > 0 && t < copy) copy = t;
    }

    printf("version,ms,GB_per_s,sum\n");
    printf("cpu_one_core,%.3f,%.1f,%u\n", cpu, bytes / cpu / 1e6, want);
    printf("copy_to_device,%.3f,%.1f,\n", copy, bytes / copy / 1e6);
    version vs[] = {{"1_modulo", modulo, THREADS}, {"2_strided", strided, THREADS},
                    {"3_sequential", sequential, THREADS}, {"4_two_loads", two_loads, 2 * THREADS},
                    {"5_shuffle", shuffle, 2 * THREADS}, {"6_many_loads", many_loads, 0}};
    for (version v : vs) {
        double best = 1e30;
        unsigned sum = 0;
        for (int r = 0; r < REPS + 1; r++) {                    // run 0 is the warm-up
            double t = now();
            sum = reduce(v, d, a, b, n);
            t = now() - t;
            if (r > 0 && t < best) best = t;
        }
        printf("%s,%.3f,%.1f,%u%s\n", v.name, best, bytes / best / 1e6, sum, sum == want ? "" : "  WRONG");
    }
    return 0;
}
