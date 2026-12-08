// device.cu -- what the GPU is made of, as the CUDA runtime reports it.
#include <cstdio>
#include <cuda_runtime.h>

int main() {
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) { printf("no CUDA device\n"); return 1; }
    printf("%s (compute capability %d.%d)\n", p.name, p.major, p.minor);
    printf("  streaming multiprocessors (SMs)   %d\n", p.multiProcessorCount);
    printf("  threads in a warp                 %d\n", p.warpSize);
    printf("  most threads in a block           %d\n", p.maxThreadsPerBlock);
    printf("  most threads resident on an SM    %d\n", p.maxThreadsPerMultiProcessor);
    printf("  registers for a block             %d\n", p.regsPerBlock);
    printf("  shared memory for a block         %zu KB\n", p.sharedMemPerBlock / 1024);
    printf("  global memory                     %.1f GB\n", p.totalGlobalMem / 1073741824.0);
    return 0;
}
