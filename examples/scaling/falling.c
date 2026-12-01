// falling.c -- going parallel has a price, paid once. Karp-Flatt's e falls.
//
// Prefix sum: y[i] = x[0] + ... + x[i]. The serial loop reads x once. The
// parallel algorithm must read it twice: each thread first sums its block, so
// that every block knows where to start, and then scans its block. Speedup is
// measured against the serial loop, so one thread runs the serial loop.
#include "harness.h"

#define N (1L << 24)            // 2 arrays of 128 MB
#define PASSES 20

static double *x, *y;

static void prefix_sum(int threads) {
    if (threads == 1) {                         // the serial program: one pass
        double acc = 0;
        for (long i = 0; i < N; i++) { acc += x[i]; y[i] = acc; }
        return;
    }
    double start[MAXT + 1] = {0};               // start[t]: sum of the blocks before t
    #pragma omp parallel num_threads(threads)
    {
        int t = omp_get_thread_num();
        long lo = N * t / threads, hi = N * (t + 1) / threads;

        double sum = 0;                         // pass 1: sum my block
        for (long i = lo; i < hi; i++) sum += x[i];
        start[t + 1] = sum;

        #pragma omp barrier
        #pragma omp single                      // one thread adds up the block sums
        for (int k = 1; k < threads; k++) start[k + 1] += start[k];

        double acc = start[t];                  // pass 2: scan my block
        for (long i = lo; i < hi; i++) { acc += x[i]; y[i] = acc; }
    }
}

static double run(int threads) {
    for (int p = 0; p < PASSES; p++) prefix_sum(threads);
    return y[N - 1];
}

int main(void) {
    x = malloc(N * sizeof(double));
    y = malloc(N * sizeof(double));
    for (long i = 0; i < N; i++) { x[i] = 1; y[i] = 0; }
    measure(run, 4);                            // the 4 performance cores
}
