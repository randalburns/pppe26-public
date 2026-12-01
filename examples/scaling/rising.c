// rising.c -- a shared resource fills up. Karp-Flatt's e rises.
//
// a[i] = sqrt(b[i]) * sqrt(c[i]) over arrays far larger than the caches.
// Every iteration is independent: nothing here is serial. But each one moves
// 24 bytes to or from memory, and all the cores share one memory system.
// One thread is held back by the square roots. Four are held back by memory.
//
// How many threads it takes to fill the memory system depends on the machine.
// On a machine with more memory bandwidth per core, build with -DTRIAD
// (make rising_triad): the same loop with almost no arithmetic.
#include "harness.h"
#include <math.h>

#define N (1L << 24)            // 3 arrays of 128 MB
#define PASSES 30

static double *a, *b, *c;

static double run(int threads) {
    for (int p = 0; p < PASSES; p++) {
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (long i = 0; i < N; i++)
#ifdef TRIAD
            a[i] = b[i] + 3.0 * c[i];           // almost no arithmetic: all memory
#else
            a[i] = sqrt(b[i]) * sqrt(c[i]);
#endif
    }
    return a[N / 2];
}

int main(void) {
    a = malloc(N * sizeof(double));
    b = malloc(N * sizeof(double));
    c = malloc(N * sizeof(double));
    for (long i = 0; i < N; i++) { a[i] = 0; b[i] = i; c[i] = 2; }
    measure(run, 4);                            // the 4 performance cores
}
