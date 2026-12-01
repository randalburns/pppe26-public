// jumps.c -- the cores are not all alike. Karp-Flatt's e jumps.
//
// The loop is compute bound and every iteration is independent: nothing here
// is serial. schedule(static) gives each thread an equal share. The M5 has 4
// performance cores and 6 efficiency cores, so from the fifth thread on, some
// shares run on a slower core, and the loop ends when the slowest finishes.
#include "harness.h"

#define STEPS 100000L

// One unit of work: 4096 multiply-adds, each waiting for the last. No memory.
__attribute__((noinline)) static double work(double v) {
    for (int k = 0; k < 4096; k++) v = v * 0.999999 + 1e-6;
    return v;
}

static double run(int threads) {
    double sum = 0;
    #pragma omp parallel for schedule(static) reduction(+:sum) num_threads(threads)
    for (long i = 0; i < STEPS; i++)
        sum += work(i * 1e-6);
    return sum;
}

int main(void) { measure(run, 10); }            // 4 performance + 6 efficiency
