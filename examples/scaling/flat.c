// flat.c -- a fixed serial fraction. Karp-Flatt's e stays flat.
//
// The program does STEPS units of the same work. One unit in ten is done in a
// chain, where each unit needs the result of the one before, so it cannot be
// parallelized. The other nine in ten are independent and run in a parallel
// loop. The serial fraction is 0.10 by construction.
#include "harness.h"

#define STEPS 100000L
#define SERIAL (STEPS / 10)

// One unit of work: 4096 multiply-adds, each waiting for the last. No memory.
// noinline, so a unit costs the same in the serial chain and in the loop.
__attribute__((noinline)) static double work(double v) {
    for (int k = 0; k < 4096; k++) v = v * 0.999999 + 1e-6;
    return v;
}

static double run(int threads) {
    double x = 0.5, sum = 0;

    for (long i = 0; i < SERIAL; i++)           // serial: x depends on x
        x = work(x);

    #pragma omp parallel for reduction(+:sum) num_threads(threads)
    for (long i = SERIAL; i < STEPS; i++)       // parallel: independent
        sum += work(i * 1e-6);

    return x + sum;
}

int main(void) { measure(run, 4); }             // the 4 performance cores
