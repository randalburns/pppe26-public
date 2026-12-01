// cache.c -- the extra cores bring cache with them. Speedup is superlinear and
// Karp-Flatt's e is negative. (On the M5 it does not fall: see the README.)
//
// LOOKUPS random reads of a 512 KB table. The table is cut into one slice per
// thread, and each thread reads only its own slice. The total work is the
// same at every thread count, but the slices get smaller: on one thread the
// table is four times the size of a core's private L1 cache (128 KB), on four
// threads each slice fits in one.
#include "harness.h"
#include <stdint.h>

#define TABLE (512 * 1024 / 4)      // 131072 ints = 512 KB
#define LOOKUPS 100000000L

static int table[TABLE];

static double run(int threads) {
    long sum = 0;
    #pragma omp parallel reduction(+:sum) num_threads(threads)
    {
        int t = omp_get_thread_num();
        int *slice = table + (long)TABLE * t / threads;
        uint32_t len = TABLE / threads, r = 12345 + t;
        for (long i = 0; i < LOOKUPS / threads; i++) {  // each read waits for the last
            int v = slice[((uint64_t)r * len) >> 32];   // a random slot of my slice
            r = r * 1664525u + 1013904223u + v;         // the next slot depends on it
            sum += v;
        }
    }
    return (double)sum;
}

int main(void) {
    for (int i = 0; i < TABLE; i++) table[i] = i & 7;
    measure(run, 4);                            // the 4 performance cores
}
