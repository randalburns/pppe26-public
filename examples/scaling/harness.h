// harness.h -- time run(threads) for threads = 1..max and print a CSV.
//
// Every thread count is measured REPS times in one process, after a warm-up
// pass. Rounds alternate between ascending and descending thread counts, so
// no count is always first or always follows the same neighbour. The CSV
// reports the median time; speedup and e are computed from the medians.
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#define REPS 9
#define MAXT 64

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

// `max` is the default; MAX_THREADS in the environment overrides it, so the
// same programs run on a machine with more cores (MAX_THREADS=32 ./flat).
static void measure(double (*run)(int threads), int max) {
    static double t[MAXT + 1][REPS];
    double check = 0;
    if (getenv("MAX_THREADS")) max = atoi(getenv("MAX_THREADS"));
    if (max < 2 || max > MAXT) { fprintf(stderr, "MAX_THREADS must be 2..%d\n", MAXT); exit(1); }

    // Idle libomp workers spin for 200 ms by default. After a 10-thread run
    // they would compete with a 2-thread run for the fast cores. Sleep at once.
    kmp_set_blocktime(0);

    for (int n = 1; n <= max; n++) check += run(n);     // warm-up, not timed

    for (int r = 0; r < REPS; r++)
        for (int i = 0; i < max; i++) {
            int n = (r % 2) ? max - i : i + 1;
            double t0 = omp_get_wtime();
            check += run(n);                // using the result keeps the work alive
            t[n][r] = omp_get_wtime() - t0;
        }

    printf("threads,seconds,min_seconds,max_seconds,speedup,e\n");
    for (int n = 1; n <= max; n++) qsort(t[n], REPS, sizeof(double), cmp_double);
    double t1 = t[1][REPS / 2];
    for (int n = 1; n <= max; n++) {
        double s = t1 / t[n][REPS / 2];
        printf("%d,%.6f,%.6f,%.6f,%.3f,", n, t[n][REPS / 2], t[n][0], t[n][REPS - 1], s);
        if (n == 1) printf("\n");           // e is undefined on one thread
        else printf("%.4f\n", (1 / s - 1.0 / n) / (1 - 1.0 / n));
    }
    fprintf(stderr, "checksum %g\n", check);
}
