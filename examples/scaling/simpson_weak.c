// simpson_weak.c -- weak scaling that works: Simpson's rule on a grid that
// gets finer with the threads.
//
// Run:  ./simpson_weak        threads are 1, 2, ... up to MAX_THREADS (default 4)
//
// The integrand is Activity 4's `trig`: a sum of 1024 sines with random
// signs. One thread integrates [0, 1] with Simpson's rule on 262,144 equal
// intervals. n threads integrate the same [0, 1] on n times as many
// intervals, each 1/n as wide: a finer answer and n times the work. Every
// point costs the same, one evaluation of f. The threads share only the 1024
// coefficients, which they read.
// The output reports the best of 7 runs and E_weak = T(1) / T(n).
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#define TERMS 1024
#define INTERVALS (1L << 18)    // intervals per thread (even, as Simpson's rule needs)
#define REPS 7

static double sign[TERMS + 1];

// sum of sign[k] sin(k w x) for k = 1..1024, by Clenshaw's recurrence.
static double f(double x) {
    double th = 2 * M_PI * 1.37 * x, c2 = 2 * cos(th), b1 = 0, b2 = 0;
    for (int k = TERMS; k >= 1; k--) {
        double b0 = c2 * b1 - b2 + sign[k];
        b2 = b1;
        b1 = b0;
    }
    return b1 * sin(th);
}

// Integrate f over [0, 1] by Simpson's 1/3 rule on INTERVALS * threads
// equal intervals: the end points weigh 1, the odd points 4, the even points 2.
static double run(int threads) {
    long N = INTERVALS * threads;                           // the grid gets finer with the threads
    double h = 1.0 / N, sum = 0;
    #pragma omp parallel for schedule(static) reduction(+:sum) num_threads(threads)
    for (long i = 0; i <= N; i++) {
        double w = (i == 0 || i == N) ? 1 : (i & 1) ? 4 : 2;
        sum += w * f(i * h);
    }
    return sum * h / 3;
}

int main(void) {
    int max = getenv("MAX_THREADS") ? atoi(getenv("MAX_THREADS")) : 4;  // default: the M5's performance cores
    unsigned long long r = 12345;
    for (int k = 0; k <= TERMS; k++) {
        r = r * 6364136223846793005ULL + 1442695040888963407ULL;
        sign[k] = (r >> 63) ? 1.0 / 32 : -1.0 / 32;
    }

    double t1 = 0;
    printf("threads,intervals,ms,E_weak,integral\n");
    for (int n = 1; n <= max; n++) {
        double best = 1e30, answer = 0;
        for (int rep = 0; rep < REPS + 1; rep++) {  // run 0 is the warm-up
            double t = omp_get_wtime();
            answer = run(n);
            t = omp_get_wtime() - t;
            if (rep > 0 && t < best) best = t;
        }
        if (n == 1) t1 = best;
        printf("%d,%ld,%.2f,%.3f,%.12f\n", n, INTERVALS * n, best * 1e3, t1 / best, answer);
    }
    return 0;
}
