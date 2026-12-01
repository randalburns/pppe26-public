// fft_weak.c -- weak scaling of a radix-2 FFT: N grows with the threads.
//
// Build (macOS):  clang -O3 -Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include \
//                   -L/opt/homebrew/opt/libomp/lib -lomp fft_weak.c -o fft_weak
// Build (Linux):  gcc -O3 -fopenmp fft_weak.c -o fft_weak -lm
// Run:            ./fft_weak [log2 of points per thread, default 20] [serial]
//                 "serial" leaves the bit-reversal step on one thread.
//                 Threads are 1, 2, 4, ... up to MAX_THREADS (default 4).
//
// With n threads the transform has N = n * N0 points, so the memory per
// thread is constant. The work is (N/2) * log2(N) butterflies, which grows
// a little faster than n. The output reports the best of 7 runs, split into
// the bit reversal and the stages, and two efficiencies:
//   E_weak_time = T(1) / T(n)
//   E_weak_work = the same, corrected for the extra work per thread

#include <complex.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef double complex cplx;

// Reverse the low `bits` bits of i, in a constant number of steps: swap
// neighbouring bits, then pairs, then nibbles, bytes, ... and shift down.
static unsigned long rev(unsigned long i, int bits) {
    i = ((i >> 1)  & 0x5555555555555555UL) | ((i & 0x5555555555555555UL) << 1);
    i = ((i >> 2)  & 0x3333333333333333UL) | ((i & 0x3333333333333333UL) << 2);
    i = ((i >> 4)  & 0x0F0F0F0F0F0F0F0FUL) | ((i & 0x0F0F0F0F0F0F0F0FUL) << 4);
    i = ((i >> 8)  & 0x00FF00FF00FF00FFUL) | ((i & 0x00FF00FF00FF00FFUL) << 8);
    i = ((i >> 16) & 0x0000FFFF0000FFFFUL) | ((i & 0x0000FFFF0000FFFFUL) << 16);
    i = (i >> 32) | (i << 32);
    return i >> (64 - bits);
}

static double bitrev_seconds;       // time of the last bit reversal

// Step 1: put x in bit-reversed order. Theta(N) moves, and each swap is
// done by exactly one iteration (the one with i < j), so it is safe to
// run in parallel.
static void bit_reverse(cplx *x, long n, int bits, int parallel) {
    #pragma omp parallel for if(parallel)
    for (long i = 0; i < n; i++) {
        long j = (long)rev((unsigned long)i, bits);
        if (i < j) { cplx t = x[i]; x[i] = x[j]; x[j] = t; }
    }
}

// Step 2: log2(N) stages. Stage `len` combines blocks of len/2 into blocks
// of len. Every stage does N/2 butterflies and touches the whole array.
// The twiddle factors of the stage with half = len/2 are w[half .. len-1],
// stored together so that the inner loop reads them in order.
static void fft(cplx *x, const cplx *w, long n, int bits, int par_bitrev) {
    double t0 = omp_get_wtime();
    bit_reverse(x, n, bits, par_bitrev);
    bitrev_seconds = omp_get_wtime() - t0;
    int threads = omp_get_max_threads();
    for (long len = 2; len <= n; len <<= 1) {
        long half = len / 2;
        if (n / len >= threads) {
            // early stages: many small blocks. Give each thread whole blocks.
            #pragma omp parallel for
            for (long i = 0; i < n; i += len)
                for (long j = 0; j < half; j++) {
                    cplx u = x[i + j], v = w[half + j] * x[i + j + half];
                    x[i + j] = u + v;  x[i + j + half] = u - v;
                }
        } else {
            // late stages: a few large blocks. Split the inside of each.
            for (long i = 0; i < n; i += len) {
                #pragma omp parallel for
                for (long j = 0; j < half; j++) {
                    cplx u = x[i + j], v = w[half + j] * x[i + j + half];
                    x[i + j] = u + v;  x[i + j + half] = u - v;
                }
            }
        }
    }
}

int main(int argc, char **argv) {
    int lg0 = argc > 1 ? atoi(argv[1]) : 20;
    int par_bitrev = !(argc > 2 && !strcmp(argv[2], "serial"));
    int max = getenv("MAX_THREADS") ? atoi(getenv("MAX_THREADS")) : 4;  // default: the M5's performance cores
    int reps = 7;
    double t1 = 0, work1 = 0;

    printf("threads,log2N,ms,bitrev_ms,stages_ms,butterflies,stage_ns_per_butterfly,E_weak_time,E_weak_work,parseval_err\n");
    for (int c = 0; (1 << c) <= max; c++) {
        int p = 1 << c, bits = lg0 + c;             // N = p * N0
        long n = 1L << bits;
        omp_set_num_threads(p);
        cplx *x = malloc(n * sizeof *x), *w = malloc(n * sizeof *w);
        for (long half = 1; half < n; half <<= 1) {
            #pragma omp parallel for
            for (long j = 0; j < half; j++) w[half + j] = cexp(-M_PI * I * j / half);
        }

        double best = 1e30, best_rev = 0, err = 0;
        for (int r = 0; r < reps + 1; r++) {        // run 0 is the warm-up
            #pragma omp parallel for
            for (long k = 0; k < n; k++) x[k] = sin(0.001 * k) + 0.5 * I * cos(0.003 * k);
            double in = 0, out = 0;
            for (long k = 0; k < n; k++) in += creal(x[k] * conj(x[k]));
            double t = omp_get_wtime();
            fft(x, w, n, bits, par_bitrev);
            t = omp_get_wtime() - t;
            for (long k = 0; k < n; k++) out += creal(x[k] * conj(x[k]));
            err = fabs(out / (n * in) - 1.0);       // Parseval: sum|X|^2 = N sum|x|^2
            if (r > 0 && t < best) { best = t; best_rev = bitrev_seconds; }
        }
        double work = 0.5 * n * bits;               // butterflies
        if (c == 0) { t1 = best; work1 = work; }
        printf("%d,%d,%.2f,%.2f,%.2f,%.0f,%.3f,%.3f,%.3f,%.1e\n", p, bits, best * 1e3,
               best_rev * 1e3, (best - best_rev) * 1e3, work,
               (best - best_rev) * 1e9 / work, t1 / best, (t1 / work1) / (best / (work / p)), err);
        free(x); free(w);
    }
    return 0;
}
