// blur.c -- a 3x3 box blur of a large image, one band of rows per thread.
//
// Each output pixel is the average of the 9 input pixels around it. Every
// pixel is independent: nothing here is serial. The image (128 MB in, 128 MB
// out) is far larger than the caches, so every pass reads and writes DRAM.
#include "harness.h"

#define W 8192
#define H 4096                  // 8192 x 4096 floats = 128 MB
#define PASSES 4

static float *in, *out;

static double run(int threads) {
    for (int p = 0; p < PASSES; p++) {
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (long y = 1; y < H - 1; y++)
            for (long x = 1; x < W - 1; x++) {
                float s = 0;
                for (int dy = -1; dy <= 1; dy++)
                    for (int dx = -1; dx <= 1; dx++) s += in[(y + dy) * W + x + dx];
                out[y * W + x] = s * (1.0f / 9);
            }
    }
    return out[(H / 2) * W + W / 2];
}

int main(void) {
    in = malloc(sizeof(float) * W * H);
    out = malloc(sizeof(float) * W * H);
    for (long i = 0; i < (long)W * H; i++) { in[i] = i % 251; out[i] = 0; }
    measure(run, omp_get_num_procs());          // every core, fast and slow
}
