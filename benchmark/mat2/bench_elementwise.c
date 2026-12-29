// Elementwise benchmark: add, in-place add, axpy (12 B/elem), constant fill,
// sequential/parallel callback initialization (4 B/elem), contiguous/transposed
// copy, and sequential/parallel map (8 B/elem).
//
// Usage: bin/benchmark/mat2/bench_elementwise [n] [iters]
#include "elementwise.h"
#include "rng.h"
#include "timer.h"
#include "utils.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static float rng_init2(uint32_t row, uint32_t col, void *ctx) {
  (void)row;
  (void)col;
  return rng_f((Rng *)ctx);
}

static float coord_init2(uint32_t row, uint32_t col, void *ctx) {
  (void)ctx;
  return (float)((row * 31u + col) & 255u) * 0x1p-8f;
}

static float sigmoid_fn(float x, void *ctx) {
  (void)ctx;
  return 1.0f / (1.0f + expf(-x));
}

int main(int argc, char **argv) {
  uint32_t n = argc > 1 ? (uint32_t)strtoul(argv[1], NULL, 10) : 2048;
  int iters = argc > 2 ? atoi(argv[2]) : 5;
  size_t elems = (size_t)n * n;

  float *a = malloc(elems * sizeof(float));
  float *b = malloc(elems * sizeof(float));
  float *c = malloc(elems * sizeof(float));
  if (!a || !b || !c)
    return 1;

  Rng rng = {0};
  Mat2 A = {n, n, n, 1, a};
  Mat2 B = {n, n, n, 1, b};
  Mat2 C = {n, n, n, 1, c};
  Mat2 AT = transposeMat2(&A);
  initMat2(&A, rng_init2, &rng);
  initMat2(&B, rng_init2, &rng);
  initMat2(&C, rng_init2, &rng);

#define RUN_EW(name, bytes_per_elem, expr)                                     \
  do {                                                                         \
    expr; /* warmup */                                                         \
    double best = 1e30;                                                        \
    for (int r = 0; r < iters; ++r) {                                          \
      double t0 = timer_now_ms();                                              \
      expr;                                                                    \
      double dt = timer_now_ms() - t0;                                         \
      if (dt < best)                                                           \
        best = dt;                                                             \
    }                                                                          \
    printf("%-18s %8.3f ms %7.2f GB/s\n", name, best,                          \
           (double)(bytes_per_elem) * elems / best / 1e6);                     \
  } while (0)

  printf("libmat elementwise n=%u iters=%d threads=%u\n", n, iters,
         mat2GetNumThreads());
  RUN_EW("add", 12, addMat2(&C, &A, &B));
  RUN_EW("add inplace", 12, addMat2InPlace(&A, &B));
  RUN_EW("axpy", 12, axpyMat2(&A, 1.25f, &B));
  RUN_EW("fill", 4, fillMat2(&C, 1.0f));
  RUN_EW("init", 4, initMat2(&C, coord_init2, NULL));
  RUN_EW("init parallel", 4, initMat2Parallel(&C, coord_init2, NULL));
  RUN_EW("copy", 8, copyMat2(&C, &A));
  RUN_EW("copy transpose", 8, copyMat2(&C, &AT));
  RUN_EW("map sigmoid", 8, mapMat2(&C, &A, sigmoid_fn, NULL));
  RUN_EW("map sigmoid par", 8, mapMat2Parallel(&C, &A, sigmoid_fn, NULL));

#undef RUN_EW

  free(a);
  free(b);
  free(c);
  return 0;
}
