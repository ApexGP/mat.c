// Mat3 elementwise benchmark: add, in-place add, axpy, batch=1 broadcast,
// constant fill, sequential/parallel callback initialization,
// contiguous/transposed copy, and sequential/parallel map.
//
// Usage: bin/benchmark/mat3/bench_elementwise [batch] [n] [iters]
#include "elementwise.h"
#include "rng.h"
#include "timer.h"
#include "utils.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static float rng_init3(uint32_t batch, uint32_t row, uint32_t col, void *ctx) {
  (void)batch;
  (void)row;
  (void)col;
  return rng_f((Rng *)ctx);
}

static float coord_init3(uint32_t batch, uint32_t row, uint32_t col,
                         void *ctx) {
  (void)ctx;
  return (float)((batch * 131u + row * 31u + col) & 255u) * 0x1p-8f;
}

static float sigmoid_fn(float x, void *ctx) {
  (void)ctx;
  return 1.0f / (1.0f + expf(-x));
}

static void relu_block_fn(float *dst, const float *src, uint32_t n, void *ctx) {
  (void)ctx;
  for (uint32_t i = 0; i < n; ++i)
    dst[i] = src[i] > 0.0f ? src[i] : 0.0f;
}

static void relu_bwd_block2_fn(float *dst, const float *a, const float *b,
                               uint32_t n, void *ctx) {
  (void)ctx;
  for (uint32_t i = 0; i < n; ++i)
    dst[i] = b[i] > 0.0f ? a[i] : 0.0f;
}

int main(int argc, char **argv) {
  uint32_t B = argc > 1 ? (uint32_t)strtoul(argv[1], NULL, 10) : 64;
  uint32_t n = argc > 2 ? (uint32_t)strtoul(argv[2], NULL, 10) : 512;
  int iters = argc > 3 ? atoi(argv[3]) : 5;
  size_t elems = (size_t)B * n * n;

  float *a = (float *)malloc(elems * sizeof(float));
  float *b = (float *)malloc(elems * sizeof(float));
  float *b1 = (float *)malloc((size_t)n * n * sizeof(float));
  float *b_row = (float *)malloc((size_t)n * sizeof(float));
  float *c = (float *)malloc(elems * sizeof(float));
  if (!a || !b || !b1 || !b_row || !c)
    return 1;

  Rng rng = {0};
  Mat3 A = {B, n, n, n * n, n, 1, a};
  Mat3 Bm = {B, n, n, n * n, n, 1, b};
  Mat3 B1 = {1, n, n, n * n, n, 1, b1};
  Mat3 BRow = {1, 1, n, n, n, 1, b_row};
  Mat3 C = {B, n, n, n * n, n, 1, c};
  Mat3 AT = transposeMat3(&A);
  initMat3(&A, rng_init3, &rng);
  initMat3(&Bm, rng_init3, &rng);
  initMat3(&B1, rng_init3, &rng);
  initMat3(&BRow, rng_init3, &rng);

#define RUN_EW(name, bytes_per_elem, expr)                                     \
  do {                                                                         \
    expr;                                                                      \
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

  printf("libmat Mat3 elementwise shape=[%u,%u,%u] iters=%d threads=%u\n", B, n,
         n, iters, mat2GetNumThreads());
  RUN_EW("add", 12, addMat3(&C, &A, &Bm));
  RUN_EW("add inplace", 12, addMat3InPlace(&A, &Bm));
  RUN_EW("axpy", 12, axpyMat3(&A, 1.25f, &Bm));
  RUN_EW("add bcast B[1]", 8, addMat3(&C, &A, &B1));
  RUN_EW("fill", 4, fillMat3(&C, 1.0f));
  RUN_EW("init", 4, initMat3(&C, coord_init3, NULL));
  RUN_EW("init parallel", 4, initMat3Parallel(&C, coord_init3, NULL));
  RUN_EW("copy", 8, copyMat3(&C, &A));
  RUN_EW("copy transpose", 8, copyMat3(&C, &AT));
  RUN_EW("map sigmoid", 8, mapMat3(&C, &A, sigmoid_fn, NULL));
  RUN_EW("map sigmoid par", 8, mapMat3Parallel(&C, &A, sigmoid_fn, NULL));
  RUN_EW("add bcast [1,1,N]", 8, addMat3(&C, &A, &BRow));
  RUN_EW("mapBlock relu par", 8,
         mapBlockMat3Parallel(&C, &A, relu_block_fn, NULL));
  RUN_EW("mapBlock2 relu_bwd", 12,
         mapBlock2Mat3Parallel(&C, &A, &Bm, relu_bwd_block2_fn, NULL));

#undef RUN_EW

  free(a);
  free(b);
  free(b1);
  free(b_row);
  free(c);
  return 0;
}
