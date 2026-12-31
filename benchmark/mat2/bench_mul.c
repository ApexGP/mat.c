// GEMM shape benchmark. Measures the kernel paths of libmat for a square
// problem: row-major, transposed layouts, and the fused epilogue.
//
// Usage: bin/benchmark/mat2/bench_mul [n] [iters]
#include "mul.h"
#include "rng.h"
#include "timer.h"
#include "utils.h"
#include <stdio.h>
#include <stdlib.h>

static float rng_init2(uint32_t row, uint32_t col, void *ctx) {
  (void)row;
  (void)col;
  return rng_f((Rng *)ctx);
}

int main(int argc, char **argv) {
  uint32_t n = argc > 1 ? (uint32_t)strtoul(argv[1], NULL, 10) : 1024;
  int iters = argc > 2 ? atoi(argv[2]) : 5;
  size_t elems = (size_t)n * n;

  float *a = malloc(elems * sizeof(float));
  float *b = malloc(elems * sizeof(float));
  float *bt_store = malloc(elems * sizeof(float));
  float *at_store = malloc(elems * sizeof(float));
  float *c = malloc(elems * sizeof(float));
  float *d = malloc(elems * sizeof(float));
  float *bias = malloc((size_t)n * sizeof(float));
  if (!a || !b || !bt_store || !at_store || !c || !d || !bias)
    return 1;

  Rng rng = {0};
  Mat2 A = {n, n, n, 1, a};
  Mat2 B = {n, n, n, 1, b};
  Mat2 BtStore = {n, n, n, 1, bt_store};
  Mat2 AtStore = {n, n, n, 1, at_store};
  Mat2 C = {n, n, n, 1, c};
  Mat2 D = {n, n, n, 1, d};
  Mat2 Bias = {1, n, n, 1, bias};
  initMat2(&A, rng_init2, &rng);
  initMat2(&B, rng_init2, &rng);
  initMat2(&BtStore, rng_init2, &rng);
  initMat2(&AtStore, rng_init2, &rng);
  initMat2(&D, rng_init2, &rng);
  initMat2(&Bias, rng_init2, &rng);
  Mat2 BT = transposeMat2(&BtStore);
  Mat2 AT = transposeMat2(&AtStore);

  double flop = 2.0 * n * n * n;

#define RUN(name, expr)                                                        \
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
    printf("%-22s %9.3f ms %7.2f GFLOP/s\n", name, best, flop / best / 1e6);   \
  } while (0)

  printf("libmat GEMM n=%u iters=%d\n", n, iters);
  RUN("A * B", mulMat2(&C, &A, &B));
  RUN("A * B^T", mulMat2(&C, &A, &BT));
  RUN("A^T * B", mulMat2(&C, &AT, &B));
  RUN("A^T * B^T", mulMat2(&C, &AT, &BT));
  RUN("gemm fused beta=1", gemmMat2(&C, &A, &B, 1.0f, &D, 1.0f));
  RUN("gemm bias [1,N]", gemmMat2(&C, &A, &B, 1.0f, &Bias, 1.0f));

#undef RUN

  free(a);
  free(b);
  free(bt_store);
  free(at_store);
  free(c);
  free(d);
  free(bias);
  return 0;
}
