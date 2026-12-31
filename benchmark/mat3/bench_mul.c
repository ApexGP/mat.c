// Mat3 batched GEMM benchmark: covers all three adaptive parallel regimes
// (multi-head attention, broadcast-weight batched linear, few-batch / large
// slice GEMM).
//
// Usage: bin/benchmark/mat3/bench_mul [iters]
#include "mul.h"
#include "rng.h"
#include "timer.h"
#include "utils.h"
#include <stdio.h>
#include <stdlib.h>

static float rng_init3(uint32_t batch, uint32_t row, uint32_t col, void *ctx) {
  (void)batch;
  (void)row;
  (void)col;
  return rng_f((Rng *)ctx);
}

static void bench_bmm_impl(const char *label, uint32_t B, uint32_t M,
                           uint32_t N, uint32_t K, int bcast_b, int use_bias,
                           int iters, Rng *rng) {
  uint32_t bb = bcast_b ? 1 : B;
  float *a = (float *)malloc((size_t)B * M * K * sizeof(float));
  float *b = (float *)malloc((size_t)bb * K * N * sizeof(float));
  float *c = (float *)malloc((size_t)B * M * N * sizeof(float));
  float *bias = use_bias ? (float *)malloc((size_t)N * sizeof(float)) : NULL;
  if (!a || !b || !c || (use_bias && !bias))
    exit(1);

  Mat3 A = {B, M, K, M * K, K, 1, a};
  Mat3 Bm = {bb, K, N, K * N, N, 1, b};
  Mat3 C = {B, M, N, M * N, N, 1, c};
  Mat3 Bias = {1, 1, N, N, N, 1, bias};
  initMat3(&A, rng_init3, rng);
  initMat3(&Bm, rng_init3, rng);
  if (use_bias)
    initMat3(&Bias, rng_init3, rng);

  // Warmup
  if (use_bias)
    gemmMat3(&C, &A, &Bm, 1.0f, &Bias, 1.0f);
  else
    mulMat3(&C, &A, &Bm);

  double best = 1e30;
  for (int r = 0; r < iters; ++r) {
    double t0 = timer_now_ms();
    if (use_bias)
      gemmMat3(&C, &A, &Bm, 1.0f, &Bias, 1.0f);
    else
      mulMat3(&C, &A, &Bm);
    double dt = timer_now_ms() - t0;
    if (dt < best)
      best = dt;
  }
  double flop = 2.0 * (double)B * M * N * K;
  printf("%-32s %8.3f ms %7.2f GFLOP/s\n", label, best, flop / best / 1e6);

  free(a);
  free(b);
  free(c);
  free(bias);
}

int main(int argc, char **argv) {
  int iters = argc > 1 ? atoi(argv[1]) : 5;
  Rng rng = {0};

  printf("libmat Mat3 GEMM iters=%d threads=%u\n", iters, mat2GetNumThreads());
  bench_bmm_impl("BMM [64, 128, 128] x [64,64]", 64, 128, 128, 64, 0, 0, iters,
                 &rng);
  bench_bmm_impl("BMM [32, 256, 256] x [32,64]", 32, 256, 256, 64, 0, 0, iters,
                 &rng);
  bench_bmm_impl("Linear [32, 64, 1024] x W[1]", 32, 64, 1024, 1024, 1, 0,
                 iters, &rng);
  bench_bmm_impl("Large [3, 1024, 1024] x [3]", 3, 1024, 1024, 1024, 0, 0,
                 iters, &rng);
  bench_bmm_impl("Linear + bias[1,1,N]", 32, 64, 1024, 1024, 1, 1, iters, &rng);
  return 0;
}
