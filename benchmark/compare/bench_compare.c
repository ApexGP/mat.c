// Cross-library GEMM / GEMV comparison benchmark for libmat.
//
// Compares libmat against an optional BLAS reference backend across square
// GEMM, tiny / neural-network shapes, Row-GEMV (M=1), Col-GEMV (N=1), and
// skinny GEMM (small M), reporting median/best latency, GFLOP/s, effective
// bandwidth (GB/s for GEMV / skinny shapes), and elementwise max error.
//
// Zero third-party dependencies are linked into libmat.a. Reference backends
// are enabled strictly at compile time via preprocessor macros:
//
//   1) Standalone (default `make bench`, libmat only):
//        cc -std=c11 -O3 -Wall -Wextra -Wpedantic -pthread \
//           -Imat/include -Ivendor/rng -Ivendor/timer \
//           benchmark/compare/bench_compare.c vendor/rng/rng.c lib/libmat.a \
//           -lm -o /tmp/bench_compare
//
//   2) Apple Accelerate (macOS, includes Apple AMX matrix coprocessor):
//        cc -std=c11 -O3 -Wall -Wextra -Wpedantic -pthread \
//           -Imat/include -Ivendor/rng -Ivendor/timer \
//           -DMAT_COMPARE_ACCELERATE -DACCELERATE_NEW_LAPACK \
//           benchmark/compare/bench_compare.c vendor/rng/rng.c lib/libmat.a \
//           -framework Accelerate -lm -o /tmp/bench_compare
//
//   3) OpenBLAS (Homebrew macOS / Linux):
//        cc -std=c11 -O3 -Wall -Wextra -Wpedantic -pthread \
//           -Imat/include -Ivendor/rng -Ivendor/timer \
//           -DMAT_COMPARE_OPENBLAS -I/opt/homebrew/opt/openblas/include \
//           benchmark/compare/bench_compare.c vendor/rng/rng.c lib/libmat.a \
//           -L/opt/homebrew/opt/openblas/lib -lopenblas -lm \
//           -o /tmp/bench_compare
//
// Usage:
//   bench_compare [--threads <n|auto|all>] [--rounds <n>] [--min-ms <ms>]
//                 [--only <all|square|tiny|row_gemv|col_gemv|skinny>]

#include "mul.h"
#include "rng.h"
#include "timer.h"
#include "utils.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(MAT_COMPARE_ACCELERATE) && defined(MAT_COMPARE_OPENBLAS)
#error "Define at most one of MAT_COMPARE_ACCELERATE or MAT_COMPARE_OPENBLAS"
#endif

#if defined(MAT_COMPARE_ACCELERATE)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#define HAVE_REF_BACKEND 1
#elif defined(MAT_COMPARE_OPENBLAS)
#include <cblas.h>
#define HAVE_REF_BACKEND 1
#else
#define HAVE_REF_BACKEND 0
#endif

#define MAX_ROUNDS 64
#define MAX_BATCH 1000000u

typedef enum {
  OP_GEMM_NN = 0, // A[M,K] * B[K,N] -> C[M,N]
  OP_GEMM_NT,     // A[M,K] * B^T[K,N] (B_store is N x K) -> C[M,N]
  OP_ROW_GEMV_NN, // x[1,K] * W[K,N] -> y[1,N]
  OP_ROW_GEMV_NT, // x[1,K] * W^T[K,N] (W_store is N x K) -> y[1,N]
  OP_COL_GEMV_NN  // A[M,K] * x[K,1] -> y[M,1]
} BenchOp;

typedef enum {
  SUITE_ALL = 0,
  SUITE_SQUARE,
  SUITE_TINY,
  SUITE_ROW_GEMV,
  SUITE_COL_GEMV,
  SUITE_SKINNY
} BenchSuite;

typedef enum {
  THREADS_BOTH = 0, // run 1T and auto (default multithreaded)
  THREADS_SINGLE,   // run explicit --threads <n> (or 0 for auto)
} ThreadMode;

typedef struct {
  ThreadMode thread_mode;
  uint32_t explicit_threads;
  int rounds;
  int rounds_explicit;
  double min_round_ms;
  BenchSuite suite;
} BenchConfig;

typedef struct {
  const char *label;
  BenchOp op;
  uint32_t M;
  uint32_t N;
  uint32_t K;
} BenchCase;

typedef struct {
  BenchOp op;
  uint32_t M;
  uint32_t N;
  uint32_t K;
  Mat2 A;
  Mat2 B;
  Mat2 C_mat;
  const float *a_buf;
  const float *b_buf;
  float *c_ref;
} KernelCtx;

typedef struct {
  double median_ms;
  double best_ms;
  uint32_t batch;
} TimingResult;

typedef void (*BenchFn)(KernelCtx *ctx);

static volatile float g_sink = 0.0f;

static float *alloc_aligned_f32(size_t count) {
  size_t elems = count > 0 ? count : 1u;
  size_t bytes = elems * sizeof(float);
  size_t total = bytes + 64u + sizeof(void *);
  void *raw = malloc(total);
  if (!raw) {
    return NULL;
  }
  uintptr_t addr = (uintptr_t)raw + sizeof(void *);
  uintptr_t aligned = (addr + 63u) & ~(uintptr_t)63u;
  void **slot = (void **)(aligned - sizeof(void *));
  *slot = raw;
  return (float *)aligned;
}

static void free_aligned_f32(float *ptr) {
  if (!ptr) {
    return;
  }
  void **slot = (void **)((uintptr_t)ptr - sizeof(void *));
  free(*slot);
}

static void fill_uniform_sym(float *buf, size_t count, Rng *rng) {
  for (size_t i = 0; i < count; ++i) {
    buf[i] = rng_f(rng) * 2.0f - 1.0f;
  }
}

static int cmp_double(const void *lhs, const void *rhs) {
  double a = *(const double *)lhs;
  double b = *(const double *)rhs;
  return (a > b) - (a < b);
}

static void format_time(double ms, char *buf, size_t cap) {
  if (ms < 0.001) {
    snprintf(buf, cap, "%.1f ns", ms * 1e6);
  } else if (ms < 1.0) {
    snprintf(buf, cap, "%.2f us", ms * 1e3);
  } else {
    snprintf(buf, cap, "%.3f ms", ms);
  }
}

static const char *op_short_name(BenchOp op) {
  switch (op) {
  case OP_GEMM_NN:
    return "A*B";
  case OP_GEMM_NT:
    return "A*B^T";
  case OP_ROW_GEMV_NN:
    return "x*W";
  case OP_ROW_GEMV_NT:
    return "x*W^T";
  case OP_COL_GEMV_NN:
    return "A*x";
  }
  return "?";
}

static void run_mat_kernel(KernelCtx *ctx) {
  mulMat2(&ctx->C_mat, &ctx->A, &ctx->B);
}

#if HAVE_REF_BACKEND
static const char *ref_backend_short_name(void) {
#if defined(MAT_COMPARE_ACCELERATE)
  return "accel";
#elif defined(MAT_COMPARE_OPENBLAS)
  return "openblas";
#endif
}

static void ref_set_threads(uint32_t threads) {
#if defined(MAT_COMPARE_OPENBLAS)
  openblas_set_num_threads((int)threads);
#else
  (void)threads;
#endif
}

static void run_ref_kernel(KernelCtx *ctx) {
  const int M = (int)ctx->M;
  const int N = (int)ctx->N;
  const int K = (int)ctx->K;
  switch (ctx->op) {
  case OP_GEMM_NN:
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.0f,
                ctx->a_buf, K, ctx->b_buf, N, 0.0f, ctx->c_ref, N);
    break;
  case OP_GEMM_NT:
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f,
                ctx->a_buf, K, ctx->b_buf, K, 0.0f, ctx->c_ref, N);
    break;
  case OP_ROW_GEMV_NN:
    // y[N] = W[K,N]^T * x[K]
    cblas_sgemv(CblasRowMajor, CblasTrans, K, N, 1.0f, ctx->b_buf, N,
                ctx->a_buf, 1, 0.0f, ctx->c_ref, 1);
    break;
  case OP_ROW_GEMV_NT:
    // y[N] = W_store[N,K] * x[K]
    cblas_sgemv(CblasRowMajor, CblasNoTrans, N, K, 1.0f, ctx->b_buf, K,
                ctx->a_buf, 1, 0.0f, ctx->c_ref, 1);
    break;
  case OP_COL_GEMV_NN:
    // y[M] = A[M,K] * x[K]
    cblas_sgemv(CblasRowMajor, CblasNoTrans, M, K, 1.0f, ctx->a_buf, K,
                ctx->b_buf, 1, 0.0f, ctx->c_ref, 1);
    break;
  }
}
#endif

static TimingResult measure_kernel(BenchFn fn, KernelCtx *ctx,
                                   const float *out_buf,
                                   const BenchConfig *cfg) {
  double samples[MAX_ROUNDS];
  uint32_t batch = 1u;

  // 1) Explicit warmup call.
  fn(ctx);
  g_sink = out_buf[0];

  // 2) Adaptive inner batching so every timed round exceeds cfg->min_round_ms.
  double t0 = timer_now_ms();
  fn(ctx);
  double probe_ms = timer_now_ms() - t0;
  g_sink = out_buf[0];

  while (probe_ms < cfg->min_round_ms && batch < MAX_BATCH) {
    uint32_t next_batch = batch;
    if (probe_ms < 1e-4) {
      next_batch = batch * 16u;
    } else {
      double scale = (cfg->min_round_ms * 1.25) / probe_ms;
      if (scale < 2.0) {
        scale = 2.0;
      } else if (scale > 16.0) {
        scale = 16.0;
      }
      double scaled = ceil((double)batch * scale);
      next_batch = scaled >= (double)MAX_BATCH ? MAX_BATCH : (uint32_t)scaled;
    }
    if (next_batch > MAX_BATCH) {
      next_batch = MAX_BATCH;
    }
    if (next_batch == batch) {
      break;
    }
    batch = next_batch;
    double c0 = timer_now_ms();
    for (uint32_t i = 0; i < batch; ++i) {
      fn(ctx);
    }
    probe_ms = timer_now_ms() - c0;
    g_sink = out_buf[0];
  }

  int rounds = cfg->rounds;
  if (!cfg->rounds_explicit && batch == 1u && probe_ms >= 200.0 && rounds > 5) {
    rounds = 5;
  }

  // 3) Collect timed rounds.
  for (int r = 0; r < rounds; ++r) {
    double r0 = timer_now_ms();
    for (uint32_t i = 0; i < batch; ++i) {
      fn(ctx);
    }
    double dt = timer_now_ms() - r0;
    g_sink = out_buf[0];
    samples[r] = dt / (double)batch;
  }

  qsort(samples, (size_t)rounds, sizeof(double), cmp_double);

  TimingResult res;
  res.best_ms = samples[0];
  if (rounds % 2 == 1) {
    res.median_ms = samples[rounds / 2];
  } else {
    res.median_ms = 0.5 * (samples[rounds / 2 - 1] + samples[rounds / 2]);
  }
  res.batch = batch;
  return res;
}

static void print_table_header(const char *title, int show_bw) {
  printf("\n=== %s ===\n", title);
#if HAVE_REF_BACKEND
  const char *rname = ref_backend_short_name();
  if (show_bw) {
    printf("%-18s %-5s %14s | %10s %10s %7s %7s %7s | "
           "%10s %10s %7s %7s %7s | %7s %8s\n",
           "Case", "Op", "M x N x K", "mat med", "mat best", "matGFm", "matGFb",
           "matGB/s", "ref med", "ref best", "refGFm", "refGFb", "refGB/s",
           "mat/ref", "max_err");
    printf("(%s: ref=%s; GFm/GFb=median/best GFLOP/s; GB/s=median effective "
           "bandwidth)\n",
           title, rname);
  } else {
    printf("%-18s %-5s %14s | %10s %10s %7s %7s | "
           "%10s %10s %7s %7s | %7s %8s\n",
           "Case", "Op", "M x N x K", "mat med", "mat best", "matGFm", "matGFb",
           "ref med", "ref best", "refGFm", "refGFb", "mat/ref", "max_err");
    printf("(%s: ref=%s; GFm/GFb=median/best GFLOP/s)\n", title, rname);
  }
#else
  if (show_bw) {
    printf("%-18s %-5s %14s | %10s %10s %7s %7s %7s | %6s\n", "Case", "Op",
           "M x N x K", "mat med", "mat best", "matGFm", "matGFb", "matGB/s",
           "batch");
  } else {
    printf("%-18s %-5s %14s | %10s %10s %7s %7s | %6s\n", "Case", "Op",
           "M x N x K", "mat med", "mat best", "matGFm", "matGFb", "batch");
  }
#endif
}

static int run_case(const BenchCase *bc, int show_bw, const BenchConfig *cfg,
                    Rng *rng) {
  const uint32_t M = bc->M;
  const uint32_t N = bc->N;
  const uint32_t K = bc->K;
  const int b_trans = (bc->op == OP_GEMM_NT || bc->op == OP_ROW_GEMV_NT);

  size_t a_elems = (size_t)M * (size_t)K;
  size_t b_elems = (size_t)K * (size_t)N;
  size_t c_elems = (size_t)M * (size_t)N;

  float *a_buf = alloc_aligned_f32(a_elems);
  float *b_buf = alloc_aligned_f32(b_elems);
  float *c_mat = alloc_aligned_f32(c_elems);
  float *c_ref = NULL;
#if HAVE_REF_BACKEND
  c_ref = alloc_aligned_f32(c_elems);
#endif

  if (!a_buf || !b_buf || !c_mat
#if HAVE_REF_BACKEND
      || !c_ref
#endif
  ) {
    fprintf(stderr, "OOM allocating case %s (%ux%ux%u)\n", bc->label, M, N, K);
    free_aligned_f32(a_buf);
    free_aligned_f32(b_buf);
    free_aligned_f32(c_mat);
    free_aligned_f32(c_ref);
    return 1;
  }

  fill_uniform_sym(a_buf, a_elems, rng);
  fill_uniform_sym(b_buf, b_elems, rng);
  memset(c_mat, 0, c_elems * sizeof(float));
#if HAVE_REF_BACKEND
  memset(c_ref, 0, c_elems * sizeof(float));
#endif

  Mat2 A = {M, K, K, 1, a_buf};
  Mat2 B_store =
      b_trans ? (Mat2){N, K, K, 1, b_buf} : (Mat2){K, N, N, 1, b_buf};
  Mat2 B = b_trans ? transposeMat2(&B_store) : B_store;
  Mat2 C = {M, N, N, 1, c_mat};

  KernelCtx ctx;
  ctx.op = bc->op;
  ctx.M = M;
  ctx.N = N;
  ctx.K = K;
  ctx.A = A;
  ctx.B = B;
  ctx.C_mat = C;
  ctx.a_buf = a_buf;
  ctx.b_buf = b_buf;
  ctx.c_ref = c_ref;

  // Correctness verification prior to timing.
  int status = 0;
#if HAVE_REF_BACKEND
  run_mat_kernel(&ctx);
  run_ref_kernel(&ctx);
  float max_abs = 0.0f;
  for (size_t i = 0; i < c_elems; ++i) {
    float diff = fabsf(c_mat[i] - c_ref[i]);
    // An unordered comparison would otherwise silently skip NaN.
    if (!isfinite(diff)) {
      max_abs = diff;
      break;
    }
    if (diff > max_abs) {
      max_abs = diff;
    }
  }
  float tol = 1e-3f * (float)sqrt((double)K) + 1e-4f;
  if (!(max_abs <= tol)) {
    fprintf(stderr,
            "FAIL correctness on %s (%s %ux%ux%u): max_abs=%.3e, tol=%.3e\n",
            bc->label, op_short_name(bc->op), M, N, K, (double)max_abs,
            (double)tol);
    status = 1;
  }
#endif

  TimingResult mat_res = measure_kernel(run_mat_kernel, &ctx, c_mat, cfg);
#if HAVE_REF_BACKEND
  TimingResult ref_res = measure_kernel(run_ref_kernel, &ctx, c_ref, cfg);
#endif

  double flops = 2.0 * (double)M * (double)N * (double)K;
  double bytes =
      ((double)M * (double)K + (double)K * (double)N + (double)M * (double)N) *
      (double)sizeof(float);

  double mat_gfm = flops / (mat_res.median_ms * 1e6);
  double mat_gfb = flops / (mat_res.best_ms * 1e6);
  double mat_bw = bytes / (mat_res.median_ms * 1e6);

  char shape_buf[24];
  char mat_med_s[20];
  char mat_best_s[20];
  snprintf(shape_buf, sizeof(shape_buf), "%ux%ux%u", M, N, K);
  format_time(mat_res.median_ms, mat_med_s, sizeof(mat_med_s));
  format_time(mat_res.best_ms, mat_best_s, sizeof(mat_best_s));

#if HAVE_REF_BACKEND
  double ref_gfm = flops / (ref_res.median_ms * 1e6);
  double ref_gfb = flops / (ref_res.best_ms * 1e6);
  double ref_bw = bytes / (ref_res.median_ms * 1e6);
  double ratio = ref_res.median_ms / mat_res.median_ms;

  char ref_med_s[20];
  char ref_best_s[20];
  format_time(ref_res.median_ms, ref_med_s, sizeof(ref_med_s));
  format_time(ref_res.best_ms, ref_best_s, sizeof(ref_best_s));

  if (show_bw) {
    printf("%-18s %-5s %14s | %10s %10s %7.2f %7.2f %7.2f | "
           "%10s %10s %7.2f %7.2f %7.2f | %6.2fx %8.1e\n",
           bc->label, op_short_name(bc->op), shape_buf, mat_med_s, mat_best_s,
           mat_gfm, mat_gfb, mat_bw, ref_med_s, ref_best_s, ref_gfm, ref_gfb,
           ref_bw, ratio, (double)max_abs);
  } else {
    printf("%-18s %-5s %14s | %10s %10s %7.2f %7.2f | "
           "%10s %10s %7.2f %7.2f | %6.2fx %8.1e\n",
           bc->label, op_short_name(bc->op), shape_buf, mat_med_s, mat_best_s,
           mat_gfm, mat_gfb, ref_med_s, ref_best_s, ref_gfm, ref_gfb, ratio,
           (double)max_abs);
  }
#else
  if (show_bw) {
    printf("%-18s %-5s %14s | %10s %10s %7.2f %7.2f %7.2f | %6u\n", bc->label,
           op_short_name(bc->op), shape_buf, mat_med_s, mat_best_s, mat_gfm,
           mat_gfb, mat_bw, mat_res.batch);
  } else {
    printf("%-18s %-5s %14s | %10s %10s %7.2f %7.2f | %6u\n", bc->label,
           op_short_name(bc->op), shape_buf, mat_med_s, mat_best_s, mat_gfm,
           mat_gfb, mat_res.batch);
  }
#endif
  fflush(stdout);

  free_aligned_f32(a_buf);
  free_aligned_f32(b_buf);
  free_aligned_f32(c_mat);
  free_aligned_f32(c_ref);
  return status;
}

static int run_suites_for_threads(uint32_t requested_threads,
                                  const char *mode_label,
                                  const BenchConfig *cfg) {
  mat2SetNumThreads(requested_threads);
  uint32_t actual_threads = mat2GetNumThreads();
#if HAVE_REF_BACKEND
  ref_set_threads(actual_threads);
#endif

  printf("\n==================================================================="
         "=============\n");
  printf("Thread Mode: %s (libmat threads=%u)\n", mode_label, actual_threads);
  printf("====================================================================="
         "===========\n");

  Rng rng;
  rng_seed(&rng, 0xC0FFEE123456789ULL);
  int failures = 0;

  // 1) Square GEMM (M=N=K), both A*B and A*B^T.
  if (cfg->suite == SUITE_ALL || cfg->suite == SUITE_SQUARE) {
    static const uint32_t sq_sizes[] = {4,  8,   16,  24,  32,   48,
                                        64, 128, 256, 512, 1024, 2048};
    size_t count = sizeof(sq_sizes) / sizeof(sq_sizes[0]);
    print_table_header("Square GEMM (M=N=K)", 0);
    for (size_t i = 0; i < count; ++i) {
      uint32_t n = sq_sizes[i];
      char label[24];
      snprintf(label, sizeof(label), "sq_%u", n);
      BenchCase nn = {label, OP_GEMM_NN, n, n, n};
      BenchCase nt = {label, OP_GEMM_NT, n, n, n};
      failures += run_case(&nn, 0, cfg, &rng);
      failures += run_case(&nt, 0, cfg, &rng);
    }
  }

  // 2) Tiny / teaching neural-network shapes.
  if (cfg->suite == SUITE_ALL || cfg->suite == SUITE_TINY) {
    static const BenchCase tiny_cases[] = {
        {"xor_l1_4x2x3", OP_GEMM_NN, 4, 2, 3},
        {"xor_l1_4x3x2", OP_GEMM_NN, 4, 3, 2},
        {"xor_l2_4x1x3", OP_GEMM_NN, 4, 1, 3},
        {"tiny_16x16x16", OP_GEMM_NN, 16, 16, 16},
        {"tiny_32x16x32", OP_GEMM_NN, 32, 16, 32},
        {"tiny_32x16x32", OP_GEMM_NT, 32, 16, 32},
    };
    size_t count = sizeof(tiny_cases) / sizeof(tiny_cases[0]);
    print_table_header("Tiny / Teaching NN Shapes", 0);
    for (size_t i = 0; i < count; ++i) {
      failures += run_case(&tiny_cases[i], 0, cfg, &rng);
    }
  }

  // 3) Row-GEMV (M=1): x[1,K] @ W[K,N] and x[1,K] @ W^T[K,N].
  if (cfg->suite == SUITE_ALL || cfg->suite == SUITE_ROW_GEMV) {
    static const uint32_t gemv_sizes[] = {32, 64, 128, 256, 512, 1024, 4096};
    size_t count = sizeof(gemv_sizes) / sizeof(gemv_sizes[0]);
    print_table_header("Row-GEMV (M=1)", 1);
    for (size_t i = 0; i < count; ++i) {
      uint32_t s = gemv_sizes[i];
      char label[24];
      snprintf(label, sizeof(label), "row_gemv_%u", s);
      BenchCase nn = {label, OP_ROW_GEMV_NN, 1, s, s};
      BenchCase nt = {label, OP_ROW_GEMV_NT, 1, s, s};
      failures += run_case(&nn, 1, cfg, &rng);
      failures += run_case(&nt, 1, cfg, &rng);
    }
  }

  // 4) Col-GEMV (N=1): A[M,K] @ x[K,1].
  if (cfg->suite == SUITE_ALL || cfg->suite == SUITE_COL_GEMV) {
    static const uint32_t gemv_sizes[] = {32, 64, 128, 256, 512, 1024, 4096};
    size_t count = sizeof(gemv_sizes) / sizeof(gemv_sizes[0]);
    print_table_header("Col-GEMV (N=1)", 1);
    for (size_t i = 0; i < count; ++i) {
      uint32_t s = gemv_sizes[i];
      char label[24];
      snprintf(label, sizeof(label), "col_gemv_%u", s);
      BenchCase nn = {label, OP_COL_GEMV_NN, s, 1, s};
      failures += run_case(&nn, 1, cfg, &rng);
    }
  }

  // 5) Skinny GEMM (small M, large K=N=1024).
  if (cfg->suite == SUITE_ALL || cfg->suite == SUITE_SKINNY) {
    static const uint32_t skinny_m[] = {2, 4, 8, 16};
    size_t count = sizeof(skinny_m) / sizeof(skinny_m[0]);
    print_table_header("Skinny GEMM (M x 1024 @ 1024 x 1024)", 1);
    for (size_t i = 0; i < count; ++i) {
      uint32_t m = skinny_m[i];
      char label[24];
      snprintf(label, sizeof(label), "skinny_m%u", m);
      BenchCase nn = {label, OP_GEMM_NN, m, 1024, 1024};
      BenchCase nt = {label, OP_GEMM_NT, m, 1024, 1024};
      failures += run_case(&nn, 1, cfg, &rng);
      failures += run_case(&nt, 1, cfg, &rng);
    }
  }

  return failures;
}

static void print_usage(const char *prog) {
  printf(
      "Usage: %s [options]\n"
      "  --threads <n|auto|all>   Thread mode (default: all = 1T + auto)\n"
      "  --rounds <n>             Timed rounds per case (1..%d, default 7)\n"
      "  --min-ms <ms>            Min duration per round in ms (default 2.0)\n"
      "  --only <suite>           all|square|tiny|row_gemv|col_gemv|skinny\n"
      "  -h, --help               Show this help\n",
      prog, MAX_ROUNDS);
}

static int parse_args(int argc, char **argv, BenchConfig *cfg) {
  cfg->thread_mode = THREADS_BOTH;
  cfg->explicit_threads = 0u;
  cfg->rounds = 7;
  cfg->rounds_explicit = 0;
  cfg->min_round_ms = 2.0;
  cfg->suite = SUITE_ALL;

  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
      print_usage(argv[0]);
      return 1;
    } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
      const char *val = argv[++i];
      if (strcmp(val, "all") == 0) {
        cfg->thread_mode = THREADS_BOTH;
      } else if (strcmp(val, "auto") == 0) {
        cfg->thread_mode = THREADS_SINGLE;
        cfg->explicit_threads = 0u;
      } else {
        long t = strtol(val, NULL, 10);
        if (t < 0 || t > 1024) {
          fprintf(stderr, "Invalid --threads value: %s\n", val);
          return -1;
        }
        cfg->thread_mode = THREADS_SINGLE;
        cfg->explicit_threads = (uint32_t)t;
      }
    } else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) {
      int r = atoi(argv[++i]);
      if (r < 1 || r > MAX_ROUNDS) {
        fprintf(stderr, "Invalid --rounds value (must be 1..%d)\n", MAX_ROUNDS);
        return -1;
      }
      cfg->rounds = r;
      cfg->rounds_explicit = 1;
    } else if (strcmp(argv[i], "--min-ms") == 0 && i + 1 < argc) {
      double ms = atof(argv[++i]);
      if (!(ms > 0.0)) {
        fprintf(stderr, "Invalid --min-ms value\n");
        return -1;
      }
      cfg->min_round_ms = ms;
    } else if (strcmp(argv[i], "--only") == 0 && i + 1 < argc) {
      const char *s = argv[++i];
      if (strcmp(s, "all") == 0) {
        cfg->suite = SUITE_ALL;
      } else if (strcmp(s, "square") == 0) {
        cfg->suite = SUITE_SQUARE;
      } else if (strcmp(s, "tiny") == 0) {
        cfg->suite = SUITE_TINY;
      } else if (strcmp(s, "row_gemv") == 0) {
        cfg->suite = SUITE_ROW_GEMV;
      } else if (strcmp(s, "col_gemv") == 0) {
        cfg->suite = SUITE_COL_GEMV;
      } else if (strcmp(s, "skinny") == 0) {
        cfg->suite = SUITE_SKINNY;
      } else {
        fprintf(stderr, "Invalid --only suite: %s\n", s);
        return -1;
      }
    } else {
      fprintf(stderr, "Unknown argument: %s\n", argv[i]);
      print_usage(argv[0]);
      return -1;
    }
  }
  return 0;
}

static void cpu_boost_warmup(void) {
  enum { W = 64 };
  float *a = alloc_aligned_f32((size_t)W * W);
  float *b = alloc_aligned_f32((size_t)W * W);
  float *c = alloc_aligned_f32((size_t)W * W);
  if (!a || !b || !c) {
    free_aligned_f32(a);
    free_aligned_f32(b);
    free_aligned_f32(c);
    return;
  }
  Rng rng;
  rng_seed(&rng, 0x12345678ULL);
  fill_uniform_sym(a, (size_t)W * W, &rng);
  fill_uniform_sym(b, (size_t)W * W, &rng);
  Mat2 A = {W, W, W, 1, a};
  Mat2 B = {W, W, W, 1, b};
  Mat2 C = {W, W, W, 1, c};
  mat2SetNumThreads(1u);
  double t0 = timer_now_ms();
  while (timer_now_ms() - t0 < 25.0) {
    mulMat2(&C, &A, &B);
    g_sink = c[0];
  }
  free_aligned_f32(a);
  free_aligned_f32(b);
  free_aligned_f32(c);
}

int main(int argc, char **argv) {
  BenchConfig cfg;
  int rc = parse_args(argc, argv, &cfg);
  if (rc != 0) {
    return rc > 0 ? 0 : 1;
  }

  cpu_boost_warmup();

  printf("libmat Cross-Library Comparison Benchmark\n");
  printf("Timing: 1 warmup + adaptive batching (target >= %.2f ms/round) + %d "
         "rounds (median & best)\n",
         cfg.min_round_ms, cfg.rounds);
#if defined(MAT_COMPARE_ACCELERATE)
  printf("Reference Backend: Apple Accelerate (cblas_sgemm / cblas_sgemv)\n");
  printf("Note: Apple Accelerate dispatches via GCD and Apple AMX hardware "
         "matrix coprocessor;\n"
         "      its internal concurrency is not constrained to libmat's "
         "--threads setting and\n"
         "      serves as the platform vendor/hardware ceiling reference.\n");
#elif defined(MAT_COMPARE_OPENBLAS)
  printf("Reference Backend: OpenBLAS (cblas_sgemm / cblas_sgemv; thread "
         "count matched)\n");
#else
  printf("Reference Backend: none (libmat standalone mode)\n");
  printf("Tip: compile with -DMAT_COMPARE_ACCELERATE -framework Accelerate "
         "(macOS) or\n"
         "     -DMAT_COMPARE_OPENBLAS -lopenblas to enable reference "
         "comparison.\n");
#endif

  int failures = 0;
  if (cfg.thread_mode == THREADS_SINGLE) {
    char label[32];
    if (cfg.explicit_threads == 0u) {
      snprintf(label, sizeof(label), "auto");
    } else {
      snprintf(label, sizeof(label), "%uT", cfg.explicit_threads);
    }
    failures += run_suites_for_threads(cfg.explicit_threads, label, &cfg);
  } else {
    // Query auto thread count first, then run 1T and (if auto > 1) auto.
    mat2SetNumThreads(0u);
    uint32_t auto_threads = mat2GetNumThreads();

    failures += run_suites_for_threads(1u, "1T", &cfg);
    if (auto_threads > 1u) {
      char label[32];
      snprintf(label, sizeof(label), "auto (%uT)", auto_threads);
      failures += run_suites_for_threads(0u, label, &cfg);
    }
  }

  if (failures > 0) {
    fprintf(stderr, "\nBENCHMARK COMPLETED WITH %d CORRECTNESS FAILURE(S)!\n",
            failures);
    return 1;
  }
#if HAVE_REF_BACKEND
  printf("\nAll cases verified cleanly.\n");
#else
  printf("\nTiming only. Correctness checks skipped (no reference backend).\n");
#endif
  return 0;
}
