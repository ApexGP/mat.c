#include "elementwise.h"
#include "mul.h"
#include "numeric_check.h"
#include "reduce.h"
#include "rng.h"
#include "utils.h"
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <process.h>
#include <windows.h>
typedef HANDLE test_thread_t;
#define TEST_THREAD_RET unsigned __stdcall
#define TEST_THREAD_RETURN return 0
static int test_thread_create(test_thread_t *t, unsigned(__stdcall *fn)(void *),
                              void *arg) {
  uintptr_t h = _beginthreadex(NULL, 0, fn, arg, 0, NULL);
  if (h == 0)
    return -1;
  *t = (HANDLE)h;
  return 0;
}
static void test_thread_join(test_thread_t t) {
  WaitForSingleObject(t, INFINITE);
  CloseHandle(t);
}
#else
#include <pthread.h>
typedef pthread_t test_thread_t;
#define TEST_THREAD_RET void *
#define TEST_THREAD_RETURN return NULL
static int test_thread_create(test_thread_t *t, void *(*fn)(void *),
                              void *arg) {
  return pthread_create(t, NULL, fn, arg);
}
static void test_thread_join(test_thread_t t) {
  pthread_join(t, NULL);
}
#endif

static void test_set_env(const char *name, const char *val) {
#if defined(_WIN32)
  _putenv_s(name, val ? val : "");
#else
  if (val)
    setenv(name, val, 1);
  else
    unsetenv(name);
#endif
}

static int g_failures = 0;

static void check_fail(const char *msg, float got, float exp, uint32_t i,
                       uint32_t j) {
  fprintf(stderr, "FAIL [%s] at (%u,%u): got=%.6f exp=%.6f diff=%.6e\n", msg, i,
          j, got, exp, fabsf(got - exp));
  ++g_failures;
}

static void check_fail_tol(const char *msg, float got, double ref, double tol,
                           uint32_t i, uint32_t j) {
  fprintf(stderr,
          "FAIL [%s] at (%u,%u): got=%.9g ref=%.9g diff=%.6e tol=%.6e\n", msg,
          i, j, (double)got, ref, fabs((double)got - ref), tol);
  ++g_failures;
}

static int float_bits_eq(float a, float b) {
  return memcmp(&a, &b, sizeof(float)) == 0;
}

static float get_elem(const Mat2 *m, uint32_t i, uint32_t j) {
  return m->data[(size_t)i * m->row_stride + (size_t)j * m->col_stride];
}

static float rand_sym_init(uint32_t row, uint32_t col, void *ctx) {
  (void)row;
  (void)col;
  return rng_f((Rng *)ctx) * 2.0f - 1.0f;
}

static void fill_rand(Mat2 *m, Rng *rng) {
  initMat2(m, rand_sym_init, rng);
}

typedef struct {
  uint64_t seed;
  float lo;
  float hi;
} HashInitCtx;

static float hash_coord_init(uint32_t row, uint32_t col, void *ctx) {
  const HashInitCtx *hc = (const HashInitCtx *)ctx;
  uint64_t z = ((uint64_t)row << 32) | (uint64_t)col;
  z ^= hc ? hc->seed : 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z = z ^ (z >> 31);
  float u = (float)(z >> 40) * (1.0f / 16777216.0f);
  if (!hc)
    return u * 2.0f - 1.0f;
  return hc->lo + u * (hc->hi - hc->lo);
}

static void ref_gemm(double *ref, const Mat2 *A, const Mat2 *B, float alpha,
                     const Mat2 *D, float beta, uint32_t M, uint32_t N,
                     uint32_t K) {
  for (uint32_t i = 0; i < M; ++i) {
    for (uint32_t j = 0; j < N; ++j) {
      double acc = 0.0;
      if (alpha != 0.0f) {
        for (uint32_t k = 0; k < K; ++k)
          acc += (double)get_elem(A, i, k) * (double)get_elem(B, k, j);
        acc *= (double)alpha;
      }
      if (D && beta != 0.0f)
        acc += (double)beta * (double)get_elem(D, i, j);
      ref[(size_t)i * N + j] = acc;
    }
  }
}

static void verify_gemm_case(const char *name, uint32_t M, uint32_t N,
                             uint32_t K, int transA, int transB, int transC,
                             int transD, int d_mode, float alpha, float beta,
                             Rng *rng) {
  const uint32_t pad = 7;

  uint32_t a_s_rows = transA ? K : M;
  uint32_t a_s_cols = transA ? M : K;
  uint32_t a_stride = a_s_cols + pad;
  float *a_buf =
      (float *)calloc((size_t)(a_s_rows + 1) * a_stride + 1, sizeof(float));

  uint32_t b_s_rows = transB ? N : K;
  uint32_t b_s_cols = transB ? K : N;
  uint32_t b_stride = b_s_cols + pad;
  float *b_buf =
      (float *)calloc((size_t)(b_s_rows + 1) * b_stride + 1, sizeof(float));

  uint32_t c_s_rows = transC ? N : M;
  uint32_t c_s_cols = transC ? M : N;
  uint32_t c_stride = c_s_cols + pad;
  size_t c_total = (size_t)(c_s_rows + 1) * c_stride + 1;
  float *c_buf = (float *)malloc(c_total * sizeof(float));
  const float SENTINEL = 12345.625f;
  for (size_t idx = 0; idx < c_total; ++idx)
    c_buf[idx] = SENTINEL;

  uint32_t d_s_rows = transD ? N : M;
  uint32_t d_s_cols = transD ? M : N;
  uint32_t d_stride = d_s_cols + pad;
  float *d_buf =
      (float *)calloc((size_t)(d_s_rows + 1) * d_stride + 1, sizeof(float));

  Mat2 A_base = {a_s_rows, a_s_cols, a_stride, 1, a_buf};
  Mat2 B_base = {b_s_rows, b_s_cols, b_stride, 1, b_buf};
  Mat2 C_base = {c_s_rows, c_s_cols, c_stride, 1, c_buf};
  Mat2 D_base = {d_s_rows, d_s_cols, d_stride, 1, d_buf};

  fill_rand(&A_base, rng);
  fill_rand(&B_base, rng);
  fill_rand(&D_base, rng);

  Mat2 A = transA ? transposeMat2(&A_base) : A_base;
  Mat2 B = transB ? transposeMat2(&B_base) : B_base;
  Mat2 C = transC ? transposeMat2(&C_base) : C_base;
  Mat2 D = transD ? transposeMat2(&D_base) : D_base;

  if (d_mode == 2) {
    fill_rand(&C, rng);
  } else if (beta == 0.0f) {
    fillMat2(&C, NAN);
  }

  if (alpha == 0.0f) {
    fillMat2(&A, NAN);
    fillMat2(&B, NAN);
  }

  const Mat2 *D_ptr = (d_mode == 0) ? NULL : (d_mode == 2 ? &C : &D);

  double *ref = (double *)calloc((size_t)M * N + 1, sizeof(double));
  ref_gemm(ref, &A, &B, alpha, D_ptr, beta, M, N, K);

  if (alpha == 1.0f && d_mode == 0 && beta == 0.0f)
    mulMat2(&C, &A, &B);
  else
    gemmMat2(&C, &A, &B, alpha, D_ptr, beta);

  float tol = 1e-4f * (1.0f + sqrtf((float)K) * (fabsf(alpha) + 1.0f));
  int local_err = 0;
  for (uint32_t i = 0; i < M && local_err < 3; ++i) {
    for (uint32_t j = 0; j < N && local_err < 3; ++j) {
      float got = get_elem(&C, i, j);
      float exp = (float)ref[(size_t)i * N + j];
      if (!finite_close(got, exp, tol)) {
        check_fail(name, got, exp, i, j);
        ++local_err;
      }
    }
  }

  for (uint32_t i = 0; i < c_s_rows; ++i) {
    for (uint32_t j = c_s_cols; j < c_stride; ++j) {
      if (c_buf[(size_t)i * c_stride + j] != SENTINEL) {
        check_fail("padding_corrupt", c_buf[(size_t)i * c_stride + j], SENTINEL,
                   i, j);
        break;
      }
    }
  }

  free(a_buf);
  free(b_buf);
  free(c_buf);
  free(d_buf);
  free(ref);
}

static void test_elementwise(Rng *rng) {
  uint32_t dims[][2] = {
      {0, 5}, {5, 0}, {1, 1}, {3, 17}, {19, 33}, {64, 65}, {1025, 1025},
  };
  for (size_t t = 0; t < sizeof(dims) / sizeof(dims[0]); ++t) {
    uint32_t M = dims[t][0], N = dims[t][1];
    uint32_t stride = N + 5;
    size_t sz = (size_t)(M + 1) * stride + 1;
    float *a = (float *)calloc(sz, sizeof(float));
    float *b = (float *)calloc(sz, sizeof(float));
    float *c = (float *)calloc(sz, sizeof(float));
    Mat2 A = {M, N, stride, 1, a};
    Mat2 B = {M, N, stride, 1, b};
    Mat2 C = {M, N, stride, 1, c};
    fill_rand(&A, rng);
    fill_rand(&B, rng);

    addMat2(&C, &A, &B);
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        float exp = get_elem(&A, i, j) + get_elem(&B, i, j);
        if (!finite_close(get_elem(&C, i, j), exp, 1e-6f)) {
          check_fail("addMat2", get_elem(&C, i, j), exp, i, j);
          goto next_dim;
        }
      }
    }

    float *a_copy = (float *)malloc(sz * sizeof(float));
    memcpy(a_copy, a, sz * sizeof(float));
    addMat2InPlace(&A, &B);
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        float exp = a_copy[(size_t)i * stride + j] + get_elem(&B, i, j);
        if (!finite_close(get_elem(&A, i, j), exp, 1e-6f)) {
          check_fail("addMat2InPlace", get_elem(&A, i, j), exp, i, j);
          free(a_copy);
          goto next_dim;
        }
      }
    }

    memcpy(a_copy, a, sz * sizeof(float));
    axpyMat2(&A, -1.75f, &B);
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        float exp =
            a_copy[(size_t)i * stride + j] + (-1.75f) * get_elem(&B, i, j);
        if (!finite_close(get_elem(&A, i, j), exp, 1e-5f)) {
          check_fail("axpyMat2", get_elem(&A, i, j), exp, i, j);
          free(a_copy);
          goto next_dim;
        }
      }
    }
    free(a_copy);

    if (M > 0 && N > 0 && M <= 100) {
      Mat2 AT = transposeMat2(&A);
      Mat2 BT = transposeMat2(&B);
      Mat2 CT = transposeMat2(&C);
      addMat2(&CT, &AT, &BT);
      for (uint32_t i = 0; i < CT.rows; ++i) {
        for (uint32_t j = 0; j < CT.cols; ++j) {
          float exp = get_elem(&AT, i, j) + get_elem(&BT, i, j);
          if (!finite_close(get_elem(&CT, i, j), exp, 1e-6f)) {
            check_fail("addMat2_trans", get_elem(&CT, i, j), exp, i, j);
            goto next_dim;
          }
        }
      }
    }
  next_dim:
    free(a);
    free(b);
    free(c);
  }
}

typedef struct {
  uint32_t expected_cols;
  uint32_t seq;
  int order_errors;
} SeqOrderCtx;

static float seq_order_init(uint32_t row, uint32_t col, void *ctx) {
  SeqOrderCtx *sc = (SeqOrderCtx *)ctx;
  uint32_t exp_r = sc->seq / sc->expected_cols;
  uint32_t exp_c = sc->seq % sc->expected_cols;
  if (row != exp_r || col != exp_c)
    ++sc->order_errors;
  float val = (float)sc->seq;
  ++sc->seq;
  return val;
}

static float count_calls_init(uint32_t row, uint32_t col, void *ctx) {
  (void)row;
  (void)col;
  uint32_t *cnt = (uint32_t *)ctx;
  ++(*cnt);
  return 1.0f;
}

static float coord_null_ctx_init(uint32_t row, uint32_t col, void *ctx) {
  (void)ctx;
  return (float)row * 100.0f + (float)col * 0.25f - 13.5f;
}

static void check_padded_sentinels(const char *name, const float *buf,
                                   uint32_t base_rows, uint32_t base_cols,
                                   uint32_t stride, size_t total,
                                   float sentinel) {
  int errs = 0;
  for (uint32_t i = 0; i < base_rows && errs < 3; ++i) {
    for (uint32_t j = base_cols; j < stride && errs < 3; ++j) {
      float v = buf[(size_t)i * stride + j];
      if (!float_bits_eq(v, sentinel)) {
        check_fail(name, v, sentinel, i, j);
        ++errs;
      }
    }
  }
  for (size_t idx = (size_t)base_rows * stride; idx < total && errs < 3;
       ++idx) {
    if (!float_bits_eq(buf[idx], sentinel)) {
      check_fail(name, buf[idx], sentinel, (uint32_t)idx, 0);
      ++errs;
    }
  }
}

// mode: 0 = exact float value, 1 = -0.0f (signbit & zero), 2 = NAN
static void check_fill2_case(const char *name, uint32_t rows, uint32_t cols,
                             uint32_t pad, int trans, float val, int mode) {
  const float SENTINEL = 12345.625f;
  uint32_t base_rows = trans ? cols : rows;
  uint32_t base_cols = trans ? rows : cols;
  uint32_t stride = base_cols + pad;
  size_t total = (size_t)(base_rows + 1u) * stride + 1u;
  float *buf = (float *)malloc(total * sizeof(float));
  for (size_t idx = 0; idx < total; ++idx)
    buf[idx] = SENTINEL;

  Mat2 base = {base_rows, base_cols, stride, 1u, buf};
  Mat2 view = trans ? transposeMat2(&base) : base;

  fillMat2(&view, val);

  int errs = 0;
  for (uint32_t i = 0; i < rows && errs < 3; ++i) {
    for (uint32_t j = 0; j < cols && errs < 3; ++j) {
      float got = get_elem(&view, i, j);
      int ok = 0;
      if (mode == 0)
        ok = float_bits_eq(got, val);
      else if (mode == 1)
        ok = (signbit(got) != 0 && got == 0.0f);
      else
        ok = (isnan(got) != 0);
      if (!ok) {
        check_fail(name, got, val, i, j);
        ++errs;
      }
    }
  }

  check_padded_sentinels(name, buf, base_rows, base_cols, stride, total,
                         SENTINEL);
  free(buf);
}

static void check_init2_parallel_case(const char *name, uint32_t rows,
                                      uint32_t cols, uint32_t pad, int trans,
                                      HashInitCtx *hc) {
  const float SENTINEL = 12345.625f;
  uint32_t base_rows = trans ? cols : rows;
  uint32_t base_cols = trans ? rows : cols;
  uint32_t stride = base_cols + pad;
  size_t total = (size_t)(base_rows + 1u) * stride + 1u;
  float *seq_buf = (float *)malloc(total * sizeof(float));
  float *par_buf = (float *)malloc(total * sizeof(float));
  for (size_t idx = 0; idx < total; ++idx) {
    seq_buf[idx] = SENTINEL;
    par_buf[idx] = SENTINEL;
  }

  Mat2 seq_base = {base_rows, base_cols, stride, 1u, seq_buf};
  Mat2 par_base = {base_rows, base_cols, stride, 1u, par_buf};
  Mat2 seq_view = trans ? transposeMat2(&seq_base) : seq_base;
  Mat2 par_view = trans ? transposeMat2(&par_base) : par_base;

  initMat2(&seq_view, hash_coord_init, hc);
  initMat2Parallel(&par_view, hash_coord_init, hc);

  int errs = 0;
  for (uint32_t i = 0; i < rows && errs < 3; ++i) {
    for (uint32_t j = 0; j < cols && errs < 3; ++j) {
      float got = get_elem(&par_view, i, j);
      float exp = get_elem(&seq_view, i, j);
      if (!float_bits_eq(got, exp)) {
        check_fail(name, got, exp, i, j);
        ++errs;
      }
    }
  }

  check_padded_sentinels(name, par_buf, base_rows, base_cols, stride, total,
                         SENTINEL);
  free(seq_buf);
  free(par_buf);
}

static void test_init_fill2(Rng *rng) {
  const float SENTINEL = 12345.625f;

  // 1) Zero dimensions: fillMat2 no-ops; initMat2 / initMat2Parallel invoke
  //    callback 0 times.
  {
    uint32_t zdims[][2] = {{0, 0}, {0, 5}, {5, 0}};
    float guard[8];
    for (size_t i = 0; i < 8; ++i)
      guard[i] = SENTINEL;
    for (size_t t = 0; t < sizeof(zdims) / sizeof(zdims[0]); ++t) {
      uint32_t r = zdims[t][0], c = zdims[t][1];
      Mat2 z = {r, c, c + 3u, 1u, guard};
      uint32_t calls = 0;
      fillMat2(&z, 42.0f);
      initMat2(&z, count_calls_init, &calls);
      initMat2Parallel(&z, count_calls_init, &calls);
      if (calls != 0u) {
        fprintf(stderr, "FAIL [zero_dim_calls (%u,%u)]: got=%u exp=0\n", r, c,
                calls);
        ++g_failures;
      }
      for (size_t i = 0; i < 8; ++i) {
        if (!float_bits_eq(guard[i], SENTINEL)) {
          check_fail("zero_dim_guard", guard[i], SENTINEL, (uint32_t)i, 0);
          break;
        }
      }
      Mat2 z_null = {r, c, 1u, 1u, NULL};
      fillMat2(&z_null, 1.0f);
      initMat2(&z_null, count_calls_init, &calls);
      initMat2Parallel(&z_null, count_calls_init, &calls);
      if (calls != 0u) {
        fprintf(stderr, "FAIL [zero_dim_null_calls (%u,%u)]: got=%u exp=0\n", r,
                c, calls);
        ++g_failures;
      }
    }
  }

  // 2) fillMat2: contiguous, padded, transposed, -0.0f, NAN, large MT, wide.
  check_fill2_case("fill2_contig_1x1", 1, 1, 0, 0, 3.25f, 0);
  check_fill2_case("fill2_contig_3x17", 3, 17, 0, 0, -2.5f, 0);
  check_fill2_case("fill2_contig_17x29", 17, 29, 0, 0, 6.75f, 0);
  check_fill2_case("fill2_padded", 19, 29, 7, 0, -7.5f, 0);
  check_fill2_case("fill2_transposed", 19, 29, 5, 1, 2.625f, 0);
  check_fill2_case("fill2_negzero_contig", 17, 37, 0, 0, -0.0f, 1);
  check_fill2_case("fill2_negzero_padded", 17, 37, 5, 0, -0.0f, 1);
  check_fill2_case("fill2_negzero_trans", 23, 19, 5, 1, -0.0f, 1);
  check_fill2_case("fill2_nan_padded", 17, 37, 5, 0, NAN, 2);
  check_fill2_case("fill2_nan_trans", 23, 19, 5, 1, NAN, 2);
  check_fill2_case("fill2_large_mt", 1024, 600, 7, 0, -3.75f, 0);
  check_fill2_case("fill2_large_mt_negzero", 1024, 600, 5, 0, -0.0f, 1);
  check_fill2_case("fill2_large_mt_trans", 600, 1024, 5, 1, 5.125f, 0);
  check_fill2_case("fill2_wide_short_mt", 8, 80000, 5, 0, 11.5f, 0);

  // fillMat2 with arbitrary double-non-1 strides (normal, -0.0f, NAN).
  {
    const uint32_t R = 13, C = 17, rs = 3, cs = R * rs + 5;
    size_t cap = (size_t)R * rs + (size_t)C * cs + 8u;
    float *buf = (float *)malloc(cap * sizeof(float));
    unsigned char *in_view = (unsigned char *)calloc(cap, 1);
    for (uint32_t i = 0; i < R; ++i)
      for (uint32_t j = 0; j < C; ++j)
        in_view[(size_t)i * rs + (size_t)j * cs] = 1;
    Mat2 M = {R, C, rs, cs, buf};

    const float vals[3] = {-4.25f, -0.0f, NAN};
    const int modes[3] = {0, 1, 2};
    const char *names[3] = {"fill2_arb_stride", "fill2_arb_stride_negzero",
                            "fill2_arb_stride_nan"};
    for (int k = 0; k < 3; ++k) {
      for (size_t idx = 0; idx < cap; ++idx)
        buf[idx] = SENTINEL;
      fillMat2(&M, vals[k]);
      int errs = 0;
      for (uint32_t i = 0; i < R && errs < 3; ++i) {
        for (uint32_t j = 0; j < C && errs < 3; ++j) {
          float got = get_elem(&M, i, j);
          int ok = (modes[k] == 0)
                       ? float_bits_eq(got, vals[k])
                       : (modes[k] == 1 ? (signbit(got) != 0 && got == 0.0f)
                                        : (isnan(got) != 0));
          if (!ok) {
            check_fail(names[k], got, vals[k], i, j);
            ++errs;
          }
        }
      }
      for (size_t idx = 0; idx < cap; ++idx) {
        if (!in_view[idx] && !float_bits_eq(buf[idx], SENTINEL)) {
          check_fail("fill2_arb_stride_sentinel", buf[idx], SENTINEL,
                     (uint32_t)idx, 0);
          break;
        }
      }
    }
    free(in_view);
    free(buf);
  }

  // 3) initMat2: exact row-major order, ctx == NULL, padded/trans/arb-stride.
  {
    // Padded contiguous + transposed row-major order check.
    for (int trans = 0; trans <= 1; ++trans) {
      const uint32_t R = 17, C = 23, pad = 7;
      uint32_t br = trans ? C : R;
      uint32_t bc = trans ? R : C;
      uint32_t stride = bc + pad;
      size_t total = (size_t)(br + 1u) * stride + 1u;
      float *buf = (float *)malloc(total * sizeof(float));
      for (size_t idx = 0; idx < total; ++idx)
        buf[idx] = SENTINEL;
      Mat2 base = {br, bc, stride, 1u, buf};
      Mat2 view = trans ? transposeMat2(&base) : base;

      SeqOrderCtx sc = {C, 0u, 0};
      initMat2(&view, seq_order_init, &sc);
      if (sc.order_errors != 0 || sc.seq != R * C) {
        fprintf(stderr,
                "FAIL [init2_order trans=%d]: order_errors=%d seq=%u exp=%u\n",
                trans, sc.order_errors, sc.seq, R * C);
        ++g_failures;
      }
      int errs = 0;
      for (uint32_t i = 0; i < R && errs < 3; ++i) {
        for (uint32_t j = 0; j < C && errs < 3; ++j) {
          float exp = (float)(i * C + j);
          float got = get_elem(&view, i, j);
          if (!float_bits_eq(got, exp)) {
            check_fail(trans ? "init2_order_trans" : "init2_order_padded", got,
                       exp, i, j);
            ++errs;
          }
        }
      }
      check_padded_sentinels(trans ? "init2_order_trans_sent"
                                   : "init2_order_padded_sent",
                             buf, br, bc, stride, total, SENTINEL);

      // Coordinate formula with ctx == NULL on the same layout.
      for (size_t idx = 0; idx < total; ++idx)
        buf[idx] = SENTINEL;
      initMat2(&view, coord_null_ctx_init, NULL);
      errs = 0;
      for (uint32_t i = 0; i < R && errs < 3; ++i) {
        for (uint32_t j = 0; j < C && errs < 3; ++j) {
          float exp = coord_null_ctx_init(i, j, NULL);
          float got = get_elem(&view, i, j);
          if (!float_bits_eq(got, exp)) {
            check_fail(trans ? "init2_null_ctx_trans" : "init2_null_ctx_padded",
                       got, exp, i, j);
            ++errs;
          }
        }
      }
      check_padded_sentinels(trans ? "init2_null_ctx_trans_sent"
                                   : "init2_null_ctx_padded_sent",
                             buf, br, bc, stride, total, SENTINEL);
      free(buf);
    }

    // Arbitrary double-non-1 strides row-major order + sentinel check.
    const uint32_t R = 11, C = 13, rs = 3, cs = R * rs + 4;
    size_t cap = (size_t)R * rs + (size_t)C * cs + 8u;
    float *buf = (float *)malloc(cap * sizeof(float));
    unsigned char *in_view = (unsigned char *)calloc(cap, 1);
    for (size_t idx = 0; idx < cap; ++idx)
      buf[idx] = SENTINEL;
    for (uint32_t i = 0; i < R; ++i)
      for (uint32_t j = 0; j < C; ++j)
        in_view[(size_t)i * rs + (size_t)j * cs] = 1;
    Mat2 M = {R, C, rs, cs, buf};
    SeqOrderCtx sc = {C, 0u, 0};
    initMat2(&M, seq_order_init, &sc);
    if (sc.order_errors != 0 || sc.seq != R * C) {
      fprintf(stderr, "FAIL [init2_order_arb]: order_errors=%d seq=%u exp=%u\n",
              sc.order_errors, sc.seq, R * C);
      ++g_failures;
    }
    for (uint32_t i = 0; i < R; ++i) {
      for (uint32_t j = 0; j < C; ++j) {
        float exp = (float)(i * C + j);
        float got = get_elem(&M, i, j);
        if (!float_bits_eq(got, exp)) {
          check_fail("init2_order_arb", got, exp, i, j);
          break;
        }
      }
    }
    for (size_t idx = 0; idx < cap; ++idx) {
      if (!in_view[idx] && !float_bits_eq(buf[idx], SENTINEL)) {
        check_fail("init2_arb_sentinel", buf[idx], SENTINEL, (uint32_t)idx, 0);
        break;
      }
    }
    free(in_view);
    free(buf);
  }

  // 4) initMat2Parallel: inline, large MT, wide-short, padded, transposed,
  //    arbitrary-stride, bit-exact match with initMat2.
  HashInitCtx hc = {rng_u(rng), -10.0f, 10.0f};
  check_init2_parallel_case("init2par_small_inline", 13, 17, 5, 0, &hc);
  check_init2_parallel_case("init2par_small_null_ctx", 13, 17, 5, 1, NULL);
  check_init2_parallel_case("init2par_512x512_mt", 512, 512, 7, 0, &hc);
  check_init2_parallel_case("init2par_512x512_null_ctx", 512, 512, 5, 0, NULL);
  check_init2_parallel_case("init2par_1024x600_mt", 1024, 600, 7, 0, &hc);
  check_init2_parallel_case("init2par_wide_short_mt", 8, 20000, 5, 0, &hc);
  check_init2_parallel_case("init2par_trans_mt", 256, 300, 5, 1, &hc);

  // initMat2Parallel with arbitrary double-non-1 strides (> 64K elements).
  {
    const uint32_t R = 260, C = 260, rs = 2, cs = R * rs + 3;
    size_t cap = (size_t)R * rs + (size_t)C * cs + 8u;
    float *seq_buf = (float *)malloc(cap * sizeof(float));
    float *par_buf = (float *)malloc(cap * sizeof(float));
    unsigned char *in_view = (unsigned char *)calloc(cap, 1);
    for (size_t idx = 0; idx < cap; ++idx) {
      seq_buf[idx] = SENTINEL;
      par_buf[idx] = SENTINEL;
    }
    for (uint32_t i = 0; i < R; ++i)
      for (uint32_t j = 0; j < C; ++j)
        in_view[(size_t)i * rs + (size_t)j * cs] = 1;
    Mat2 S = {R, C, rs, cs, seq_buf};
    Mat2 P = {R, C, rs, cs, par_buf};
    initMat2(&S, hash_coord_init, &hc);
    initMat2Parallel(&P, hash_coord_init, &hc);

    int errs = 0;
    for (uint32_t i = 0; i < R && errs < 3; ++i) {
      for (uint32_t j = 0; j < C && errs < 3; ++j) {
        float got = get_elem(&P, i, j);
        float exp = get_elem(&S, i, j);
        if (!float_bits_eq(got, exp)) {
          check_fail("init2par_arb_mt", got, exp, i, j);
          ++errs;
        }
      }
    }
    for (size_t idx = 0; idx < cap; ++idx) {
      if (!in_view[idx] && !float_bits_eq(par_buf[idx], SENTINEL)) {
        check_fail("init2par_arb_mt_sentinel", par_buf[idx], SENTINEL,
                   (uint32_t)idx, 0);
        break;
      }
    }
    free(in_view);
    free(seq_buf);
    free(par_buf);
  }
}

static void check_copy2_disjoint_case(const char *name, uint32_t dst_rows,
                                      uint32_t dst_cols, uint32_t src_rows,
                                      uint32_t src_cols, uint32_t dst_pad,
                                      uint32_t src_pad, int dst_trans,
                                      int src_trans, uint64_t seed) {
  const float SENTINEL = 12345.625f;

  uint32_t s_br = src_trans ? src_cols : src_rows;
  uint32_t s_bc = src_trans ? src_rows : src_cols;
  uint32_t s_stride = s_bc + src_pad;
  size_t s_total = (size_t)(s_br + 1u) * s_stride + 1u;

  uint32_t d_br = dst_trans ? dst_cols : dst_rows;
  uint32_t d_bc = dst_trans ? dst_rows : dst_cols;
  uint32_t d_stride = d_bc + dst_pad;
  size_t d_total = (size_t)(d_br + 1u) * d_stride + 1u;

  float *s_buf = (float *)malloc(s_total * sizeof(float));
  float *s_bak = (float *)malloc(s_total * sizeof(float));
  float *d_buf = (float *)malloc(d_total * sizeof(float));
  float *d_bak = (float *)malloc(d_total * sizeof(float));
  for (size_t idx = 0; idx < s_total; ++idx)
    s_buf[idx] = SENTINEL;
  for (size_t idx = 0; idx < d_total; ++idx)
    d_buf[idx] = SENTINEL;

  Mat2 s_base = {s_br, s_bc, s_stride, 1u, s_buf};
  Mat2 d_base = {d_br, d_bc, d_stride, 1u, d_buf};
  Mat2 db_base = {d_br, d_bc, d_stride, 1u, d_bak};
  Mat2 S = src_trans ? transposeMat2(&s_base) : s_base;
  Mat2 D = dst_trans ? transposeMat2(&d_base) : d_base;
  Mat2 D_bak = dst_trans ? transposeMat2(&db_base) : db_base;

  HashInitCtx hc_s = {seed ^ 0xA5A5A5A5ULL, -10.0f, 10.0f};
  HashInitCtx hc_d = {seed ^ 0x5A5A5A5AULL, 20.0f, 40.0f};
  initMat2Parallel(&S, hash_coord_init, &hc_s);
  initMat2Parallel(&D, hash_coord_init, &hc_d);
  memcpy(s_bak, s_buf, s_total * sizeof(float));
  memcpy(d_bak, d_buf, d_total * sizeof(float));

  copyMat2(&D, &S);

  if (memcmp(s_buf, s_bak, s_total * sizeof(float)) != 0) {
    fprintf(stderr, "FAIL [%s]: src modified by copyMat2\n", name);
    ++g_failures;
  }

  int errs = 0;
  for (uint32_t i = 0; i < dst_rows && errs < 3; ++i) {
    for (uint32_t j = 0; j < dst_cols && errs < 3; ++j) {
      float got = get_elem(&D, i, j);
      float exp = (i < src_rows && j < src_cols) ? get_elem(&S, i, j)
                                                 : get_elem(&D_bak, i, j);
      if (!float_bits_eq(got, exp)) {
        check_fail(name, got, exp, i, j);
        ++errs;
      }
    }
  }

  check_padded_sentinels(name, d_buf, d_br, d_bc, d_stride, d_total, SENTINEL);

  free(s_buf);
  free(s_bak);
  free(d_buf);
  free(d_bak);
}

static float special_float_from_bits(uint32_t bits) {
  float f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

static float special_float_pattern(uint32_t i, uint32_t j) {
  switch ((i * 7u + j) % 11u) {
  case 0:
    return -0.0f;
  case 1:
    return special_float_from_bits(0x7FC12345u); // +qNaN with payload
  case 2:
    return special_float_from_bits(0xFFC54321u); // -qNaN with payload
  case 3:
    return 1e-40f;
  case 4:
    return -1e-40f;
  case 5:
    return FLT_TRUE_MIN;
  case 6:
    return 0.0f;
  case 7:
    return INFINITY;
  case 8:
    return -INFINITY;
  case 9:
    return -FLT_TRUE_MIN;
  default:
    return (float)i * 3.25f - (float)j * 0.5f + 1.125f;
  }
}

static void verify_special_copy2_elem(const char *name, float got, float exp,
                                      uint32_t i, uint32_t j, int *errs) {
  int ok;
  if (isnan(exp)) {
    ok = (isnan(got) != 0 && float_bits_eq(got, exp));
  } else if (exp == 0.0f && signbit(exp) != 0) {
    ok = (signbit(got) != 0 && got == 0.0f);
  } else {
    ok = float_bits_eq(got, exp);
  }
  if (!ok) {
    check_fail(name, got, exp, i, j);
    ++(*errs);
  }
}

// Exact pad=0 tight-allocation disjoint transpose test (for ASan OOB read/write
// detection on SIMD tails) with exact IEEE-754 bit-pattern verification.
static void check_copy2_trans_tight_special(const char *name, uint32_t M,
                                            uint32_t N, int dst_col_major) {
  size_t elems = (size_t)M * (size_t)N;
  float *sb = (float *)malloc(elems * sizeof(float));
  float *db = (float *)malloc(elems * sizeof(float));
  Mat2 S = dst_col_major ? (Mat2){M, N, N, 1u, sb} : (Mat2){M, N, 1u, M, sb};
  Mat2 D = dst_col_major ? (Mat2){M, N, 1u, M, db} : (Mat2){M, N, N, 1u, db};
  for (uint32_t i = 0; i < M; ++i)
    for (uint32_t j = 0; j < N; ++j)
      sb[(size_t)i * S.row_stride + (size_t)j * S.col_stride] =
          special_float_pattern(i, j);
  copyMat2(&D, &S);
  int errs = 0;
  for (uint32_t i = 0; i < M && errs < 3; ++i) {
    for (uint32_t j = 0; j < N && errs < 3; ++j) {
      verify_special_copy2_elem(name, get_elem(&D, i, j),
                                special_float_pattern(i, j), i, j, &errs);
    }
  }
  free(sb);
  free(db);
}

// Exact pad=0 tight-allocation in-place square transpose test with IEEE-754
// bit-pattern preservation (including quiet NaN payloads and subnormals).
static void check_square_inplace_transpose_tight_special(const char *name,
                                                         uint32_t N,
                                                         int dst_is_trans) {
  size_t elems = (size_t)N * (size_t)N;
  float *buf = (float *)malloc(elems * sizeof(float));
  for (uint32_t i = 0; i < N; ++i)
    for (uint32_t j = 0; j < N; ++j)
      buf[(size_t)i * N + j] = special_float_pattern(i, j);
  Mat2 A = {N, N, N, 1u, buf};
  Mat2 AT = transposeMat2(&A);
  if (dst_is_trans)
    copyMat2(&AT, &A);
  else
    copyMat2(&A, &AT);
  int errs = 0;
  for (uint32_t i = 0; i < N && errs < 3; ++i) {
    for (uint32_t j = 0; j < N && errs < 3; ++j) {
      verify_special_copy2_elem(name, buf[(size_t)i * N + j],
                                special_float_pattern(j, i), i, j, &errs);
    }
  }
  free(buf);
}

static void check_square_inplace_transpose_padded(const char *name, uint32_t N,
                                                  uint32_t pad,
                                                  int dst_is_trans,
                                                  uint64_t seed) {
  const float SENTINEL = 12345.625f;
  uint32_t stride = N + pad;
  size_t total = (size_t)(N + 1u) * stride + 1u;
  float *buf = (float *)malloc(total * sizeof(float));
  float *orig = (float *)malloc((size_t)N * N * sizeof(float));
  for (size_t idx = 0; idx < total; ++idx)
    buf[idx] = SENTINEL;

  Mat2 A = {N, N, stride, 1u, buf};
  HashInitCtx hc = {seed, -50.0f, 50.0f};
  initMat2(&A, hash_coord_init, &hc);
  for (uint32_t i = 0; i < N; ++i)
    for (uint32_t j = 0; j < N; ++j)
      orig[(size_t)i * N + j] = get_elem(&A, i, j);

  Mat2 AT = transposeMat2(&A);
  if (dst_is_trans)
    copyMat2(&AT, &A);
  else
    copyMat2(&A, &AT);

  int errs = 0;
  for (uint32_t i = 0; i < N && errs < 3; ++i) {
    for (uint32_t j = 0; j < N && errs < 3; ++j) {
      float got = get_elem(&A, i, j);
      float exp = orig[(size_t)j * N + i];
      if (!float_bits_eq(got, exp)) {
        check_fail(name, got, exp, i, j);
        ++errs;
      }
    }
  }
  check_padded_sentinels(name, buf, N, N, stride, total, SENTINEL);

  free(buf);
  free(orig);
}

static void check_square_inplace_transpose_arb(const char *name, uint32_t N,
                                               uint32_t rs, uint32_t cs,
                                               int dst_is_trans,
                                               uint64_t seed) {
  const float SENTINEL = 12345.625f;
  size_t cap = (size_t)N * rs + (size_t)N * cs + 8u;
  float *buf = (float *)malloc(cap * sizeof(float));
  unsigned char *in_view = (unsigned char *)calloc(cap, 1);
  float *orig = (float *)malloc((size_t)N * N * sizeof(float));
  for (size_t idx = 0; idx < cap; ++idx)
    buf[idx] = SENTINEL;
  for (uint32_t i = 0; i < N; ++i)
    for (uint32_t j = 0; j < N; ++j)
      in_view[(size_t)i * rs + (size_t)j * cs] = 1;

  Mat2 A = {N, N, rs, cs, buf};
  HashInitCtx hc = {seed, -50.0f, 50.0f};
  initMat2(&A, hash_coord_init, &hc);
  for (uint32_t i = 0; i < N; ++i)
    for (uint32_t j = 0; j < N; ++j)
      orig[(size_t)i * N + j] = get_elem(&A, i, j);

  Mat2 AT = transposeMat2(&A);
  if (dst_is_trans)
    copyMat2(&AT, &A);
  else
    copyMat2(&A, &AT);

  int errs = 0;
  for (uint32_t i = 0; i < N && errs < 3; ++i) {
    for (uint32_t j = 0; j < N && errs < 3; ++j) {
      float got = get_elem(&A, i, j);
      float exp = orig[(size_t)j * N + i];
      if (!float_bits_eq(got, exp)) {
        check_fail(name, got, exp, i, j);
        ++errs;
      }
    }
  }
  for (size_t idx = 0; idx < cap; ++idx) {
    if (!in_view[idx] && !float_bits_eq(buf[idx], SENTINEL)) {
      check_fail(name, buf[idx], SENTINEL, (uint32_t)idx, 0);
      break;
    }
  }

  free(buf);
  free(in_view);
  free(orig);
}

static void check_rect_inplace_transpose(const char *name, uint32_t src_base_r,
                                         uint32_t src_base_c, uint32_t src_pad,
                                         uint32_t dst_pad, uint32_t dst_off,
                                         uint64_t seed) {
  const float SENTINEL = 12345.625f;
  uint32_t s_stride = src_base_c + src_pad;
  uint32_t d_rows = src_base_c;
  uint32_t d_cols = src_base_r;
  uint32_t d_stride = d_cols + dst_pad;

  size_t s_need = (size_t)src_base_r * s_stride;
  size_t d_need = (size_t)dst_off + (size_t)d_rows * d_stride;
  size_t used = s_need > d_need ? s_need : d_need;
  size_t guard_tail = 16u;
  size_t cap = used + guard_tail;

  float *buf = (float *)malloc(cap * sizeof(float));
  float *orig_src = (float *)malloc((size_t)d_rows * d_cols * sizeof(float));
  for (size_t idx = 0; idx < cap; ++idx)
    buf[idx] = SENTINEL;

  Mat2 s_base = {src_base_r, src_base_c, s_stride, 1u, buf};
  HashInitCtx hc = {seed, -100.0f, 100.0f};
  initMat2(&s_base, hash_coord_init, &hc);
  Mat2 src = transposeMat2(&s_base);
  for (uint32_t i = 0; i < d_rows; ++i)
    for (uint32_t j = 0; j < d_cols; ++j)
      orig_src[(size_t)i * d_cols + j] = get_elem(&src, i, j);

  Mat2 dst = {d_rows, d_cols, d_stride, 1u, buf + dst_off};
  copyMat2(&dst, &src);

  int errs = 0;
  for (uint32_t i = 0; i < d_rows && errs < 3; ++i) {
    for (uint32_t j = 0; j < d_cols && errs < 3; ++j) {
      float got = get_elem(&dst, i, j);
      float exp = orig_src[(size_t)i * d_cols + j];
      if (!float_bits_eq(got, exp)) {
        check_fail(name, got, exp, i, j);
        ++errs;
      }
    }
  }
  for (size_t idx = used; idx < cap; ++idx) {
    if (!float_bits_eq(buf[idx], SENTINEL)) {
      check_fail(name, buf[idx], SENTINEL, (uint32_t)idx, 0);
      break;
    }
  }

  free(buf);
  free(orig_src);
}

static void test_copy_sub2(Rng *rng) {
  const float SENTINEL = 12345.625f;

  // 1) Zero dimensions & NULL data: subMat2 / copyMat2 / copySubMat2 must no-op
  //    without touching guard buffers or triggering UBSan.
  {
    uint32_t zdims[][2] = {{0, 0}, {0, 5}, {5, 0}};
    float guard[16];
    float dst_guard[64];
    for (size_t i = 0; i < 16; ++i)
      guard[i] = SENTINEL;
    for (size_t i = 0; i < 64; ++i)
      dst_guard[i] = SENTINEL;
    Mat2 non_empty = {5, 6, 9, 1u, dst_guard};

    // Edge-offset zero sub-views on non-empty matrix (row_off == rows,
    // col_off == cols).
    Mat2 e1 = subMat2(&non_empty, 5, 0, 0, 6);
    Mat2 e2 = subMat2(&non_empty, 0, 6, 5, 0);
    Mat2 e3 = subMat2(&non_empty, 5, 6, 0, 0);
    if (e1.rows != 0 || e1.cols != 6 || e1.row_stride != 9 ||
        e1.col_stride != 1 || e2.rows != 5 || e2.cols != 0 ||
        e2.row_stride != 9 || e2.col_stride != 1 || e3.rows != 0 ||
        e3.cols != 0 || e3.row_stride != 9 || e3.col_stride != 1) {
      fprintf(stderr, "FAIL [subMat2_edge_zero]: unexpected dims/strides\n");
      ++g_failures;
    }
    copySubMat2(&non_empty, 5, 0, &non_empty, 5, 0, 0, 6);
    copySubMat2(&non_empty, 0, 6, &non_empty, 0, 6, 5, 0);
    copySubMat2(&non_empty, 5, 6, &non_empty, 5, 6, 0, 0);

    for (size_t t = 0; t < sizeof(zdims) / sizeof(zdims[0]); ++t) {
      uint32_t r = zdims[t][0], c = zdims[t][1];
      Mat2 z = {r, c, c + 3u, 1u, guard};
      Mat2 z_null = {r, c, c + 2u, 1u, NULL};

      Mat2 zs1 = subMat2(&z, r, c, 0, 0);
      Mat2 zs2 = subMat2(&z, r, 0, 0, c);
      Mat2 zs3 = subMat2(&z, 0, c, r, 0);
      Mat2 zn1 = subMat2(&z_null, r, c, 0, 0);
      Mat2 zn2 = subMat2(&z_null, r, 0, 0, c);
      Mat2 zn3 = subMat2(&z_null, 0, c, r, 0);
      if (zs1.rows != 0 || zs1.cols != 0 || zs2.rows != 0 || zs2.cols != c ||
          zs3.rows != r || zs3.cols != 0 || zn1.data != NULL ||
          zn2.data != NULL || zn3.data != NULL || zn1.rows != 0 ||
          zn1.cols != 0 || zn2.cols != c || zn3.rows != r) {
        fprintf(stderr, "FAIL [subMat2_zero (%u,%u)]: bad view\n", r, c);
        ++g_failures;
      }

      copyMat2(&z, &z);
      copyMat2(&z_null, &z_null);
      copyMat2(&z, &z_null);
      copyMat2(&z_null, &z);
      copyMat2(&non_empty, &z);
      copyMat2(&non_empty, &z_null);

      copySubMat2(&z, r, c, &z, r, c, 0, 0);
      copySubMat2(&z_null, r, c, &z_null, r, c, 0, 0);
      copySubMat2(&non_empty, 2, 3, &z_null, r, c, 0, 0);
      copySubMat2(&z_null, r, c, &non_empty, 2, 3, 0, 0);
      copySubMat2(&non_empty, 5, 0, &z_null, r, 0, 0, c);
      copySubMat2(&non_empty, 0, 6, &z_null, 0, c, r, 0);
    }

    for (size_t i = 0; i < 16; ++i) {
      if (!float_bits_eq(guard[i], SENTINEL)) {
        check_fail("copy_zero_guard", guard[i], SENTINEL, (uint32_t)i, 0);
        break;
      }
    }
    for (size_t i = 0; i < 64; ++i) {
      if (!float_bits_eq(dst_guard[i], SENTINEL)) {
        check_fail("copy_zero_dst_guard", dst_guard[i], SENTINEL, (uint32_t)i,
                   0);
        break;
      }
    }
  }

  // 2) subMat2 view verification: padded row-major, transposed, nested, and
  //    arbitrary double-non-1 strides.
  {
    const uint32_t R = 19, C = 23, pad = 7, stride = C + pad;
    float *buf = (float *)malloc((size_t)(R + 1u) * stride * sizeof(float));
    Mat2 base = {R, C, stride, 1u, buf};
    fill_rand(&base, rng);

    Mat2 s = subMat2(&base, 3, 5, 11, 13);
    if (s.rows != 11 || s.cols != 13 || s.row_stride != stride ||
        s.col_stride != 1u || s.data != buf + (size_t)3 * stride + 5) {
      fprintf(stderr, "FAIL [subMat2_padded]: wrong metadata\n");
      ++g_failures;
    }
    for (uint32_t i = 0; i < s.rows; ++i) {
      for (uint32_t j = 0; j < s.cols; ++j) {
        if (!float_bits_eq(get_elem(&s, i, j), get_elem(&base, i + 3, j + 5))) {
          check_fail("subMat2_padded", get_elem(&s, i, j),
                     get_elem(&base, i + 3, j + 5), i, j);
          break;
        }
      }
    }

    Mat2 nested = subMat2(&s, 2, 4, 5, 6);
    if (nested.rows != 5 || nested.cols != 6 || nested.row_stride != stride ||
        nested.col_stride != 1u) {
      fprintf(stderr, "FAIL [subMat2_nested]: wrong metadata\n");
      ++g_failures;
    }
    for (uint32_t i = 0; i < nested.rows; ++i) {
      for (uint32_t j = 0; j < nested.cols; ++j) {
        if (!float_bits_eq(get_elem(&nested, i, j),
                           get_elem(&base, i + 5, j + 9))) {
          check_fail("subMat2_nested", get_elem(&nested, i, j),
                     get_elem(&base, i + 5, j + 9), i, j);
          break;
        }
      }
    }

    Mat2 trans = transposeMat2(&base);
    Mat2 ts = subMat2(&trans, 4, 2, 9, 11);
    if (ts.rows != 9 || ts.cols != 11 || ts.row_stride != 1u ||
        ts.col_stride != stride) {
      fprintf(stderr, "FAIL [subMat2_trans]: wrong metadata\n");
      ++g_failures;
    }
    for (uint32_t i = 0; i < ts.rows; ++i) {
      for (uint32_t j = 0; j < ts.cols; ++j) {
        if (!float_bits_eq(get_elem(&ts, i, j),
                           get_elem(&trans, i + 4, j + 2))) {
          check_fail("subMat2_trans", get_elem(&ts, i, j),
                     get_elem(&trans, i + 4, j + 2), i, j);
          break;
        }
      }
    }
    free(buf);

    // Arbitrary double-non-1 strides.
    const uint32_t AR = 13, AC = 17, rs = 3, cs = AR * rs + 5;
    size_t cap = (size_t)AR * rs + (size_t)AC * cs + 8u;
    float *abuf = (float *)calloc(cap, sizeof(float));
    Mat2 arb = {AR, AC, rs, cs, abuf};
    fill_rand(&arb, rng);
    Mat2 asub = subMat2(&arb, 2, 3, 7, 9);
    if (asub.rows != 7 || asub.cols != 9 || asub.row_stride != rs ||
        asub.col_stride != cs) {
      fprintf(stderr, "FAIL [subMat2_arb]: wrong metadata\n");
      ++g_failures;
    }
    for (uint32_t i = 0; i < asub.rows; ++i) {
      for (uint32_t j = 0; j < asub.cols; ++j) {
        if (!float_bits_eq(get_elem(&asub, i, j),
                           get_elem(&arb, i + 2, j + 3))) {
          check_fail("subMat2_arb", get_elem(&asub, i, j),
                     get_elem(&arb, i + 2, j + 3), i, j);
          break;
        }
      }
    }
    free(abuf);
  }

  // 3) Disjoint copyMat2: src == dst shape AND src < dst top-left copy across
  //    all layouts (packed, padded, col-major, transposed, degenerate 1xN/Mx1).
  check_copy2_disjoint_case("copy2_packed_eq", 19, 29, 19, 29, 0, 0, 0, 0,
                            rng_u(rng));
  check_copy2_disjoint_case("copy2_padded_eq", 19, 29, 19, 29, 7, 5, 0, 0,
                            rng_u(rng));
  check_copy2_disjoint_case("copy2_colmajor_packed_eq", 19, 29, 19, 29, 0, 0, 1,
                            1, rng_u(rng));
  check_copy2_disjoint_case("copy2_colmajor_padded_eq", 19, 29, 19, 29, 7, 5, 1,
                            1, rng_u(rng));
  check_copy2_disjoint_case("copy2_row_from_col", 37, 43, 37, 43, 7, 5, 0, 1,
                            rng_u(rng));
  check_copy2_disjoint_case("copy2_col_from_row", 37, 43, 37, 43, 7, 5, 1, 0,
                            rng_u(rng));
  check_copy2_disjoint_case("copy2_1x1", 1, 1, 1, 1, 3, 5, 0, 0, rng_u(rng));
  check_copy2_disjoint_case("copy2_1x37_trans", 1, 37, 1, 37, 5, 3, 0, 1,
                            rng_u(rng));
  check_copy2_disjoint_case("copy2_37x1_trans", 37, 1, 37, 1, 5, 3, 1, 0,
                            rng_u(rng));

  // Strictly smaller src < dst top-left copies: remaining dst + sentinels
  // must stay bit-exact untouched.
  check_copy2_disjoint_case("copy2_small_into_large_row", 23, 29, 13, 17, 7, 5,
                            0, 0, rng_u(rng));
  check_copy2_disjoint_case("copy2_small_into_large_col", 23, 29, 13, 17, 7, 5,
                            1, 1, rng_u(rng));
  check_copy2_disjoint_case("copy2_small_into_large_r_from_c", 23, 29, 13, 17,
                            7, 5, 0, 1, rng_u(rng));
  check_copy2_disjoint_case("copy2_small_into_large_c_from_r", 23, 29, 13, 17,
                            7, 5, 1, 0, rng_u(rng));

  // Arbitrary double-non-1 strides (same shape, mixed, and src < dst).
  {
    const uint32_t DR = 15, DC = 19, SR = 9, SC = 11;
    const uint32_t drs = 3, dcs = DR * drs + 5;
    const uint32_t srs = 2, scs = SR * srs + 4;
    size_t dcap = (size_t)DR * drs + (size_t)DC * dcs + 8u;
    size_t scap = (size_t)SR * srs + (size_t)SC * scs + 8u;
    float *dbuf = (float *)malloc(dcap * sizeof(float));
    float *dbak = (float *)malloc(dcap * sizeof(float));
    float *sbuf = (float *)malloc(scap * sizeof(float));
    unsigned char *in_d = (unsigned char *)calloc(dcap, 1);
    for (size_t idx = 0; idx < dcap; ++idx)
      dbuf[idx] = SENTINEL;
    for (size_t idx = 0; idx < scap; ++idx)
      sbuf[idx] = SENTINEL;
    for (uint32_t i = 0; i < DR; ++i)
      for (uint32_t j = 0; j < DC; ++j)
        in_d[(size_t)i * drs + (size_t)j * dcs] = 1;

    Mat2 D = {DR, DC, drs, dcs, dbuf};
    Mat2 D_bak = {DR, DC, drs, dcs, dbak};
    Mat2 S = {SR, SC, srs, scs, sbuf};
    fill_rand(&D, rng);
    fill_rand(&S, rng);
    memcpy(dbak, dbuf, dcap * sizeof(float));

    copyMat2(&D, &S);
    int errs = 0;
    for (uint32_t i = 0; i < DR && errs < 3; ++i) {
      for (uint32_t j = 0; j < DC && errs < 3; ++j) {
        float got = get_elem(&D, i, j);
        float exp =
            (i < SR && j < SC) ? get_elem(&S, i, j) : get_elem(&D_bak, i, j);
        if (!float_bits_eq(got, exp)) {
          check_fail("copy2_arb_small_into_large", got, exp, i, j);
          ++errs;
        }
      }
    }
    for (size_t idx = 0; idx < dcap; ++idx) {
      if (!in_d[idx] && !float_bits_eq(dbuf[idx], SENTINEL)) {
        check_fail("copy2_arb_sentinel", dbuf[idx], SENTINEL, (uint32_t)idx, 0);
        break;
      }
    }

    // Also arb <- row-major and row-major <- arb.
    float *rm_buf =
        (float *)malloc((size_t)(SR + 1u) * (SC + 5u) * sizeof(float));
    for (size_t idx = 0; idx < (size_t)(SR + 1u) * (SC + 5u); ++idx)
      rm_buf[idx] = SENTINEL;
    Mat2 RM = {SR, SC, SC + 5u, 1u, rm_buf};
    copyMat2(&RM, &S);
    for (uint32_t i = 0; i < SR; ++i) {
      for (uint32_t j = 0; j < SC; ++j) {
        if (!float_bits_eq(get_elem(&RM, i, j), get_elem(&S, i, j))) {
          check_fail("copy2_rm_from_arb", get_elem(&RM, i, j),
                     get_elem(&S, i, j), i, j);
          break;
        }
      }
    }
    fill_rand(&RM, rng);
    memcpy(dbak, dbuf, dcap * sizeof(float));
    copyMat2(&D, &RM);
    for (uint32_t i = 0; i < DR; ++i) {
      for (uint32_t j = 0; j < DC; ++j) {
        float got = get_elem(&D, i, j);
        float exp =
            (i < SR && j < SC) ? get_elem(&RM, i, j) : get_elem(&D_bak, i, j);
        if (!float_bits_eq(got, exp)) {
          check_fail("copy2_arb_from_rm", got, exp, i, j);
          break;
        }
      }
    }
    for (size_t idx = 0; idx < dcap; ++idx) {
      if (!in_d[idx] && !float_bits_eq(dbuf[idx], SENTINEL)) {
        check_fail("copy2_arb_from_rm_sentinel", dbuf[idx], SENTINEL,
                   (uint32_t)idx, 0);
        break;
      }
    }

    free(rm_buf);
    free(in_d);
    free(dbuf);
    free(dbak);
    free(sbuf);
  }

  // 4) Special float bit patterns (-0.0f, NAN, subnormals 1e-40f, +-inf)
  //    across all layouts (packed, padded, col-major, transposed, arb-stride).
  {
    const uint32_t R = 37, C = 43;
    const struct {
      const char *name;
      uint32_t d_pad, s_pad;
      int d_tr, s_tr;
    } cases[] = {
        {"copy2_special_packed", 0, 0, 0, 0},
        {"copy2_special_padded", 7, 5, 0, 0},
        {"copy2_special_colmajor", 7, 5, 1, 1},
        {"copy2_special_r_from_c", 7, 5, 0, 1},
        {"copy2_special_c_from_r", 7, 5, 1, 0},
    };
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); ++k) {
      uint32_t s_br = cases[k].s_tr ? C : R;
      uint32_t s_bc = cases[k].s_tr ? R : C;
      uint32_t s_st = s_bc + cases[k].s_pad;
      size_t s_tot = (size_t)(s_br + 1u) * s_st + 1u;

      uint32_t d_br = cases[k].d_tr ? C : R;
      uint32_t d_bc = cases[k].d_tr ? R : C;
      uint32_t d_st = d_bc + cases[k].d_pad;
      size_t d_tot = (size_t)(d_br + 1u) * d_st + 1u;

      float *sb = (float *)malloc(s_tot * sizeof(float));
      float *db = (float *)malloc(d_tot * sizeof(float));
      for (size_t idx = 0; idx < s_tot; ++idx)
        sb[idx] = SENTINEL;
      for (size_t idx = 0; idx < d_tot; ++idx)
        db[idx] = SENTINEL;

      Mat2 s_base = {s_br, s_bc, s_st, 1u, sb};
      Mat2 d_base = {d_br, d_bc, d_st, 1u, db};
      Mat2 S = cases[k].s_tr ? transposeMat2(&s_base) : s_base;
      Mat2 D = cases[k].d_tr ? transposeMat2(&d_base) : d_base;
      for (uint32_t i = 0; i < R; ++i)
        for (uint32_t j = 0; j < C; ++j)
          S.data[(size_t)i * S.row_stride + (size_t)j * S.col_stride] =
              special_float_pattern(i, j);

      copyMat2(&D, &S);
      int errs = 0;
      for (uint32_t i = 0; i < R && errs < 3; ++i)
        for (uint32_t j = 0; j < C && errs < 3; ++j)
          verify_special_copy2_elem(cases[k].name, get_elem(&D, i, j),
                                    special_float_pattern(i, j), i, j, &errs);
      check_padded_sentinels(cases[k].name, db, d_br, d_bc, d_st, d_tot,
                             SENTINEL);
      free(sb);
      free(db);
    }

    // Special float bit patterns on arbitrary double-non-1 stride.
    const uint32_t rs = 3, cs = R * rs + 5;
    size_t cap = (size_t)R * rs + (size_t)C * cs + 8u;
    float *sb = (float *)malloc(cap * sizeof(float));
    float *db = (float *)malloc(cap * sizeof(float));
    for (size_t idx = 0; idx < cap; ++idx) {
      sb[idx] = SENTINEL;
      db[idx] = SENTINEL;
    }
    Mat2 S = {R, C, rs, cs, sb};
    Mat2 D = {R, C, rs, cs, db};
    for (uint32_t i = 0; i < R; ++i)
      for (uint32_t j = 0; j < C; ++j)
        sb[(size_t)i * rs + (size_t)j * cs] = special_float_pattern(i, j);
    copyMat2(&D, &S);
    int errs = 0;
    for (uint32_t i = 0; i < R && errs < 3; ++i)
      for (uint32_t j = 0; j < C && errs < 3; ++j)
        verify_special_copy2_elem("copy2_special_arb", get_elem(&D, i, j),
                                  special_float_pattern(i, j), i, j, &errs);
    free(sb);
    free(db);
  }

  // 5) Large multi-threaded disjoint copies (> 512K elements).
  check_copy2_disjoint_case("copy2_mt_packed_1024x600", 1024, 600, 1024, 600, 0,
                            0, 0, 0, rng_u(rng));
  check_copy2_disjoint_case("copy2_mt_padded_1024x600", 1024, 600, 1024, 600, 7,
                            5, 0, 0, rng_u(rng));
  check_copy2_disjoint_case("copy2_mt_wide_8x80000", 8, 80000, 8, 80000, 7, 5,
                            0, 0, rng_u(rng));
  check_copy2_disjoint_case("copy2_mt_colmajor_packed_600x1024", 600, 1024, 600,
                            1024, 0, 0, 1, 1, rng_u(rng));
  check_copy2_disjoint_case("copy2_mt_colmajor_padded_600x1024", 600, 1024, 600,
                            1024, 7, 5, 1, 1, rng_u(rng));
  check_copy2_disjoint_case("copy2_trans_r_from_c_520x600", 520, 600, 520, 600,
                            7, 5, 0, 1, rng_u(rng));
  check_copy2_disjoint_case("copy2_trans_c_from_r_520x600", 520, 600, 520, 600,
                            7, 5, 1, 0, rng_u(rng));
  check_copy2_disjoint_case("copy2_mt_trans_r_from_c_768x720", 768, 720, 768,
                            720, 7, 5, 0, 1, rng_u(rng));
  check_copy2_disjoint_case("copy2_mt_trans_c_from_r_768x720", 768, 720, 768,
                            720, 7, 5, 1, 0, rng_u(rng));

  // Tight pad=0 SIMD boundary shapes (4x4 / 8x8 / 32x32 edges) with exact
  // IEEE-754 bit patterns, plus large multi-threaded non-aligned & skinny
  // transposes.
  {
    const uint32_t bdims[] = {1,  2,  3,  4,  5,  7,  8,  9, 15,
                              16, 17, 31, 32, 33, 63, 64, 65};
    const size_t nb = sizeof(bdims) / sizeof(bdims[0]);
    for (size_t i = 0; i < nb; ++i) {
      check_copy2_trans_tight_special("copy2_trans_tight_sq_r_from_c", bdims[i],
                                      bdims[i], 0);
      check_copy2_trans_tight_special("copy2_trans_tight_sq_c_from_r", bdims[i],
                                      bdims[i], 1);
      uint32_t other = bdims[(i * 5u + 3u) % nb];
      check_copy2_trans_tight_special("copy2_trans_tight_rect_r_from_c",
                                      bdims[i], other, 0);
      check_copy2_trans_tight_special("copy2_trans_tight_rect_c_from_r",
                                      bdims[i], other, 1);
    }
    check_copy2_trans_tight_special("copy2_mt_trans_tight_773x725_rc", 773, 725,
                                    0);
    check_copy2_trans_tight_special("copy2_mt_trans_tight_773x725_cr", 773, 725,
                                    1);
    check_copy2_disjoint_case("copy2_mt_trans_padded_773x725_rc", 773, 725, 773,
                              725, 7, 5, 0, 1, rng_u(rng));
    check_copy2_disjoint_case("copy2_mt_trans_padded_773x725_cr", 773, 725, 773,
                              725, 7, 5, 1, 0, rng_u(rng));
    check_copy2_trans_tight_special("copy2_mt_trans_skinny_13x45005_rc", 13,
                                    45005, 0);
    check_copy2_trans_tight_special("copy2_mt_trans_skinny_13x45005_cr", 13,
                                    45005, 1);
    check_copy2_trans_tight_special("copy2_mt_trans_skinny_45005x13_rc", 45005,
                                    13, 0);
    check_copy2_trans_tight_special("copy2_mt_trans_skinny_45005x13_cr", 45005,
                                    13, 1);

    // Non-temporal path (>= 4M elements) with misaligned destination offsets:
    // +4 floats (+16B, simulating glibc/MSVC 16B malloc -> exercises peel path)
    // and +1 float (+4B, non-16B aligned -> exercises unaligned fallback), in
    // both r_from_c and c_from_r directions.
    {
      const uint32_t M = 2048, N = 2048;
      const size_t elems = (size_t)M * N;
      const uint32_t offs[2] = {4u, 1u};
      float *sb = (float *)malloc((elems + 8u) * sizeof(float));
      float *db = (float *)malloc((elems + 8u) * sizeof(float));
      for (size_t idx = 0; idx < elems + 8u; ++idx) {
        sb[idx] = 0.0f;
        db[idx] = SENTINEL;
      }
      for (int dir = 0; dir < 2; ++dir) {
        for (size_t oi = 0; oi < 2; ++oi) {
          uint32_t off = offs[oi];
          for (size_t idx = 0; idx < off; ++idx)
            db[idx] = SENTINEL;
          db[off + elems] = SENTINEL;
          Mat2 S = dir == 0 ? (Mat2){M, N, 1u, M, sb + off}
                            : (Mat2){M, N, N, 1u, sb + off};
          Mat2 D = dir == 0 ? (Mat2){M, N, N, 1u, db + off}
                            : (Mat2){M, N, 1u, M, db + off};
          HashInitCtx hc = {rng_u(rng), -20.0f, 20.0f};
          initMat2Parallel(&S, hash_coord_init, &hc);
          // Inject special IEEE-754 bit patterns at corners & interior seams.
          const uint32_t pts[4][2] = {
              {0, 0}, {0, 12}, {31, 32}, {M - 1, N - 1}};
          for (size_t p = 0; p < 4; ++p) {
            uint32_t pi = pts[p][0], pj = pts[p][1];
            S.data[(size_t)pi * S.row_stride + (size_t)pj * S.col_stride] =
                special_float_pattern(pi + (uint32_t)p, pj);
          }
          copyMat2(&D, &S);
          int errs = 0;
          for (uint32_t i = 0; i < M && errs < 3; i += 29u) {
            for (uint32_t j = 0; j < N && errs < 3; j += 31u) {
              if (!float_bits_eq(get_elem(&D, i, j), get_elem(&S, i, j))) {
                check_fail("copy2_nt_misaligned", get_elem(&D, i, j),
                           get_elem(&S, i, j), i, j);
                ++errs;
              }
            }
          }
          for (size_t p = 0; p < 4 && errs < 3; ++p) {
            uint32_t pi = pts[p][0], pj = pts[p][1];
            verify_special_copy2_elem("copy2_nt_misaligned_special",
                                      get_elem(&D, pi, pj),
                                      get_elem(&S, pi, pj), pi, pj, &errs);
          }
          for (size_t idx = 0; idx < off; ++idx) {
            if (!float_bits_eq(db[idx], SENTINEL)) {
              check_fail("copy2_nt_misaligned_head_sentinel", db[idx], SENTINEL,
                         (uint32_t)idx, 0);
              break;
            }
          }
          if (!float_bits_eq(db[off + elems], SENTINEL)) {
            check_fail("copy2_nt_misaligned_tail_sentinel", db[off + elems],
                       SENTINEL, M, N);
          }
        }
      }
      free(sb);
      free(db);
    }
  }

  // Large multi-threaded arbitrary double-non-1 stride (768 x 768 > 512K).
  {
    const uint32_t R = 768, C = 768;
    const uint32_t rs = 2, cs = R * rs + 3;
    size_t cap = (size_t)R * rs + (size_t)C * cs + 8u;
    float *sb = (float *)calloc(cap, sizeof(float));
    float *db = (float *)malloc(cap * sizeof(float));
    unsigned char *in_view = (unsigned char *)calloc(cap, 1);
    for (size_t idx = 0; idx < cap; ++idx)
      db[idx] = SENTINEL;
    for (uint32_t i = 0; i < R; ++i)
      for (uint32_t j = 0; j < C; ++j)
        in_view[(size_t)i * rs + (size_t)j * cs] = 1;

    Mat2 S = {R, C, rs, cs, sb};
    Mat2 D = {R, C, rs, cs, db};
    HashInitCtx hc = {rng_u(rng), -10.0f, 10.0f};
    initMat2Parallel(&S, hash_coord_init, &hc);
    copyMat2(&D, &S);

    int errs = 0;
    for (uint32_t i = 0; i < R && errs < 3; ++i) {
      for (uint32_t j = 0; j < C && errs < 3; ++j) {
        float got = get_elem(&D, i, j);
        float exp = get_elem(&S, i, j);
        if (!float_bits_eq(got, exp)) {
          check_fail("copy2_mt_arb_768x768", got, exp, i, j);
          ++errs;
        }
      }
    }
    for (size_t idx = 0; idx < cap; ++idx) {
      if (!in_view[idx] && !float_bits_eq(db[idx], SENTINEL)) {
        check_fail("copy2_mt_arb_768x768_sentinel", db[idx], SENTINEL,
                   (uint32_t)idx, 0);
        break;
      }
    }
    free(in_view);
    free(sb);
    free(db);
  }

  // 6) Disjoint copySubMat2 across all 4 transpose combinations.
  {
    const uint32_t SR = 29, SC = 35, DR = 37, DC = 43;
    const uint32_t sr = 5, sc = 7, dr = 9, dc = 11, h = 17, w = 21;
    for (int d_tr = 0; d_tr <= 1; ++d_tr) {
      for (int s_tr = 0; s_tr <= 1; ++s_tr) {
        uint32_t s_br = s_tr ? SC : SR, s_bc = s_tr ? SR : SC;
        uint32_t d_br = d_tr ? DC : DR, d_bc = d_tr ? DR : DC;
        uint32_t s_st = s_bc + 5u, d_st = d_bc + 7u;
        size_t s_tot = (size_t)(s_br + 1u) * s_st + 1u;
        size_t d_tot = (size_t)(d_br + 1u) * d_st + 1u;

        float *sb = (float *)malloc(s_tot * sizeof(float));
        float *sbak = (float *)malloc(s_tot * sizeof(float));
        float *db = (float *)malloc(d_tot * sizeof(float));
        float *dbak = (float *)malloc(d_tot * sizeof(float));
        for (size_t idx = 0; idx < s_tot; ++idx)
          sb[idx] = SENTINEL;
        for (size_t idx = 0; idx < d_tot; ++idx)
          db[idx] = SENTINEL;

        Mat2 s_base = {s_br, s_bc, s_st, 1u, sb};
        Mat2 d_base = {d_br, d_bc, d_st, 1u, db};
        Mat2 db_base = {d_br, d_bc, d_st, 1u, dbak};
        Mat2 S = s_tr ? transposeMat2(&s_base) : s_base;
        Mat2 D = d_tr ? transposeMat2(&d_base) : d_base;
        Mat2 D_bak = d_tr ? transposeMat2(&db_base) : db_base;

        fill_rand(&S, rng);
        fill_rand(&D, rng);
        memcpy(sbak, sb, s_tot * sizeof(float));
        memcpy(dbak, db, d_tot * sizeof(float));

        copySubMat2(&D, dr, dc, &S, sr, sc, h, w);

        if (memcmp(sb, sbak, s_tot * sizeof(float)) != 0) {
          fprintf(stderr, "FAIL [copySubMat2 d=%d s=%d]: src modified\n", d_tr,
                  s_tr);
          ++g_failures;
        }
        int errs = 0;
        for (uint32_t i = 0; i < DR && errs < 3; ++i) {
          for (uint32_t j = 0; j < DC && errs < 3; ++j) {
            float got = get_elem(&D, i, j);
            float exp = (i >= dr && i < dr + h && j >= dc && j < dc + w)
                            ? get_elem(&S, sr + (i - dr), sc + (j - dc))
                            : get_elem(&D_bak, i, j);
            if (!float_bits_eq(got, exp)) {
              check_fail("copySubMat2_disjoint", got, exp, i, j);
              ++errs;
            }
          }
        }
        check_padded_sentinels("copySubMat2_disjoint_sent", db, d_br, d_bc,
                               d_st, d_tot, SENTINEL);

        free(sb);
        free(sbak);
        free(db);
        free(dbak);
      }
    }
  }

  // 7) Overlapping copies:
  // 7a) Exact self-copy (copyMat2(&A, &A) and copySubMat2(&A, r, c, &A, r, c)).
  {
    const uint32_t R = 23, C = 29, pad = 7, stride = C + pad;
    size_t tot = (size_t)(R + 1u) * stride + 1u;
    float *buf = (float *)malloc(tot * sizeof(float));
    float *bak = (float *)malloc(tot * sizeof(float));
    for (size_t idx = 0; idx < tot; ++idx)
      buf[idx] = SENTINEL;
    Mat2 A = {R, C, stride, 1u, buf};
    fill_rand(&A, rng);
    memcpy(bak, buf, tot * sizeof(float));

    copyMat2(&A, &A);
    if (memcmp(buf, bak, tot * sizeof(float)) != 0) {
      fprintf(stderr, "FAIL [copy2_self_row]: modified\n");
      ++g_failures;
    }
    copySubMat2(&A, 5, 7, &A, 5, 7, 13, 17);
    if (memcmp(buf, bak, tot * sizeof(float)) != 0) {
      fprintf(stderr, "FAIL [copySub2_self_row]: modified\n");
      ++g_failures;
    }
    Mat2 AT = transposeMat2(&A);
    copyMat2(&AT, &AT);
    copySubMat2(&AT, 4, 3, &AT, 4, 3, 15, 11);
    if (memcmp(buf, bak, tot * sizeof(float)) != 0) {
      fprintf(stderr, "FAIL [copy2_self_trans]: modified\n");
      ++g_failures;
    }
    Mat2 row1 = subMat2(&A, 3, 0, 1, C);
    Mat2 col1 = subMat2(&A, 0, 4, R, 1);
    copyMat2(&row1, &row1);
    copyMat2(&col1, &col1);
    if (memcmp(buf, bak, tot * sizeof(float)) != 0) {
      fprintf(stderr, "FAIL [copy2_self_1d]: modified\n");
      ++g_failures;
    }
    free(buf);
    free(bak);
  }

  // 7b) Same-matrix overlapping copySubMat2 in ALL 8 directions (+ tight
  //     1-step shifts) on padded 37 x 43 row-major AND transposed (col-major).
  {
    const uint32_t R = 37, C = 43;
    const uint32_t sr = 7, sc = 9, h = 21, w = 25;
    const int dirs[][2] = {
        {-5, 0}, {5, 0}, {0, -7}, {0, 7}, {-5, -7}, {-5, 7},
        {5, -7}, {5, 7}, {-1, 0}, {1, 0}, {0, -1},  {0, 1},
    };
    for (int trans = 0; trans <= 1; ++trans) {
      uint32_t br = trans ? C : R;
      uint32_t bc = trans ? R : C;
      uint32_t pad = trans ? 5u : 7u;
      uint32_t stride = bc + pad;
      size_t tot = (size_t)(br + 1u) * stride + 1u;

      float *init_buf = (float *)malloc(tot * sizeof(float));
      float *work_buf = (float *)malloc(tot * sizeof(float));
      float *ref = (float *)malloc((size_t)R * C * sizeof(float));
      for (size_t idx = 0; idx < tot; ++idx)
        init_buf[idx] = SENTINEL;

      Mat2 init_base = {br, bc, stride, 1u, init_buf};
      Mat2 init_view = trans ? transposeMat2(&init_base) : init_base;
      fill_rand(&init_view, rng);

      Mat2 work_base = {br, bc, stride, 1u, work_buf};
      Mat2 work_view = trans ? transposeMat2(&work_base) : work_base;

      for (size_t d = 0; d < sizeof(dirs) / sizeof(dirs[0]); ++d) {
        uint32_t dr = (uint32_t)((int32_t)sr + dirs[d][0]);
        uint32_t dc = (uint32_t)((int32_t)sc + dirs[d][1]);
        memcpy(work_buf, init_buf, tot * sizeof(float));

        for (uint32_t i = 0; i < R; ++i)
          for (uint32_t j = 0; j < C; ++j)
            ref[(size_t)i * C + j] = get_elem(&init_view, i, j);
        for (uint32_t i = 0; i < h; ++i)
          for (uint32_t j = 0; j < w; ++j)
            ref[(size_t)(dr + i) * C + (dc + j)] =
                get_elem(&init_view, sr + i, sc + j);

        copySubMat2(&work_view, dr, dc, &work_view, sr, sc, h, w);

        int errs = 0;
        for (uint32_t i = 0; i < R && errs < 3; ++i) {
          for (uint32_t j = 0; j < C && errs < 3; ++j) {
            float got = get_elem(&work_view, i, j);
            float exp = ref[(size_t)i * C + j];
            if (!float_bits_eq(got, exp)) {
              check_fail(trans ? "copySub2_overlap8_col"
                               : "copySub2_overlap8_row",
                         got, exp, i, j);
              ++errs;
            }
          }
        }
        check_padded_sentinels(trans ? "copySub2_overlap8_col_sent"
                                     : "copySub2_overlap8_row_sent",
                               work_buf, br, bc, stride, tot, SENTINEL);
      }

      free(init_buf);
      free(work_buf);
      free(ref);
    }

    // Packed contiguous single-memmove shifts (both row-major and col-major,
    // multi-row/col and 1D row/col).
    const uint32_t PR = 24, PC = 19;
    size_t ptot = (size_t)PR * PC + 16u;
    float *pinit = (float *)malloc(ptot * sizeof(float));
    float *pwork = (float *)malloc(ptot * sizeof(float));
    for (size_t idx = 0; idx < ptot; ++idx)
      pinit[idx] = SENTINEL;
    Mat2 pm_init = {PR, PC, PC, 1u, pinit};
    fill_rand(&pm_init, rng);
    Mat2 pm_work = {PR, PC, PC, 1u, pwork};

    // Row-major packed shift up (-3) and down (+3).
    const int rshifts[2] = {-3, 3};
    for (int s = 0; s < 2; ++s) {
      uint32_t s0 = 5, d0 = (uint32_t)((int32_t)s0 + rshifts[s]), hh = 14;
      memcpy(pwork, pinit, ptot * sizeof(float));
      copySubMat2(&pm_work, d0, 0, &pm_work, s0, 0, hh, PC);
      for (uint32_t i = 0; i < PR; ++i) {
        for (uint32_t j = 0; j < PC; ++j) {
          float exp = (i >= d0 && i < d0 + hh)
                          ? get_elem(&pm_init, s0 + (i - d0), j)
                          : get_elem(&pm_init, i, j);
          if (!float_bits_eq(get_elem(&pm_work, i, j), exp)) {
            check_fail("copy2_packed_row_shift", get_elem(&pm_work, i, j), exp,
                       i, j);
            break;
          }
        }
      }
      for (size_t idx = (size_t)PR * PC; idx < ptot; ++idx)
        if (!float_bits_eq(pwork[idx], SENTINEL)) {
          check_fail("copy2_packed_row_shift_sent", pwork[idx], SENTINEL,
                     (uint32_t)idx, 0);
          break;
        }
    }

    // Col-major packed shift left (-3) and right (+3).
    Mat2 pcm_init = transposeMat2(&pm_init);
    Mat2 pcm_work = transposeMat2(&pm_work);
    for (int s = 0; s < 2; ++s) {
      uint32_t s0 = 5, d0 = (uint32_t)((int32_t)s0 + rshifts[s]), ww = 14;
      memcpy(pwork, pinit, ptot * sizeof(float));
      copySubMat2(&pcm_work, 0, d0, &pcm_work, 0, s0, PC, ww);
      for (uint32_t i = 0; i < PC; ++i) {
        for (uint32_t j = 0; j < PR; ++j) {
          float exp = (j >= d0 && j < d0 + ww)
                          ? get_elem(&pcm_init, i, s0 + (j - d0))
                          : get_elem(&pcm_init, i, j);
          if (!float_bits_eq(get_elem(&pcm_work, i, j), exp)) {
            check_fail("copy2_packed_col_shift", get_elem(&pcm_work, i, j), exp,
                       i, j);
            break;
          }
        }
      }
      for (size_t idx = (size_t)PR * PC; idx < ptot; ++idx)
        if (!float_bits_eq(pwork[idx], SENTINEL)) {
          check_fail("copy2_packed_col_shift_sent", pwork[idx], SENTINEL,
                     (uint32_t)idx, 0);
          break;
        }
    }
    free(pinit);
    free(pwork);
  }

  // 7c) Larger dst whose unused tail overlaps src, while accessed M x N region
  //     is disjoint (row-major, col-major, and large >512K MT).
  {
    for (int trans = 0; trans <= 1; ++trans) {
      const uint32_t R = 24, C = 28;
      uint32_t br = trans ? C : R, bc = trans ? R : C;
      uint32_t stride = bc + 5u;
      size_t tot = (size_t)(br + 1u) * stride + 1u;
      float *buf = (float *)malloc(tot * sizeof(float));
      float *bak = (float *)malloc(tot * sizeof(float));
      for (size_t idx = 0; idx < tot; ++idx)
        buf[idx] = SENTINEL;

      Mat2 base = {br, bc, stride, 1u, buf};
      Mat2 b_bak = {br, bc, stride, 1u, bak};
      Mat2 D = trans ? transposeMat2(&base) : base;
      Mat2 D_bak = trans ? transposeMat2(&b_bak) : b_bak;
      fill_rand(&D, rng);
      memcpy(bak, buf, tot * sizeof(float));

      uint32_t sr = trans ? 4u : 12u;
      uint32_t sc = trans ? 14u : 5u;
      uint32_t sh = 10u, sw = 12u;
      Mat2 S = subMat2(&D, sr, sc, sh, sw);

      copyMat2(&D, &S);

      int errs = 0;
      for (uint32_t i = 0; i < R && errs < 3; ++i) {
        for (uint32_t j = 0; j < C && errs < 3; ++j) {
          float got = get_elem(&D, i, j);
          float exp = (i < sh && j < sw) ? get_elem(&D_bak, sr + i, sc + j)
                                         : get_elem(&D_bak, i, j);
          if (!float_bits_eq(got, exp)) {
            check_fail(trans ? "copy2_tail_overlap_col"
                             : "copy2_tail_overlap_row",
                       got, exp, i, j);
            ++errs;
          }
        }
      }
      check_padded_sentinels(trans ? "copy2_tail_overlap_col_sent"
                                   : "copy2_tail_overlap_row_sent",
                             buf, br, bc, stride, tot, SENTINEL);
      free(buf);
      free(bak);
    }

    // Large > 512K elements tail-overlap disjoint case.
    const uint32_t LR = 1200, LC = 1024, SH = 520;
    size_t ltot = (size_t)LR * LC;
    float *lbuf = (float *)malloc(ltot * sizeof(float));
    float *lbak = (float *)malloc(ltot * sizeof(float));
    Mat2 LD = {LR, LC, LC, 1u, lbuf};
    Mat2 LD_bak = {LR, LC, LC, 1u, lbak};
    HashInitCtx hc = {rng_u(rng), -5.0f, 5.0f};
    initMat2Parallel(&LD, hash_coord_init, &hc);
    memcpy(lbak, lbuf, ltot * sizeof(float));

    Mat2 LS = subMat2(&LD, 600, 0, SH, LC);
    copyMat2(&LD, &LS);

    int errs = 0;
    for (uint32_t i = 0; i < LR && errs < 3; ++i) {
      for (uint32_t j = 0; j < LC && errs < 3; ++j) {
        float got = get_elem(&LD, i, j);
        float exp =
            (i < SH) ? get_elem(&LD_bak, 600u + i, j) : get_elem(&LD_bak, i, j);
        if (!float_bits_eq(got, exp)) {
          check_fail("copy2_tail_overlap_mt", got, exp, i, j);
          ++errs;
        }
      }
    }
    free(lbuf);
    free(lbak);
  }

  // 7d) Square in-place transpose: small (17x17 padded), large (129x129 padded
  //     > 32x32 tile), and arbitrary double-non-1 stride (19x19 and 35x35).
  check_square_inplace_transpose_padded("copy2_sq_tr_17_AT_A", 17, 5, 1,
                                        rng_u(rng));
  check_square_inplace_transpose_padded("copy2_sq_tr_17_A_AT", 17, 5, 0,
                                        rng_u(rng));
  check_square_inplace_transpose_padded("copy2_sq_tr_129_AT_A", 129, 7, 1,
                                        rng_u(rng));
  check_square_inplace_transpose_padded("copy2_sq_tr_129_A_AT", 129, 7, 0,
                                        rng_u(rng));
  check_square_inplace_transpose_arb("copy2_sq_tr_arb19_AT_A", 19, 3,
                                     19 * 3 + 5, 1, rng_u(rng));
  check_square_inplace_transpose_arb("copy2_sq_tr_arb19_A_AT", 19, 3,
                                     19 * 3 + 5, 0, rng_u(rng));
  check_square_inplace_transpose_arb("copy2_sq_tr_arb35_AT_A", 35, 2,
                                     35 * 2 + 3, 1, rng_u(rng));

  // Tight pad=0 in-place square transpose across SIMD tile boundaries + large
  // multi-threaded square sizes (both even and odd tile counts) with exact
  // IEEE-754 bit patterns.
  {
    const uint32_t sq_dims[] = {1,  2,  3,  4,  5,  7,  8,  9, 15,
                                16, 17, 31, 32, 33, 63, 64, 65};
    for (size_t i = 0; i < sizeof(sq_dims) / sizeof(sq_dims[0]); ++i) {
      check_square_inplace_transpose_tight_special("copy2_sq_tr_tight_A_AT",
                                                   sq_dims[i], 0);
      check_square_inplace_transpose_tight_special("copy2_sq_tr_tight_AT_A",
                                                   sq_dims[i], 1);
    }
    check_square_inplace_transpose_tight_special("copy2_mt_sq_tr_tight_769_A",
                                                 769, 0);
    check_square_inplace_transpose_tight_special("copy2_mt_sq_tr_tight_769_AT",
                                                 769, 1);
    check_square_inplace_transpose_tight_special("copy2_mt_sq_tr_tight_768_A",
                                                 768, 0);
    check_square_inplace_transpose_padded("copy2_mt_sq_tr_pad_769_A_AT", 769, 7,
                                          0, rng_u(rng));
    check_square_inplace_transpose_padded("copy2_mt_sq_tr_pad_769_AT_A", 769, 7,
                                          1, rng_u(rng));
  }

  // 7e) Complex overlap (temp snapshot path): rectangular in-place transpose
  //     (<= 1024 stack_tmp AND > 1024 malloc) + mismatched-stride overlaps.
  check_rect_inplace_transpose("copy2_rect_tr_19x37_stack", 19, 37, 5, 3, 0,
                               rng_u(rng));
  check_rect_inplace_transpose("copy2_rect_tr_37x19_stack", 37, 19, 4, 4, 0,
                               rng_u(rng));
  check_rect_inplace_transpose("copy2_rect_tr_45x60_heap", 45, 60, 5, 7, 0,
                               rng_u(rng));
  check_rect_inplace_transpose("copy2_rect_tr_60x45_heap_off", 60, 45, 5, 3, 3,
                               rng_u(rng));

  // Overlapping mismatched-stride views inside the same buffer (stack & heap).
  {
    const struct {
      const char *name;
      uint32_t R, C, s_rs, d_rs, s_off, d_off;
    } mcases[] = {
        {"copy2_mismatch_stride_stack", 17, 23, 23, 29, 0, 5},
        {"copy2_mismatch_stride_heap", 41, 37, 43, 39, 7, 0},
    };
    for (size_t k = 0; k < sizeof(mcases) / sizeof(mcases[0]); ++k) {
      uint32_t R = mcases[k].R, C = mcases[k].C;
      size_t s_need = (size_t)mcases[k].s_off + (size_t)R * mcases[k].s_rs;
      size_t d_need = (size_t)mcases[k].d_off + (size_t)R * mcases[k].d_rs;
      size_t used = s_need > d_need ? s_need : d_need;
      size_t cap = used + 16u;

      float *buf = (float *)malloc(cap * sizeof(float));
      float *orig = (float *)malloc((size_t)R * C * sizeof(float));
      for (size_t idx = 0; idx < cap; ++idx)
        buf[idx] = SENTINEL;

      Mat2 S = {R, C, mcases[k].s_rs, 1u, buf + mcases[k].s_off};
      Mat2 D = {R, C, mcases[k].d_rs, 1u, buf + mcases[k].d_off};
      fill_rand(&S, rng);
      for (uint32_t i = 0; i < R; ++i)
        for (uint32_t j = 0; j < C; ++j)
          orig[(size_t)i * C + j] = get_elem(&S, i, j);

      copyMat2(&D, &S);

      int errs = 0;
      for (uint32_t i = 0; i < R && errs < 3; ++i) {
        for (uint32_t j = 0; j < C && errs < 3; ++j) {
          float got = get_elem(&D, i, j);
          float exp = orig[(size_t)i * C + j];
          if (!float_bits_eq(got, exp)) {
            check_fail(mcases[k].name, got, exp, i, j);
            ++errs;
          }
        }
      }
      for (size_t idx = used; idx < cap; ++idx) {
        if (!float_bits_eq(buf[idx], SENTINEL)) {
          check_fail(mcases[k].name, buf[idx], SENTINEL, (uint32_t)idx, 0);
          break;
        }
      }
      free(buf);
      free(orig);
    }

    // Overlapping arbitrary double-non-1 stride shift (hits temp snapshot).
    const uint32_t R = 13, C = 17, rs = 2, cs = R * rs + 3;
    size_t used = (size_t)R * rs + (size_t)C * cs + 2u;
    size_t cap = used + 16u;
    float *buf = (float *)malloc(cap * sizeof(float));
    float *orig = (float *)malloc((size_t)R * C * sizeof(float));
    for (size_t idx = 0; idx < cap; ++idx)
      buf[idx] = SENTINEL;
    Mat2 S = {R, C, rs, cs, buf};
    Mat2 D = {R, C, rs, cs, buf + 1};
    fill_rand(&S, rng);
    for (uint32_t i = 0; i < R; ++i)
      for (uint32_t j = 0; j < C; ++j)
        orig[(size_t)i * C + j] = get_elem(&S, i, j);
    copyMat2(&D, &S);
    int errs = 0;
    for (uint32_t i = 0; i < R && errs < 3; ++i) {
      for (uint32_t j = 0; j < C && errs < 3; ++j) {
        float got = get_elem(&D, i, j);
        float exp = orig[(size_t)i * C + j];
        if (!float_bits_eq(got, exp)) {
          check_fail("copy2_overlap_arb_shift", got, exp, i, j);
          ++errs;
        }
      }
    }
    for (size_t idx = used; idx < cap; ++idx) {
      if (!float_bits_eq(buf[idx], SENTINEL)) {
        check_fail("copy2_overlap_arb_shift_sent", buf[idx], SENTINEL,
                   (uint32_t)idx, 0);
        break;
      }
    }
    free(buf);
    free(orig);
  }
}

static float map_count_calls(float x, void *ctx) {
  uint32_t *cnt = (uint32_t *)ctx;
  ++(*cnt);
  return x + 1.0f;
}

static float map_sigmoid(float x, void *ctx) {
  (void)ctx;
  return 1.0f / (1.0f + expf(-x));
}

typedef struct {
  float alpha;
} LeakyReluCtx;

static float map_leaky_relu(float x, void *ctx) {
  float alpha = ctx ? ((const LeakyReluCtx *)ctx)->alpha : 0.01f;
  return x >= 0.0f ? x : alpha * x;
}

typedef struct {
  float lo;
  float hi;
} ClampCtx;

static float map_clamp(float x, void *ctx) {
  float lo = ctx ? ((const ClampCtx *)ctx)->lo : -1.0f;
  float hi = ctx ? ((const ClampCtx *)ctx)->hi : 1.0f;
  if (x < lo)
    return lo;
  if (x > hi)
    return hi;
  return x;
}

typedef struct {
  const float *expected_seq;
  uint32_t count;
  uint32_t total;
  double sum;
  int order_errors;
} MapOrderCtx;

static float map_seq_order(float x, void *ctx) {
  MapOrderCtx *mc = (MapOrderCtx *)ctx;
  if (mc->count >= mc->total || !float_bits_eq(x, mc->expected_seq[mc->count]))
    ++mc->order_errors;
  mc->sum += (double)x;
  uint32_t idx = mc->count;
  ++mc->count;
  return x + (float)idx * 0.125f;
}

static void check_map2_case(const char *name, uint32_t rows, uint32_t cols,
                            uint32_t dst_pad, uint32_t src_pad, int dst_trans,
                            int src_trans, MatMapFn fn, void *ctx,
                            uint64_t seed) {
  const float SENTINEL = 12345.625f;
  uint32_t s_br = src_trans ? cols : rows;
  uint32_t s_bc = src_trans ? rows : cols;
  uint32_t s_st = s_bc + src_pad;
  size_t s_tot = (size_t)(s_br + 1u) * s_st + 1u;

  uint32_t d_br = dst_trans ? cols : rows;
  uint32_t d_bc = dst_trans ? rows : cols;
  uint32_t d_st = d_bc + dst_pad;
  size_t d_tot = (size_t)(d_br + 1u) * d_st + 1u;

  float *s_buf = (float *)malloc(s_tot * sizeof(float));
  float *s_bak = (float *)malloc(s_tot * sizeof(float));
  float *seq_buf = (float *)malloc(d_tot * sizeof(float));
  float *par_buf = (float *)malloc(d_tot * sizeof(float));
  for (size_t idx = 0; idx < s_tot; ++idx)
    s_buf[idx] = SENTINEL;
  for (size_t idx = 0; idx < d_tot; ++idx) {
    seq_buf[idx] = SENTINEL;
    par_buf[idx] = SENTINEL;
  }

  Mat2 s_base = {s_br, s_bc, s_st, 1u, s_buf};
  Mat2 seq_base = {d_br, d_bc, d_st, 1u, seq_buf};
  Mat2 par_base = {d_br, d_bc, d_st, 1u, par_buf};
  Mat2 S = src_trans ? transposeMat2(&s_base) : s_base;
  Mat2 Z_seq = dst_trans ? transposeMat2(&seq_base) : seq_base;
  Mat2 Z_par = dst_trans ? transposeMat2(&par_base) : par_base;

  HashInitCtx hc = {seed, -6.0f, 6.0f};
  initMat2Parallel(&S, hash_coord_init, &hc);
  memcpy(s_bak, s_buf, s_tot * sizeof(float));

  mapMat2(&Z_seq, &S, fn, ctx);
  if (memcmp(s_buf, s_bak, s_tot * sizeof(float)) != 0) {
    fprintf(stderr, "FAIL [%s]: src modified by mapMat2\n", name);
    ++g_failures;
  }

  mapMat2Parallel(&Z_par, &S, fn, ctx);
  if (memcmp(s_buf, s_bak, s_tot * sizeof(float)) != 0) {
    fprintf(stderr, "FAIL [%s]: src modified by mapMat2Parallel\n", name);
    ++g_failures;
  }

  int errs = 0;
  for (uint32_t i = 0; i < rows && errs < 3; ++i) {
    for (uint32_t j = 0; j < cols && errs < 3; ++j) {
      float exp = fn(get_elem(&S, i, j), ctx);
      float g_seq = get_elem(&Z_seq, i, j);
      float g_par = get_elem(&Z_par, i, j);
      if (!float_bits_eq(g_seq, exp)) {
        check_fail(name, g_seq, exp, i, j);
        ++errs;
      } else if (!float_bits_eq(g_par, g_seq)) {
        check_fail(name, g_par, g_seq, i, j);
        ++errs;
      }
    }
  }

  check_padded_sentinels(name, seq_buf, d_br, d_bc, d_st, d_tot, SENTINEL);
  check_padded_sentinels(name, par_buf, d_br, d_bc, d_st, d_tot, SENTINEL);

  free(s_buf);
  free(s_bak);
  free(seq_buf);
  free(par_buf);
}

static void check_map2_inplace_case(const char *name, uint32_t rows,
                                    uint32_t cols, uint32_t pad, int trans,
                                    int parallel, uint64_t seed) {
  const float SENTINEL = 12345.625f;
  uint32_t br = trans ? cols : rows;
  uint32_t bc = trans ? rows : cols;
  uint32_t st = bc + pad;
  size_t tot = (size_t)(br + 1u) * st + 1u;

  float *buf = (float *)malloc(tot * sizeof(float));
  float *bak = (float *)malloc(tot * sizeof(float));
  for (size_t idx = 0; idx < tot; ++idx)
    buf[idx] = SENTINEL;

  Mat2 base = {br, bc, st, 1u, buf};
  Mat2 bak_base = {br, bc, st, 1u, bak};
  Mat2 A = trans ? transposeMat2(&base) : base;
  Mat2 A_bak = trans ? transposeMat2(&bak_base) : bak_base;

  HashInitCtx hc = {seed, -6.0f, 6.0f};
  initMat2Parallel(&A, hash_coord_init, &hc);
  memcpy(bak, buf, tot * sizeof(float));

  if (parallel)
    mapMat2Parallel(&A, &A, map_sigmoid, NULL);
  else
    mapMat2(&A, &A, map_sigmoid, NULL);

  int errs = 0;
  for (uint32_t i = 0; i < rows && errs < 3; ++i) {
    for (uint32_t j = 0; j < cols && errs < 3; ++j) {
      float got = get_elem(&A, i, j);
      float exp = map_sigmoid(get_elem(&A_bak, i, j), NULL);
      if (!float_bits_eq(got, exp)) {
        check_fail(name, got, exp, i, j);
        ++errs;
      }
    }
  }
  check_padded_sentinels(name, buf, br, bc, st, tot, SENTINEL);

  free(buf);
  free(bak);
}

static void test_map2(Rng *rng) {
  const float SENTINEL = 12345.625f;

  // 1) Zero dimensions & NULL data: callback invoked 0 times, guard untouched.
  {
    uint32_t zdims[][2] = {{0, 0}, {0, 5}, {5, 0}};
    float guard[8];
    for (size_t i = 0; i < 8; ++i)
      guard[i] = SENTINEL;
    for (size_t t = 0; t < sizeof(zdims) / sizeof(zdims[0]); ++t) {
      uint32_t r = zdims[t][0], c = zdims[t][1];
      Mat2 z = {r, c, c + 3u, 1u, guard};
      Mat2 z_null = {r, c, 1u, 1u, NULL};
      uint32_t calls = 0;

      mapMat2(&z, &z, map_count_calls, &calls);
      mapMat2Parallel(&z, &z, map_count_calls, &calls);
      mapMat2(&z_null, &z_null, map_count_calls, &calls);
      mapMat2Parallel(&z_null, &z_null, map_count_calls, &calls);
      mapMat2(&z, &z_null, map_count_calls, &calls);
      mapMat2Parallel(&z_null, &z, map_count_calls, &calls);

      if (calls != 0u) {
        fprintf(stderr, "FAIL [map2_zero_calls (%u,%u)]: got=%u exp=0\n", r, c,
                calls);
        ++g_failures;
      }
      for (size_t i = 0; i < 8; ++i) {
        if (!float_bits_eq(guard[i], SENTINEL)) {
          check_fail("map2_zero_guard", guard[i], SENTINEL, (uint32_t)i, 0);
          break;
        }
      }
    }
  }

  // 2) Core use case z0 = sigmoid(a0) + parameterized callbacks (ctx != NULL
  //    and ctx == NULL) + layout & multi-threaded coverage (mapMat2 vs
  //    mapMat2Parallel bit-exact equality, src bit-for-bit unchanged via
  //    memcmp).
  LeakyReluCtx lrelu = {0.2f};
  ClampCtx clamp_ctx = {-1.5f, 2.25f};

  check_map2_case("map2_sigmoid_small_padded", 13, 17, 7, 5, 0, 0, map_sigmoid,
                  NULL, rng_u(rng));
  check_map2_case("map2_sigmoid_small_trans", 13, 17, 5, 7, 1, 1, map_sigmoid,
                  NULL, rng_u(rng));
  check_map2_case("map2_sigmoid_small_mixed_rc", 13, 17, 7, 5, 0, 1,
                  map_sigmoid, NULL, rng_u(rng));
  check_map2_case("map2_sigmoid_small_mixed_cr", 13, 17, 5, 7, 1, 0,
                  map_sigmoid, NULL, rng_u(rng));

  check_map2_case("map2_lrelu_ctx_small", 19, 23, 7, 5, 0, 0, map_leaky_relu,
                  &lrelu, rng_u(rng));
  check_map2_case("map2_lrelu_null_ctx", 19, 23, 5, 7, 1, 1, map_leaky_relu,
                  NULL, rng_u(rng));
  check_map2_case("map2_clamp_ctx_small", 19, 23, 7, 5, 0, 1, map_clamp,
                  &clamp_ctx, rng_u(rng));
  check_map2_case("map2_clamp_null_ctx", 19, 23, 5, 7, 1, 0, map_clamp, NULL,
                  rng_u(rng));

  // Large MT coverage (> 64K and > 512K elements).
  check_map2_case("map2_sigmoid_mt_512x512", 512, 512, 7, 5, 0, 0, map_sigmoid,
                  NULL, rng_u(rng));
  check_map2_case("map2_lrelu_mt_512x512", 512, 512, 7, 5, 0, 0, map_leaky_relu,
                  &lrelu, rng_u(rng));
  check_map2_case("map2_clamp_mt_512x512", 512, 512, 5, 7, 0, 0, map_clamp,
                  &clamp_ctx, rng_u(rng));
  check_map2_case("map2_sigmoid_mt_1024x600", 1024, 600, 7, 5, 0, 0,
                  map_sigmoid, NULL, rng_u(rng));
  check_map2_case("map2_sigmoid_mt_wide_8x20000", 8, 20000, 7, 5, 0, 0,
                  map_sigmoid, NULL, rng_u(rng));
  check_map2_case("map2_sigmoid_mt_trans_256x300", 256, 300, 5, 7, 1, 1,
                  map_sigmoid, NULL, rng_u(rng));
  check_map2_case("map2_sigmoid_mt_mixed_256x300", 256, 300, 7, 5, 0, 1,
                  map_sigmoid, NULL, rng_u(rng));

  // 3) Deterministic sequential order on mapMat2 (padded, transposed, mixed,
  //    and arbitrary double-non-1 stride).
  {
    const uint32_t R = 17, C = 23;
    const int layouts[3][2] = {{0, 0}, {1, 1}, {0, 1}};
    for (int k = 0; k < 3; ++k) {
      int d_tr = layouts[k][0], s_tr = layouts[k][1];
      uint32_t s_br = s_tr ? C : R, s_bc = s_tr ? R : C, s_st = s_bc + 5u;
      uint32_t d_br = d_tr ? C : R, d_bc = d_tr ? R : C, d_st = d_bc + 7u;
      size_t s_tot = (size_t)(s_br + 1u) * s_st + 1u;
      size_t d_tot = (size_t)(d_br + 1u) * d_st + 1u;

      float *sb = (float *)malloc(s_tot * sizeof(float));
      float *sbak = (float *)malloc(s_tot * sizeof(float));
      float *db = (float *)malloc(d_tot * sizeof(float));
      float *seq_exp = (float *)malloc((size_t)R * C * sizeof(float));
      for (size_t idx = 0; idx < s_tot; ++idx)
        sb[idx] = SENTINEL;
      for (size_t idx = 0; idx < d_tot; ++idx)
        db[idx] = SENTINEL;

      Mat2 s_base = {s_br, s_bc, s_st, 1u, sb};
      Mat2 d_base = {d_br, d_bc, d_st, 1u, db};
      Mat2 S = s_tr ? transposeMat2(&s_base) : s_base;
      Mat2 D = d_tr ? transposeMat2(&d_base) : d_base;
      fill_rand(&S, rng);
      memcpy(sbak, sb, s_tot * sizeof(float));

      double exp_sum = 0.0;
      for (uint32_t i = 0; i < R; ++i) {
        for (uint32_t j = 0; j < C; ++j) {
          float v = get_elem(&S, i, j);
          seq_exp[(size_t)i * C + j] = v;
          exp_sum += (double)v;
        }
      }

      MapOrderCtx mc = {seq_exp, 0u, R * C, 0.0, 0};
      mapMat2(&D, &S, map_seq_order, &mc);

      if (mc.order_errors != 0 || mc.count != R * C ||
          !finite_close(mc.sum, exp_sum, 1e-12)) {
        fprintf(stderr,
                "FAIL [map2_order k=%d]: errs=%d cnt=%u exp=%u sum=%.9g "
                "exp_sum=%.9g\n",
                k, mc.order_errors, mc.count, R * C, mc.sum, exp_sum);
        ++g_failures;
      }
      if (memcmp(sb, sbak, s_tot * sizeof(float)) != 0) {
        fprintf(stderr, "FAIL [map2_order k=%d]: src modified\n", k);
        ++g_failures;
      }
      int errs = 0;
      for (uint32_t i = 0; i < R && errs < 3; ++i) {
        for (uint32_t j = 0; j < C && errs < 3; ++j) {
          float exp = seq_exp[(size_t)i * C + j] + (float)(i * C + j) * 0.125f;
          float got = get_elem(&D, i, j);
          if (!float_bits_eq(got, exp)) {
            check_fail("map2_order_val", got, exp, i, j);
            ++errs;
          }
        }
      }
      check_padded_sentinels("map2_order_sent", db, d_br, d_bc, d_st, d_tot,
                             SENTINEL);

      free(sb);
      free(sbak);
      free(db);
      free(seq_exp);
    }

    // Sequential order on arbitrary double-non-1 stride.
    const uint32_t AR = 11, AC = 13, rs = 3, cs = AR * rs + 4;
    size_t cap = (size_t)AR * rs + (size_t)AC * cs + 8u;
    float *sb = (float *)malloc(cap * sizeof(float));
    float *sbak = (float *)malloc(cap * sizeof(float));
    float *db = (float *)malloc(cap * sizeof(float));
    unsigned char *in_view = (unsigned char *)calloc(cap, 1);
    float *seq_exp = (float *)malloc((size_t)AR * AC * sizeof(float));
    for (size_t idx = 0; idx < cap; ++idx) {
      sb[idx] = SENTINEL;
      db[idx] = SENTINEL;
    }
    for (uint32_t i = 0; i < AR; ++i)
      for (uint32_t j = 0; j < AC; ++j)
        in_view[(size_t)i * rs + (size_t)j * cs] = 1;

    Mat2 S = {AR, AC, rs, cs, sb};
    Mat2 D = {AR, AC, rs, cs, db};
    fill_rand(&S, rng);
    memcpy(sbak, sb, cap * sizeof(float));
    double exp_sum = 0.0;
    for (uint32_t i = 0; i < AR; ++i) {
      for (uint32_t j = 0; j < AC; ++j) {
        float v = get_elem(&S, i, j);
        seq_exp[(size_t)i * AC + j] = v;
        exp_sum += (double)v;
      }
    }

    MapOrderCtx mc = {seq_exp, 0u, AR * AC, 0.0, 0};
    mapMat2(&D, &S, map_seq_order, &mc);
    if (mc.order_errors != 0 || mc.count != AR * AC ||
        !finite_close(mc.sum, exp_sum, 1e-12)) {
      fprintf(stderr, "FAIL [map2_order_arb]: errs=%d cnt=%u\n",
              mc.order_errors, mc.count);
      ++g_failures;
    }
    if (memcmp(sb, sbak, cap * sizeof(float)) != 0) {
      fprintf(stderr, "FAIL [map2_order_arb]: src modified\n");
      ++g_failures;
    }
    for (uint32_t i = 0; i < AR; ++i) {
      for (uint32_t j = 0; j < AC; ++j) {
        float exp = seq_exp[(size_t)i * AC + j] + (float)(i * AC + j) * 0.125f;
        if (!float_bits_eq(get_elem(&D, i, j), exp)) {
          check_fail("map2_order_arb_val", get_elem(&D, i, j), exp, i, j);
          break;
        }
      }
    }
    for (size_t idx = 0; idx < cap; ++idx) {
      if (!in_view[idx] && !float_bits_eq(db[idx], SENTINEL)) {
        check_fail("map2_order_arb_sent", db[idx], SENTINEL, (uint32_t)idx, 0);
        break;
      }
    }
    free(sb);
    free(sbak);
    free(db);
    free(in_view);
    free(seq_exp);
  }

  // 4) In-place transform (dst == src): mapMat2 and mapMat2Parallel on small
  //    and large (512 x 512, transposed) views.
  check_map2_inplace_case("map2_inplace_seq_small", 17, 23, 5, 0, 0,
                          rng_u(rng));
  check_map2_inplace_case("map2_inplace_par_small", 17, 23, 5, 0, 1,
                          rng_u(rng));
  check_map2_inplace_case("map2_inplace_seq_trans", 19, 23, 5, 1, 0,
                          rng_u(rng));
  check_map2_inplace_case("map2_inplace_par_trans", 19, 23, 5, 1, 1,
                          rng_u(rng));
  check_map2_inplace_case("map2_inplace_seq_512x512", 512, 512, 7, 0, 0,
                          rng_u(rng));
  check_map2_inplace_case("map2_inplace_par_512x512", 512, 512, 7, 0, 1,
                          rng_u(rng));
  check_map2_inplace_case("map2_inplace_par_trans_mt", 260, 300, 5, 1, 1,
                          rng_u(rng));

  // 5) Multi-threaded arbitrary double-non-1 strides (260 x 260 > 64K) with
  //    non-view sentinel checks and in-place check.
  {
    const uint32_t R = 260, C = 260, rs = 2, cs = R * rs + 3;
    size_t cap = (size_t)R * rs + (size_t)C * cs + 8u;
    float *sb = (float *)malloc(cap * sizeof(float));
    float *sbak = (float *)malloc(cap * sizeof(float));
    float *seq_buf = (float *)malloc(cap * sizeof(float));
    float *par_buf = (float *)malloc(cap * sizeof(float));
    unsigned char *in_view = (unsigned char *)calloc(cap, 1);
    for (size_t idx = 0; idx < cap; ++idx) {
      sb[idx] = SENTINEL;
      seq_buf[idx] = SENTINEL;
      par_buf[idx] = SENTINEL;
    }
    for (uint32_t i = 0; i < R; ++i)
      for (uint32_t j = 0; j < C; ++j)
        in_view[(size_t)i * rs + (size_t)j * cs] = 1;

    Mat2 S = {R, C, rs, cs, sb};
    Mat2 Z_seq = {R, C, rs, cs, seq_buf};
    Mat2 Z_par = {R, C, rs, cs, par_buf};
    HashInitCtx hc = {rng_u(rng), -6.0f, 6.0f};
    initMat2Parallel(&S, hash_coord_init, &hc);
    memcpy(sbak, sb, cap * sizeof(float));

    mapMat2(&Z_seq, &S, map_sigmoid, NULL);
    mapMat2Parallel(&Z_par, &S, map_sigmoid, NULL);
    if (memcmp(sb, sbak, cap * sizeof(float)) != 0) {
      fprintf(stderr, "FAIL [map2_arb_mt]: src modified\n");
      ++g_failures;
    }

    int errs = 0;
    for (uint32_t i = 0; i < R && errs < 3; ++i) {
      for (uint32_t j = 0; j < C && errs < 3; ++j) {
        float exp = map_sigmoid(get_elem(&S, i, j), NULL);
        float g_seq = get_elem(&Z_seq, i, j);
        float g_par = get_elem(&Z_par, i, j);
        if (!float_bits_eq(g_seq, exp) || !float_bits_eq(g_par, g_seq)) {
          check_fail("map2_arb_mt", g_par, exp, i, j);
          ++errs;
        }
      }
    }
    for (size_t idx = 0; idx < cap; ++idx) {
      if (!in_view[idx] && (!float_bits_eq(seq_buf[idx], SENTINEL) ||
                            !float_bits_eq(par_buf[idx], SENTINEL))) {
        check_fail("map2_arb_mt_sentinel", par_buf[idx], SENTINEL,
                   (uint32_t)idx, 0);
        break;
      }
    }

    // In-place parallel map on arbitrary stride (> 64K).
    mapMat2Parallel(&S, &S, map_sigmoid, NULL);
    errs = 0;
    for (uint32_t i = 0; i < R && errs < 3; ++i) {
      for (uint32_t j = 0; j < C && errs < 3; ++j) {
        float got = get_elem(&S, i, j);
        float exp = get_elem(&Z_seq, i, j);
        if (!float_bits_eq(got, exp)) {
          check_fail("map2_arb_mt_inplace", got, exp, i, j);
          ++errs;
        }
      }
    }
    for (size_t idx = 0; idx < cap; ++idx) {
      if (!in_view[idx] && !float_bits_eq(sb[idx], SENTINEL)) {
        check_fail("map2_arb_mt_inplace_sentinel", sb[idx], SENTINEL,
                   (uint32_t)idx, 0);
        break;
      }
    }

    free(in_view);
    free(sb);
    free(sbak);
    free(seq_buf);
    free(par_buf);
  }
}

static void check_submat2_sentinels(const char *name, const float *buf,
                                    uint32_t p_rows, uint32_t p_stride,
                                    size_t total, uint32_t r0, uint32_t c0,
                                    uint32_t h, uint32_t w, float sentinel) {
  int errs = 0;
  for (size_t idx = 0; idx < total && errs < 3; ++idx) {
    int inside = 0;
    if (idx < (size_t)p_rows * p_stride) {
      uint32_t r = (uint32_t)(idx / p_stride);
      uint32_t c = (uint32_t)(idx % p_stride);
      if (r >= r0 && r < r0 + h && c >= c0 && c < c0 + w)
        inside = 1;
    }
    if (!inside && !float_bits_eq(buf[idx], sentinel)) {
      check_fail(name, buf[idx], sentinel, (uint32_t)(idx / p_stride),
                 (uint32_t)(idx % p_stride));
      ++errs;
    }
  }
}

static void test_submat2_composition(Rng *rng) {
  const uint32_t P_ROWS = 40u, P_COLS = 44u, P_PAD = 5u;
  const uint32_t P_STRIDE = P_COLS + P_PAD;
  const size_t P_TOTAL = (size_t)(P_ROWS + 1u) * P_STRIDE + 1u;
  const float SENT_A = 11111.125f;
  const float SENT_B = 22222.25f;
  const float SENT_C = 33333.375f;
  const float SENT_D = 44444.5f;

  const uint32_t M = 17u, N = 19u, K = 21u;

  float *a_buf = (float *)malloc(P_TOTAL * sizeof(float));
  float *b_buf = (float *)malloc(P_TOTAL * sizeof(float));
  float *c_buf = (float *)malloc(P_TOTAL * sizeof(float));
  float *d_buf = (float *)malloc(P_TOTAL * sizeof(float));
  float *d_bak = (float *)malloc(P_TOTAL * sizeof(float));
  double *ref = (double *)calloc((size_t)M * N, sizeof(double));

  for (size_t idx = 0; idx < P_TOTAL; ++idx) {
    a_buf[idx] = SENT_A;
    b_buf[idx] = SENT_B;
    c_buf[idx] = SENT_C;
    d_buf[idx] = SENT_D;
  }

  Mat2 A_parent = {P_ROWS, P_COLS, P_STRIDE, 1u, a_buf};
  Mat2 B_parent = {P_ROWS, P_COLS, P_STRIDE, 1u, b_buf};
  Mat2 C_parent = {P_ROWS, P_COLS, P_STRIDE, 1u, c_buf};
  Mat2 D_parent = {P_ROWS, P_COLS, P_STRIDE, 1u, d_buf};

  Mat2 subA = subMat2(&A_parent, 5u, 7u, M, K);
  Mat2 subB = subMat2(&B_parent, 3u, 6u, K, N);
  Mat2 subC = subMat2(&C_parent, 4u, 8u, M, N);
  Mat2 subD = subMat2(&D_parent, 6u, 5u, M, N);

  // 1) fillMat2 on subC
  fillMat2(&subC, 2.5f);
  for (uint32_t i = 0; i < M; ++i) {
    for (uint32_t j = 0; j < N; ++j) {
      float got = get_elem(&subC, i, j);
      if (!float_bits_eq(got, 2.5f) ||
          !float_bits_eq(get_elem(&C_parent, 4u + i, 8u + j), 2.5f)) {
        check_fail("sub2_fill", got, 2.5f, i, j);
        break;
      }
    }
  }
  check_submat2_sentinels("sub2_fill_sent", c_buf, P_ROWS, P_STRIDE, P_TOTAL,
                          4u, 8u, M, N, SENT_C);

  // 2) initMat2 on subA & subD, initMat2Parallel on subB
  HashInitCtx hcA = {rng_u(rng), -2.0f, 2.0f};
  HashInitCtx hcB = {rng_u(rng), -2.0f, 2.0f};
  HashInitCtx hcD = {rng_u(rng), -2.0f, 2.0f};
  initMat2(&subA, hash_coord_init, &hcA);
  initMat2Parallel(&subB, hash_coord_init, &hcB);
  initMat2(&subD, hash_coord_init, &hcD);

  for (uint32_t i = 0; i < M; ++i) {
    for (uint32_t k = 0; k < K; ++k) {
      float exp = hash_coord_init(i, k, &hcA);
      if (!float_bits_eq(get_elem(&subA, i, k), exp)) {
        check_fail("sub2_initA", get_elem(&subA, i, k), exp, i, k);
        break;
      }
    }
  }
  for (uint32_t k = 0; k < K; ++k) {
    for (uint32_t j = 0; j < N; ++j) {
      float exp = hash_coord_init(k, j, &hcB);
      if (!float_bits_eq(get_elem(&subB, k, j), exp)) {
        check_fail("sub2_initB_par", get_elem(&subB, k, j), exp, k, j);
        break;
      }
    }
  }
  for (uint32_t i = 0; i < M; ++i) {
    for (uint32_t j = 0; j < N; ++j) {
      float exp = hash_coord_init(i, j, &hcD);
      if (!float_bits_eq(get_elem(&subD, i, j), exp)) {
        check_fail("sub2_initD", get_elem(&subD, i, j), exp, i, j);
        break;
      }
    }
  }
  check_submat2_sentinels("sub2_initA_sent", a_buf, P_ROWS, P_STRIDE, P_TOTAL,
                          5u, 7u, M, K, SENT_A);
  check_submat2_sentinels("sub2_initB_sent", b_buf, P_ROWS, P_STRIDE, P_TOTAL,
                          3u, 6u, K, N, SENT_B);
  check_submat2_sentinels("sub2_initD_sent", d_buf, P_ROWS, P_STRIDE, P_TOTAL,
                          6u, 5u, M, N, SENT_D);
  memcpy(d_bak, d_buf, P_TOTAL * sizeof(float));

  // 3) mulMat2 & gemmMat2 (fused D and in-place D == C) on subMat2 views
  {
    const float tol_mul = 1e-4f * (1.0f + sqrtf((float)K) * 2.0f);
    const float tol_gemm = 1e-4f * (1.0f + sqrtf((float)K) * 2.5f);

    fillMat2(&subC, NAN);
    ref_gemm(ref, &subA, &subB, 1.0f, NULL, 0.0f, M, N, K);
    mulMat2(&subC, &subA, &subB);
    int errs = 0;
    for (uint32_t i = 0; i < M && errs < 3; ++i) {
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        float got = get_elem(&subC, i, j);
        float exp = (float)ref[(size_t)i * N + j];
        if (!finite_close(got, exp, tol_mul)) {
          check_fail("sub2_mul", got, exp, i, j);
          ++errs;
        }
      }
    }
    check_submat2_sentinels("sub2_mul_sent", c_buf, P_ROWS, P_STRIDE, P_TOTAL,
                            4u, 8u, M, N, SENT_C);

    ref_gemm(ref, &subA, &subB, 1.5f, &subD, -0.5f, M, N, K);
    gemmMat2(&subC, &subA, &subB, 1.5f, &subD, -0.5f);
    errs = 0;
    for (uint32_t i = 0; i < M && errs < 3; ++i) {
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        float got = get_elem(&subC, i, j);
        float exp = (float)ref[(size_t)i * N + j];
        if (!finite_close(got, exp, tol_gemm)) {
          check_fail("sub2_gemm", got, exp, i, j);
          ++errs;
        }
      }
    }
    check_submat2_sentinels("sub2_gemm_sent", c_buf, P_ROWS, P_STRIDE, P_TOTAL,
                            4u, 8u, M, N, SENT_C);
    if (memcmp(d_buf, d_bak, P_TOTAL * sizeof(float)) != 0) {
      fprintf(stderr, "FAIL [sub2_gemm]: D_parent modified\n");
      ++g_failures;
    }

    // In-place accumulate D == C on subC
    ref_gemm(ref, &subA, &subB, -0.5f, &subC, 0.75f, M, N, K);
    gemmMat2(&subC, &subA, &subB, -0.5f, &subC, 0.75f);
    errs = 0;
    for (uint32_t i = 0; i < M && errs < 3; ++i) {
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        float got = get_elem(&subC, i, j);
        float exp = (float)ref[(size_t)i * N + j];
        if (!finite_close(got, exp, tol_gemm)) {
          check_fail("sub2_gemm_inplace", got, exp, i, j);
          ++errs;
        }
      }
    }
    check_submat2_sentinels("sub2_gemm_inplace_sent", c_buf, P_ROWS, P_STRIDE,
                            P_TOTAL, 4u, 8u, M, N, SENT_C);
  }

  // 4) addMat2, addMat2InPlace, axpyMat2 on subMat2 views
  {
    addMat2(&subC, &subD, &subD);
    int errs = 0;
    for (uint32_t i = 0; i < M && errs < 3; ++i) {
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        float exp = get_elem(&subD, i, j) + get_elem(&subD, i, j);
        float got = get_elem(&subC, i, j);
        if (!finite_close(got, exp, 1e-6f)) {
          check_fail("sub2_add", got, exp, i, j);
          ++errs;
        }
      }
    }
    check_submat2_sentinels("sub2_add_sent", c_buf, P_ROWS, P_STRIDE, P_TOTAL,
                            4u, 8u, M, N, SENT_C);

    addMat2InPlace(&subC, &subD);
    errs = 0;
    for (uint32_t i = 0; i < M && errs < 3; ++i) {
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        float exp = 3.0f * get_elem(&subD, i, j);
        float got = get_elem(&subC, i, j);
        if (!finite_close(got, exp, 1e-5f)) {
          check_fail("sub2_add_inplace", got, exp, i, j);
          ++errs;
        }
      }
    }
    check_submat2_sentinels("sub2_add_inplace_sent", c_buf, P_ROWS, P_STRIDE,
                            P_TOTAL, 4u, 8u, M, N, SENT_C);

    axpyMat2(&subC, -0.25f, &subD);
    errs = 0;
    for (uint32_t i = 0; i < M && errs < 3; ++i) {
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        float exp = 2.75f * get_elem(&subD, i, j);
        float got = get_elem(&subC, i, j);
        if (!finite_close(got, exp, 1e-5f)) {
          check_fail("sub2_axpy", got, exp, i, j);
          ++errs;
        }
      }
    }
    check_submat2_sentinels("sub2_axpy_sent", c_buf, P_ROWS, P_STRIDE, P_TOTAL,
                            4u, 8u, M, N, SENT_C);
    if (memcmp(d_buf, d_bak, P_TOTAL * sizeof(float)) != 0) {
      fprintf(stderr, "FAIL [sub2_ew]: D_parent modified\n");
      ++g_failures;
    }
  }

  // 5) mapMat2 & mapMat2Parallel on subMat2 views (verify subD untouched)
  {
    mapMat2(&subC, &subD, map_sigmoid, NULL);
    int errs = 0;
    for (uint32_t i = 0; i < M && errs < 3; ++i) {
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        float exp = map_sigmoid(get_elem(&subD, i, j), NULL);
        float got = get_elem(&subC, i, j);
        if (!float_bits_eq(got, exp)) {
          check_fail("sub2_map", got, exp, i, j);
          ++errs;
        }
      }
    }
    if (memcmp(d_buf, d_bak, P_TOTAL * sizeof(float)) != 0) {
      fprintf(stderr, "FAIL [sub2_map]: D_parent modified\n");
      ++g_failures;
    }
    check_submat2_sentinels("sub2_map_sent", c_buf, P_ROWS, P_STRIDE, P_TOTAL,
                            4u, 8u, M, N, SENT_C);

    fillMat2(&subC, -99.0f);
    mapMat2Parallel(&subC, &subD, map_sigmoid, NULL);
    errs = 0;
    for (uint32_t i = 0; i < M && errs < 3; ++i) {
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        float exp = map_sigmoid(get_elem(&subD, i, j), NULL);
        float got = get_elem(&subC, i, j);
        if (!float_bits_eq(got, exp)) {
          check_fail("sub2_map_par", got, exp, i, j);
          ++errs;
        }
      }
    }
    if (memcmp(d_buf, d_bak, P_TOTAL * sizeof(float)) != 0) {
      fprintf(stderr, "FAIL [sub2_map_par]: D_parent modified\n");
      ++g_failures;
    }
    check_submat2_sentinels("sub2_map_par_sent", c_buf, P_ROWS, P_STRIDE,
                            P_TOTAL, 4u, 8u, M, N, SENT_C);
  }

  // 6) Chained composition: transposeMat2(subMat2(...)) for both input and
  //    output, plus commutativity with subMat2(transposeMat2(...)).
  {
    for (size_t idx = 0; idx < P_TOTAL; ++idx)
      a_buf[idx] = SENT_A;
    Mat2 subA_t_src = subMat2(&A_parent, 2u, 3u, K, M);
    HashInitCtx hcAT = {rng_u(rng), -2.0f, 2.0f};
    initMat2(&subA_t_src, hash_coord_init, &hcAT);
    check_submat2_sentinels("sub2_at_src_sent", a_buf, P_ROWS, P_STRIDE,
                            P_TOTAL, 2u, 3u, K, M, SENT_A);

    Mat2 subAT = transposeMat2(&subA_t_src);
    const float tol_mul = 1e-4f * (1.0f + sqrtf((float)K) * 2.0f);
    const float tol_gemm = 1e-4f * (1.0f + sqrtf((float)K) * 2.5f);

    // Transposed subMat2 input into normal subMat2 output
    fillMat2(&subC, NAN);
    ref_gemm(ref, &subAT, &subB, 1.0f, NULL, 0.0f, M, N, K);
    mulMat2(&subC, &subAT, &subB);
    int errs = 0;
    for (uint32_t i = 0; i < M && errs < 3; ++i) {
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        float got = get_elem(&subC, i, j);
        float exp = (float)ref[(size_t)i * N + j];
        if (!finite_close(got, exp, tol_mul)) {
          check_fail("sub2_chain_mul_AT", got, exp, i, j);
          ++errs;
        }
      }
    }
    check_submat2_sentinels("sub2_chain_mul_AT_sent", c_buf, P_ROWS, P_STRIDE,
                            P_TOTAL, 4u, 8u, M, N, SENT_C);
    check_submat2_sentinels("sub2_chain_at_sent", a_buf, P_ROWS, P_STRIDE,
                            P_TOTAL, 2u, 3u, K, M, SENT_A);

    // Transposed subMat2 output: transposeMat2(subMat2(&C_parent, 5, 6, N, M))
    for (size_t idx = 0; idx < P_TOTAL; ++idx)
      c_buf[idx] = SENT_C;
    Mat2 subC_t_raw = subMat2(&C_parent, 5u, 6u, N, M);
    Mat2 subCT = transposeMat2(&subC_t_raw);

    // Verify subMat2(transposeMat2(C_parent), 6, 5, M, N) matches subCT
    Mat2 C_parent_T = transposeMat2(&C_parent);
    Mat2 sub_of_CT = subMat2(&C_parent_T, 6u, 5u, M, N);
    if (sub_of_CT.rows != subCT.rows || sub_of_CT.cols != subCT.cols ||
        sub_of_CT.row_stride != subCT.row_stride ||
        sub_of_CT.col_stride != subCT.col_stride ||
        sub_of_CT.data != subCT.data) {
      fprintf(stderr, "FAIL [sub2_transpose_commute]: view mismatch\n");
      ++g_failures;
    }

    // mapMat2 & mapMat2Parallel onto transposed subMat2 output
    mapMat2(&subCT, &subD, map_sigmoid, NULL);
    errs = 0;
    for (uint32_t i = 0; i < M && errs < 3; ++i) {
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        float exp = map_sigmoid(get_elem(&subD, i, j), NULL);
        float got = get_elem(&subCT, i, j);
        if (!float_bits_eq(got, exp) ||
            !float_bits_eq(get_elem(&C_parent, 5u + j, 6u + i), exp)) {
          check_fail("sub2_chain_map_subCT", got, exp, i, j);
          ++errs;
        }
      }
    }
    if (memcmp(d_buf, d_bak, P_TOTAL * sizeof(float)) != 0) {
      fprintf(stderr, "FAIL [sub2_chain_map_subCT]: D_parent modified\n");
      ++g_failures;
    }
    check_submat2_sentinels("sub2_chain_map_subCT_sent", c_buf, P_ROWS,
                            P_STRIDE, P_TOTAL, 5u, 6u, N, M, SENT_C);

    fillMat2(&subCT, -7.25f);
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        if (!float_bits_eq(get_elem(&subCT, i, j), -7.25f)) {
          check_fail("sub2_chain_fill_subCT", get_elem(&subCT, i, j), -7.25f, i,
                     j);
          break;
        }
      }
    }
    check_submat2_sentinels("sub2_chain_fill_subCT_sent", c_buf, P_ROWS,
                            P_STRIDE, P_TOTAL, 5u, 6u, N, M, SENT_C);

    mapMat2Parallel(&subCT, &subD, map_sigmoid, NULL);
    errs = 0;
    for (uint32_t i = 0; i < M && errs < 3; ++i) {
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        float exp = map_sigmoid(get_elem(&subD, i, j), NULL);
        float got = get_elem(&subCT, i, j);
        if (!float_bits_eq(got, exp)) {
          check_fail("sub2_chain_map_par_subCT", got, exp, i, j);
          ++errs;
        }
      }
    }
    check_submat2_sentinels("sub2_chain_map_par_subCT_sent", c_buf, P_ROWS,
                            P_STRIDE, P_TOTAL, 5u, 6u, N, M, SENT_C);

    // mulMat2, gemmMat2, addMat2, addMat2InPlace, axpyMat2, initMat2* on subCT
    ref_gemm(ref, &subAT, &subB, 1.0f, NULL, 0.0f, M, N, K);
    mulMat2(&subCT, &subAT, &subB);
    errs = 0;
    for (uint32_t i = 0; i < M && errs < 3; ++i) {
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        float got = get_elem(&subCT, i, j);
        float exp = (float)ref[(size_t)i * N + j];
        if (!finite_close(got, exp, tol_mul)) {
          check_fail("sub2_chain_mul_subCT", got, exp, i, j);
          ++errs;
        }
      }
    }
    check_submat2_sentinels("sub2_chain_mul_subCT_sent", c_buf, P_ROWS,
                            P_STRIDE, P_TOTAL, 5u, 6u, N, M, SENT_C);

    ref_gemm(ref, &subAT, &subB, 1.5f, &subD, -0.5f, M, N, K);
    gemmMat2(&subCT, &subAT, &subB, 1.5f, &subD, -0.5f);
    errs = 0;
    for (uint32_t i = 0; i < M && errs < 3; ++i) {
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        float got = get_elem(&subCT, i, j);
        float exp = (float)ref[(size_t)i * N + j];
        if (!finite_close(got, exp, tol_gemm)) {
          check_fail("sub2_chain_gemm_subCT", got, exp, i, j);
          ++errs;
        }
      }
    }
    check_submat2_sentinels("sub2_chain_gemm_subCT_sent", c_buf, P_ROWS,
                            P_STRIDE, P_TOTAL, 5u, 6u, N, M, SENT_C);

    addMat2(&subCT, &subD, &subD);
    addMat2InPlace(&subCT, &subD);
    axpyMat2(&subCT, -0.25f, &subD);
    errs = 0;
    for (uint32_t i = 0; i < M && errs < 3; ++i) {
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        float exp = 2.75f * get_elem(&subD, i, j);
        float got = get_elem(&subCT, i, j);
        if (!finite_close(got, exp, 1e-5f)) {
          check_fail("sub2_chain_ew_subCT", got, exp, i, j);
          ++errs;
        }
      }
    }
    check_submat2_sentinels("sub2_chain_ew_subCT_sent", c_buf, P_ROWS, P_STRIDE,
                            P_TOTAL, 5u, 6u, N, M, SENT_C);

    initMat2(&subCT, hash_coord_init, &hcA);
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        float exp = hash_coord_init(i, j, &hcA);
        if (!float_bits_eq(get_elem(&subCT, i, j), exp)) {
          check_fail("sub2_chain_init_subCT", get_elem(&subCT, i, j), exp, i,
                     j);
          break;
        }
      }
    }
    check_submat2_sentinels("sub2_chain_init_subCT_sent", c_buf, P_ROWS,
                            P_STRIDE, P_TOTAL, 5u, 6u, N, M, SENT_C);

    initMat2Parallel(&subCT, hash_coord_init, &hcB);
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        float exp = hash_coord_init(i, j, &hcB);
        if (!float_bits_eq(get_elem(&subCT, i, j), exp)) {
          check_fail("sub2_chain_init_par_subCT", get_elem(&subCT, i, j), exp,
                     i, j);
          break;
        }
      }
    }
    check_submat2_sentinels("sub2_chain_init_par_subCT_sent", c_buf, P_ROWS,
                            P_STRIDE, P_TOTAL, 5u, 6u, N, M, SENT_C);
  }

  // 7) Multi-threaded threshold subMat2 (> 64K elements) for initMat2Parallel
  //    and mapMat2Parallel with surrounding parent sentinel checks.
  {
    const uint32_t MP_R = 280u, MP_C = 284u, MP_PAD = 5u;
    const uint32_t MP_ST = MP_C + MP_PAD;
    const size_t MP_TOT = (size_t)(MP_R + 1u) * MP_ST + 1u;
    const uint32_t SR = 260u, SC = 260u;

    float *ms_buf = (float *)malloc(MP_TOT * sizeof(float));
    float *ms_bak = (float *)malloc(MP_TOT * sizeof(float));
    float *md_buf = (float *)malloc(MP_TOT * sizeof(float));
    for (size_t idx = 0; idx < MP_TOT; ++idx) {
      ms_buf[idx] = SENT_A;
      md_buf[idx] = SENT_C;
    }
    Mat2 ms_parent = {MP_R, MP_C, MP_ST, 1u, ms_buf};
    Mat2 md_parent = {MP_R, MP_C, MP_ST, 1u, md_buf};
    Mat2 mt_src = subMat2(&ms_parent, 9u, 11u, SR, SC);
    Mat2 mt_dst = subMat2(&md_parent, 7u, 13u, SR, SC);

    HashInitCtx hcMt = {rng_u(rng), -4.0f, 4.0f};
    initMat2Parallel(&mt_src, hash_coord_init, &hcMt);
    check_submat2_sentinels("sub2_mt_init_sent", ms_buf, MP_R, MP_ST, MP_TOT,
                            9u, 11u, SR, SC, SENT_A);
    memcpy(ms_bak, ms_buf, MP_TOT * sizeof(float));

    fillMat2(&mt_dst, 4.25f);
    check_submat2_sentinels("sub2_mt_fill_sent", md_buf, MP_R, MP_ST, MP_TOT,
                            7u, 13u, SR, SC, SENT_C);

    mapMat2Parallel(&mt_dst, &mt_src, map_sigmoid, NULL);
    int errs = 0;
    for (uint32_t i = 0; i < SR && errs < 3; ++i) {
      for (uint32_t j = 0; j < SC && errs < 3; ++j) {
        float exp = map_sigmoid(hash_coord_init(i, j, &hcMt), NULL);
        float got = get_elem(&mt_dst, i, j);
        if (!float_bits_eq(got, exp)) {
          check_fail("sub2_mt_map_par", got, exp, i, j);
          ++errs;
        }
      }
    }
    if (memcmp(ms_buf, ms_bak, MP_TOT * sizeof(float)) != 0) {
      fprintf(stderr, "FAIL [sub2_mt_map_par]: src parent modified\n");
      ++g_failures;
    }
    check_submat2_sentinels("sub2_mt_map_par_sent", md_buf, MP_R, MP_ST, MP_TOT,
                            7u, 13u, SR, SC, SENT_C);

    free(ms_buf);
    free(ms_bak);
    free(md_buf);
  }

  free(a_buf);
  free(b_buf);
  free(c_buf);
  free(d_buf);
  free(d_bak);
  free(ref);
}

typedef struct {
  Rng *rng;
  float lo;
  float hi;
} RangeInitCtx;

static float rand_range_init(uint32_t row, uint32_t col, void *ctx) {
  (void)row;
  (void)col;
  RangeInitCtx *rc = (RangeInitCtx *)ctx;
  return rc->lo + rng_f(rc->rng) * (rc->hi - rc->lo);
}

typedef struct {
  Rng *rng;
  int32_t lo;
  int32_t hi;
} IntRangeInitCtx;

static float rand_int_init(uint32_t row, uint32_t col, void *ctx) {
  (void)row;
  (void)col;
  IntRangeInitCtx *ic = (IntRangeInitCtx *)ctx;
  uint32_t span = (uint32_t)(ic->hi - ic->lo + 1);
  int32_t v = ic->lo + (int32_t)(rng_u(ic->rng) % span);
  return (float)v;
}

typedef struct {
  Rng *rng;
  uint32_t K;
  float mag;
} CancelInitCtx;

static float cancel_a_init(uint32_t row, uint32_t col, void *ctx) {
  CancelInitCtx *cc = (CancelInitCtx *)ctx;
  // Even rows cancel every adjacent k pair; odd rows cancel across the K/2
  // midpoint (crossing the MATMUL_KC = 384 pc-block boundary when K > 384).
  float sign;
  if ((row & 1u) == 0u)
    sign = ((col & 1u) == 0u) ? 1.0f : -1.0f;
  else
    sign = (col < cc->K / 2u) ? 1.0f : -1.0f;
  return sign * cc->mag + (rng_f(cc->rng) * 2.0f - 1.0f);
}

static float cancel_b_init(uint32_t row, uint32_t col, void *ctx) {
  (void)row;
  (void)col;
  CancelInitCtx *cc = (CancelInitCtx *)ctx;
  return cc->mag + (rng_f(cc->rng) * 2.0f - 1.0f);
}

static void ref_gemm_bounds(double *ref, double *abs_bound, const Mat2 *A,
                            const Mat2 *B, float alpha, const Mat2 *D,
                            float beta, uint32_t M, uint32_t N, uint32_t K) {
  const double d_alpha = (double)alpha;
  const double abs_alpha = fabs(d_alpha);
  const double d_beta = (double)beta;
  const double abs_beta = fabs(d_beta);
  const int has_d = (D != NULL && beta != 0.0f);
  const uint32_t a_cs = A->col_stride;
  const uint32_t b_rs = B->row_stride;

  for (uint32_t i = 0; i < M; ++i) {
    const float *a_row = A->data + (size_t)i * A->row_stride;
    for (uint32_t j = 0; j < N; ++j) {
      double dot = 0.0;
      double abs_dot = 0.0;
      if (alpha != 0.0f) {
        const float *b_col = B->data + (size_t)j * B->col_stride;
        for (uint32_t k = 0; k < K; ++k) {
          double av = (double)a_row[(size_t)k * a_cs];
          double bv = (double)b_col[(size_t)k * b_rs];
          dot += av * bv;
          abs_dot += fabs(av) * fabs(bv);
        }
      }
      double r = (alpha != 0.0f) ? (d_alpha * dot) : 0.0;
      double ab = (alpha != 0.0f) ? (abs_alpha * abs_dot) : 0.0;
      if (has_d) {
        double dv = (double)get_elem(D, i, j);
        r += d_beta * dv;
        ab += abs_beta * fabs(dv);
      }
      ref[(size_t)i * N + j] = r;
      abs_bound[(size_t)i * N + j] = ab;
    }
  }
}

static void verify_gemm_precision_case(
    const char *name, uint32_t M, uint32_t N, uint32_t K, int transA,
    int transB, int transC, int transD, int d_mode, float alpha, float beta,
    Mat2InitFn initA, void *ctxA, Mat2InitFn initB, void *ctxB,
    Mat2InitFn initD, void *ctxD, int exact_match) {
  const uint32_t pad = 7;
  const float SENTINEL = 12345.625f;

  uint32_t a_s_rows = transA ? K : M;
  uint32_t a_s_cols = transA ? M : K;
  uint32_t a_stride = a_s_cols + pad;
  float *a_buf =
      (float *)calloc((size_t)(a_s_rows + 1u) * a_stride + 1u, sizeof(float));

  uint32_t b_s_rows = transB ? N : K;
  uint32_t b_s_cols = transB ? K : N;
  uint32_t b_stride = b_s_cols + pad;
  float *b_buf =
      (float *)calloc((size_t)(b_s_rows + 1u) * b_stride + 1u, sizeof(float));

  uint32_t c_s_rows = transC ? N : M;
  uint32_t c_s_cols = transC ? M : N;
  uint32_t c_stride = c_s_cols + pad;
  size_t c_total = (size_t)(c_s_rows + 1u) * c_stride + 1u;
  float *c_buf = (float *)malloc(c_total * sizeof(float));
  for (size_t idx = 0; idx < c_total; ++idx)
    c_buf[idx] = SENTINEL;

  uint32_t d_s_rows = transD ? N : M;
  uint32_t d_s_cols = transD ? M : N;
  uint32_t d_stride = d_s_cols + pad;
  float *d_buf =
      (float *)calloc((size_t)(d_s_rows + 1u) * d_stride + 1u, sizeof(float));

  Mat2 A_base = {a_s_rows, a_s_cols, a_stride, 1u, a_buf};
  Mat2 B_base = {b_s_rows, b_s_cols, b_stride, 1u, b_buf};
  Mat2 C_base = {c_s_rows, c_s_cols, c_stride, 1u, c_buf};
  Mat2 D_base = {d_s_rows, d_s_cols, d_stride, 1u, d_buf};

  Mat2 A = transA ? transposeMat2(&A_base) : A_base;
  Mat2 B = transB ? transposeMat2(&B_base) : B_base;
  Mat2 C = transC ? transposeMat2(&C_base) : C_base;
  Mat2 D = transD ? transposeMat2(&D_base) : D_base;

  initMat2(&A, initA, ctxA);
  initMat2(&B, initB, ctxB);

  if (d_mode == 2) {
    initMat2(&C, initD, ctxD);
  } else {
    if (d_mode == 1 && initD)
      initMat2(&D, initD, ctxD);
    if (beta == 0.0f)
      fillMat2(&C, NAN);
  }

  const Mat2 *D_ptr = (d_mode == 0) ? NULL : (d_mode == 2 ? &C : &D);

  size_t mn = (size_t)M * N;
  double *ref = (double *)calloc(mn + 1u, sizeof(double));
  double *abs_bound = (double *)calloc(mn + 1u, sizeof(double));
  ref_gemm_bounds(ref, abs_bound, &A, &B, alpha, D_ptr, beta, M, N, K);

  if (alpha == 1.0f && d_mode == 0 && beta == 0.0f)
    mulMat2(&C, &A, &B);
  else
    gemmMat2(&C, &A, &B, alpha, D_ptr, beta);

  int local_err = 0;
  for (uint32_t i = 0; i < M && local_err < 3; ++i) {
    for (uint32_t j = 0; j < N && local_err < 3; ++j) {
      float got = get_elem(&C, i, j);
      double ref_v = ref[(size_t)i * N + j];
      if (exact_match) {
        if (isnan(got) || isinf(got) || got != (float)ref_v) {
          check_fail_tol(name, got, ref_v, 0.0, i, j);
          ++local_err;
        }
      } else {
        double tol = (double)(K + 4u) * (double)FLT_EPSILON *
                         abs_bound[(size_t)i * N + j] +
                     4.0 * (double)FLT_MIN;
        if (!finite_close((double)got, ref_v, tol)) {
          check_fail_tol(name, got, ref_v, tol, i, j);
          ++local_err;
        }
      }
    }
  }

  check_padded_sentinels(name, c_buf, c_s_rows, c_s_cols, c_stride, c_total,
                         SENTINEL);

  free(a_buf);
  free(b_buf);
  free(c_buf);
  free(d_buf);
  free(ref);
  free(abs_bound);
}

static void verify_gemm_1024_sampled(const char *name, int use_fused_d,
                                     float alpha, float beta, HashInitCtx ctxA,
                                     HashInitCtx ctxB, HashInitCtx ctxD,
                                     uint32_t c_pad) {
  const uint32_t N = 1024u;
  const float SENTINEL = 12345.625f;
  const uint32_t c_stride = N + c_pad;
  const size_t c_total = (size_t)(N + 1u) * c_stride + 1u;

  float *a_buf = (float *)malloc((size_t)N * N * sizeof(float));
  float *b_buf = (float *)malloc((size_t)N * N * sizeof(float));
  float *c_buf = (float *)malloc(c_total * sizeof(float));
  float *d_buf =
      use_fused_d ? (float *)malloc((size_t)N * N * sizeof(float)) : NULL;

  for (size_t idx = 0; idx < c_total; ++idx)
    c_buf[idx] = SENTINEL;

  Mat2 A = {N, N, N, 1u, a_buf};
  Mat2 B = {N, N, N, 1u, b_buf};
  Mat2 C = {N, N, c_stride, 1u, c_buf};
  Mat2 D = {N, N, N, 1u, d_buf};

  initMat2Parallel(&A, hash_coord_init, &ctxA);
  initMat2Parallel(&B, hash_coord_init, &ctxB);
  if (use_fused_d) {
    initMat2Parallel(&D, hash_coord_init, &ctxD);
    gemmMat2(&C, &A, &B, alpha, &D, beta);
  } else {
    fillMat2(&C, NAN);
    mulMat2(&C, &A, &B);
  }

  // Strategic boundary grid (16 x 16 = 256 points, covering all 4 corners and
  // microkernel tile boundaries 0, 7, 8, 11, 12, 15, 16, 1015..1023) plus 128
  // deterministic interior points = 384 exact double checks.
  const uint32_t b_idx[16] = {
      0,    7,    8,    11,   12,   15,   16,   1015,
      1016, 1017, 1018, 1019, 1020, 1021, 1022, 1023,
  };
  uint32_t pts[384][2];
  size_t n_pts = 0;
  for (size_t r = 0; r < 16; ++r) {
    for (size_t c = 0; c < 16; ++c) {
      pts[n_pts][0] = b_idx[r];
      pts[n_pts][1] = b_idx[c];
      ++n_pts;
    }
  }
  Rng pt_rng;
  rng_seed(&pt_rng, ctxA.seed ^ 0xC0FFEE1024ULL);
  for (size_t s = 0; s < 128; ++s) {
    pts[n_pts][0] = (uint32_t)(rng_u(&pt_rng) % N);
    pts[n_pts][1] = (uint32_t)(rng_u(&pt_rng) % N);
    ++n_pts;
  }

  int local_err = 0;
  for (size_t p = 0; p < n_pts && local_err < 3; ++p) {
    uint32_t i = pts[p][0];
    uint32_t j = pts[p][1];
    double dot = 0.0;
    double abs_dot = 0.0;
    const float *a_row = a_buf + (size_t)i * N;
    for (uint32_t k = 0; k < N; ++k) {
      double av = (double)a_row[k];
      double bv = (double)b_buf[(size_t)k * N + j];
      dot += av * bv;
      abs_dot += fabs(av) * fabs(bv);
    }
    double ref = (double)alpha * dot;
    double abs_bound = fabs((double)alpha) * abs_dot;
    if (use_fused_d && beta != 0.0f) {
      double dv = (double)d_buf[(size_t)i * N + j];
      ref += (double)beta * dv;
      abs_bound += fabs((double)beta) * fabs(dv);
    }
    double tol = (double)(N + 4u) * (double)FLT_EPSILON * abs_bound +
                 4.0 * (double)FLT_MIN;
    float got = get_elem(&C, i, j);
    if (!finite_close((double)got, ref, tol)) {
      check_fail_tol(name, got, ref, tol, i, j);
      ++local_err;
    }
  }

  check_padded_sentinels(name, c_buf, N, N, c_stride, c_total, SENTINEL);

  free(a_buf);
  free(b_buf);
  free(c_buf);
  free(d_buf);
}

static void verify_gemm_large_sampled(const char *name, uint32_t M, uint32_t N,
                                      uint32_t K, int transA, int transB,
                                      int transC, int transD, int d_mode,
                                      float alpha, float beta, HashInitCtx ctxA,
                                      HashInitCtx ctxB, HashInitCtx ctxD,
                                      uint32_t pad) {
  const float SENTINEL = 12345.625f;

  uint32_t a_s_rows = transA ? K : M;
  uint32_t a_s_cols = transA ? M : K;
  uint32_t a_stride = a_s_cols + pad;
  size_t a_total = (pad == 0u) ? (size_t)a_s_rows * a_s_cols
                               : (size_t)(a_s_rows + 1u) * a_stride + 1u;

  uint32_t b_s_rows = transB ? N : K;
  uint32_t b_s_cols = transB ? K : N;
  uint32_t b_stride = b_s_cols + pad;
  size_t b_total = (pad == 0u) ? (size_t)b_s_rows * b_s_cols
                               : (size_t)(b_s_rows + 1u) * b_stride + 1u;

  uint32_t c_s_rows = transC ? N : M;
  uint32_t c_s_cols = transC ? M : N;
  uint32_t c_stride = c_s_cols + pad;
  size_t c_total = (pad == 0u) ? (size_t)c_s_rows * c_s_cols
                               : (size_t)(c_s_rows + 1u) * c_stride + 1u;

  uint32_t d_s_rows = transD ? N : M;
  uint32_t d_s_cols = transD ? M : N;
  uint32_t d_stride = d_s_cols + pad;
  size_t d_total = (d_mode == 1)
                       ? ((pad == 0u) ? (size_t)d_s_rows * d_s_cols
                                      : (size_t)(d_s_rows + 1u) * d_stride + 1u)
                       : 0u;

  float *a_buf = (float *)malloc(a_total * sizeof(float));
  float *b_buf = (float *)malloc(b_total * sizeof(float));
  float *c_buf = (float *)malloc(c_total * sizeof(float));
  float *d_buf =
      (d_mode == 1) ? (float *)malloc(d_total * sizeof(float)) : NULL;

  if (pad > 0u) {
    for (size_t idx = 0; idx < c_total; ++idx)
      c_buf[idx] = SENTINEL;
  }

  Mat2 A_base = {a_s_rows, a_s_cols, a_stride, 1u, a_buf};
  Mat2 B_base = {b_s_rows, b_s_cols, b_stride, 1u, b_buf};
  Mat2 C_base = {c_s_rows, c_s_cols, c_stride, 1u, c_buf};
  Mat2 D_base = {d_s_rows, d_s_cols, d_stride, 1u, d_buf};

  Mat2 A = transA ? transposeMat2(&A_base) : A_base;
  Mat2 B = transB ? transposeMat2(&B_base) : B_base;
  Mat2 C = transC ? transposeMat2(&C_base) : C_base;
  Mat2 D = transD ? transposeMat2(&D_base) : D_base;

  initMat2Parallel(&A, hash_coord_init, &ctxA);
  initMat2Parallel(&B, hash_coord_init, &ctxB);
  if (d_mode == 2) {
    initMat2Parallel(&C, hash_coord_init, &ctxD);
  } else {
    if (d_mode == 1)
      initMat2Parallel(&D, hash_coord_init, &ctxD);
    if (beta == 0.0f)
      fillMat2(&C, NAN);
  }

  const Mat2 *D_ptr = (d_mode == 0) ? NULL : (d_mode == 2 ? &C : &D);
  if (alpha == 1.0f && d_mode == 0 && beta == 0.0f)
    mulMat2(&C, &A, &B);
  else
    gemmMat2(&C, &A, &B, alpha, D_ptr, beta);

  // 15 x 15 strategic boundary grid covering 6x16 / 8x12 / 4x8 head & tail
  // microkernel boundaries plus 64 deterministic interior points = 289 checks.
  const uint32_t r_idx[15] = {
      0u,      1u,     5u,     6u,     7u,     8u,     11u,    12u,
      M - 12u, M - 8u, M - 7u, M - 6u, M - 5u, M - 2u, M - 1u,
  };
  const uint32_t c_idx[15] = {
      0u,      1u,      7u,      8u,      11u,    12u,    15u,    16u,
      N - 16u, N - 15u, N - 12u, N - 11u, N - 8u, N - 2u, N - 1u,
  };
  uint32_t pts[289][2];
  size_t n_pts = 0;
  for (size_t r = 0; r < 15u; ++r) {
    for (size_t c = 0; c < 15u; ++c) {
      pts[n_pts][0] = r_idx[r];
      pts[n_pts][1] = c_idx[c];
      ++n_pts;
    }
  }
  Rng pt_rng;
  rng_seed(&pt_rng, ctxA.seed ^ ((uint64_t)M << 16) ^ (uint64_t)N);
  for (size_t s = 0; s < 64u; ++s) {
    pts[n_pts][0] = (uint32_t)(rng_u(&pt_rng) % M);
    pts[n_pts][1] = (uint32_t)(rng_u(&pt_rng) % N);
    ++n_pts;
  }

  int local_err = 0;
  for (size_t p = 0; p < n_pts && local_err < 3; ++p) {
    uint32_t i = pts[p][0];
    uint32_t j = pts[p][1];
    double dot = 0.0;
    double abs_dot = 0.0;
    for (uint32_t k = 0; k < K; ++k) {
      double av = (double)get_elem(&A, i, k);
      double bv = (double)get_elem(&B, k, j);
      dot += av * bv;
      abs_dot += fabs(av) * fabs(bv);
    }
    double ref = (double)alpha * dot;
    double abs_bound = fabs((double)alpha) * abs_dot;
    if (D_ptr && beta != 0.0f) {
      double dv = (d_mode == 2) ? (double)hash_coord_init(i, j, &ctxD)
                                : (double)get_elem(&D, i, j);
      ref += (double)beta * dv;
      abs_bound += fabs((double)beta) * fabs(dv);
    }
    double tol = (double)(K + 4u) * (double)FLT_EPSILON * abs_bound +
                 4.0 * (double)FLT_MIN;
    float got = get_elem(&C, i, j);
    if (!finite_close((double)got, ref, tol)) {
      check_fail_tol(name, got, ref, tol, i, j);
      ++local_err;
    }
  }

  if (pad > 0u) {
    check_padded_sentinels(name, c_buf, c_s_rows, c_s_cols, c_stride, c_total,
                           SENTINEL);
  }

  free(a_buf);
  free(b_buf);
  free(c_buf);
  free(d_buf);
}

static void verify_gemm_tight_case(const char *name, uint32_t M, uint32_t N,
                                   uint32_t K, int transA, int transB,
                                   int transC, int transD, int d_mode,
                                   float alpha, float beta, Rng *rng) {
  uint32_t a_s_rows = transA ? K : M;
  uint32_t a_s_cols = transA ? M : K;
  uint32_t b_s_rows = transB ? N : K;
  uint32_t b_s_cols = transB ? K : N;
  uint32_t c_s_rows = transC ? N : M;
  uint32_t c_s_cols = transC ? M : N;
  uint32_t d_s_rows = transD ? N : M;
  uint32_t d_s_cols = transD ? M : N;

  // Exact pad=0 tight malloc() allocations with zero trailing guard floats so
  // ASan immediately traps any 1-float SIMD over-read or over-write.
  float *a_buf = (float *)malloc((size_t)M * K * sizeof(float));
  float *b_buf = (float *)malloc((size_t)K * N * sizeof(float));
  float *c_buf = (float *)malloc((size_t)M * N * sizeof(float));
  float *d_buf =
      (d_mode == 1) ? (float *)malloc((size_t)M * N * sizeof(float)) : NULL;

  Mat2 A_base = {a_s_rows, a_s_cols, a_s_cols, 1u, a_buf};
  Mat2 B_base = {b_s_rows, b_s_cols, b_s_cols, 1u, b_buf};
  Mat2 C_base = {c_s_rows, c_s_cols, c_s_cols, 1u, c_buf};
  Mat2 D_base = {d_s_rows, d_s_cols, d_s_cols, 1u, d_buf};

  fill_rand(&A_base, rng);
  fill_rand(&B_base, rng);
  if (d_mode == 1)
    fill_rand(&D_base, rng);

  Mat2 A = transA ? transposeMat2(&A_base) : A_base;
  Mat2 B = transB ? transposeMat2(&B_base) : B_base;
  Mat2 C = transC ? transposeMat2(&C_base) : C_base;
  Mat2 D = transD ? transposeMat2(&D_base) : D_base;

  if (d_mode == 2) {
    fill_rand(&C, rng);
  } else if (beta == 0.0f) {
    fillMat2(&C, NAN);
  }

  const Mat2 *D_ptr = (d_mode == 0) ? NULL : (d_mode == 2 ? &C : &D);

  size_t mn = (size_t)M * N;
  double *ref = (double *)malloc(mn * sizeof(double));
  double *abs_bound = (double *)malloc(mn * sizeof(double));
  ref_gemm_bounds(ref, abs_bound, &A, &B, alpha, D_ptr, beta, M, N, K);

  if (alpha == 1.0f && d_mode == 0 && beta == 0.0f)
    mulMat2(&C, &A, &B);
  else
    gemmMat2(&C, &A, &B, alpha, D_ptr, beta);

  int local_err = 0;
  for (uint32_t i = 0; i < M && local_err < 3; ++i) {
    for (uint32_t j = 0; j < N && local_err < 3; ++j) {
      float got = get_elem(&C, i, j);
      double ref_v = ref[(size_t)i * N + j];
      double tol = (double)(K + 4u) * (double)FLT_EPSILON *
                       abs_bound[(size_t)i * N + j] +
                   4.0 * (double)FLT_MIN;
      if (!finite_close((double)got, ref_v, tol)) {
        check_fail_tol(name, got, ref_v, tol, i, j);
        ++local_err;
      }
    }
  }

  free(a_buf);
  free(b_buf);
  free(c_buf);
  free(d_buf);
  free(ref);
  free(abs_bound);
}

static void test_gemm_tight_boundaries(Rng *rng) {
  // Tight pad=0 boundaries hugging AVX2 MR=6 / NR=16 and K 4/8-step unroll
  // remainders (as well as NEON 8x12 and scalar 4x8 tails).
  const uint32_t shapes[][3] = {
      {5u, 15u, 3u},  {6u, 16u, 4u},   {7u, 17u, 5u},   {11u, 31u, 7u},
      {12u, 32u, 8u}, {13u, 33u, 9u},  {6u, 16u, 1u},   {6u, 16u, 2u},
      {6u, 16u, 6u},  {13u, 17u, 15u}, {18u, 33u, 17u},
  };
  const int trans_combos[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
  const char *trans_names[4] = {"NN", "NT", "TN", "TT"};

  for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); ++s) {
    uint32_t M = shapes[s][0], N = shapes[s][1], K = shapes[s][2];
    for (int t = 0; t < 4; ++t) {
      int tA = trans_combos[t][0];
      int tB = trans_combos[t][1];
      char tag[96];

      snprintf(tag, sizeof(tag), "tight_%ux%ux%u_%s_mul", M, N, K,
               trans_names[t]);
      verify_gemm_tight_case(tag, M, N, K, tA, tB, 0, 0, 0, 1.0f, 0.0f, rng);

      snprintf(tag, sizeof(tag), "tight_%ux%ux%u_%s_alpha_D", M, N, K,
               trans_names[t]);
      verify_gemm_tight_case(tag, M, N, K, tA, tB, 0, tA ^ tB, 1, -1.75f, 0.5f,
                             rng);

      snprintf(tag, sizeof(tag), "tight_%ux%ux%u_%s_inplace_DC", M, N, K,
               trans_names[t]);
      verify_gemm_tight_case(tag, M, N, K, tA, tB, 0, 0, 2, -1.75f, 0.5f, rng);

      // Transposed output C^T exercises strided edge write-back (e.g.
      // gemmUkernelAvx2_6x16Edge).
      snprintf(tag, sizeof(tag), "tight_%ux%ux%u_%s_transC_mul", M, N, K,
               trans_names[t]);
      verify_gemm_tight_case(tag, M, N, K, tA, tB, 1, 0, 0, 1.0f, 0.0f, rng);

      snprintf(tag, sizeof(tag), "tight_%ux%ux%u_%s_transC_fusedD", M, N, K,
               trans_names[t]);
      verify_gemm_tight_case(tag, M, N, K, tA, tB, 1, 0, 1, -1.75f, 0.5f, rng);

      snprintf(tag, sizeof(tag), "tight_%ux%ux%u_%s_transC_inplace_DC", M, N, K,
               trans_names[t]);
      verify_gemm_tight_case(tag, M, N, K, tA, tB, 1, 1, 2, -1.75f, 0.5f, rng);
    }
  }

  // Tight pad=0 multi-pc (K = 389 > MATMUL_KC = 384 -> accumulate == 1) on
  // exact 6x16 full and 6x16+1 edge tiles across NN/NT/TN/TT and C^T.
  for (int t = 0; t < 4; ++t) {
    int tA = trans_combos[t][0];
    int tB = trans_combos[t][1];
    char tag[96];

    snprintf(tag, sizeof(tag), "tight_6x16x389_%s_accum", trans_names[t]);
    verify_gemm_tight_case(tag, 6u, 16u, 389u, tA, tB, 0, 0, 2, -1.75f, 0.5f,
                           rng);

    snprintf(tag, sizeof(tag), "tight_7x17x389_%s_transC_accum",
             trans_names[t]);
    verify_gemm_tight_case(tag, 7u, 17u, 389u, tA, tB, 1, 0, 1, -1.75f, 0.5f,
                           rng);
  }
}

static void test_gemm_precision(Rng *rng) {
  // 1) Multi-K-block (pc > 0, K > MATMUL_KC = 384): K = 405 (2 pc passes) and
  //    K = 805 (3 pc passes) across NN, NT, TN, TT, transposed C, fused D, and
  //    in-place D == C with padding sentinels.
  verify_gemm_precision_case("prec_k405_NN", 45, 43, 405, 0, 0, 0, 0, 0, 1.0f,
                             0.0f, rand_sym_init, rng, rand_sym_init, rng, NULL,
                             NULL, 0);
  verify_gemm_precision_case("prec_k405_NT", 45, 43, 405, 0, 1, 0, 0, 0, 1.0f,
                             0.0f, rand_sym_init, rng, rand_sym_init, rng, NULL,
                             NULL, 0);
  verify_gemm_precision_case("prec_k405_TN", 45, 43, 405, 1, 0, 0, 0, 0, 1.0f,
                             0.0f, rand_sym_init, rng, rand_sym_init, rng, NULL,
                             NULL, 0);
  verify_gemm_precision_case("prec_k405_TT", 45, 43, 405, 1, 1, 0, 0, 0, 1.0f,
                             0.0f, rand_sym_init, rng, rand_sym_init, rng, NULL,
                             NULL, 0);
  verify_gemm_precision_case("prec_k405_transC_fusedD", 45, 43, 405, 0, 1, 1, 1,
                             1, 1.25f, -0.75f, rand_sym_init, rng,
                             rand_sym_init, rng, rand_sym_init, rng, 0);
  verify_gemm_precision_case("prec_k405_inplace_DC", 45, 43, 405, 1, 0, 0, 0, 2,
                             -0.5f, 1.75f, rand_sym_init, rng, rand_sym_init,
                             rng, rand_sym_init, rng, 0);
  verify_gemm_precision_case("prec_k405_inplace_DC_transC", 45, 43, 405, 1, 1,
                             1, 1, 2, 0.75f, -1.25f, rand_sym_init, rng,
                             rand_sym_init, rng, rand_sym_init, rng, 0);

  verify_gemm_precision_case("prec_k805_NN", 41, 47, 805, 0, 0, 0, 0, 0, 1.0f,
                             0.0f, rand_sym_init, rng, rand_sym_init, rng, NULL,
                             NULL, 0);
  verify_gemm_precision_case("prec_k805_NT", 41, 47, 805, 0, 1, 0, 0, 0, 1.0f,
                             0.0f, rand_sym_init, rng, rand_sym_init, rng, NULL,
                             NULL, 0);
  verify_gemm_precision_case("prec_k805_TN", 41, 47, 805, 1, 0, 0, 0, 0, 1.0f,
                             0.0f, rand_sym_init, rng, rand_sym_init, rng, NULL,
                             NULL, 0);
  verify_gemm_precision_case("prec_k805_TT", 41, 47, 805, 1, 1, 0, 0, 0, 1.0f,
                             0.0f, rand_sym_init, rng, rand_sym_init, rng, NULL,
                             NULL, 0);
  verify_gemm_precision_case("prec_k805_transC_fusedD", 41, 47, 805, 1, 0, 1, 0,
                             1, -1.5f, 0.625f, rand_sym_init, rng,
                             rand_sym_init, rng, rand_sym_init, rng, 0);
  verify_gemm_precision_case("prec_k805_inplace_DC", 41, 47, 805, 0, 1, 1, 1, 2,
                             1.25f, -0.5f, rand_sym_init, rng, rand_sym_init,
                             rng, rand_sym_init, rng, 0);

  // 2) Multi-N-block streaming (jc > 0, N > nc_block ~ 2724) + pc > 0 + edges.
  verify_gemm_precision_case("prec_multi_jc_fusedD", 19, 2800, 400, 0, 0, 0, 0,
                             1, 1.25f, -0.5f, rand_sym_init, rng, rand_sym_init,
                             rng, rand_sym_init, rng, 0);
  verify_gemm_precision_case("prec_multi_jc_inplace_NT", 19, 2800, 400, 0, 1, 0,
                             0, 2, 0.75f, 1.5f, rand_sym_init, rng,
                             rand_sym_init, rng, rand_sym_init, rng, 0);

  // 3) Large symmetric magnitudes (K = 420 > 384): [-1e3, 1e3] and [-1e5, 1e5].
  {
    RangeInitCtx r1e3 = {rng, -1e3f, 1e3f};
    RangeInitCtx d1e7 = {rng, -1e7f, 1e7f};
    verify_gemm_precision_case("prec_large_sym_1e3", 43, 45, 420, 0, 0, 0, 0, 1,
                               1.5f, -0.75f, rand_range_init, &r1e3,
                               rand_range_init, &r1e3, rand_range_init, &d1e7,
                               0);

    RangeInitCtx r1e5 = {rng, -1e5f, 1e5f};
    RangeInitCtx d1e11 = {rng, -1e11f, 1e11f};
    verify_gemm_precision_case("prec_large_sym_1e5", 43, 45, 420, 0, 1, 0, 0, 1,
                               1.5f, -0.75f, rand_range_init, &r1e5,
                               rand_range_init, &r1e5, rand_range_init, &d1e11,
                               0);
  }

  // 4) Large positive-only [500, 1500] (K = 420 > 384): O(K) sum growth.
  {
    RangeInitCtx rpos = {rng, 500.0f, 1500.0f};
    RangeInitCtx dpos = {rng, 1e8f, 5e8f};
    verify_gemm_precision_case("prec_large_pos_mul", 43, 45, 420, 0, 0, 0, 0, 0,
                               1.0f, 0.0f, rand_range_init, &rpos,
                               rand_range_init, &rpos, NULL, NULL, 0);
    verify_gemm_precision_case("prec_large_pos_gemm", 43, 45, 420, 1, 0, 0, 0,
                               1, 1.25f, 0.5f, rand_range_init, &rpos,
                               rand_range_init, &rpos, rand_range_init, &dpos,
                               0);
  }

  // 5) Catastrophic cancellation (K = 420 > 384): alternating +1e4/-1e4 (and
  //    cross-pc-block K/2 cancellation on odd rows) + O(1) perturbation.
  {
    CancelInitCtx cc = {rng, 420u, 1e4f};
    RangeInitCtx d_cancel = {rng, -1e5f, 1e5f};
    verify_gemm_precision_case("prec_cancel_mul", 43, 45, 420, 0, 0, 0, 0, 0,
                               1.0f, 0.0f, cancel_a_init, &cc, cancel_b_init,
                               &cc, NULL, NULL, 0);
    verify_gemm_precision_case("prec_cancel_gemm", 43, 45, 420, 0, 1, 0, 0, 1,
                               1.0f, -1.0f, cancel_a_init, &cc, cancel_b_init,
                               &cc, rand_range_init, &d_cancel, 0);
  }

  // 6) Mixed dynamic range (K = 420): A in [-1e4, 1e4], B in [-1e-4, 1e-4],
  //    D in [-1e3, 1e3], alpha = 100.0f, beta = -0.01f.
  {
    RangeInitCtx rA = {rng, -1e4f, 1e4f};
    RangeInitCtx rB = {rng, -1e-4f, 1e-4f};
    RangeInitCtx rD = {rng, -1e3f, 1e3f};
    verify_gemm_precision_case("prec_mixed_range", 43, 45, 420, 0, 0, 0, 0, 1,
                               100.0f, -0.01f, rand_range_init, &rA,
                               rand_range_init, &rB, rand_range_init, &rD, 0);
  }

  // 7) Tiny near-underflow (K = 400): A, B in [-1e-18f, 1e-18f],
  //    D in [-1e-35f, 1e-35f].
  {
    RangeInitCtx rAB = {rng, -1e-18f, 1e-18f};
    RangeInitCtx rD = {rng, -1e-35f, 1e-35f};
    verify_gemm_precision_case("prec_tiny_underflow", 43, 45, 400, 0, 0, 0, 0,
                               1, 1.5f, -0.5f, rand_range_init, &rAB,
                               rand_range_init, &rAB, rand_range_init, &rD, 0);
  }

  // 8) Exact large integers (K = 400 > 384, pc > 0): max intermediate <=
  //    2.403e6 < 2^24 => bit-exact got == (float)ref.
  {
    IntRangeInitCtx iA = {rng, -20, 20};
    IntRangeInitCtx iB = {rng, 50, 150};
    IntRangeInitCtx iD = {rng, -1000, 1000};
    verify_gemm_precision_case("prec_exact_int_fused", 43, 45, 400, 0, 0, 0, 0,
                               1, 2.0f, -3.0f, rand_int_init, &iA,
                               rand_int_init, &iB, rand_int_init, &iD, 1);
    verify_gemm_precision_case("prec_exact_int_inplace_trans", 43, 45, 400, 1,
                               1, 1, 1, 2, 2.0f, -3.0f, rand_int_init, &iA,
                               rand_int_init, &iB, rand_int_init, &iD, 1);
  }

  // 9) Full-rank 1024 x 1024 x 1024 GEMM precision (sampled exact double).
  {
    HashInitCtx aA = {0xA1024ULL, -1e3f, 1e3f};
    HashInitCtx bA = {0xB1024ULL, -1e3f, 1e3f};
    HashInitCtx dA = {0xD1024ULL, -1e7f, 1e7f};
    verify_gemm_1024_sampled("prec_1024_sym_fusedD", 1, 1.25f, -0.75f, aA, bA,
                             dA, 7u);

    HashInitCtx aB = {0xA2048ULL, 0.0f, 100.0f};
    HashInitCtx bB = {0xB2048ULL, 0.0f, 100.0f};
    HashInitCtx dB = {0ULL, 0.0f, 0.0f};
    verify_gemm_1024_sampled("prec_1024_pos_mul", 0, 1.0f, 0.0f, aB, bB, dB,
                             0u);
  }

  // 10) Unaligned large NT/TN/TT GEMM precision (521 x 527 x 519: multi-pc
  //     K > 384, unaligned 6x16 / 8x12 tails, pad=0 tight & padded views).
  {
    HashInitCtx aL = {0xA521ULL, -100.0f, 100.0f};
    HashInitCtx bL = {0xB527ULL, -100.0f, 100.0f};
    HashInitCtx dL = {0xD519ULL, -1e5f, 1e5f};
    verify_gemm_large_sampled("prec_521x527x519_NT_tight", 521u, 527u, 519u, 0,
                              1, 0, 0, 0, 1.0f, 0.0f, aL, bL, dL, 0u);
    verify_gemm_large_sampled("prec_521x527x519_TN_fusedD", 521u, 527u, 519u, 1,
                              0, 0, 1, 1, -1.25f, 0.75f, aL, bL, dL, 7u);
    verify_gemm_large_sampled("prec_521x527x519_TT_transC_inplace_tight", 521u,
                              527u, 519u, 1, 1, 1, 1, 2, 1.5f, -0.5f, aL, bL,
                              dL, 0u);
  }
}

// ============================================================================
// mat2SameView degenerate-dimension aliasing regression
// ============================================================================

static void verify_same_view2_case(const char *name, uint32_t M, uint32_t N,
                                   uint32_t c_rs, uint32_t c_cs, uint32_t d_rs,
                                   uint32_t d_cs) {
  const size_t GUARD = 64u;
  const float SENTINEL = 12345.625f;
  const size_t span = (size_t)(M - 1u) * c_rs + (size_t)(N - 1u) * c_cs + 1u;
  const size_t total = GUARD + span + GUARD;

  float *buf = (float *)malloc(total * sizeof(float));
  unsigned char *in_view = (unsigned char *)calloc(total, 1u);
  float *orig = (float *)malloc((size_t)M * N * sizeof(float));
  float *a_buf = (float *)malloc((size_t)M * sizeof(float));
  float *b_buf = (float *)malloc((size_t)N * sizeof(float));
  if (!buf || !in_view || !orig || !a_buf || !b_buf) {
    fprintf(stderr, "FAIL [%s]: allocation failed\n", name);
    ++g_failures;
    free(buf);
    free(in_view);
    free(orig);
    free(a_buf);
    free(b_buf);
    return;
  }

  for (uint32_t i = 0; i < M; ++i)
    a_buf[i] = NAN;
  for (uint32_t j = 0; j < N; ++j)
    b_buf[j] = NAN;
  for (uint32_t i = 0; i < M; ++i)
    for (uint32_t j = 0; j < N; ++j)
      in_view[GUARD + (size_t)i * c_rs + (size_t)j * c_cs] = 1u;

  Mat2 A = {M, 1u, 1u, 1u, a_buf};
  Mat2 B = {1u, N, N, 1u, b_buf};
  Mat2 C = {M, N, c_rs, c_cs, buf + GUARD};
  Mat2 D = {M, N, d_rs, d_cs, buf + GUARD};

  // 1) beta = 2.5f: in-place scaling with differing degenerate stride.
  for (size_t idx = 0; idx < total; ++idx)
    buf[idx] = SENTINEL;
  for (uint32_t i = 0; i < M; ++i) {
    for (uint32_t j = 0; j < N; ++j) {
      float v = (float)((int)((i * 17u + j * 7u) % 41u) - 20) * 0.25f;
      orig[(size_t)i * N + j] = v;
      C.data[(size_t)i * c_rs + (size_t)j * c_cs] = v;
    }
  }
  gemmMat2(&C, &A, &B, 0.0f, &D, 2.5f);
  for (uint32_t i = 0; i < M; ++i) {
    for (uint32_t j = 0; j < N; ++j) {
      float got = get_elem(&C, i, j);
      float exp = orig[(size_t)i * N + j] * 2.5f;
      if (!float_bits_eq(got, exp))
        check_fail(name, got, exp, i, j);
    }
  }
  for (size_t idx = 0; idx < total; ++idx) {
    if (!in_view[idx] && !float_bits_eq(buf[idx], SENTINEL)) {
      check_fail(name, buf[idx], SENTINEL, (uint32_t)idx, 0u);
      break;
    }
  }

  // 2) beta = 1.0f: in-place no-op must preserve exact bits (-0.0f & qNaN).
  for (size_t idx = 0; idx < total; ++idx)
    buf[idx] = SENTINEL;
  for (uint32_t i = 0; i < M; ++i) {
    for (uint32_t j = 0; j < N; ++j) {
      float v;
      if (i == 0u && j == 0u)
        v = -0.0f;
      else if (i == M - 1u && j == N - 1u)
        v = special_float_from_bits(0x7FC12345u);
      else
        v = (float)((int)((i * 13u + j * 5u) % 37u) - 18) * 0.25f;
      orig[(size_t)i * N + j] = v;
      C.data[(size_t)i * c_rs + (size_t)j * c_cs] = v;
    }
  }
  gemmMat2(&C, &A, &B, 0.0f, &D, 1.0f);
  for (uint32_t i = 0; i < M; ++i) {
    for (uint32_t j = 0; j < N; ++j) {
      float got = get_elem(&C, i, j);
      float exp = orig[(size_t)i * N + j];
      if (!float_bits_eq(got, exp))
        check_fail(name, got, exp, i, j);
    }
  }
  for (size_t idx = 0; idx < total; ++idx) {
    if (!in_view[idx] && !float_bits_eq(buf[idx], SENTINEL)) {
      check_fail(name, buf[idx], SENTINEL, (uint32_t)idx, 1u);
      break;
    }
  }

  free(buf);
  free(in_view);
  free(orig);
  free(a_buf);
  free(b_buf);
}

static void test_gemm2_same_view_degenerate(void) {
  // rows == 1: D.row_stride != C.row_stride
  verify_same_view2_case("sameview2_1x37_contig", 1u, 37u, 37u, 1u, 99u, 1u);
  verify_same_view2_case("sameview2_1x37_strided", 1u, 37u, 200u, 3u, 999u, 3u);

  // cols == 1: D.col_stride != C.col_stride
  verify_same_view2_case("sameview2_37x1_contig_dcol", 37u, 1u, 1u, 1u, 1u,
                         97u);
  verify_same_view2_case("sameview2_37x1_padded_dcol", 37u, 1u, 5u, 1u, 5u,
                         83u);
  verify_same_view2_case("sameview2_37x1_rev_ccol", 37u, 1u, 3u, 7u, 3u, 1u);
  verify_same_view2_case("sameview2_37x1_both_strided", 37u, 1u, 4u, 7u, 4u,
                         19u);

  // 1 x 1: both strides degenerate
  verify_same_view2_case("sameview2_1x1_both_degen", 1u, 1u, 1u, 1u, 77u, 53u);
}

// ============================================================================
// Large non-temporal streaming write coverage (>= 8M elements / >= 32 MB/buf)
// ============================================================================

#define NT2_PAT_LEN                                                            \
  65521u // prime (~256 KB), coprime with strides & cache lines

static uint64_t nt2_splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

static float *nt2_align64_guard_base(float *raw, size_t guard) {
  uintptr_t addr = (uintptr_t)(raw + guard);
  size_t mis = (size_t)(addr & 63u);
  size_t pad = (mis == 0u) ? 0u : (64u - mis) / sizeof(float);
  return raw + guard + pad;
}

static void nt2_fill_repeat(float *dst, size_t count, const float *pat,
                            size_t pat_len) {
  size_t pos = 0u;
  while (pos < count) {
    size_t chunk = count - pos;
    if (chunk > pat_len)
      chunk = pat_len;
    memcpy(dst + pos, pat, chunk * sizeof(float));
    pos += chunk;
  }
}

static void nt2_set_guards(float *ptr, size_t span, size_t guard,
                           float sentinel) {
  float *front = ptr - guard;
  for (size_t i = 0; i < guard; ++i) {
    front[i] = sentinel;
    ptr[span + i] = sentinel;
  }
}

static void nt2_check_guards(const char *tag, const float *ptr, size_t span,
                             size_t guard, float sentinel) {
  const float *front = ptr - guard;
  for (size_t i = 0; i < guard; ++i) {
    float fg = front[i];
    if (!float_bits_eq(fg, sentinel)) {
      check_fail(tag, fg, sentinel, 0u, (uint32_t)i);
      return;
    }
    float bg = ptr[span + i];
    if (!float_bits_eq(bg, sentinel)) {
      check_fail(tag, bg, sentinel, 1u, (uint32_t)i);
      return;
    }
  }
}

static void nt2_set_row_pad(float *ptr, uint32_t M, uint32_t N, uint32_t rs,
                            float sentinel) {
  for (uint32_t i = 0; i < M; ++i) {
    float *row = ptr + (size_t)i * rs;
    for (uint32_t j = N; j < rs; ++j)
      row[j] = sentinel;
  }
}

static void nt2_check_row_pad(const char *tag, const float *ptr, uint32_t M,
                              uint32_t N, uint32_t rs, float sentinel) {
  int errs = 0;
  for (uint32_t i = 0; i < M; ++i) {
    const float *row = ptr + (size_t)i * rs;
    for (uint32_t j = N; j < rs; ++j) {
      if (!float_bits_eq(row[j], sentinel)) {
        if (errs < 6)
          check_fail(tag, row[j], sentinel, i, j);
        else
          ++g_failures;
        ++errs;
      }
    }
  }
}

// op: 0=fill(scalar), 1=clear(+0.0f), 2=add(A+B), 3=copy(copy_src),
//     4=scale(scalar*B), 5=sub(A-B), 6=mul(A*B)
static void nt2_verify_elem(const char *tag, const Mat2 *C, uint32_t i,
                            uint32_t j, int op, float scalar,
                            const float *pat_a, size_t off_a, uint32_t rs_a,
                            const float *pat_b, size_t off_b, uint32_t rs_b,
                            const Mat2 *copy_src, int *errs) {
  float got = get_elem(C, i, j);
  float exp;
  if (op == 0) {
    exp = scalar;
  } else if (op == 1) {
    exp = 0.0f;
  } else if (op == 2) {
    float va = pat_a[(off_a + (size_t)i * rs_a + j) % NT2_PAT_LEN];
    float vb = pat_b[(off_b + (size_t)i * rs_b + j) % NT2_PAT_LEN];
    exp = va + vb;
  } else if (op == 3) {
    exp = get_elem(copy_src, i, j);
  } else if (op == 4) {
    float vb = pat_b[(off_b + (size_t)i * rs_b + j) % NT2_PAT_LEN];
    exp = scalar * vb;
  } else if (op == 5) {
    float va = pat_a[(off_a + (size_t)i * rs_a + j) % NT2_PAT_LEN];
    float vb = pat_b[(off_b + (size_t)i * rs_b + j) % NT2_PAT_LEN];
    exp = va - vb;
  } else {
    float va = pat_a[(off_a + (size_t)i * rs_a + j) % NT2_PAT_LEN];
    float vb = pat_b[(off_b + (size_t)i * rs_b + j) % NT2_PAT_LEN];
    exp = va * vb;
  }
  if (!float_bits_eq(got, exp)) {
    if (*errs < 6)
      check_fail(tag, got, exp, i, j);
    else
      ++g_failures;
    ++(*errs);
  }
}

static void nt2_verify_grid(const char *tag, const Mat2 *C, int op,
                            float scalar, const float *pat_a, size_t off_a,
                            uint32_t rs_a, const float *pat_b, size_t off_b,
                            uint32_t rs_b, const Mat2 *copy_src) {
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  uint8_t row_mark[4096];
  memset(row_mark, 0, M < 4096u ? M : 4096u);

  const uint32_t edge_rows[] = {0u, 1u, 2u, 15u, 16u, 17u, 31u, 32u, 33u};
  for (size_t k = 0; k < sizeof(edge_rows) / sizeof(edge_rows[0]); ++k) {
    uint32_t r = edge_rows[k];
    if (r < M && r < 4096u)
      row_mark[r] = 1u;
    if (M > r && (M - 1u - r) < 4096u)
      row_mark[M - 1u - r] = 1u;
  }
  const uint32_t thread_counts[] = {2u, 3u, 4u, 6u, 8u, 10u, 12u, 16u};
  for (size_t tc = 0; tc < sizeof(thread_counts) / sizeof(thread_counts[0]);
       ++tc) {
    uint32_t T = thread_counts[tc];
    for (uint32_t t = 1u; t < T; ++t) {
      uint32_t b = (uint32_t)(((uint64_t)t * M) / T);
      if (b > 0u && b - 1u < 4096u)
        row_mark[b - 1u] = 1u;
      if (b < M && b < 4096u)
        row_mark[b] = 1u;
      if (b + 1u < M && b + 1u < 4096u)
        row_mark[b + 1u] = 1u;
    }
  }
  for (uint32_t i = 0; i < M && i < 4096u; i += 67u)
    row_mark[i] = 1u;

  int errs = 0;
  const uint32_t head_end = N < 33u ? N : 33u;
  const uint32_t tail_beg = N > 33u ? N - 33u : 0u;
  const uint32_t j_step = N > 100000u ? 4093u : 137u;

  for (uint32_t i = 0; i < M; ++i) {
    nt2_verify_elem(tag, C, i, 0u, op, scalar, pat_a, off_a, rs_a, pat_b, off_b,
                    rs_b, copy_src, &errs);
    if (N > 1u)
      nt2_verify_elem(tag, C, i, N - 1u, op, scalar, pat_a, off_a, rs_a, pat_b,
                      off_b, rs_b, copy_src, &errs);

    if (i < 4096u && row_mark[i]) {
      for (uint32_t j = 0u; j < head_end; ++j)
        nt2_verify_elem(tag, C, i, j, op, scalar, pat_a, off_a, rs_a, pat_b,
                        off_b, rs_b, copy_src, &errs);
      for (uint32_t j = tail_beg; j < N; ++j)
        nt2_verify_elem(tag, C, i, j, op, scalar, pat_a, off_a, rs_a, pat_b,
                        off_b, rs_b, copy_src, &errs);

      uint32_t mids[3] = {N / 2u, N / 4u, (3u * N) / 4u};
      size_t n_mids = (N > 100000u) ? 3u : 1u;
      for (size_t mc = 0; mc < n_mids; ++mc) {
        uint32_t c0 = mids[mc] > 16u ? mids[mc] - 16u : 0u;
        uint32_t c1 = mids[mc] + 17u < N ? mids[mc] + 17u : N;
        for (uint32_t j = c0; j < c1; ++j)
          nt2_verify_elem(tag, C, i, j, op, scalar, pat_a, off_a, rs_a, pat_b,
                          off_b, rs_b, copy_src, &errs);
      }
      for (uint32_t j = head_end; j < tail_beg; j += j_step)
        nt2_verify_elem(tag, C, i, j, op, scalar, pat_a, off_a, rs_a, pat_b,
                        off_b, rs_b, copy_src, &errs);
    }
  }
}

static void test_large_nt_streaming2(void) {
  const uint32_t M = 2051u;
  const uint32_t N = 4099u;
  const uint32_t PAD = 5u;
  const uint32_t PAD_RS = N + PAD;
  const uint32_t WIDE_M = 4u;
  const uint32_t WIDE_N = 2100000u;

  const size_t COMPACT_SPAN = (size_t)M * N;
  const size_t PAD_SPAN = (size_t)M * PAD_RS;
  const size_t WIDE_SPAN = (size_t)WIDE_M * WIDE_N;
  const size_t MAX_ELEMS = PAD_SPAN; // 8,417,304 >= COMPACT_SPAN & WIDE_SPAN
  const size_t GUARD = 64u;
  const size_t MAX_OFF = 4u;
  const size_t RAW_CAP = GUARD + 16u + MAX_OFF + MAX_ELEMS + GUARD;

  const float SENTINEL = 12345.625f;
  const float QNAN = special_float_from_bits(0x7FC12345u);
  const float NQNAN = special_float_from_bits(0xFFC54321u);

  float *raw_a = (float *)malloc(RAW_CAP * sizeof(float));
  float *raw_b = (float *)malloc(RAW_CAP * sizeof(float));
  float *raw_c = (float *)calloc(RAW_CAP, sizeof(float));
  float *pat_a = (float *)malloc((size_t)NT2_PAT_LEN * sizeof(float));
  float *pat_b = (float *)malloc((size_t)NT2_PAT_LEN * sizeof(float));
  float *ga_buf = (float *)malloc((size_t)M * sizeof(float));
  float *gb_buf = (float *)malloc((size_t)N * sizeof(float));
  if (!raw_a || !raw_b || !raw_c || !pat_a || !pat_b || !ga_buf || !gb_buf) {
    fprintf(stderr, "FAIL [test_large_nt_streaming2]: allocation failed\n");
    ++g_failures;
    free(raw_a);
    free(raw_b);
    free(raw_c);
    free(pat_a);
    free(pat_b);
    free(ga_buf);
    free(gb_buf);
    return;
  }

  // Exact dyadic patterns:
  //   pat_a: odd/16 in [-63.9375, 63.9375] (never 0)
  //   pat_b: non-zero halves in [-16.0, 16.0] \ {0}
  // Guarantees A, A+B (odd/16, != A), beta*B for beta in {-1.5, 1.75} (even/16,
  // != 0), +0.0f, -0.0f, QNAN, and SENTINEL are pairwise distinct everywhere.
  for (uint32_t k = 0; k < NT2_PAT_LEN; ++k) {
    uint64_t ha = nt2_splitmix64((uint64_t)k ^ 0xA1B2C3D4E5F60718ULL);
    int32_t qa = (int32_t)(ha % 1024u) - 512;
    pat_a[k] = (float)(2 * qa + 1) * 0.0625f;

    uint64_t hb = nt2_splitmix64((uint64_t)k ^ 0x1807F6E5D4C3B2A1ULL);
    int32_t qb = (int32_t)(hb % 64u) - 32;
    if (qb >= 0)
      ++qb;
    pat_b[k] = (float)qb * 0.5f;
  }
  for (uint32_t i = 0; i < M; ++i)
    ga_buf[i] = NAN;
  for (uint32_t j = 0; j < N; ++j)
    gb_buf[j] = NAN;

  float *base_a = nt2_align64_guard_base(raw_a, GUARD);
  float *base_b = nt2_align64_guard_base(raw_b, GUARD);
  float *base_c = nt2_align64_guard_base(raw_c, GUARD);

  nt2_fill_repeat(base_a, MAX_OFF + MAX_ELEMS, pat_a, NT2_PAT_LEN);
  nt2_fill_repeat(base_b, MAX_OFF + MAX_ELEMS, pat_b, NT2_PAT_LEN);
  // Seed C endpoints so the very first fillMat2(QNAN) overwrites non-NaN.
  base_c[0] = SENTINEL;
  base_c[1] = SENTINEL;
  base_c[COMPACT_SPAN] = SENTINEL;

  Mat2 Ga = {M, 1u, 1u, 1u, ga_buf};
  Mat2 Gb = {1u, N, N, 1u, gb_buf};

  // 1) Compact row-major with +1 float (+4B) and +4 float (+16B) misalignment
  const size_t offs[2] = {1u, 4u};
  for (size_t oi = 0; oi < 2u; ++oi) {
    const size_t off = offs[oi];
    float *ap = base_a + off;
    float *bp = base_b + off;
    float *cp = base_c + off;
    Mat2 A = {M, N, N, 1u, ap};
    Mat2 B = {M, N, N, 1u, bp};
    Mat2 C = {M, N, N, 1u, cp};

    nt2_set_guards(cp, COMPACT_SPAN, GUARD, SENTINEL);

    // 1a) fillMat2(qNaN payload 0x7FC12345u)
    fillMat2(&C, QNAN);
    nt2_check_guards("nt2_compact_fill_qnan_guard", cp, COMPACT_SPAN, GUARD,
                     SENTINEL);
    nt2_verify_grid("nt2_compact_fill_qnan", &C, 0, QNAN, pat_a, off, N, pat_b,
                    off, N, NULL);

    // 1b) gemmMat2(alpha=0, beta=0.0f) -> clear NT clobbers qNaN with +0.0f
    gemmMat2(&C, &Ga, &Gb, 0.0f, (oi == 0u ? &B : NULL), 0.0f);
    nt2_check_guards("nt2_compact_clear_guard", cp, COMPACT_SPAN, GUARD,
                     SENTINEL);
    nt2_verify_grid("nt2_compact_clear", &C, 1, 0.0f, pat_a, off, N, pat_b, off,
                    N, NULL);

    // 1c) fillMat2(-0.0f) overwrites +0.0f preserving negative-zero sign bit
    fillMat2(&C, -0.0f);
    nt2_check_guards("nt2_compact_fill_negzero_guard", cp, COMPACT_SPAN, GUARD,
                     SENTINEL);
    nt2_verify_grid("nt2_compact_fill_negzero", &C, 0, -0.0f, pat_a, off, N,
                    pat_b, off, N, NULL);

    // 1d) addMat2 NT
    addMat2(&C, &A, &B);
    nt2_check_guards("nt2_compact_add_guard", cp, COMPACT_SPAN, GUARD,
                     SENTINEL);
    nt2_verify_grid("nt2_compact_add", &C, 2, 0.0f, pat_a, off, N, pat_b, off,
                    N, NULL);

    // 1d2) subtractMat2 NT
    subtractMat2(&C, &A, &B);
    nt2_check_guards("nt2_compact_sub_guard", cp, COMPACT_SPAN, GUARD,
                     SENTINEL);
    nt2_verify_grid("nt2_compact_sub", &C, 5, 0.0f, pat_a, off, N, pat_b, off,
                    N, NULL);

    // 1d3) mulElemMat2 NT
    mulElemMat2(&C, &A, &B);
    nt2_check_guards("nt2_compact_mul_guard", cp, COMPACT_SPAN, GUARD,
                     SENTINEL);
    nt2_verify_grid("nt2_compact_mul", &C, 6, 0.0f, pat_a, off, N, pat_b, off,
                    N, NULL);

    // 1e) copyMat2 NT (with planted special IEEE-754 bit patterns)
    const size_t sp_idx[3] = {1u, (size_t)(M / 2u) * N + 64u,
                              (size_t)(M - 1u) * N + (N - 2u)};
    const float sp_val[3] = {QNAN, NQNAN, -0.0f};
    float saved[3];
    for (int s = 0; s < 3; ++s) {
      saved[s] = ap[sp_idx[s]];
      ap[sp_idx[s]] = sp_val[s];
    }
    copyMat2(&C, &A);
    nt2_check_guards("nt2_compact_copy_guard", cp, COMPACT_SPAN, GUARD,
                     SENTINEL);
    nt2_verify_grid("nt2_compact_copy", &C, 3, 0.0f, pat_a, off, N, pat_b, off,
                    N, &A);
    for (int s = 0; s < 3; ++s) {
      if (!float_bits_eq(cp[sp_idx[s]], sp_val[s]))
        check_fail("nt2_compact_copy_special", cp[sp_idx[s]], sp_val[s],
                   (uint32_t)oi, (uint32_t)s);
      ap[sp_idx[s]] = saved[s];
    }

    // 1f) gemmMat2(alpha=0, beta=-1.5f) -> scale NT
    gemmMat2(&C, &Ga, &Gb, 0.0f, &B, -1.5f);
    nt2_check_guards("nt2_compact_scale_guard", cp, COMPACT_SPAN, GUARD,
                     SENTINEL);
    nt2_verify_grid("nt2_compact_scale", &C, 4, -1.5f, pat_a, off, N, pat_b,
                    off, N, NULL);
  }

  // 2) Padded row_stride = N + 5 (non-compact per-row NT path, mismatched
  //    source/dest misalignment: A at +4, B/C at +1)
  {
    const size_t off_a = 4u;
    const size_t off_bc = 1u;
    float *ap = base_a + off_a;
    float *bp = base_b + off_bc;
    float *cp = base_c + off_bc;
    Mat2 A = {M, N, PAD_RS, 1u, ap};
    Mat2 B = {M, N, PAD_RS, 1u, bp};
    Mat2 C = {M, N, PAD_RS, 1u, cp};

    nt2_set_guards(cp, PAD_SPAN, GUARD, SENTINEL);
    nt2_set_row_pad(cp, M, N, PAD_RS, SENTINEL);

    // 2a) fillMat2(qNaN) & fillMat2(-0.0f)
    fillMat2(&C, QNAN);
    nt2_check_guards("nt2_pad_fill_qnan_guard", cp, PAD_SPAN, GUARD, SENTINEL);
    nt2_check_row_pad("nt2_pad_fill_qnan_pad", cp, M, N, PAD_RS, SENTINEL);
    nt2_verify_grid("nt2_pad_fill_qnan", &C, 0, QNAN, pat_a, off_a, PAD_RS,
                    pat_b, off_bc, PAD_RS, NULL);

    fillMat2(&C, -0.0f);
    nt2_check_guards("nt2_pad_fill_negzero_guard", cp, PAD_SPAN, GUARD,
                     SENTINEL);
    nt2_check_row_pad("nt2_pad_fill_negzero_pad", cp, M, N, PAD_RS, SENTINEL);
    nt2_verify_grid("nt2_pad_fill_negzero", &C, 0, -0.0f, pat_a, off_a, PAD_RS,
                    pat_b, off_bc, PAD_RS, NULL);

    // 2b) addMat2 padded
    addMat2(&C, &A, &B);
    nt2_check_guards("nt2_pad_add_guard", cp, PAD_SPAN, GUARD, SENTINEL);
    nt2_check_row_pad("nt2_pad_add_pad", cp, M, N, PAD_RS, SENTINEL);
    nt2_verify_grid("nt2_pad_add", &C, 2, 0.0f, pat_a, off_a, PAD_RS, pat_b,
                    off_bc, PAD_RS, NULL);

    // 2b2) subtractMat2 padded
    subtractMat2(&C, &A, &B);
    nt2_check_guards("nt2_pad_sub_guard", cp, PAD_SPAN, GUARD, SENTINEL);
    nt2_check_row_pad("nt2_pad_sub_pad", cp, M, N, PAD_RS, SENTINEL);
    nt2_verify_grid("nt2_pad_sub", &C, 5, 0.0f, pat_a, off_a, PAD_RS, pat_b,
                    off_bc, PAD_RS, NULL);

    // 2b3) mulElemMat2 padded
    mulElemMat2(&C, &A, &B);
    nt2_check_guards("nt2_pad_mul_guard", cp, PAD_SPAN, GUARD, SENTINEL);
    nt2_check_row_pad("nt2_pad_mul_pad", cp, M, N, PAD_RS, SENTINEL);
    nt2_verify_grid("nt2_pad_mul", &C, 6, 0.0f, pat_a, off_a, PAD_RS, pat_b,
                    off_bc, PAD_RS, NULL);

    // 2c) copyMat2 padded (with planted special IEEE-754 bit patterns)
    const size_t sp_idx[3] = {1u, (size_t)(M / 2u) * PAD_RS + 64u,
                              (size_t)(M - 1u) * PAD_RS + (N - 2u)};
    const float sp_val[3] = {QNAN, NQNAN, -0.0f};
    float saved[3];
    for (int s = 0; s < 3; ++s) {
      saved[s] = ap[sp_idx[s]];
      ap[sp_idx[s]] = sp_val[s];
    }
    copyMat2(&C, &A);
    nt2_check_guards("nt2_pad_copy_guard", cp, PAD_SPAN, GUARD, SENTINEL);
    nt2_check_row_pad("nt2_pad_copy_pad", cp, M, N, PAD_RS, SENTINEL);
    nt2_verify_grid("nt2_pad_copy", &C, 3, 0.0f, pat_a, off_a, PAD_RS, pat_b,
                    off_bc, PAD_RS, &A);
    for (int s = 0; s < 3; ++s) {
      if (!float_bits_eq(cp[sp_idx[s]], sp_val[s]))
        check_fail("nt2_pad_copy_special", cp[sp_idx[s]], sp_val[s], 0u,
                   (uint32_t)s);
      ap[sp_idx[s]] = saved[s];
    }

    // 2d) gemmMat2(alpha=0, beta=1.75f) padded -> scale NT
    gemmMat2(&C, &Ga, &Gb, 0.0f, &B, 1.75f);
    nt2_check_guards("nt2_pad_scale_guard", cp, PAD_SPAN, GUARD, SENTINEL);
    nt2_check_row_pad("nt2_pad_scale_pad", cp, M, N, PAD_RS, SENTINEL);
    nt2_verify_grid("nt2_pad_scale", &C, 4, 1.75f, pat_a, off_a, PAD_RS, pat_b,
                    off_bc, PAD_RS, NULL);

    // 2e) gemmMat2(alpha=0, beta=0.0f) padded -> clear NT
    gemmMat2(&C, &Ga, &Gb, 0.0f, &B, 0.0f);
    nt2_check_guards("nt2_pad_clear_guard", cp, PAD_SPAN, GUARD, SENTINEL);
    nt2_check_row_pad("nt2_pad_clear_pad", cp, M, N, PAD_RS, SENTINEL);
    nt2_verify_grid("nt2_pad_clear", &C, 1, 0.0f, pat_a, off_a, PAD_RS, pat_b,
                    off_bc, PAD_RS, NULL);
  }

  // 3) Wide-short large matrix (4 x 2,100,000 = 8.4M) exercising min_chunk = 1
  //    parallel row partitioning across addMat2 & gemmMat2(alpha=0).
  {
    const size_t off = 1u;
    float *ap = base_a + off;
    float *bp = base_b + off;
    float *cp = base_c + off;
    Mat2 A = {WIDE_M, WIDE_N, WIDE_N, 1u, ap};
    Mat2 B = {WIDE_M, WIDE_N, WIDE_N, 1u, bp};
    Mat2 C = {WIDE_M, WIDE_N, WIDE_N, 1u, cp};

    nt2_set_guards(cp, WIDE_SPAN, GUARD, SENTINEL);

    addMat2(&C, &A, &B);
    nt2_check_guards("nt2_wide_add_guard", cp, WIDE_SPAN, GUARD, SENTINEL);
    nt2_verify_grid("nt2_wide_add", &C, 2, 0.0f, pat_a, off, WIDE_N, pat_b, off,
                    WIDE_N, NULL);

    subtractMat2(&C, &A, &B);
    nt2_check_guards("nt2_wide_sub_guard", cp, WIDE_SPAN, GUARD, SENTINEL);
    nt2_verify_grid("nt2_wide_sub", &C, 5, 0.0f, pat_a, off, WIDE_N, pat_b, off,
                    WIDE_N, NULL);

    mulElemMat2(&C, &A, &B);
    nt2_check_guards("nt2_wide_mul_guard", cp, WIDE_SPAN, GUARD, SENTINEL);
    nt2_verify_grid("nt2_wide_mul", &C, 6, 0.0f, pat_a, off, WIDE_N, pat_b, off,
                    WIDE_N, NULL);

    // Reuse buf_a (disjoint from C and D=B) for alpha=0 dummy A/B operands.
    for (uint32_t i = 0; i < WIDE_M; ++i)
      base_a[i] = NAN;
    for (uint32_t j = 0; j < 16u; ++j)
      base_a[64u + j] = NAN;
    Mat2 WGa = {WIDE_M, 1u, 1u, 1u, base_a};
    Mat2 WGb = {1u, WIDE_N, WIDE_N, 1u, base_a + 64u};

    gemmMat2(&C, &WGa, &WGb, 0.0f, &B, -1.5f);
    nt2_check_guards("nt2_wide_scale_guard", cp, WIDE_SPAN, GUARD, SENTINEL);
    nt2_verify_grid("nt2_wide_scale", &C, 4, -1.5f, pat_a, off, WIDE_N, pat_b,
                    off, WIDE_N, NULL);

    gemmMat2(&C, &WGa, &WGb, 0.0f, NULL, 0.0f);
    nt2_check_guards("nt2_wide_clear_guard", cp, WIDE_SPAN, GUARD, SENTINEL);
    nt2_verify_grid("nt2_wide_clear", &C, 1, 0.0f, pat_a, off, WIDE_N, pat_b,
                    off, WIDE_N, NULL);
  }

  free(raw_a);
  free(raw_b);
  free(raw_c);
  free(pat_a);
  free(pat_b);
  free(ga_buf);
  free(gb_buf);
}

// ============================================================================
// Wide-short MT in-place & tall-skinny compact 1D flattening coverage
// ============================================================================

static void verify_ew2_inplace_flat_case(
    const char *tag, uint32_t M, uint32_t N, uint32_t pad, size_t off_a,
    size_t off_b, float scale_beta, float *base_a, float *base_b, float *base_c,
    const float *pat_a, const float *pat_b, float *nan_buf, size_t guard) {
  const float SENTINEL = 12345.625f;
  const float AXPY_ALPHA = -1.5f;
  const uint32_t rs = N + pad;
  const size_t span = (size_t)M * rs;
  float *ap = base_a + off_a;
  float *bp = base_b + off_b;
  float *cp = base_c + off_a;
  char step_tag[96];

  nt2_fill_repeat(ap, span, pat_a, NT2_PAT_LEN);
  nt2_fill_repeat(bp, span, pat_b, NT2_PAT_LEN);
  nt2_set_guards(ap, span, guard, SENTINEL);
  nt2_set_guards(bp, span, guard, SENTINEL);
  nt2_set_guards(cp, span, guard, SENTINEL);
  if (pad > 0u) {
    nt2_set_row_pad(ap, M, N, rs, SENTINEL);
    nt2_set_row_pad(bp, M, N, rs, SENTINEL);
    nt2_set_row_pad(cp, M, N, rs, SENTINEL);
  }

  Mat2 A = {M, N, rs, 1u, ap};
  Mat2 B = {M, N, rs, 1u, bp};
  Mat2 C = {M, N, rs, 1u, cp};
  Mat2 Ga = {M, 1u, 1u, 1u, nan_buf};
  Mat2 Gb = {1u, N, N, 1u, nan_buf};

  // 0a) subtractMat2 out-of-place: C = a0 - b0
  subtractMat2(&C, &A, &B);
  snprintf(step_tag, sizeof(step_tag), "%s_sub_guard", tag);
  nt2_check_guards(step_tag, cp, span, guard, SENTINEL);
  if (pad > 0u) {
    snprintf(step_tag, sizeof(step_tag), "%s_sub_pad", tag);
    nt2_check_row_pad(step_tag, cp, M, N, rs, SENTINEL);
  }
  snprintf(step_tag, sizeof(step_tag), "%s_sub", tag);
  {
    size_t idx = 0u;
    int errs = 0;
    for (uint32_t i = 0; i < M; ++i) {
      const float *row = cp + (size_t)i * rs;
      for (uint32_t j = 0; j < N; ++j) {
        float exp = pat_a[idx] - pat_b[idx];
        if (!float_bits_eq(row[j], exp)) {
          if (errs < 6)
            check_fail(step_tag, row[j], exp, i, j);
          else
            ++g_failures;
          ++errs;
        }
        if (++idx == NT2_PAT_LEN)
          idx = 0u;
      }
      idx += pad;
      if (idx >= NT2_PAT_LEN)
        idx -= NT2_PAT_LEN;
    }
  }

  // 0b) mulElemMat2 out-of-place: C = a0 * b0
  mulElemMat2(&C, &A, &B);
  snprintf(step_tag, sizeof(step_tag), "%s_mul_guard", tag);
  nt2_check_guards(step_tag, cp, span, guard, SENTINEL);
  if (pad > 0u) {
    snprintf(step_tag, sizeof(step_tag), "%s_mul_pad", tag);
    nt2_check_row_pad(step_tag, cp, M, N, rs, SENTINEL);
  }
  snprintf(step_tag, sizeof(step_tag), "%s_mul", tag);
  {
    size_t idx = 0u;
    int errs = 0;
    for (uint32_t i = 0; i < M; ++i) {
      const float *row = cp + (size_t)i * rs;
      for (uint32_t j = 0; j < N; ++j) {
        float exp = pat_a[idx] * pat_b[idx];
        if (!float_bits_eq(row[j], exp)) {
          if (errs < 6)
            check_fail(step_tag, row[j], exp, i, j);
          else
            ++g_failures;
          ++errs;
        }
        if (++idx == NT2_PAT_LEN)
          idx = 0u;
      }
      idx += pad;
      if (idx >= NT2_PAT_LEN)
        idx -= NT2_PAT_LEN;
    }
  }

  // 1) addMat2InPlace: A = a0 + b0
  addMat2InPlace(&A, &B);
  snprintf(step_tag, sizeof(step_tag), "%s_add_ip_guard", tag);
  nt2_check_guards(step_tag, ap, span, guard, SENTINEL);
  nt2_check_guards(step_tag, bp, span, guard, SENTINEL);
  if (pad > 0u) {
    snprintf(step_tag, sizeof(step_tag), "%s_add_ip_pad", tag);
    nt2_check_row_pad(step_tag, ap, M, N, rs, SENTINEL);
  }
  snprintf(step_tag, sizeof(step_tag), "%s_add_ip", tag);
  {
    size_t idx = 0u;
    int errs = 0;
    for (uint32_t i = 0; i < M; ++i) {
      const float *row = ap + (size_t)i * rs;
      for (uint32_t j = 0; j < N; ++j) {
        float exp = pat_a[idx] + pat_b[idx];
        if (!float_bits_eq(row[j], exp)) {
          if (errs < 6)
            check_fail(step_tag, row[j], exp, i, j);
          else
            ++g_failures;
          ++errs;
        }
        if (++idx == NT2_PAT_LEN)
          idx = 0u;
      }
      idx += pad;
      if (idx >= NT2_PAT_LEN)
        idx -= NT2_PAT_LEN;
    }
  }

  // 2) axpyMat2: A = (a0 + b0) + (-1.5f) * b0
  axpyMat2(&A, AXPY_ALPHA, &B);
  snprintf(step_tag, sizeof(step_tag), "%s_axpy_guard", tag);
  nt2_check_guards(step_tag, ap, span, guard, SENTINEL);
  if (pad > 0u) {
    snprintf(step_tag, sizeof(step_tag), "%s_axpy_pad", tag);
    nt2_check_row_pad(step_tag, ap, M, N, rs, SENTINEL);
  }
  snprintf(step_tag, sizeof(step_tag), "%s_axpy", tag);
  {
    size_t idx = 0u;
    int errs = 0;
    for (uint32_t i = 0; i < M; ++i) {
      const float *row = ap + (size_t)i * rs;
      for (uint32_t j = 0; j < N; ++j) {
        float exp = (pat_a[idx] + pat_b[idx]) + AXPY_ALPHA * pat_b[idx];
        if (!float_bits_eq(row[j], exp)) {
          if (errs < 6)
            check_fail(step_tag, row[j], exp, i, j);
          else
            ++g_failures;
          ++errs;
        }
        if (++idx == NT2_PAT_LEN)
          idx = 0u;
      }
      idx += pad;
      if (idx >= NT2_PAT_LEN)
        idx -= NT2_PAT_LEN;
    }
  }

  // 3) gemmMat2(alpha=0, D==C, beta=scale_beta): in-place scale
  gemmMat2(&A, &Ga, &Gb, 0.0f, &A, scale_beta);
  snprintf(step_tag, sizeof(step_tag), "%s_scale_ip_guard", tag);
  nt2_check_guards(step_tag, ap, span, guard, SENTINEL);
  if (pad > 0u) {
    snprintf(step_tag, sizeof(step_tag), "%s_scale_ip_pad", tag);
    nt2_check_row_pad(step_tag, ap, M, N, rs, SENTINEL);
  }
  snprintf(step_tag, sizeof(step_tag), "%s_scale_ip", tag);
  {
    size_t idx = 0u;
    int errs = 0;
    for (uint32_t i = 0; i < M; ++i) {
      const float *row = ap + (size_t)i * rs;
      for (uint32_t j = 0; j < N; ++j) {
        float exp =
            ((pat_a[idx] + pat_b[idx]) + AXPY_ALPHA * pat_b[idx]) * scale_beta;
        if (!float_bits_eq(row[j], exp)) {
          if (errs < 6)
            check_fail(step_tag, row[j], exp, i, j);
          else
            ++g_failures;
          ++errs;
        }
        if (++idx == NT2_PAT_LEN)
          idx = 0u;
      }
      idx += pad;
      if (idx >= NT2_PAT_LEN)
        idx -= NT2_PAT_LEN;
    }
  }

  // 4) Reset A = a0, then subtractMat2InPlace: A = a0 - b0
  nt2_fill_repeat(ap, span, pat_a, NT2_PAT_LEN);
  if (pad > 0u)
    nt2_set_row_pad(ap, M, N, rs, SENTINEL);
  subtractMat2InPlace(&A, &B);
  snprintf(step_tag, sizeof(step_tag), "%s_sub_ip_guard", tag);
  nt2_check_guards(step_tag, ap, span, guard, SENTINEL);
  if (pad > 0u) {
    snprintf(step_tag, sizeof(step_tag), "%s_sub_ip_pad", tag);
    nt2_check_row_pad(step_tag, ap, M, N, rs, SENTINEL);
  }
  snprintf(step_tag, sizeof(step_tag), "%s_sub_ip", tag);
  {
    size_t idx = 0u;
    int errs = 0;
    for (uint32_t i = 0; i < M; ++i) {
      const float *row = ap + (size_t)i * rs;
      for (uint32_t j = 0; j < N; ++j) {
        float exp = pat_a[idx] - pat_b[idx];
        if (!float_bits_eq(row[j], exp)) {
          if (errs < 6)
            check_fail(step_tag, row[j], exp, i, j);
          else
            ++g_failures;
          ++errs;
        }
        if (++idx == NT2_PAT_LEN)
          idx = 0u;
      }
      idx += pad;
      if (idx >= NT2_PAT_LEN)
        idx -= NT2_PAT_LEN;
    }
  }

  // 5) mulElemMat2InPlace: A = (a0 - b0) * b0
  mulElemMat2InPlace(&A, &B);
  snprintf(step_tag, sizeof(step_tag), "%s_mul_ip_guard", tag);
  nt2_check_guards(step_tag, ap, span, guard, SENTINEL);
  if (pad > 0u) {
    snprintf(step_tag, sizeof(step_tag), "%s_mul_ip_pad", tag);
    nt2_check_row_pad(step_tag, ap, M, N, rs, SENTINEL);
  }
  snprintf(step_tag, sizeof(step_tag), "%s_mul_ip", tag);
  {
    size_t idx = 0u;
    int errs = 0;
    for (uint32_t i = 0; i < M; ++i) {
      const float *row = ap + (size_t)i * rs;
      for (uint32_t j = 0; j < N; ++j) {
        float exp = (pat_a[idx] - pat_b[idx]) * pat_b[idx];
        if (!float_bits_eq(row[j], exp)) {
          if (errs < 6)
            check_fail(step_tag, row[j], exp, i, j);
          else
            ++g_failures;
          ++errs;
        }
        if (++idx == NT2_PAT_LEN)
          idx = 0u;
      }
      idx += pad;
      if (idx >= NT2_PAT_LEN)
        idx -= NT2_PAT_LEN;
    }
  }
}

static void test_ew2_wide_and_tall_flat(void) {
  const uint32_t WIDE_M = 8u;
  const uint32_t WIDE_N = 131072u;
  const uint32_t WIDE_PAD = 5u;
  const size_t MAX_SPAN = (size_t)WIDE_M * (WIDE_N + WIDE_PAD);
  const size_t GUARD = 64u;
  const size_t MAX_OFF = 4u;
  const size_t RAW_CAP = GUARD + 16u + MAX_OFF + MAX_SPAN + GUARD;

  float *raw_a = (float *)malloc(RAW_CAP * sizeof(float));
  float *raw_b = (float *)malloc(RAW_CAP * sizeof(float));
  float *raw_c = (float *)malloc(RAW_CAP * sizeof(float));
  float *pat_a = (float *)malloc((size_t)NT2_PAT_LEN * sizeof(float));
  float *pat_b = (float *)malloc((size_t)NT2_PAT_LEN * sizeof(float));
  float *nan_buf = (float *)malloc((size_t)WIDE_N * sizeof(float));
  if (!raw_a || !raw_b || !raw_c || !pat_a || !pat_b || !nan_buf) {
    fprintf(stderr, "FAIL [test_ew2_wide_and_tall_flat]: allocation failed\n");
    ++g_failures;
    free(raw_a);
    free(raw_b);
    free(raw_c);
    free(pat_a);
    free(pat_b);
    free(nan_buf);
    return;
  }

  // Exact dyadic patterns (odd/16 and non-zero halves) guarantee bit-exact
  // results across addInPlace, axpy(-1.5f), scaleInPlace(1.75f / -2.25f),
  // subtract[InPlace], and mulElem[InPlace] regardless of FMA contraction.
  for (uint32_t k = 0; k < NT2_PAT_LEN; ++k) {
    uint64_t ha = nt2_splitmix64((uint64_t)k ^ 0x55AA33CC11EE7799ULL);
    int32_t qa = (int32_t)(ha % 512u) - 256;
    pat_a[k] = (float)(2 * qa + 1) * 0.0625f;

    uint64_t hb = nt2_splitmix64((uint64_t)k ^ 0x9977EE11CC33AA55ULL);
    int32_t qb = (int32_t)(hb % 64u) - 32;
    if (qb >= 0)
      ++qb;
    pat_b[k] = (float)qb * 0.5f;
  }
  for (uint32_t i = 0; i < WIDE_N; ++i)
    nan_buf[i] = NAN;

  float *base_a = nt2_align64_guard_base(raw_a, GUARD);
  float *base_b = nt2_align64_guard_base(raw_b, GUARD);
  float *base_c = nt2_align64_guard_base(raw_c, GUARD);

  // 1) Wide-short matrices (8 x 131072 = 1M > MAT2_ELEMENTWISE_THREAD_MIN_WORK)
  //    in both compact and row-padded layouts.
  verify_ew2_inplace_flat_case("ew2_wide_compact_8x131072", WIDE_M, WIDE_N, 0u,
                               1u, 4u, 1.75f, base_a, base_b, base_c, pat_a,
                               pat_b, nan_buf, GUARD);
  verify_ew2_inplace_flat_case("ew2_wide_padded_8x131072", WIDE_M, WIDE_N,
                               WIDE_PAD, 1u, 4u, 1.75f, base_a, base_b, base_c,
                               pat_a, pat_b, nan_buf, GUARD);

  // 2) Compact tall-skinny matrices with odd short columns (> 512K -> MT)
  //    exercising 1D flattening and unaligned starts / odd scalar tails.
  verify_ew2_inplace_flat_case("ew2_tall_131072x5", 131072u, 5u, 0u, 1u, 1u,
                               -2.25f, base_a, base_b, base_c, pat_a, pat_b,
                               nan_buf, GUARD);
  verify_ew2_inplace_flat_case("ew2_tall_131072x7", 131072u, 7u, 0u, 4u, 1u,
                               -2.25f, base_a, base_b, base_c, pat_a, pat_b,
                               nan_buf, GUARD);
  verify_ew2_inplace_flat_case("ew2_tall_65537x9_odd", 65537u, 9u, 0u, 3u, 2u,
                               -2.25f, base_a, base_b, base_c, pat_a, pat_b,
                               nan_buf, GUARD);

  free(raw_a);
  free(raw_b);
  free(raw_c);
  free(pat_a);
  free(pat_b);
  free(nan_buf);
}

// ============================================================================
// P0-3: subtractMat2[InPlace] & mulElemMat2[InPlace] comprehensive coverage
// ============================================================================

static void test_sub_mul_elem2(Rng *rng) {
  const float SENTINEL = 12345.625f;

  // 1) Zero dimensions: safely no-op without touching guarded memory.
  {
    const uint32_t zdims[3][2] = {{0u, 0u}, {0u, 5u}, {5u, 0u}};
    float guard[16];
    for (size_t i = 0; i < 16u; ++i)
      guard[i] = SENTINEL;
    for (size_t t = 0; t < 3u; ++t) {
      uint32_t r = zdims[t][0], c = zdims[t][1];
      Mat2 A = {r, c, c + 2u, 1u, guard};
      Mat2 B = {r, c, c + 2u, 1u, guard + 8u};
      Mat2 C = {r, c, c + 2u, 1u, guard};
      subtractMat2(&C, &A, &B);
      subtractMat2InPlace(&A, &B);
      mulElemMat2(&C, &A, &B);
      mulElemMat2InPlace(&A, &B);
      for (size_t i = 0; i < 16u; ++i) {
        if (!float_bits_eq(guard[i], SENTINEL)) {
          check_fail("sub_mul_zero_guard", guard[i], SENTINEL, (uint32_t)t,
                     (uint32_t)i);
          break;
        }
      }
    }
  }

  // 2) Small/medium shapes across compact, padded, transposed, and
  //    double-non-1 arbitrary strides with sentinel verification.
  const uint32_t dims[][2] = {
      {1u, 1u},   {1u, 17u},  {17u, 1u},    {3u, 19u},
      {19u, 33u}, {64u, 65u}, {257u, 263u},
  };
  for (size_t d = 0; d < sizeof(dims) / sizeof(dims[0]); ++d) {
    const uint32_t M = dims[d][0];
    const uint32_t N = dims[d][1];

    // 2a) Compact (pad=0), padded (pad=5), transposed (pad=5).
    for (int mode = 0; mode < 3; ++mode) {
      const int trans = (mode == 2);
      const uint32_t pad = (mode == 0) ? 0u : 5u;
      const uint32_t br = trans ? N : M;
      const uint32_t bc = trans ? M : N;
      const uint32_t stride = bc + pad;
      const size_t total = (size_t)(br + 1u) * stride + 1u;

      float *ab = (float *)malloc(total * sizeof(float));
      float *a0 = (float *)malloc(total * sizeof(float));
      float *bb = (float *)malloc(total * sizeof(float));
      float *cb = (float *)malloc(total * sizeof(float));
      for (size_t idx = 0; idx < total; ++idx) {
        ab[idx] = SENTINEL;
        bb[idx] = SENTINEL;
        cb[idx] = SENTINEL;
      }

      Mat2 Ab = {br, bc, stride, 1u, ab};
      Mat2 Bb = {br, bc, stride, 1u, bb};
      Mat2 Cb = {br, bc, stride, 1u, cb};
      Mat2 A = trans ? transposeMat2(&Ab) : Ab;
      Mat2 B = trans ? transposeMat2(&Bb) : Bb;
      Mat2 C = trans ? transposeMat2(&Cb) : Cb;
      fill_rand(&A, rng);
      fill_rand(&B, rng);
      memcpy(a0, ab, total * sizeof(float));
      Mat2 A0b = {br, bc, stride, 1u, a0};
      Mat2 A0 = trans ? transposeMat2(&A0b) : A0b;

      subtractMat2(&C, &A, &B);
      check_padded_sentinels("sub2_pad", cb, br, bc, stride, total, SENTINEL);
      for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
          float exp = get_elem(&A0, i, j) - get_elem(&B, i, j);
          float got = get_elem(&C, i, j);
          if (!finite_close(got, exp, 1e-6f)) {
            check_fail("subtractMat2", got, exp, i, j);
            i = M;
            break;
          }
        }
      }

      mulElemMat2(&C, &A, &B);
      check_padded_sentinels("mul2_pad", cb, br, bc, stride, total, SENTINEL);
      for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
          float exp = get_elem(&A0, i, j) * get_elem(&B, i, j);
          float got = get_elem(&C, i, j);
          if (!finite_close(got, exp, 1e-6f)) {
            check_fail("mulElemMat2", got, exp, i, j);
            i = M;
            break;
          }
        }
      }

      subtractMat2InPlace(&A, &B);
      check_padded_sentinels("sub2_ip_pad", ab, br, bc, stride, total,
                             SENTINEL);
      for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
          float exp = get_elem(&A0, i, j) - get_elem(&B, i, j);
          float got = get_elem(&A, i, j);
          if (!finite_close(got, exp, 1e-6f)) {
            check_fail("subtractMat2InPlace", got, exp, i, j);
            i = M;
            break;
          }
        }
      }

      memcpy(ab, a0, total * sizeof(float));
      mulElemMat2InPlace(&A, &B);
      check_padded_sentinels("mul2_ip_pad", ab, br, bc, stride, total,
                             SENTINEL);
      for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
          float exp = get_elem(&A0, i, j) * get_elem(&B, i, j);
          float got = get_elem(&A, i, j);
          if (!finite_close(got, exp, 1e-6f)) {
            check_fail("mulElemMat2InPlace", got, exp, i, j);
            i = M;
            break;
          }
        }
      }

      free(ab);
      free(a0);
      free(bb);
      free(cb);
    }

    // 2b) Arbitrary double-non-1 strides + full sentinel verification.
    if (M <= 64u && N <= 65u) {
      const uint32_t rs = 3u;
      const uint32_t cs = M * rs + 5u;
      const size_t cap = (size_t)M * rs + (size_t)N * cs + 8u;
      float *ab = (float *)malloc(cap * sizeof(float));
      float *a0 = (float *)malloc(cap * sizeof(float));
      float *bb = (float *)malloc(cap * sizeof(float));
      float *cb = (float *)malloc(cap * sizeof(float));
      unsigned char *in_view = (unsigned char *)calloc(cap, 1u);
      for (size_t idx = 0; idx < cap; ++idx) {
        ab[idx] = SENTINEL;
        bb[idx] = SENTINEL;
        cb[idx] = SENTINEL;
      }
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j)
          in_view[(size_t)i * rs + (size_t)j * cs] = 1u;

      Mat2 A = {M, N, rs, cs, ab};
      Mat2 A0 = {M, N, rs, cs, a0};
      Mat2 B = {M, N, rs, cs, bb};
      Mat2 C = {M, N, rs, cs, cb};
      fill_rand(&A, rng);
      fill_rand(&B, rng);
      memcpy(a0, ab, cap * sizeof(float));

      subtractMat2(&C, &A, &B);
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j) {
          float exp = get_elem(&A0, i, j) - get_elem(&B, i, j);
          if (!finite_close(get_elem(&C, i, j), exp, 1e-6f)) {
            check_fail("sub2_arb", get_elem(&C, i, j), exp, i, j);
            i = M;
            break;
          }
        }
      for (size_t idx = 0; idx < cap; ++idx)
        if (!in_view[idx] && !float_bits_eq(cb[idx], SENTINEL)) {
          check_fail("sub2_arb_sent", cb[idx], SENTINEL, (uint32_t)idx, 0u);
          break;
        }

      mulElemMat2(&C, &A, &B);
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j) {
          float exp = get_elem(&A0, i, j) * get_elem(&B, i, j);
          if (!finite_close(get_elem(&C, i, j), exp, 1e-6f)) {
            check_fail("mul2_arb", get_elem(&C, i, j), exp, i, j);
            i = M;
            break;
          }
        }
      for (size_t idx = 0; idx < cap; ++idx)
        if (!in_view[idx] && !float_bits_eq(cb[idx], SENTINEL)) {
          check_fail("mul2_arb_sent", cb[idx], SENTINEL, (uint32_t)idx, 0u);
          break;
        }

      subtractMat2InPlace(&A, &B);
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j) {
          float exp = get_elem(&A0, i, j) - get_elem(&B, i, j);
          if (!finite_close(get_elem(&A, i, j), exp, 1e-6f)) {
            check_fail("sub2_ip_arb", get_elem(&A, i, j), exp, i, j);
            i = M;
            break;
          }
        }
      for (size_t idx = 0; idx < cap; ++idx)
        if (!in_view[idx] && !float_bits_eq(ab[idx], SENTINEL)) {
          check_fail("sub2_ip_arb_sent", ab[idx], SENTINEL, (uint32_t)idx, 0u);
          break;
        }

      memcpy(ab, a0, cap * sizeof(float));
      mulElemMat2InPlace(&A, &B);
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j) {
          float exp = get_elem(&A0, i, j) * get_elem(&B, i, j);
          if (!finite_close(get_elem(&A, i, j), exp, 1e-6f)) {
            check_fail("mul2_ip_arb", get_elem(&A, i, j), exp, i, j);
            i = M;
            break;
          }
        }
      for (size_t idx = 0; idx < cap; ++idx)
        if (!in_view[idx] && !float_bits_eq(ab[idx], SENTINEL)) {
          check_fail("mul2_ip_arb_sent", ab[idx], SENTINEL, (uint32_t)idx, 0u);
          break;
        }

      free(in_view);
      free(ab);
      free(a0);
      free(bb);
      free(cb);
    }
  }
}

// ============================================================================
// P0-2: Tiny GEMM & Bidirectional Pack-Free GEMV (Row-GEMV + Col-GEMV)
// ============================================================================

static void verify_gemm2_arb_and_nan_dc(const char *tag, uint32_t M, uint32_t N,
                                        uint32_t K, Rng *rng) {
  const float SENTINEL = 12345.625f;
  const uint32_t a_rs = 2u, a_cs = M * a_rs + 3u;
  const uint32_t b_rs = 3u, b_cs = K * b_rs + 2u;
  const uint32_t c_rs = 2u, c_cs = M * c_rs + 3u;
  const uint32_t d_rs = 3u, d_cs = M * d_rs + 2u;
  const size_t cap_a = (size_t)M * a_rs + (size_t)K * a_cs + 8u;
  const size_t cap_b = (size_t)K * b_rs + (size_t)N * b_cs + 8u;
  const size_t cap_c = (size_t)M * c_rs + (size_t)N * c_cs + 8u;
  const size_t cap_d = (size_t)M * d_rs + (size_t)N * d_cs + 8u;

  float *ab = (float *)calloc(cap_a, sizeof(float));
  float *bb = (float *)calloc(cap_b, sizeof(float));
  float *cb = (float *)malloc(cap_c * sizeof(float));
  float *db = (float *)calloc(cap_d, sizeof(float));
  double *ref = (double *)calloc((size_t)M * N + 1u, sizeof(double));
  unsigned char *in_c = (unsigned char *)calloc(cap_c, 1u);
  if (!ab || !bb || !cb || !db || !ref || !in_c) {
    fprintf(stderr, "FAIL [%s]: allocation failed\n", tag);
    ++g_failures;
    free(ab);
    free(bb);
    free(cb);
    free(db);
    free(ref);
    free(in_c);
    return;
  }

  for (size_t idx = 0; idx < cap_c; ++idx)
    cb[idx] = SENTINEL;
  for (uint32_t i = 0; i < M; ++i)
    for (uint32_t j = 0; j < N; ++j)
      in_c[(size_t)i * c_rs + (size_t)j * c_cs] = 1u;

  Mat2 A = {M, K, a_rs, a_cs, ab};
  Mat2 B = {K, N, b_rs, b_cs, bb};
  Mat2 C = {M, N, c_rs, c_cs, cb};
  Mat2 D = {M, N, d_rs, d_cs, db};
  fill_rand(&A, rng);
  fill_rand(&B, rng);
  fill_rand(&D, rng);

  // Case 1: D == C with NaN-filled C and beta == 0.0f (must NOT produce NaN).
  fillMat2(&C, NAN);
  ref_gemm(ref, &A, &B, -1.5f, &C, 0.0f, M, N, K);
  gemmMat2(&C, &A, &B, -1.5f, &C, 0.0f);
  float tol = 1e-4f * (1.0f + sqrtf((float)K) * 2.5f);
  for (uint32_t i = 0; i < M; ++i) {
    for (uint32_t j = 0; j < N; ++j) {
      float got = get_elem(&C, i, j);
      float exp = (float)ref[(size_t)i * N + j];
      if (!finite_close(got, exp, tol)) {
        check_fail(tag, got, exp, i, j);
        i = M;
        break;
      }
    }
  }
  for (size_t idx = 0; idx < cap_c; ++idx) {
    if (!in_c[idx] && !float_bits_eq(cb[idx], SENTINEL)) {
      check_fail(tag, cb[idx], SENTINEL, (uint32_t)idx, 0u);
      break;
    }
  }

  // Case 2: D != C with alpha=-1.5, beta=-0.75.
  ref_gemm(ref, &A, &B, -1.5f, &D, -0.75f, M, N, K);
  gemmMat2(&C, &A, &B, -1.5f, &D, -0.75f);
  for (uint32_t i = 0; i < M; ++i) {
    for (uint32_t j = 0; j < N; ++j) {
      float got = get_elem(&C, i, j);
      float exp = (float)ref[(size_t)i * N + j];
      if (!finite_close(got, exp, tol)) {
        check_fail(tag, got, exp, i, j);
        i = M;
        break;
      }
    }
  }
  for (size_t idx = 0; idx < cap_c; ++idx) {
    if (!in_c[idx] && !float_bits_eq(cb[idx], SENTINEL)) {
      check_fail(tag, cb[idx], SENTINEL, (uint32_t)idx, 0u);
      break;
    }
  }

  // Case 3: D == C in-place with finite C and beta=1.0f.
  fill_rand(&C, rng);
  ref_gemm(ref, &A, &B, 1.0f, &C, 1.0f, M, N, K);
  gemmMat2(&C, &A, &B, 1.0f, &C, 1.0f);
  for (uint32_t i = 0; i < M; ++i) {
    for (uint32_t j = 0; j < N; ++j) {
      float got = get_elem(&C, i, j);
      float exp = (float)ref[(size_t)i * N + j];
      if (!finite_close(got, exp, tol)) {
        check_fail(tag, got, exp, i, j);
        i = M;
        break;
      }
    }
  }
  for (size_t idx = 0; idx < cap_c; ++idx) {
    if (!in_c[idx] && !float_bits_eq(cb[idx], SENTINEL)) {
      check_fail(tag, cb[idx], SENTINEL, (uint32_t)idx, 0u);
      break;
    }
  }

  free(ab);
  free(bb);
  free(cb);
  free(db);
  free(ref);
  free(in_c);
}

static void check_1d_vec_sentinels(const char *tag, const float *base,
                                   size_t guard, uint32_t len, uint32_t stride,
                                   float sentinel) {
  for (size_t g = 0; g < guard; ++g) {
    if (!float_bits_eq(base[g], sentinel)) {
      check_fail(tag, base[g], sentinel, 0u, (uint32_t)g);
      return;
    }
  }
  const float *p = base + guard;
  if (stride > 1u) {
    for (uint32_t i = 0; i < len; ++i) {
      for (uint32_t s = 1u; s < stride; ++s) {
        float v = p[(size_t)i * stride + s];
        if (!float_bits_eq(v, sentinel)) {
          check_fail(tag, v, sentinel, i, s);
          return;
        }
      }
    }
  }
  const size_t end = (size_t)len * stride;
  for (size_t g = 0; g < guard; ++g) {
    if (!float_bits_eq(p[end + g], sentinel)) {
      check_fail(tag, p[end + g], sentinel, 1u, (uint32_t)g);
      return;
    }
  }
}

// Run all (alpha, d_mode, beta) combinations on a prepared Row-GEMV view
// (M == 1) against precomputed dot_ref[j] = sum_k A[0,k] * B[k,j].
static void run_row_gemv_combos(const char *tag, const Mat2 *A, const Mat2 *B,
                                Mat2 *C, float *c_raw, size_t c_guard,
                                const Mat2 *D, const float *c_orig,
                                const double *dot_ref, float sentinel) {
  const uint32_t N = C->cols;
  const uint32_t K = A->cols;
  const float alphas[2] = {1.0f, -1.5f};
  // {d_mode: 0=NULL, 1=D!=C, 2=D==C, beta}
  const int d_modes[8] = {0, 0, 1, 1, 1, 2, 2, 2};
  const float betas[8] = {0.0f, 1.0f, 0.0f, 1.0f, -0.75f, 0.0f, 1.0f, -0.75f};

  for (int ai = 0; ai < 2; ++ai) {
    const float alpha = alphas[ai];
    for (int ci = 0; ci < 8; ++ci) {
      const int d_mode = d_modes[ci];
      const float beta = betas[ci];
      const int has_d = (d_mode != 0 && beta != 0.0f);
      const float tol =
          1e-4f *
          (1.0f + sqrtf((float)K) * (fabsf(alpha) + 1.0f) + fabsf(beta));

      // Reset C sentinels and logical contents.
      const size_t c_span = (size_t)N * C->col_stride;
      for (size_t idx = 0; idx < c_guard + c_span + c_guard; ++idx)
        c_raw[idx] = sentinel;
      if (d_mode == 2 && beta != 0.0f) {
        for (uint32_t j = 0; j < N; ++j)
          C->data[(size_t)j * C->col_stride] = c_orig[j];
      } else {
        for (uint32_t j = 0; j < N; ++j)
          C->data[(size_t)j * C->col_stride] = NAN;
      }

      const Mat2 *D_ptr = (d_mode == 0) ? NULL : (d_mode == 2 ? C : D);
      if (alpha == 1.0f && d_mode == 0 && beta == 0.0f)
        mulMat2(C, A, B);
      else
        gemmMat2(C, A, B, alpha, D_ptr, beta);

      int errs = 0;
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        double acc = (double)alpha * dot_ref[j];
        if (has_d) {
          float dv = (d_mode == 2) ? c_orig[j] : get_elem(D, 0u, j);
          acc += (double)beta * (double)dv;
        }
        float got = get_elem(C, 0u, j);
        float exp = (float)acc;
        if (!finite_close(got, exp, tol)) {
          check_fail(tag, got, exp, (uint32_t)(ai * 8 + ci), j);
          ++errs;
        }
      }
      check_1d_vec_sentinels(tag, c_raw, c_guard, N, C->col_stride, sentinel);
    }
  }
}

// Run all (alpha, d_mode, beta) combinations on a prepared Col-GEMV view
// (N == 1) against precomputed dot_ref[i] = sum_k A[i,k] * B[k,0].
static void run_col_gemv_combos(const char *tag, const Mat2 *A, const Mat2 *B,
                                Mat2 *C, float *c_raw, size_t c_guard,
                                const Mat2 *D, const float *c_orig,
                                const double *dot_ref, float sentinel) {
  const uint32_t M = C->rows;
  const uint32_t K = A->cols;
  const float alphas[2] = {1.0f, -1.25f};
  const int d_modes[7] = {0, 1, 1, 1, 2, 2, 2};
  const float betas[7] = {0.0f, 0.0f, 1.0f, -0.75f, 0.0f, 1.0f, -0.75f};

  for (int ai = 0; ai < 2; ++ai) {
    const float alpha = alphas[ai];
    for (int ci = 0; ci < 7; ++ci) {
      const int d_mode = d_modes[ci];
      const float beta = betas[ci];
      const int has_d = (d_mode != 0 && beta != 0.0f);
      const float tol =
          1e-4f *
          (1.0f + sqrtf((float)K) * (fabsf(alpha) + 1.0f) + fabsf(beta));

      const size_t c_span = (size_t)M * C->row_stride;
      for (size_t idx = 0; idx < c_guard + c_span + c_guard; ++idx)
        c_raw[idx] = sentinel;
      if (d_mode == 2 && beta != 0.0f) {
        for (uint32_t i = 0; i < M; ++i)
          C->data[(size_t)i * C->row_stride] = c_orig[i];
      } else {
        for (uint32_t i = 0; i < M; ++i)
          C->data[(size_t)i * C->row_stride] = NAN;
      }

      const Mat2 *D_ptr = (d_mode == 0) ? NULL : (d_mode == 2 ? C : D);
      if (alpha == 1.0f && d_mode == 0 && beta == 0.0f)
        mulMat2(C, A, B);
      else
        gemmMat2(C, A, B, alpha, D_ptr, beta);

      int errs = 0;
      for (uint32_t i = 0; i < M && errs < 3; ++i) {
        double acc = (double)alpha * dot_ref[i];
        if (has_d) {
          float dv = (d_mode == 2) ? c_orig[i] : get_elem(D, i, 0u);
          acc += (double)beta * (double)dv;
        }
        float got = get_elem(C, i, 0u);
        float exp = (float)acc;
        if (!finite_close(got, exp, tol)) {
          check_fail(tag, got, exp, i, (uint32_t)(ai * 7 + ci));
          ++errs;
        }
      }
      check_1d_vec_sentinels(tag, c_raw, c_guard, M, C->row_stride, sentinel);
    }
  }
}

static void test_tiny_and_gemv2(Rng *rng) {
  const float SENTINEL = 12345.625f;
  const size_t GUARD = 16u;

  // 1) Teaching & boundary Tiny GEMM + 1x1xK shapes (incl. >4096 K-block and
  //    extreme aspect ratio 2x2048x1 == MATMUL_TINY_MAX_WORK).
  {
    const uint32_t tiny_shapes[][3] = {
        {1u, 1u, 1u},    {1u, 1u, 17u},   {1u, 1u, 4500u}, {4u, 2u, 3u},
        {4u, 1u, 3u},    {2u, 3u, 4u},    {4u, 4u, 4u},    {7u, 9u, 13u},
        {16u, 16u, 16u}, {2u, 2048u, 1u},
    };
    for (size_t s = 0; s < sizeof(tiny_shapes) / sizeof(tiny_shapes[0]); ++s) {
      uint32_t M = tiny_shapes[s][0];
      uint32_t N = tiny_shapes[s][1];
      uint32_t K = tiny_shapes[s][2];
      char tag[64];
      snprintf(tag, sizeof(tag), "tiny_%ux%ux%u_NN", M, N, K);
      verify_gemm_case(tag, M, N, K, 0, 0, 0, 0, 0, 1.0f, 0.0f, rng);
      snprintf(tag, sizeof(tag), "tiny_%ux%ux%u_NT_D", M, N, K);
      verify_gemm_case(tag, M, N, K, 0, 1, 0, 0, 1, -1.5f, -0.75f, rng);
      snprintf(tag, sizeof(tag), "tiny_%ux%ux%u_TN_DC", M, N, K);
      verify_gemm_case(tag, M, N, K, 1, 0, 0, 0, 2, 1.25f, 0.5f, rng);
      snprintf(tag, sizeof(tag), "tiny_%ux%ux%u_TT_tC", M, N, K);
      verify_gemm_case(tag, M, N, K, 1, 1, 1, 1, 1, 1.0f, 1.0f, rng);
      snprintf(tag, sizeof(tag), "tiny_%ux%ux%u_arb_nanDC", M, N, K);
      verify_gemm2_arb_and_nan_dc(tag, M, N, K, rng);
    }
  }

  // 2) Comprehensive Row-GEMV (M == 1) sweep across strip boundaries,
  //    G1/G2/strided-A/strided-CD/double-non-1 layouts, alpha, beta, D modes.
  {
    const uint32_t Ns[] = {1u, 3u, 4u, 7u, 16u, 33u, 64u, 1025u, 2049u};
    const uint32_t Ks[] = {1u, 7u, 65u, 513u};
    const uint32_t MAX_N = 2049u;
    const uint32_t MAX_K = 513u;
    const size_t A_CAP = (size_t)MAX_K * 3u + 16u;
    const size_t B_CAP = (size_t)MAX_N * ((size_t)MAX_K * 2u + 8u) + 16u;
    const size_t C_CAP = GUARD + (size_t)MAX_N * 3u + GUARD;
    const size_t D_CAP = (size_t)MAX_N * 3u + 16u;

    float *a_buf = (float *)malloc(A_CAP * sizeof(float));
    float *b_buf = (float *)malloc(B_CAP * sizeof(float));
    float *c_raw = (float *)malloc(C_CAP * sizeof(float));
    float *d_buf = (float *)malloc(D_CAP * sizeof(float));
    float *c_orig = (float *)malloc((size_t)MAX_N * sizeof(float));
    double *dot_ref = (double *)malloc((size_t)MAX_N * sizeof(double));
    if (!a_buf || !b_buf || !c_raw || !d_buf || !c_orig || !dot_ref) {
      fprintf(stderr, "FAIL [test_tiny_and_gemv2]: Row-GEMV alloc failed\n");
      ++g_failures;
      free(a_buf);
      free(b_buf);
      free(c_raw);
      free(d_buf);
      free(c_orig);
      free(dot_ref);
      return;
    }

    for (size_t ni = 0; ni < sizeof(Ns) / sizeof(Ns[0]); ++ni) {
      const uint32_t N = Ns[ni];
      for (size_t ki = 0; ki < sizeof(Ks) / sizeof(Ks[0]); ++ki) {
        const uint32_t K = Ks[ki];
        // Layout:
        //   0: G1 row-major (unit A/C/D)
        //   1: G2 col-major B^T (unit A/C/D)
        //   2: G1 + non-unit A & C/D
        //   3: G2 + non-unit A & C/D
        //   4: double-non-1 arbitrary B + non-unit A/C/D
        for (int lay = 0; lay < 5; ++lay) {
          uint32_t a_cs = (lay == 0 || lay == 1) ? 1u : (lay == 4 ? 2u : 3u);
          uint32_t c_cs = (lay == 0 || lay == 1) ? 1u : (lay == 4 ? 2u : 3u);
          uint32_t d_cs = (lay == 0 || lay == 1) ? 1u : (lay == 4 ? 3u : 2u);
          uint32_t b_rs, b_cs;
          if (lay == 0 || lay == 2) {
            b_rs = N + 5u;
            b_cs = 1u;
          } else if (lay == 1 || lay == 3) {
            b_rs = 1u;
            b_cs = K + 5u;
          } else {
            b_rs = 2u;
            b_cs = K * 2u + 3u;
          }

          Mat2 A = {1u, K, K * a_cs + 3u, a_cs, a_buf};
          Mat2 B = {K, N, b_rs, b_cs, b_buf};
          Mat2 C = {1u, N, N * c_cs + 3u, c_cs, c_raw + GUARD};
          Mat2 D = {1u, N, N * d_cs + 3u, d_cs, d_buf};

          fill_rand(&A, rng);
          fill_rand(&B, rng);
          fill_rand(&D, rng);
          for (uint32_t j = 0; j < N; ++j)
            c_orig[j] = rng_f(rng) * 2.0f - 1.0f;

          for (uint32_t j = 0; j < N; ++j) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k)
              acc += (double)get_elem(&A, 0u, k) * (double)get_elem(&B, k, j);
            dot_ref[j] = acc;
          }

          char tag[64];
          snprintf(tag, sizeof(tag), "rgemv_N%u_K%u_L%d", N, K, lay);
          run_row_gemv_combos(tag, &A, &B, &C, c_raw, GUARD, &D, c_orig,
                              dot_ref, SENTINEL);
        }
      }
    }

    free(a_buf);
    free(b_buf);
    free(c_raw);
    free(d_buf);
    free(c_orig);
    free(dot_ref);
  }

  // 3) Large multi-threaded Row-GEMV (>= 524,288) & multi-block K > 4096.
  {
    const uint32_t cases[][2] = {
        {769u, 1029u}, // 791,301 >= 524,288 (MT G1, G2 zero-copy/scaled, arb)
        {4200u, 200u}, // 840,000 >= 524,288, crosses MATMUL_GEMV_AX_BLOCK=4096
        {4200u, 33u},  // inline < 524,288, crosses MATMUL_GEMV_AX_BLOCK=4096
    };
    const size_t MAX_K = 4200u;
    const size_t MAX_N = 1029u;
    const size_t B_CAP_ARB =
        (size_t)769u * 2u + (size_t)MAX_N * (769u * 2u + 3u) + 16u;
    const size_t B_CAP_BIGK = (size_t)MAX_K * (200u + 8u) + 16u;
    const size_t B_CAP = B_CAP_ARB > B_CAP_BIGK ? B_CAP_ARB : B_CAP_BIGK;
    float *a_buf = (float *)malloc((MAX_K * 3u + 16u) * sizeof(float));
    float *b_buf = (float *)malloc(B_CAP * sizeof(float));
    float *c_raw =
        (float *)malloc((GUARD + MAX_N * 3u + GUARD) * sizeof(float));
    float *d_buf = (float *)malloc((MAX_N * 3u + 16u) * sizeof(float));
    float *c_orig = (float *)malloc(MAX_N * sizeof(float));
    double *dot_ref = (double *)malloc(MAX_N * sizeof(double));
    if (!a_buf || !b_buf || !c_raw || !d_buf || !c_orig || !dot_ref) {
      fprintf(stderr, "FAIL [test_tiny_and_gemv2]: MT Row-GEMV alloc failed\n");
      ++g_failures;
      free(a_buf);
      free(b_buf);
      free(c_raw);
      free(d_buf);
      free(c_orig);
      free(dot_ref);
      return;
    }

    for (size_t ci = 0; ci < 3u; ++ci) {
      const uint32_t K = cases[ci][0];
      const uint32_t N = cases[ci][1];
      const int max_lay = (ci == 0u) ? 5 : 4;
      for (int lay = 0; lay < max_lay; ++lay) {
        // 0: G1 unit, 1: G2 unit (tests alpha=1 zero-copy & alpha=-1.5 scaled),
        // 2: G1 strided A/C/D, 3: G2 strided A/C/D, 4: double-non-1 strided B
        uint32_t a_cs = (lay == 0 || lay == 1) ? 1u : 3u;
        uint32_t c_cs = (lay == 0 || lay == 1) ? 1u : 2u;
        uint32_t d_cs = (lay == 0 || lay == 1) ? 1u : 3u;
        uint32_t b_rs, b_cs;
        if (lay == 0 || lay == 2) {
          b_rs = N + 5u;
          b_cs = 1u;
        } else if (lay == 1 || lay == 3) {
          b_rs = 1u;
          b_cs = K + 5u;
        } else {
          b_rs = 2u;
          b_cs = K * 2u + 3u;
        }

        Mat2 A = {1u, K, K * a_cs + 3u, a_cs, a_buf};
        Mat2 B = {K, N, b_rs, b_cs, b_buf};
        Mat2 C = {1u, N, N * c_cs + 3u, c_cs, c_raw + GUARD};
        Mat2 D = {1u, N, N * d_cs + 3u, d_cs, d_buf};
        fill_rand(&A, rng);
        fill_rand(&B, rng);
        fill_rand(&D, rng);
        for (uint32_t j = 0; j < N; ++j)
          c_orig[j] = rng_f(rng) * 2.0f - 1.0f;
        for (uint32_t j = 0; j < N; ++j) {
          double acc = 0.0;
          for (uint32_t k = 0; k < K; ++k)
            acc += (double)get_elem(&A, 0u, k) * (double)get_elem(&B, k, j);
          dot_ref[j] = acc;
        }
        char tag[64];
        snprintf(tag, sizeof(tag), "mt_rgemv_K%u_N%u_L%d", K, N, lay);
        run_row_gemv_combos(tag, &A, &B, &C, c_raw, GUARD, &D, c_orig, dot_ref,
                            SENTINEL);
      }
    }

    free(a_buf);
    free(b_buf);
    free(c_raw);
    free(d_buf);
    free(c_orig);
    free(dot_ref);
  }

  // 4) Col-GEMV (N == 1): small/medium + large MT (M=1029, K=769) +
  //    multi-block (M=200, K=4200), covering A row-major, A^T col-major,
  //    double-non-1 strided A, strided B/C/D, D==C, NaN-C, and sentinels.
  {
    const uint32_t col_cases[][2] = {
        {1u, 1u},     {3u, 7u},      {33u, 65u},
        {1025u, 65u}, {1029u, 769u}, {200u, 4200u},
    };
    const size_t MAX_M = 1029u;
    const size_t MAX_K = 4200u;
    const size_t A_CAP_ARB =
        (size_t)MAX_M * 2u + (size_t)769u * (MAX_M * 2u + 3u) + 16u;
    const size_t A_CAP_BIGK = (size_t)MAX_K * (200u + 8u) + 16u;
    const size_t A_CAP = A_CAP_ARB > A_CAP_BIGK ? A_CAP_ARB : A_CAP_BIGK;
    float *a_buf = (float *)malloc(A_CAP * sizeof(float));
    float *b_buf = (float *)malloc((MAX_K * 3u + 16u) * sizeof(float));
    float *c_raw =
        (float *)malloc((GUARD + MAX_M * 3u + GUARD) * sizeof(float));
    float *d_buf = (float *)malloc((MAX_M * 3u + 16u) * sizeof(float));
    float *c_orig = (float *)malloc(MAX_M * sizeof(float));
    double *dot_ref = (double *)malloc(MAX_M * sizeof(double));
    if (!a_buf || !b_buf || !c_raw || !d_buf || !c_orig || !dot_ref) {
      fprintf(stderr, "FAIL [test_tiny_and_gemv2]: Col-GEMV alloc failed\n");
      ++g_failures;
      free(a_buf);
      free(b_buf);
      free(c_raw);
      free(d_buf);
      free(c_orig);
      free(dot_ref);
      return;
    }

    for (size_t ci = 0; ci < sizeof(col_cases) / sizeof(col_cases[0]); ++ci) {
      const uint32_t M = col_cases[ci][0];
      const uint32_t K = col_cases[ci][1];
      const int max_lay = (K <= 769u) ? 5 : 4;
      for (int lay = 0; lay < max_lay; ++lay) {
        // 0: A row-major (transposed to G2 col-major in gemv_row_mat2), unit
        // B/C 1: A^T col-major (transposed to G1 row-major), unit B/C 2: A
        // row-major + strided B/C/D 3: A^T col-major + strided B/C/D 4: A
        // double-non-1 arbitrary stride + strided B/C/D
        uint32_t b_rs = (lay == 0 || lay == 1) ? 1u : 3u;
        uint32_t c_rs = (lay == 0 || lay == 1) ? 1u : 3u;
        uint32_t d_rs = (lay == 0 || lay == 1) ? 1u : 2u;
        uint32_t a_rs, a_cs;
        if (lay == 0 || lay == 2) {
          a_rs = K + 5u;
          a_cs = 1u;
        } else if (lay == 1 || lay == 3) {
          a_rs = 1u;
          a_cs = M + 5u;
        } else {
          a_rs = 2u;
          a_cs = M * 2u + 3u;
        }

        Mat2 A = {M, K, a_rs, a_cs, a_buf};
        Mat2 B = {K, 1u, b_rs, 1u, b_buf};
        Mat2 C = {M, 1u, c_rs, 1u, c_raw + GUARD};
        Mat2 D = {M, 1u, d_rs, 1u, d_buf};
        fill_rand(&A, rng);
        fill_rand(&B, rng);
        fill_rand(&D, rng);
        for (uint32_t i = 0; i < M; ++i)
          c_orig[i] = rng_f(rng) * 2.0f - 1.0f;

        for (uint32_t i = 0; i < M; ++i) {
          double acc = 0.0;
          for (uint32_t k = 0; k < K; ++k)
            acc += (double)get_elem(&A, i, k) * (double)get_elem(&B, k, 0u);
          dot_ref[i] = acc;
        }

        char tag[64];
        snprintf(tag, sizeof(tag), "cgemv_M%u_K%u_L%d", M, K, lay);
        run_col_gemv_combos(tag, &A, &B, &C, c_raw, GUARD, &D, c_orig, dot_ref,
                            SENTINEL);
      }
    }

    free(a_buf);
    free(b_buf);
    free(c_raw);
    free(d_buf);
    free(c_orig);
    free(dot_ref);
  }
}

// ============================================================================
// P0-4: Mat2 Reductions (sum, mean, max, reduceSum/Mean/Max, argmax)
// ============================================================================

static int float_reduce_eq(float got, double ref, double rel_tol,
                           double abs_tol) {
  if (isnan(ref))
    return isnan(got) != 0;
  if (isnan(got))
    return 0;
  if (isinf(ref))
    return isinf(got) && ((got > 0.0f) == (ref > 0.0));
  if (isinf(got))
    return 0;
  double tol = rel_tol * fabs(ref) + abs_tol;
  return fabs((double)got - ref) <= tol;
}

static void ref_reduce2_full(const Mat2 *m, double *out_sum, double *out_mean,
                             float *out_max) {
  double s = 0.0;
  float best = 0.0f;
  int have_best = 0;
  for (uint32_t i = 0; i < m->rows; ++i) {
    for (uint32_t j = 0; j < m->cols; ++j) {
      float v = get_elem(m, i, j);
      s += (double)v;
      if (!have_best) {
        best = v;
        have_best = 1;
      } else if (!isnan(best) && (v > best || isnan(v))) {
        best = v;
      }
    }
  }
  *out_sum = s;
  *out_mean = (m->rows > 0u && m->cols > 0u)
                  ? (s / ((double)m->rows * (double)m->cols))
                  : 0.0;
  if (out_max)
    *out_max = best;
}

static void ref_reduce2_axis(const Mat2 *m, uint32_t axis, double *out_sum,
                             double *out_mean, float *out_max,
                             uint32_t *out_argmax) {
  if (axis == 0u) {
    for (uint32_t j = 0; j < m->cols; ++j) {
      double s = 0.0;
      float best = 0.0f;
      uint32_t best_idx = 0u;
      for (uint32_t i = 0; i < m->rows; ++i) {
        float v = get_elem(m, i, j);
        s += (double)v;
        if (i == 0u) {
          best = v;
          best_idx = 0u;
        } else if (!isnan(best) && (v > best || isnan(v))) {
          best = v;
          best_idx = i;
        }
      }
      out_sum[j] = s;
      out_mean[j] = (m->rows > 0u) ? (s / (double)m->rows) : 0.0;
      if (out_max)
        out_max[j] = best;
      if (out_argmax)
        out_argmax[j] = best_idx;
    }
  } else {
    for (uint32_t i = 0; i < m->rows; ++i) {
      double s = 0.0;
      float best = 0.0f;
      uint32_t best_idx = 0u;
      for (uint32_t j = 0; j < m->cols; ++j) {
        float v = get_elem(m, i, j);
        s += (double)v;
        if (j == 0u) {
          best = v;
          best_idx = 0u;
        } else if (!isnan(best) && (v > best || isnan(v))) {
          best = v;
          best_idx = j;
        }
      }
      out_sum[i] = s;
      out_mean[i] = (m->cols > 0u) ? (s / (double)m->cols) : 0.0;
      if (out_max)
        out_max[i] = best;
      if (out_argmax)
        out_argmax[i] = best_idx;
    }
  }
}

static void check_u32_guards(const char *tag, const uint32_t *raw, size_t guard,
                             uint32_t len, uint32_t sentinel) {
  for (size_t g = 0; g < guard; ++g) {
    if (raw[g] != sentinel || raw[guard + len + g] != sentinel) {
      fprintf(stderr, "FAIL [%s]: u32 guard corrupt at %u\n", tag, (uint32_t)g);
      ++g_failures;
      return;
    }
  }
}

static void verify_reduce2_all_ops(const char *tag, const Mat2 *M,
                                   uint32_t dst_stride) {
  const float SENTINEL = 12345.625f;
  const uint32_t IDX_SENTINEL = 0xDEADBEEFu;
  const size_t GUARD = 16u;
  const uint32_t rows = M->rows;
  const uint32_t cols = M->cols;

  // Full reductions
  double ref_sum = 0.0, ref_mean = 0.0;
  float ref_max = 0.0f;
  ref_reduce2_full(M, &ref_sum, &ref_mean, &ref_max);
  float got_sum = sumMat2(M);
  float got_mean = meanMat2(M);
  float got_max = maxMat2(M);
  if (!float_reduce_eq(got_sum, ref_sum, 1e-5, 1e-5))
    check_fail_tol(tag, got_sum, ref_sum, 1e-5 * fabs(ref_sum) + 1e-5, 0u, 0u);
  if (!float_reduce_eq(got_mean, ref_mean, 1e-5, 1e-5))
    check_fail_tol(tag, got_mean, ref_mean, 1e-5 * fabs(ref_mean) + 1e-5, 0u,
                   1u);
  if (!float_reduce_eq(got_max, (double)ref_max, 0.0, 0.0))
    check_fail(tag, got_max, ref_max, 0u, 2u);

  // Dual-axis reductions (axis 0 and axis 1)
  for (uint32_t axis = 0u; axis <= 1u; ++axis) {
    const uint32_t out_len = (axis == 0u) ? cols : rows;
    const size_t raw_n = GUARD + (size_t)out_len * dst_stride + GUARD;
    float *d_raw = (float *)malloc(raw_n * sizeof(float));
    uint32_t *i_raw =
        (uint32_t *)malloc((GUARD + out_len + GUARD) * sizeof(uint32_t));
    double *r_sum = (double *)malloc((size_t)out_len * sizeof(double));
    double *r_mean = (double *)malloc((size_t)out_len * sizeof(double));
    float *r_max = (float *)malloc((size_t)out_len * sizeof(float));
    uint32_t *r_arg = (uint32_t *)malloc((size_t)out_len * sizeof(uint32_t));

    ref_reduce2_axis(M, axis, r_sum, r_mean, r_max, r_arg);

    Mat2 D;
    if (axis == 0u) {
      D.rows = 1u;
      D.cols = cols;
      D.row_stride = cols * dst_stride + 3u;
      D.col_stride = dst_stride;
      D.data = d_raw + GUARD;
    } else {
      D.rows = rows;
      D.cols = 1u;
      D.row_stride = dst_stride;
      D.col_stride = 1u;
      D.data = d_raw + GUARD;
    }

    // reduceSumMat2
    for (size_t k = 0; k < raw_n; ++k)
      d_raw[k] = SENTINEL;
    reduceSumMat2(&D, M, axis);
    check_1d_vec_sentinels(tag, d_raw, GUARD, out_len, dst_stride, SENTINEL);
    for (uint32_t k = 0; k < out_len; ++k) {
      float got = (axis == 0u) ? get_elem(&D, 0u, k) : get_elem(&D, k, 0u);
      if (!float_reduce_eq(got, r_sum[k], 1e-5, 1e-5)) {
        check_fail_tol(tag, got, r_sum[k], 1e-5 * fabs(r_sum[k]) + 1e-5, axis,
                       k);
        break;
      }
    }

    // reduceMeanMat2
    for (size_t k = 0; k < raw_n; ++k)
      d_raw[k] = SENTINEL;
    reduceMeanMat2(&D, M, axis);
    check_1d_vec_sentinels(tag, d_raw, GUARD, out_len, dst_stride, SENTINEL);
    for (uint32_t k = 0; k < out_len; ++k) {
      float got = (axis == 0u) ? get_elem(&D, 0u, k) : get_elem(&D, k, 0u);
      if (!float_reduce_eq(got, r_mean[k], 1e-5, 1e-5)) {
        check_fail_tol(tag, got, r_mean[k], 1e-5 * fabs(r_mean[k]) + 1e-5, axis,
                       k);
        break;
      }
    }

    // reduceMaxMat2
    for (size_t k = 0; k < raw_n; ++k)
      d_raw[k] = SENTINEL;
    reduceMaxMat2(&D, M, axis);
    check_1d_vec_sentinels(tag, d_raw, GUARD, out_len, dst_stride, SENTINEL);
    for (uint32_t k = 0; k < out_len; ++k) {
      float got = (axis == 0u) ? get_elem(&D, 0u, k) : get_elem(&D, k, 0u);
      if (!float_reduce_eq(got, (double)r_max[k], 0.0, 0.0)) {
        check_fail(tag, got, r_max[k], axis, k);
        break;
      }
    }

    // argmaxMat2
    for (size_t k = 0; k < GUARD + out_len + GUARD; ++k)
      i_raw[k] = IDX_SENTINEL;
    argmaxMat2(i_raw + GUARD, M, axis);
    check_u32_guards(tag, i_raw, GUARD, out_len, IDX_SENTINEL);
    for (uint32_t k = 0; k < out_len; ++k) {
      if (i_raw[GUARD + k] != r_arg[k]) {
        fprintf(stderr, "FAIL [%s argmax ax=%u] at %u: got=%u exp=%u\n", tag,
                axis, k, i_raw[GUARD + k], r_arg[k]);
        ++g_failures;
        break;
      }
    }

    free(d_raw);
    free(i_raw);
    free(r_sum);
    free(r_mean);
    free(r_max);
    free(r_arg);
  }
}

static void test_reduce2(Rng *rng) {
  const float SENTINEL = 12345.625f;

  // 1) Empty matrices: 0x0, 0x5, 5x0 (guarded & NULL data).
  {
    const uint32_t zdims[3][2] = {{0u, 0u}, {0u, 5u}, {5u, 0u}};
    float guard[16];
    for (size_t i = 0; i < 16u; ++i)
      guard[i] = SENTINEL;
    for (size_t t = 0; t < 3u; ++t) {
      uint32_t r = zdims[t][0], c = zdims[t][1];
      Mat2 z = {r, c, c + 2u, 1u, guard};
      Mat2 zn = {r, c, 1u, 1u, NULL};
      if (sumMat2(&z) != 0.0f || meanMat2(&z) != 0.0f || sumMat2(&zn) != 0.0f ||
          meanMat2(&zn) != 0.0f) {
        fprintf(stderr, "FAIL [reduce2_empty (%u,%u)]: non-zero sum/mean\n", r,
                c);
        ++g_failures;
      }
    }

    // 0x5 axis=0 -> dst 1x5 filled with 0.0f (unit & strided dst + sentinels).
    for (uint32_t ds = 1u; ds <= 3u; ds += 2u) {
      float d_raw[16 + 5 * 3 + 16];
      Mat2 src05 = {0u, 5u, 5u, 1u, NULL};
      Mat2 dst15 = {1u, 5u, 5u * ds + 2u, ds, d_raw + 16};

      for (size_t k = 0; k < sizeof(d_raw) / sizeof(d_raw[0]); ++k)
        d_raw[k] = SENTINEL;
      for (uint32_t j = 0; j < 5u; ++j)
        dst15.data[(size_t)j * ds] = NAN;
      reduceSumMat2(&dst15, &src05, 0u);
      check_1d_vec_sentinels("rsum2_0x5_ax0_sent", d_raw, 16u, 5u, ds,
                             SENTINEL);
      for (uint32_t j = 0; j < 5u; ++j)
        if (!float_bits_eq(get_elem(&dst15, 0u, j), 0.0f))
          check_fail("rsum2_0x5_ax0", get_elem(&dst15, 0u, j), 0.0f, 0u, j);

      for (uint32_t j = 0; j < 5u; ++j)
        dst15.data[(size_t)j * ds] = 99.5f;
      reduceMeanMat2(&dst15, &src05, 0u);
      check_1d_vec_sentinels("rmean2_0x5_ax0_sent", d_raw, 16u, 5u, ds,
                             SENTINEL);
      for (uint32_t j = 0; j < 5u; ++j)
        if (!float_bits_eq(get_elem(&dst15, 0u, j), 0.0f))
          check_fail("rmean2_0x5_ax0", get_elem(&dst15, 0u, j), 0.0f, 0u, j);
    }

    // 5x0 axis=1 -> dst 5x1 filled with 0.0f (unit & strided dst + sentinels).
    for (uint32_t ds = 1u; ds <= 3u; ds += 2u) {
      float d_raw[16 + 5 * 3 + 16];
      Mat2 src50 = {5u, 0u, 1u, 1u, NULL};
      Mat2 dst51 = {5u, 1u, ds, 1u, d_raw + 16};

      for (size_t k = 0; k < sizeof(d_raw) / sizeof(d_raw[0]); ++k)
        d_raw[k] = SENTINEL;
      for (uint32_t i = 0; i < 5u; ++i)
        dst51.data[(size_t)i * ds] = NAN;
      reduceSumMat2(&dst51, &src50, 1u);
      check_1d_vec_sentinels("rsum2_5x0_ax1_sent", d_raw, 16u, 5u, ds,
                             SENTINEL);
      for (uint32_t i = 0; i < 5u; ++i)
        if (!float_bits_eq(get_elem(&dst51, i, 0u), 0.0f))
          check_fail("rsum2_5x0_ax1", get_elem(&dst51, i, 0u), 0.0f, i, 0u);

      for (uint32_t i = 0; i < 5u; ++i)
        dst51.data[(size_t)i * ds] = 99.5f;
      reduceMeanMat2(&dst51, &src50, 1u);
      check_1d_vec_sentinels("rmean2_5x0_ax1_sent", d_raw, 16u, 5u, ds,
                             SENTINEL);
      for (uint32_t i = 0; i < 5u; ++i)
        if (!float_bits_eq(get_elem(&dst51, i, 0u), 0.0f))
          check_fail("rmean2_5x0_ax1", get_elem(&dst51, i, 0u), 0.0f, i, 0u);
    }

    // Zero output dim no-ops for sum/mean/max/argmax.
    {
      Mat2 src50 = {5u, 0u, 1u, 1u, guard};
      Mat2 dst10 = {1u, 0u, 1u, 1u, guard};
      Mat2 src05 = {0u, 5u, 5u, 1u, guard};
      Mat2 dst01 = {0u, 1u, 1u, 1u, guard};
      Mat2 src00 = {0u, 0u, 1u, 1u, guard};
      Mat2 dst10z = {1u, 0u, 1u, 1u, guard};
      Mat2 dst01z = {0u, 1u, 1u, 1u, guard};
      reduceSumMat2(&dst10, &src50, 0u);
      reduceMeanMat2(&dst10, &src50, 0u);
      reduceMaxMat2(&dst10, &src50, 0u);
      argmaxMat2(NULL, &src50, 0u);
      reduceSumMat2(&dst01, &src05, 1u);
      reduceMeanMat2(&dst01, &src05, 1u);
      reduceMaxMat2(&dst01, &src05, 1u);
      argmaxMat2(NULL, &src05, 1u);
      reduceSumMat2(&dst10z, &src00, 0u);
      reduceMeanMat2(&dst01z, &src00, 1u);
      for (size_t i = 0; i < 16u; ++i) {
        if (!float_bits_eq(guard[i], SENTINEL)) {
          check_fail("reduce2_zero_out_guard", guard[i], SENTINEL, 0u,
                     (uint32_t)i);
          break;
        }
      }
    }
  }

  // 2) Scalar & dual-axis reductions across shapes & layouts
  //    (incl. 65x1033 crossing 1024 column strip).
  {
    const uint32_t shapes[][2] = {
        {1u, 1u}, {1u, 17u}, {17u, 1u}, {33u, 65u}, {65u, 1033u},
    };
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); ++s) {
      const uint32_t M = shapes[s][0];
      const uint32_t N = shapes[s][1];
      for (int lay = 0; lay < 4; ++lay) {
        // 0: compact, 1: padded, 2: transposed (row_stride==1), 3: double-non-1
        size_t cap;
        Mat2 V;
        if (lay == 0 || lay == 1) {
          uint32_t rs = N + (lay == 1 ? 7u : 0u);
          cap = (size_t)M * rs + 8u;
          float *buf = (float *)calloc(cap, sizeof(float));
          V.rows = M;
          V.cols = N;
          V.row_stride = rs;
          V.col_stride = 1u;
          V.data = buf;
        } else if (lay == 2) {
          uint32_t cs = M + 7u;
          cap = (size_t)N * cs + 8u;
          float *buf = (float *)calloc(cap, sizeof(float));
          Mat2 base = {N, M, cs, 1u, buf};
          V = transposeMat2(&base);
        } else {
          uint32_t rs = 3u;
          uint32_t cs = M * rs + 5u;
          cap = (size_t)M * rs + (size_t)N * cs + 8u;
          float *buf = (float *)calloc(cap, sizeof(float));
          V.rows = M;
          V.cols = N;
          V.row_stride = rs;
          V.col_stride = cs;
          V.data = buf;
        }
        fill_rand(&V, rng);
        char tag[64];
        snprintf(tag, sizeof(tag), "red2_%ux%u_L%d_ds1", M, N, lay);
        verify_reduce2_all_ops(tag, &V, 1u);
        snprintf(tag, sizeof(tag), "red2_%ux%u_L%d_ds3", M, N, lay);
        verify_reduce2_all_ops(tag, &V, 3u);
        free(V.data);
      }
    }
  }

  // 3) IEEE-754 extremes: all-negative, all--INFINITY, ties, NaN propagation
  //    & first-NaN index (incl. 65x1033 strip boundary), and 1e38f overflow.
  {
    // 3a) All-negative & all--INFINITY & ties across compact/transposed/arb.
    const uint32_t M = 35u, N = 39u;
    for (int lay = 0; lay < 3; ++lay) {
      uint32_t rs, cs;
      size_t cap;
      if (lay == 0) {
        rs = N + 5u;
        cs = 1u;
        cap = (size_t)M * rs + 8u;
      } else if (lay == 1) {
        rs = 1u;
        cs = M + 5u;
        cap = (size_t)N * cs + 8u;
      } else {
        rs = 2u;
        cs = M * 2u + 3u;
        cap = (size_t)M * rs + (size_t)N * cs + 8u;
      }
      float *buf = (float *)calloc(cap, sizeof(float));
      Mat2 V = {M, N, rs, cs, buf};
      char tag[64];

      // All negative in [-500.0f, -0.5f]
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j)
          V.data[(size_t)i * rs + (size_t)j * cs] = -0.5f - rng_f(rng) * 499.5f;
      snprintf(tag, sizeof(tag), "red2_allneg_L%d", lay);
      verify_reduce2_all_ops(tag, &V, 1u);

      // All -INFINITY
      fillMat2(&V, -INFINITY);
      snprintf(tag, sizeof(tag), "red2_neginf_L%d", lay);
      verify_reduce2_all_ops(tag, &V, 1u);
      // Plant -FLT_MAX at non-zero positions
      V.data[(size_t)17u * rs + (size_t)23u * cs] = -FLT_MAX;
      V.data[(size_t)(M - 1u) * rs + (size_t)(N - 1u) * cs] = -FLT_MAX;
      snprintf(tag, sizeof(tag), "red2_neginf_fltmax_L%d", lay);
      verify_reduce2_all_ops(tag, &V, 1u);

      // All equal ties -> must return index 0 everywhere
      fillMat2(&V, -3.5f);
      snprintf(tag, sizeof(tag), "red2_alleq_L%d", lay);
      verify_reduce2_all_ops(tag, &V, 1u);

      // Planted ties at indices {3, 7, 15, 31, dim-1} -> must pick index 3
      fillMat2(&V, -10.0f);
      const uint32_t tie_pos[5] = {3u, 7u, 15u, 31u, 34u};
      for (uint32_t j = 0; j < N; ++j)
        for (int p = 0; p < 5; ++p)
          V.data[(size_t)tie_pos[p] * rs + (size_t)j * cs] = 42.25f;
      snprintf(tag, sizeof(tag), "red2_ties_ax0_L%d", lay);
      verify_reduce2_all_ops(tag, &V, 1u);

      fillMat2(&V, -10.0f);
      for (uint32_t i = 0; i < M; ++i)
        for (int p = 0; p < 5; ++p)
          V.data[(size_t)i * rs + (size_t)tie_pos[p] * cs] = 42.25f;
      snprintf(tag, sizeof(tag), "red2_ties_ax1_L%d", lay);
      verify_reduce2_all_ops(tag, &V, 1u);

      free(buf);
    }

    // 3b) NaN propagation & exact first-NaN index (first/mid/SIMD/tail,
    //     multiple NaNs + earlier +INFINITY, clean neighbor slices).
    const uint32_t NM = 37u, NN = 39u;
    for (int lay = 0; lay < 4; ++lay) {
      uint32_t rs, cs;
      size_t cap;
      if (lay == 0) {
        rs = NN;
        cs = 1u;
        cap = (size_t)NM * rs + 8u;
      } else if (lay == 1) {
        rs = NN + 5u;
        cs = 1u;
        cap = (size_t)NM * rs + 8u;
      } else if (lay == 2) {
        rs = 1u;
        cs = NM + 5u;
        cap = (size_t)NN * cs + 8u;
      } else {
        rs = 3u;
        cs = NM * 3u + 5u;
        cap = (size_t)NM * rs + (size_t)NN * cs + 8u;
      }
      float *buf = (float *)calloc(cap, sizeof(float));
      Mat2 V = {NM, NN, rs, cs, buf};
      char tag[64];

      // Single NaN at first / middle / last for maxMat2
      const uint32_t nan_pts[3][2] = {
          {0u, 0u}, {NM / 2u, NN / 2u}, {NM - 1u, NN - 1u}};
      for (int p = 0; p < 3; ++p) {
        fill_rand(&V, rng);
        V.data[(size_t)nan_pts[p][0] * rs + (size_t)nan_pts[p][1] * cs] = NAN;
        if (!isnan(maxMat2(&V))) {
          fprintf(stderr, "FAIL [maxMat2_nan L%d pt=%d]: did not return NaN\n",
                  lay, p);
          ++g_failures;
        }
      }

      // Patterned NaNs along axis=0 & axis=1 (leaving adjacent slices clean).
      fill_rand(&V, rng);
      // Col 0: NaN at 0; Col 1: clean; Col 2: +INF at 1, NaN at 5 & 19;
      // Col 3..10: NaNs at SIMD boundaries {3, 4, 7, 8, 15, 16, 31, 32};
      // Col 11: clean; Col 38 (tail): NaN at NM-1.
      V.data[(size_t)0u * rs + (size_t)0u * cs] = NAN;
      V.data[(size_t)1u * rs + (size_t)2u * cs] = INFINITY;
      V.data[(size_t)5u * rs + (size_t)2u * cs] = NAN;
      V.data[(size_t)19u * rs + (size_t)2u * cs] = NAN;
      const uint32_t simd_idx[8] = {3u, 4u, 7u, 8u, 15u, 16u, 31u, 32u};
      for (uint32_t k = 0; k < 8u; ++k)
        V.data[(size_t)simd_idx[k] * rs + (size_t)(3u + k) * cs] = NAN;
      V.data[(size_t)(NM - 1u) * rs + (size_t)(NN - 1u) * cs] = NAN;
      // Also plant row-oriented NaN + earlier +INF on row 25, clean row 24/26.
      V.data[(size_t)25u * rs + (size_t)1u * cs] = INFINITY;
      V.data[(size_t)25u * rs + (size_t)17u * cs] = NAN;
      V.data[(size_t)25u * rs + (size_t)33u * cs] = NAN;
      V.data[(size_t)27u * rs + (size_t)(NN - 1u) * cs] = NAN;

      snprintf(tag, sizeof(tag), "red2_nan_L%d", lay);
      verify_reduce2_all_ops(tag, &V, 1u);
      free(buf);
    }

    // 3c) NaN across 1024-column strip boundary (65 x 1033).
    {
      const uint32_t SM = 65u, SN = 1033u;
      float *buf = (float *)malloc((size_t)SM * SN * sizeof(float));
      Mat2 V = {SM, SN, SN, 1u, buf};
      fill_rand(&V, rng);
      V.data[(size_t)0u * SN + 0u] = NAN;
      V.data[(size_t)3u * SN + 1023u] = INFINITY;
      V.data[(size_t)17u * SN + 1023u] = NAN;
      V.data[(size_t)40u * SN + 1023u] = NAN;
      V.data[(size_t)64u * SN + 1024u] = NAN;
      V.data[(size_t)11u * SN + 1032u] = NAN;
      verify_reduce2_all_ops("red2_nan_strip_65x1033", &V, 1u);
      free(buf);
    }

    // 3d) Large magnitude 1e38f array: meanMat2 & reduceMeanMat2 must NOT
    //     overflow to INF (verifies double-precision accumulation).
    {
      const uint32_t OM = 100u, ON = 100u;
      for (int lay = 0; lay < 3; ++lay) {
        uint32_t rs = (lay == 0) ? ON : (lay == 1 ? 1u : 2u);
        uint32_t cs = (lay == 0) ? 1u : (lay == 1 ? OM + 3u : OM * 2u + 3u);
        size_t cap = (lay == 0)
                         ? (size_t)OM * rs
                         : (lay == 1 ? (size_t)ON * cs
                                     : (size_t)OM * rs + (size_t)ON * cs);
        float *buf = (float *)calloc(cap + 8u, sizeof(float));
        Mat2 V = {OM, ON, rs, cs, buf};
        for (uint32_t i = 0; i < OM; ++i)
          for (uint32_t j = 0; j < ON; ++j)
            V.data[(size_t)i * rs + (size_t)j * cs] =
                (((i + j) & 1u) == 0u) ? 1e38f : 2e38f;
        const float exp_mean = 1.5e38f;
        float gm = meanMat2(&V);
        if (!isfinite(gm) || fabsf(gm - exp_mean) > 1e-5f * exp_mean)
          check_fail("mean2_1e38", gm, exp_mean, (uint32_t)lay, 0u);

        float d0[100], d1[100];
        Mat2 D0 = {1u, ON, ON, 1u, d0};
        Mat2 D1 = {OM, 1u, 1u, 1u, d1};
        reduceMeanMat2(&D0, &V, 0u);
        reduceMeanMat2(&D1, &V, 1u);
        for (uint32_t j = 0; j < ON; ++j) {
          if (!isfinite(d0[j]) || fabsf(d0[j] - exp_mean) > 1e-5f * exp_mean) {
            check_fail("rmean2_1e38_ax0", d0[j], exp_mean, (uint32_t)lay, j);
            break;
          }
        }
        for (uint32_t i = 0; i < OM; ++i) {
          if (!isfinite(d1[i]) || fabsf(d1[i] - exp_mean) > 1e-5f * exp_mean) {
            check_fail("rmean2_1e38_ax1", d1[i], exp_mean, (uint32_t)lay, i);
            break;
          }
        }
        free(buf);
      }
    }
  }

  // 4) Multi-threaded determinism & correctness (>= 512K):
  //    4a) 1024 x 769 (787,456 >= 524,288) across compact/padded/trans/arb.
  {
    const uint32_t M = 1024u, N = 769u;
    double *ref_s0 = (double *)malloc((size_t)N * sizeof(double));
    double *ref_m0 = (double *)malloc((size_t)N * sizeof(double));
    float *ref_x0 = (float *)malloc((size_t)N * sizeof(float));
    uint32_t *ref_a0 = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    double *ref_s1 = (double *)malloc((size_t)M * sizeof(double));
    double *ref_m1 = (double *)malloc((size_t)M * sizeof(double));
    float *ref_x1 = (float *)malloc((size_t)M * sizeof(float));
    uint32_t *ref_a1 = (uint32_t *)malloc((size_t)M * sizeof(uint32_t));

    float *r0_t1 = (float *)malloc((size_t)N * sizeof(float));
    float *r0_mt0 = (float *)malloc((size_t)N * sizeof(float));
    float *r0_mt1 = (float *)malloc((size_t)N * sizeof(float));
    float *r1_t1 = (float *)malloc((size_t)M * sizeof(float));
    float *r1_mt0 = (float *)malloc((size_t)M * sizeof(float));
    float *r1_mt1 = (float *)malloc((size_t)M * sizeof(float));
    uint32_t *a0_t1 = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint32_t *a0_mt = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint32_t *a1_t1 = (uint32_t *)malloc((size_t)M * sizeof(uint32_t));
    uint32_t *a1_mt = (uint32_t *)malloc((size_t)M * sizeof(uint32_t));

    for (int lay = 0; lay < 4; ++lay) {
      uint32_t rs, cs;
      size_t cap;
      if (lay == 0) {
        rs = N;
        cs = 1u;
        cap = (size_t)M * rs;
      } else if (lay == 1) {
        rs = N + 7u;
        cs = 1u;
        cap = (size_t)M * rs;
      } else if (lay == 2) {
        rs = 1u;
        cs = M + 7u;
        cap = (size_t)N * cs;
      } else {
        rs = 2u;
        cs = M * 2u + 3u;
        cap = (size_t)M * rs + (size_t)N * cs;
      }
      float *buf = (float *)malloc((cap + 8u) * sizeof(float));
      Mat2 V = {M, N, rs, cs, buf};
      HashInitCtx hc = {0x98765432ULL + (uint64_t)lay * 131ULL, -1.0f, 1.0f};
      initMat2Parallel(&V, hash_coord_init, &hc);

      double ref_sum = 0.0, ref_mean = 0.0;
      float ref_max = 0.0f;
      ref_reduce2_full(&V, &ref_sum, &ref_mean, &ref_max);
      ref_reduce2_axis(&V, 0u, ref_s0, ref_m0, ref_x0, ref_a0);
      ref_reduce2_axis(&V, 1u, ref_s1, ref_m1, ref_x1, ref_a1);

      Mat2 D0_t1 = {1u, N, N, 1u, r0_t1};
      Mat2 D0_mt0 = {1u, N, N, 1u, r0_mt0};
      Mat2 D0_mt1 = {1u, N, N, 1u, r0_mt1};
      Mat2 D1_t1 = {M, 1u, 1u, 1u, r1_t1};
      Mat2 D1_mt0 = {M, 1u, 1u, 1u, r1_mt0};
      Mat2 D1_mt1 = {M, 1u, 1u, 1u, r1_mt1};

      // Single-thread baseline
      mat2SetNumThreads(1u);
      float sum_t1 = sumMat2(&V);
      float mean_t1 = meanMat2(&V);
      float max_t1 = maxMat2(&V);
      reduceSumMat2(&D0_t1, &V, 0u);
      reduceSumMat2(&D1_t1, &V, 1u);
      argmaxMat2(a0_t1, &V, 0u);
      argmaxMat2(a1_t1, &V, 1u);

      if (!float_reduce_eq(sum_t1, ref_sum, 1e-5, 1e-5) ||
          !float_reduce_eq(mean_t1, ref_mean, 1e-5, 1e-5) ||
          !float_bits_eq(max_t1, ref_max)) {
        fprintf(stderr, "FAIL [red2_mt_1024x769_t1 L%d]\n", lay);
        ++g_failures;
      }

      // Multi-threaded runs (T=4 x 3 + T=2): verify accuracy + bit-exact
      // determinism across runs and across thread counts >= 2.
      const uint32_t t_seq[4] = {4u, 4u, 4u, 2u};
      float sum_first = 0.0f, mean_first = 0.0f, max_first = 0.0f;
      for (int run = 0; run < 4; ++run) {
        mat2SetNumThreads(t_seq[run]);
        float s_got = sumMat2(&V);
        float m_got = meanMat2(&V);
        float x_got = maxMat2(&V);
        if (!float_reduce_eq(s_got, ref_sum, 1e-5, 1e-5) ||
            !float_reduce_eq(m_got, ref_mean, 1e-5, 1e-5) ||
            !float_bits_eq(x_got, ref_max) || !float_bits_eq(x_got, max_t1)) {
          fprintf(stderr, "FAIL [red2_mt_1024x769 L%d run=%d]\n", lay, run);
          ++g_failures;
        }
        if (run == 0) {
          sum_first = s_got;
          mean_first = m_got;
          max_first = x_got;
        } else if (!float_bits_eq(s_got, sum_first) ||
                   !float_bits_eq(m_got, mean_first) ||
                   !float_bits_eq(x_got, max_first)) {
          fprintf(stderr, "FAIL [red2_mt_1024x769_det L%d run=%d]\n", lay, run);
          ++g_failures;
        }

        Mat2 *D0_cur = (run == 0) ? &D0_mt0 : &D0_mt1;
        Mat2 *D1_cur = (run == 0) ? &D1_mt0 : &D1_mt1;
        reduceSumMat2(D0_cur, &V, 0u);
        reduceSumMat2(D1_cur, &V, 1u);
        for (uint32_t j = 0; j < N; ++j) {
          if (!float_reduce_eq(D0_cur->data[j], ref_s0[j], 1e-5, 1e-5) ||
              (run > 0 && !float_bits_eq(D0_cur->data[j], r0_mt0[j])) ||
              !float_bits_eq(D0_cur->data[j], r0_t1[j])) {
            check_fail("red2_mt_rsum0", D0_cur->data[j], r0_t1[j],
                       (uint32_t)lay, j);
            break;
          }
        }
        for (uint32_t i = 0; i < M; ++i) {
          if (!float_reduce_eq(D1_cur->data[i], ref_s1[i], 1e-5, 1e-5) ||
              (run > 0 && !float_bits_eq(D1_cur->data[i], r1_mt0[i])) ||
              !float_bits_eq(D1_cur->data[i], r1_t1[i])) {
            check_fail("red2_mt_rsum1", D1_cur->data[i], r1_t1[i],
                       (uint32_t)lay, i);
            break;
          }
        }

        if (run == 0 || run == 3) {
          reduceMeanMat2(&D0_mt1, &V, 0u);
          reduceMeanMat2(&D1_mt1, &V, 1u);
          for (uint32_t j = 0; j < N; ++j)
            if (!float_reduce_eq(D0_mt1.data[j], ref_m0[j], 1e-5, 1e-5)) {
              check_fail("red2_mt_rmean0", D0_mt1.data[j], (float)ref_m0[j],
                         (uint32_t)lay, j);
              break;
            }
          for (uint32_t i = 0; i < M; ++i)
            if (!float_reduce_eq(D1_mt1.data[i], ref_m1[i], 1e-5, 1e-5)) {
              check_fail("red2_mt_rmean1", D1_mt1.data[i], (float)ref_m1[i],
                         (uint32_t)lay, i);
              break;
            }

          reduceMaxMat2(&D0_mt1, &V, 0u);
          reduceMaxMat2(&D1_mt1, &V, 1u);
          argmaxMat2(a0_mt, &V, 0u);
          argmaxMat2(a1_mt, &V, 1u);
          for (uint32_t j = 0; j < N; ++j) {
            if (!float_bits_eq(D0_mt1.data[j], ref_x0[j]) ||
                a0_mt[j] != ref_a0[j] || a0_mt[j] != a0_t1[j]) {
              fprintf(stderr, "FAIL [red2_mt_max0 L%d j=%u]\n", lay, j);
              ++g_failures;
              break;
            }
          }
          for (uint32_t i = 0; i < M; ++i) {
            if (!float_bits_eq(D1_mt1.data[i], ref_x1[i]) ||
                a1_mt[i] != ref_a1[i] || a1_mt[i] != a1_t1[i]) {
              fprintf(stderr, "FAIL [red2_mt_max1 L%d i=%u]\n", lay, i);
              ++g_failures;
              break;
            }
          }
        }
      }

      // Plant NaN at tail (M-1, N-1) and verify MT NaN propagation.
      if (lay == 0) {
        mat2SetNumThreads(4u);
        V.data[(size_t)(M - 1u) * rs + (size_t)(N - 1u) * cs] = NAN;
        if (!isnan(maxMat2(&V))) {
          fprintf(stderr, "FAIL [red2_mt_1024x769_nan max]\n");
          ++g_failures;
        }
        reduceMaxMat2(&D0_mt0, &V, 0u);
        reduceMaxMat2(&D1_mt0, &V, 1u);
        argmaxMat2(a0_mt, &V, 0u);
        argmaxMat2(a1_mt, &V, 1u);
        if (!isnan(D0_mt0.data[N - 1u]) || a0_mt[N - 1u] != M - 1u ||
            isnan(D0_mt0.data[N - 2u]) || !isnan(D1_mt0.data[M - 1u]) ||
            a1_mt[M - 1u] != N - 1u || isnan(D1_mt0.data[M - 2u])) {
          fprintf(stderr, "FAIL [red2_mt_1024x769_nan axis]\n");
          ++g_failures;
        }
      }

      free(buf);
    }

    free(ref_s0);
    free(ref_m0);
    free(ref_x0);
    free(ref_a0);
    free(ref_s1);
    free(ref_m1);
    free(ref_x1);
    free(ref_a1);
    free(r0_t1);
    free(r0_mt0);
    free(r0_mt1);
    free(r1_t1);
    free(r1_mt0);
    free(r1_mt1);
    free(a0_t1);
    free(a0_mt);
    free(a1_t1);
    free(a1_mt);
  }

  //    4b) Narrow-tall 65536 x 17 (1,114,112 >= 524,288, N < 64 -> hits
  //        Tall*Axis0Slots multi-slot parallel path!).
  {
    const uint32_t TM = 65536u, TN = 17u;
    double ref_s0[17], ref_m0[17];
    float ref_x0[17];
    uint32_t ref_a0[17];
    float d_t1[17], d_mt0[17], d_mt1[17];
    uint32_t a_t1[17], a_mt0[17], a_mt1[17];
    Mat2 Dt1 = {1u, TN, TN, 1u, d_t1};
    Mat2 Dmt0 = {1u, TN, TN, 1u, d_mt0};
    Mat2 Dmt1 = {1u, TN, TN, 1u, d_mt1};

    for (int lay = 0; lay < 3; ++lay) {
      // 0: compact (col_stride==1), 1: transposed (row_stride==1), 2: arb
      uint32_t rs, cs;
      size_t cap;
      if (lay == 0) {
        rs = TN;
        cs = 1u;
        cap = (size_t)TM * rs;
      } else if (lay == 1) {
        rs = 1u;
        cs = TM + 5u;
        cap = (size_t)TN * cs;
      } else {
        rs = 2u;
        cs = TM * 2u + 3u;
        cap = (size_t)TM * rs + (size_t)TN * cs;
      }
      float *buf = (float *)malloc((cap + 8u) * sizeof(float));
      Mat2 V = {TM, TN, rs, cs, buf};
      HashInitCtx hc = {0x13572468ULL + (uint64_t)lay * 97ULL, -1.0f, 1.0f};
      initMat2Parallel(&V, hash_coord_init, &hc);

      double ref_sum = 0.0, ref_mean = 0.0;
      float ref_max = 0.0f;
      ref_reduce2_full(&V, &ref_sum, &ref_mean, &ref_max);
      ref_reduce2_axis(&V, 0u, ref_s0, ref_m0, ref_x0, ref_a0);

      mat2SetNumThreads(1u);
      float s_t1 = sumMat2(&V);
      float x_t1 = maxMat2(&V);
      reduceSumMat2(&Dt1, &V, 0u);
      argmaxMat2(a_t1, &V, 0u);
      if (!float_reduce_eq(s_t1, ref_sum, 1e-5, 1e-5) ||
          !float_bits_eq(x_t1, ref_max)) {
        fprintf(stderr, "FAIL [red2_tall_t1 L%d]\n", lay);
        ++g_failures;
      }

      const uint32_t t_seq[4] = {4u, 4u, 4u, 2u};
      float s_first = 0.0f;
      for (int run = 0; run < 4; ++run) {
        mat2SetNumThreads(t_seq[run]);
        float s_got = sumMat2(&V);
        float m_got = meanMat2(&V);
        float x_got = maxMat2(&V);
        if (!float_reduce_eq(s_got, ref_sum, 1e-5, 1e-5) ||
            !float_reduce_eq(m_got, ref_mean, 1e-5, 1e-5) ||
            !float_bits_eq(x_got, ref_max)) {
          fprintf(stderr, "FAIL [red2_tall_full L%d run=%d]\n", lay, run);
          ++g_failures;
        }
        if (run == 0)
          s_first = s_got;
        else if (!float_bits_eq(s_got, s_first)) {
          fprintf(stderr, "FAIL [red2_tall_sum_det L%d run=%d]\n", lay, run);
          ++g_failures;
        }

        Mat2 *Dc = (run == 0) ? &Dmt0 : &Dmt1;
        reduceSumMat2(Dc, &V, 0u);
        for (uint32_t j = 0; j < TN; ++j) {
          if (!float_reduce_eq(Dc->data[j], ref_s0[j], 1e-5, 1e-5) ||
              (run > 0 && !float_bits_eq(Dc->data[j], d_mt0[j]))) {
            check_fail("red2_tall_rsum0", Dc->data[j], (float)ref_s0[j],
                       (uint32_t)lay, j);
            break;
          }
        }
        reduceMeanMat2(&Dmt1, &V, 0u);
        for (uint32_t j = 0; j < TN; ++j) {
          if (!float_reduce_eq(Dmt1.data[j], ref_m0[j], 1e-5, 1e-5)) {
            check_fail("red2_tall_rmean0", Dmt1.data[j], (float)ref_m0[j],
                       (uint32_t)lay, j);
            break;
          }
        }
        reduceMaxMat2(&Dmt1, &V, 0u);
        uint32_t *ac = (run == 0) ? a_mt0 : a_mt1;
        argmaxMat2(ac, &V, 0u);
        for (uint32_t j = 0; j < TN; ++j) {
          if (!float_bits_eq(Dmt1.data[j], ref_x0[j]) || ac[j] != ref_a0[j] ||
              ac[j] != a_t1[j] || (run > 0 && ac[j] != a_mt0[j])) {
            fprintf(stderr, "FAIL [red2_tall_max0 L%d run=%d j=%u]\n", lay, run,
                    j);
            ++g_failures;
            break;
          }
        }
      }

      // Cross-slot ties, first-NaN across slots, and 1e38f mean on compact tall
      if (lay == 0) {
        mat2SetNumThreads(4u);
        // Col 3: cross-slot tie at rows 4096 and 30000 -> must pick 4096.
        V.data[(size_t)4096u * TN + 3u] = 999.5f;
        V.data[(size_t)30000u * TN + 3u] = 999.5f;
        // Col 5: +INFINITY at 100, NaN at 10000 and 50000 -> max NaN, arg 10000
        V.data[(size_t)100u * TN + 5u] = INFINITY;
        V.data[(size_t)10000u * TN + 5u] = NAN;
        V.data[(size_t)50000u * TN + 5u] = NAN;
        // Col 16 (SIMD tail): NaN at last row TM - 1
        V.data[(size_t)(TM - 1u) * TN + 16u] = NAN;

        reduceMaxMat2(&Dmt0, &V, 0u);
        argmaxMat2(a_mt0, &V, 0u);
        if (!float_bits_eq(d_mt0[3], 999.5f) || a_mt0[3] != 4096u ||
            !isnan(d_mt0[5]) || a_mt0[5] != 10000u || isnan(d_mt0[4]) ||
            isnan(d_mt0[6]) || !isnan(d_mt0[16]) || a_mt0[16] != TM - 1u) {
          fprintf(stderr, "FAIL [red2_tall_cross_slot_tie_nan]\n");
          ++g_failures;
        }

        // 1e38f filled tall matrix -> finite meanMat2 & reduceMeanMat2(axis=0)
        fillMat2(&V, 1e38f);
        float gm = meanMat2(&V);
        reduceMeanMat2(&Dmt0, &V, 0u);
        if (!isfinite(gm) || fabsf(gm - 1e38f) > 1e-5f * 1e38f)
          check_fail("red2_tall_mean_1e38", gm, 1e38f, 0u, 0u);
        for (uint32_t j = 0; j < TN; ++j) {
          if (!isfinite(d_mt0[j]) || fabsf(d_mt0[j] - 1e38f) > 1e-5f * 1e38f) {
            check_fail("red2_tall_rmean0_1e38", d_mt0[j], 1e38f, 0u, j);
            break;
          }
        }
      }

      free(buf);
    }

    mat2SetNumThreads(0u);
  }
}

static void test_env_num_threads_parsing(Rng *rng) {
  const char *prev_env = getenv("MAT2_NUM_THREADS");
  char *saved_env = NULL;
  if (prev_env) {
    size_t len = strlen(prev_env) + 1u;
    saved_env = (char *)malloc(len);
    if (saved_env)
      memcpy(saved_env, prev_env, len);
  }

  // Record default thread count with MAT2_NUM_THREADS unset.
  test_set_env("MAT2_NUM_THREADS", NULL);
  mat2SetNumThreads(0);
  const uint32_t def_threads = mat2GetNumThreads();
  if (def_threads < 1u || def_threads > 16u) {
    fprintf(stderr, "FAIL [env MAT2_NUM_THREADS default]: got=%u\n",
            def_threads);
    ++g_failures;
  }

  // Invalid / boundary strings must safely fall back to def_threads.
  const char *invalid_vals[] = {
      "-1", "-16", "0", "", "abc", "4abc", "+2",
  };
  for (size_t i = 0; i < sizeof(invalid_vals) / sizeof(invalid_vals[0]); ++i) {
    test_set_env("MAT2_NUM_THREADS", invalid_vals[i]);
    mat2SetNumThreads(0);
    uint32_t got = mat2GetNumThreads();
    if (got != def_threads) {
      fprintf(stderr, "FAIL [env MAT2_NUM_THREADS=\"%s\"]: got=%u exp=%u\n",
              invalid_vals[i], got, def_threads);
      ++g_failures;
    }
  }

  // Overflow string (ERANGE) must clamp to a valid positive upper bound.
  test_set_env("MAT2_NUM_THREADS", "999999999999999999999999999");
  mat2SetNumThreads(0);
  {
    uint32_t got = mat2GetNumThreads();
    if (got < 1u || got > 16u || got < def_threads) {
      fprintf(stderr, "FAIL [env MAT2_NUM_THREADS overflow]: got=%u (def=%u)\n",
              got, def_threads);
      ++g_failures;
    }
  }

  // Valid whitespace-padded value " 2 " must parse to 2 pre- and post-init.
  test_set_env("MAT2_NUM_THREADS", " 2 ");
  mat2SetNumThreads(0);
  if (mat2GetNumThreads() != 2u) {
    fprintf(stderr, "FAIL [env MAT2_NUM_THREADS=\" 2 \"]: got=%u exp=2\n",
            mat2GetNumThreads());
    ++g_failures;
  }
  verify_gemm_case("env_threads_ws_2", 128, 128, 128, 0, 0, 0, 0, 0, 1.0f, 0.0f,
                   rng);
  if (mat2GetNumThreads() != 2u) {
    fprintf(stderr,
            "FAIL [env MAT2_NUM_THREADS=\" 2 \" post-init]: got=%u exp=2\n",
            mat2GetNumThreads());
    ++g_failures;
  }

  test_set_env("MAT2_NUM_THREADS", saved_env);
  free(saved_env);
  mat2SetNumThreads(0);
}

// ============================================================================
// P1: Mat2 Broadcast Elementwise, Block Map, and GEMM Bias / Skinny Tests
// ============================================================================

static int ptr_ranges_disjoint2(const void *p, size_t pn, const void *q,
                                size_t qn) {
  uintptr_t a0 = (uintptr_t)p;
  uintptr_t a1 = a0 + pn * sizeof(float);
  uintptr_t b0 = (uintptr_t)q;
  uintptr_t b1 = b0 + qn * sizeof(float);
  return (a1 <= b0) || (b1 <= a0);
}

static float get_bcast2(const Mat2 *m, uint32_t i, uint32_t j) {
  uint32_t ri = (m->rows == 1u) ? 0u : i;
  uint32_t cj = (m->cols == 1u) ? 0u : j;
  return get_elem(m, ri, cj);
}

static int float_ieee_eq2(float got, float exp) {
  if (isnan(exp))
    return isnan(got);
  return float_bits_eq(got, exp);
}

// Allocates a guarded Mat2 view of logical shape (rows, cols) with optional
// padding and optional transposition (trans==1 allocates [cols, rows] with
// row_stride = rows + pad and returns transposeMat2).
typedef struct {
  float *raw;
  float *base;
  size_t span;
  size_t guard;
  uint32_t store_rows;
  uint32_t store_cols;
  uint32_t store_rs;
  Mat2 view;
} GuardedMat2;

static GuardedMat2 alloc_guarded_mat2(uint32_t rows, uint32_t cols,
                                      uint32_t pad, int trans, float sentinel) {
  GuardedMat2 g;
  g.guard = 16u;
  g.store_rows = trans ? cols : rows;
  g.store_cols = trans ? rows : cols;
  g.store_rs = g.store_cols + pad;
  if (g.store_rs == 0u)
    g.store_rs = 1u;
  g.span = (size_t)g.store_rows * g.store_rs;
  size_t total = g.guard + g.span + g.guard + 4u;
  g.raw = (float *)malloc(total * sizeof(float));
  for (size_t k = 0; k < total; ++k)
    g.raw[k] = sentinel;
  g.base = g.raw + g.guard;
  Mat2 base_v = {g.store_rows, g.store_cols, g.store_rs, 1u, g.base};
  g.view = trans ? transposeMat2(&base_v) : base_v;
  return g;
}

static void check_guarded_mat2(const char *tag, const GuardedMat2 *g,
                               float sentinel) {
  nt2_check_guards(tag, g->base, g->span, g->guard, sentinel);
  if (g->store_rs > g->store_cols && g->store_rows > 0u) {
    nt2_check_row_pad(tag, g->base, g->store_rows, g->store_cols, g->store_rs,
                      sentinel);
  }
}

static void free_guarded_mat2(GuardedMat2 *g) {
  free(g->raw);
  g->raw = NULL;
  g->base = NULL;
}

typedef struct {
  uint64_t pos;
  const float *exp_src;
  int errors;
} Map2BcastSeqCtx;

static float map2_bcast_seq_cb(float x, void *ctx) {
  Map2BcastSeqCtx *c = (Map2BcastSeqCtx *)ctx;
  if (!float_bits_eq(x, c->exp_src[c->pos]))
    ++c->errors;
  float out = x * 1.5f + (float)((c->pos % 61u) + 1u) * 0.125f;
  ++c->pos;
  return out;
}

static float map2_bcast_pure_cb(float x, void *ctx) {
  const float *k = (const float *)ctx;
  return x * (*k) - 0.375f;
}

static void check_ew2_bcast_matrix(const char *tag, uint32_t M, uint32_t N,
                                   uint32_t pad, int trans_a, int trans_b,
                                   int trans_c, Rng *rng) {
  const float SENT = 12345.625f;
  const uint32_t r_opts[4] = {M, 1u, M, 1u};
  const uint32_t c_opts[4] = {N, N, 1u, 1u};

  GuardedMat2 C = alloc_guarded_mat2(M, N, pad, trans_c, SENT);
  GuardedMat2 A_views[4];
  GuardedMat2 B_views[4];
  for (int s = 0; s < 4; ++s) {
    A_views[s] = alloc_guarded_mat2(r_opts[s], c_opts[s], pad, trans_a, SENT);
    B_views[s] = alloc_guarded_mat2(r_opts[s], c_opts[s], pad, trans_b, SENT);
    // Offset A and B into different ranges to catch any accidental
    // commutativity bug in subtractMat2.
    for (uint32_t i = 0; i < r_opts[s]; ++i) {
      for (uint32_t j = 0; j < c_opts[s]; ++j) {
        A_views[s].view.data[(size_t)i * A_views[s].view.row_stride +
                             (size_t)j * A_views[s].view.col_stride] =
            rng_f(rng) * 2.0f + 1.5f;
        B_views[s].view.data[(size_t)i * B_views[s].view.row_stride +
                             (size_t)j * B_views[s].view.col_stride] =
            rng_f(rng) * 2.0f - 3.25f;
      }
    }
  }

  // All 16 (A shape x B shape) combinations for add, subtract, mulElem.
  for (int sa = 0; sa < 4; ++sa) {
    for (int sb = 0; sb < 4; ++sb) {
      const Mat2 *A = &A_views[sa].view;
      const Mat2 *B = &B_views[sb].view;

      addMat2(&C.view, A, B);
      for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
          float exp = get_bcast2(A, i, j) + get_bcast2(B, i, j);
          if (!finite_close(get_elem(&C.view, i, j), exp, 1e-6f)) {
            check_fail(tag, get_elem(&C.view, i, j), exp, i, j);
            goto fail_early;
          }
        }
      }

      subtractMat2(&C.view, A, B);
      for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
          float exp = get_bcast2(A, i, j) - get_bcast2(B, i, j);
          if (!finite_close(get_elem(&C.view, i, j), exp, 1e-6f)) {
            check_fail(tag, get_elem(&C.view, i, j), exp, i, j);
            goto fail_early;
          }
        }
      }

      mulElemMat2(&C.view, A, B);
      for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
          float exp = get_bcast2(A, i, j) * get_bcast2(B, i, j);
          if (!finite_close(get_elem(&C.view, i, j), exp, 1e-5f)) {
            check_fail(tag, get_elem(&C.view, i, j), exp, i, j);
            goto fail_early;
          }
        }
      }
    }
  }

  // All 4 RHS shapes for InPlace ops, axpy (alpha=0, 1, -1.75), and mapMat2.
  {
    const float alphas[3] = {0.0f, 1.0f, -1.75f};
    float *snap = (float *)malloc(((size_t)M * N + 1u) * sizeof(float));
    float *exp_src = (float *)malloc(((size_t)M * N + 1u) * sizeof(float));
    for (int sb = 0; sb < 4; ++sb) {
      const Mat2 *B = &B_views[sb].view;

      copyMat2(&C.view, &A_views[0].view);
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j)
          snap[(size_t)i * N + j] = get_elem(&C.view, i, j);
      addMat2InPlace(&C.view, B);
      for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
          float exp = snap[(size_t)i * N + j] + get_bcast2(B, i, j);
          if (!finite_close(get_elem(&C.view, i, j), exp, 1e-6f)) {
            check_fail("ew2_bcast_add_ip", get_elem(&C.view, i, j), exp, i, j);
            break;
          }
        }
      }

      copyMat2(&C.view, &A_views[0].view);
      subtractMat2InPlace(&C.view, B);
      for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
          float exp = snap[(size_t)i * N + j] - get_bcast2(B, i, j);
          if (!finite_close(get_elem(&C.view, i, j), exp, 1e-6f)) {
            check_fail("ew2_bcast_sub_ip", get_elem(&C.view, i, j), exp, i, j);
            break;
          }
        }
      }

      copyMat2(&C.view, &A_views[0].view);
      mulElemMat2InPlace(&C.view, B);
      for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
          float exp = snap[(size_t)i * N + j] * get_bcast2(B, i, j);
          if (!finite_close(get_elem(&C.view, i, j), exp, 1e-5f)) {
            check_fail("ew2_bcast_mul_ip", get_elem(&C.view, i, j), exp, i, j);
            break;
          }
        }
      }

      for (int ai = 0; ai < 3; ++ai) {
        copyMat2(&C.view, &A_views[0].view);
        axpyMat2(&C.view, alphas[ai], B);
        for (uint32_t i = 0; i < M; ++i) {
          for (uint32_t j = 0; j < N; ++j) {
            float exp =
                snap[(size_t)i * N + j] + alphas[ai] * get_bcast2(B, i, j);
            if (!finite_close(get_elem(&C.view, i, j), exp, 1e-5f)) {
              check_fail("ew2_bcast_axpy", get_elem(&C.view, i, j), exp, i, j);
              break;
            }
          }
        }
      }

      // Stateful serial mapMat2 order + call count check.
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j)
          exp_src[(size_t)i * N + j] = get_bcast2(B, i, j);
      Map2BcastSeqCtx sctx = {0u, exp_src, 0};
      mapMat2(&C.view, B, map2_bcast_seq_cb, &sctx);
      if (sctx.errors != 0 || sctx.pos != (uint64_t)M * N) {
        fprintf(stderr, "FAIL [%s mapMat2 seq]: errs=%d pos=%llu exp=%llu\n",
                tag, sctx.errors, (unsigned long long)sctx.pos,
                (unsigned long long)((uint64_t)M * N));
        ++g_failures;
      } else {
        for (uint32_t i = 0; i < M; ++i) {
          for (uint32_t j = 0; j < N; ++j) {
            uint64_t idx = (uint64_t)i * N + j;
            float exp =
                exp_src[idx] * 1.5f + (float)((idx % 61u) + 1u) * 0.125f;
            if (!float_bits_eq(get_elem(&C.view, i, j), exp)) {
              check_fail("ew2_bcast_map_seq", get_elem(&C.view, i, j), exp, i,
                         j);
              break;
            }
          }
        }
      }

      float scale = -2.25f;
      mapMat2Parallel(&C.view, B, map2_bcast_pure_cb, &scale);
      for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
          float exp = get_bcast2(B, i, j) * scale - 0.375f;
          if (!float_bits_eq(get_elem(&C.view, i, j), exp)) {
            check_fail("ew2_bcast_map_par", get_elem(&C.view, i, j), exp, i, j);
            break;
          }
        }
      }
    }
    free(snap);
    free(exp_src);
  }

fail_early:
  check_guarded_mat2(tag, &C, SENT);
  for (int s = 0; s < 4; ++s) {
    check_guarded_mat2(tag, &A_views[s], SENT);
    check_guarded_mat2(tag, &B_views[s], SENT);
    free_guarded_mat2(&A_views[s]);
    free_guarded_mat2(&B_views[s]);
  }
  free_guarded_mat2(&C);
}

static void test_ew2_broadcast(Rng *rng) {
  const float SENT = 12345.625f;

  // 1) All 16 broadcast combos across packed, padded, transposed/strided, and
  //    edge geometries ([1,1], [1,17], [17,1], odd 13x37).
  check_ew2_bcast_matrix("ew2_bcast_13x37_pack", 13u, 37u, 0u, 0, 0, 0, rng);
  check_ew2_bcast_matrix("ew2_bcast_13x37_pad", 13u, 37u, 5u, 0, 0, 0, rng);
  check_ew2_bcast_matrix("ew2_bcast_13x37_strided", 13u, 37u, 3u, 1, 1, 0, rng);
  check_ew2_bcast_matrix("ew2_bcast_13x37_transC", 13u, 37u, 3u, 0, 1, 1, rng);
  check_ew2_bcast_matrix("ew2_bcast_1x1", 1u, 1u, 3u, 0, 0, 0, rng);
  check_ew2_bcast_matrix("ew2_bcast_1x17", 1u, 17u, 3u, 0, 1, 0, rng);
  check_ew2_bcast_matrix("ew2_bcast_17x1", 17u, 1u, 3u, 1, 0, 0, rng);

  // Explicit strided [1, N] via transposeMat2([N, 1]) and strided [M, 1] via
  // transposeMat2([1, M]) with non-unit col_stride.
  {
    const uint32_t M = 13u, N = 37u;
    float *c_raw =
        (float *)malloc((size_t)(M * (N + 4u) + 32u) * sizeof(float));
    float *r_raw = (float *)malloc((size_t)(N * 5u + 32u) * sizeof(float));
    float *col_raw = (float *)malloc((size_t)(M * 4u + 32u) * sizeof(float));
    for (size_t k = 0; k < (size_t)(M * (N + 4u) + 32u); ++k)
      c_raw[k] = SENT;
    for (size_t k = 0; k < (size_t)(N * 5u + 32u); ++k)
      r_raw[k] = SENT;
    for (size_t k = 0; k < (size_t)(M * 4u + 32u); ++k)
      col_raw[k] = SENT;
    Mat2 C = {M, N, N + 4u, 1u, c_raw + 16u};
    Mat2 R_base = {N, 1u, 5u, 1u, r_raw + 16u};
    Mat2 Col_base = {1u, M, M * 4u, 4u, col_raw + 16u};
    fill_rand(&R_base, rng);
    fill_rand(&Col_base, rng);
    Mat2 RowStrided = transposeMat2(&R_base);   // [1, N], col_stride=5
    Mat2 ColStrided = transposeMat2(&Col_base); // [M, 1], row_stride=4
    subtractMat2(&C, &RowStrided, &ColStrided);
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t j = 0; j < N; ++j) {
        float exp = get_elem(&RowStrided, 0u, j) - get_elem(&ColStrided, i, 0u);
        if (!finite_close(get_elem(&C, i, j), exp, 1e-6f))
          check_fail("ew2_bcast_trans_1N_M1", get_elem(&C, i, j), exp, i, j);
      }
    nt2_check_guards("ew2_bcast_trans_guard", c_raw + 16u, (size_t)M * (N + 4u),
                     16u, SENT);
    nt2_check_row_pad("ew2_bcast_trans_rpad", c_raw + 16u, M, N, N + 4u, SENT);
    free(c_raw);
    free(r_raw);
    free(col_raw);
  }

  // 2) Zero-dim edge cases: [0,4] with [1,4], [4,0] with [4,1], [0,0] with
  // [1,1]
  {
    float guard_buf[32];
    for (size_t k = 0; k < 32u; ++k)
      guard_buf[k] = SENT;
    float one_row[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float one_col[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    float one_sc[1] = {9.0f};
    Mat2 C04 = {0u, 4u, 4u, 1u, guard_buf + 8u};
    Mat2 R14 = {1u, 4u, 4u, 1u, one_row};
    Mat2 C40 = {4u, 0u, 1u, 1u, guard_buf + 8u};
    Mat2 K41 = {4u, 1u, 1u, 1u, one_col};
    Mat2 C00 = {0u, 0u, 1u, 1u, guard_buf + 8u};
    Mat2 S11 = {1u, 1u, 1u, 1u, one_sc};
    float k = 2.0f;

    addMat2(&C04, &R14, &S11);
    subtractMat2(&C04, &S11, &R14);
    mulElemMat2(&C04, &R14, &R14);
    addMat2InPlace(&C04, &R14);
    subtractMat2InPlace(&C04, &S11);
    mulElemMat2InPlace(&C04, &R14);
    axpyMat2(&C04, 2.0f, &R14);
    mapMat2(&C04, &R14, map2_bcast_pure_cb, &k);
    mapMat2Parallel(&C04, &S11, map2_bcast_pure_cb, &k);

    addMat2(&C40, &K41, &S11);
    subtractMat2(&C40, &S11, &K41);
    mulElemMat2(&C40, &K41, &K41);
    addMat2InPlace(&C40, &K41);
    subtractMat2InPlace(&C40, &S11);
    mulElemMat2InPlace(&C40, &K41);
    axpyMat2(&C40, 2.0f, &K41);
    mapMat2(&C40, &K41, map2_bcast_pure_cb, &k);
    mapMat2Parallel(&C40, &S11, map2_bcast_pure_cb, &k);

    addMat2(&C00, &S11, &S11);
    subtractMat2(&C00, &S11, &S11);
    mulElemMat2(&C00, &S11, &S11);
    addMat2InPlace(&C00, &S11);
    subtractMat2InPlace(&C00, &S11);
    mulElemMat2InPlace(&C00, &S11);
    axpyMat2(&C00, 2.0f, &S11);
    mapMat2(&C00, &S11, map2_bcast_pure_cb, &k);
    mapMat2Parallel(&C00, &S11, map2_bcast_pure_cb, &k);

    for (size_t i = 0; i < 32u; ++i) {
      if (!float_bits_eq(guard_buf[i], SENT)) {
        check_fail("ew2_bcast_zero_guard", guard_buf[i], SENT, (uint32_t)i, 0u);
        break;
      }
    }
  }

  // 3) Parallel mapMat2Parallel broadcast (> 64K: 263 x 269 = 70,747).
  {
    const uint32_t M = 263u, N = 269u, pad = 3u;
    GuardedMat2 C = alloc_guarded_mat2(M, N, pad, 0, SENT);
    GuardedMat2 R = alloc_guarded_mat2(1u, N, pad, 0, SENT);
    GuardedMat2 K = alloc_guarded_mat2(M, 1u, pad, 0, SENT);
    GuardedMat2 S = alloc_guarded_mat2(1u, 1u, pad, 0, SENT);
    fill_rand(&R.view, rng);
    fill_rand(&K.view, rng);
    fill_rand(&S.view, rng);
    const Mat2 *srcs[3] = {&R.view, &K.view, &S.view};
    float scale = 1.75f;
    for (int si = 0; si < 3; ++si) {
      mapMat2Parallel(&C.view, srcs[si], map2_bcast_pure_cb, &scale);
      for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
          float exp = get_bcast2(srcs[si], i, j) * scale - 0.375f;
          if (!float_bits_eq(get_elem(&C.view, i, j), exp)) {
            check_fail("ew2_bcast_map_par_mt", get_elem(&C.view, i, j), exp, i,
                       j);
            goto map_mt_done;
          }
        }
      }
    }
  map_mt_done:
    check_guarded_mat2("ew2_bcast_map_par_mt", &C, SENT);
    free_guarded_mat2(&C);
    free_guarded_mat2(&R);
    free_guarded_mat2(&K);
    free_guarded_mat2(&S);
  }

  // 4) IEEE-754 special values (NAN, -0.0f, +0.0f, +/-INF) across broadcast
  //    SIMD + tail paths (17 x 35).
  {
    const uint32_t M = 17u, N = 35u;
    const float vals[7] = {
        0.0f,
        special_float_from_bits(0x80000000u), // -0.0f
        1.5f,
        -2.25f,
        (float)INFINITY,
        -(float)INFINITY,
        special_float_from_bits(0x7FC01234u), // qNaN
    };
    GuardedMat2 A = alloc_guarded_mat2(M, N, 3u, 0, SENT);
    GuardedMat2 Row = alloc_guarded_mat2(1u, N, 3u, 0, SENT);
    GuardedMat2 Col = alloc_guarded_mat2(M, 1u, 3u, 0, SENT);
    GuardedMat2 Sc = alloc_guarded_mat2(1u, 1u, 3u, 0, SENT);
    GuardedMat2 C = alloc_guarded_mat2(M, N, 3u, 0, SENT);
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t j = 0; j < N; ++j)
        A.view.data[(size_t)i * A.view.row_stride + j] =
            vals[(i * 3u + j) % 7u];
    for (uint32_t j = 0; j < N; ++j)
      Row.view.data[j] = vals[(j * 5u + 1u) % 7u];
    for (uint32_t i = 0; i < M; ++i)
      Col.view.data[(size_t)i * Col.view.row_stride] = vals[(i * 2u + 1u) % 7u];

    const Mat2 *pairs[6][2] = {
        {&A.view, &Row.view},   {&A.view, &Col.view}, {&Col.view, &A.view},
        {&Col.view, &Row.view}, {&A.view, &Sc.view},  {&Sc.view, &A.view},
    };
    // Test Sc with -0.0f, +INF, and qNaN.
    const float sc_vals[3] = {special_float_from_bits(0x80000000u),
                              (float)INFINITY,
                              special_float_from_bits(0x7FC01234u)};
    for (int sv = 0; sv < 3; ++sv) {
      Sc.view.data[0] = sc_vals[sv];
      int p_start = (sv == 0) ? 0 : 4;
      for (int p = p_start; p < 6; ++p) {
        const Mat2 *L = pairs[p][0];
        const Mat2 *R = pairs[p][1];
        for (int op = 0; op < 3; ++op) {
          if (op == 0)
            addMat2(&C.view, L, R);
          else if (op == 1)
            subtractMat2(&C.view, L, R);
          else
            mulElemMat2(&C.view, L, R);
          for (uint32_t i = 0; i < M; ++i) {
            for (uint32_t j = 0; j < N; ++j) {
              float lv = get_bcast2(L, i, j);
              float rv = get_bcast2(R, i, j);
              float exp =
                  (op == 0) ? (lv + rv) : ((op == 1) ? (lv - rv) : (lv * rv));
              float got = get_elem(&C.view, i, j);
              if (!float_ieee_eq2(got, exp)) {
                check_fail("ew2_bcast_ieee", got, exp, i, j);
                goto ieee_done;
              }
            }
          }
        }
      }
    }
  ieee_done:
    check_guarded_mat2("ew2_bcast_ieee", &C, SENT);
    free_guarded_mat2(&A);
    free_guarded_mat2(&Row);
    free_guarded_mat2(&Col);
    free_guarded_mat2(&Sc);
    free_guarded_mat2(&C);
  }

  // 5) Large NT-threshold broadcast (> 8M elements: 2049 x 4101 = 8,402,949),
  //    reusing one aligned+1 float unaligned buffer with row padding + guards.
  {
    const uint32_t M = 2049u, N = 4101u, PAD = 5u;
    const uint32_t RS = N + PAD;
    const size_t PAD_SPAN = (size_t)M * RS;
    const size_t COMPACT_SPAN = (size_t)M * N;
    const size_t GUARD = 32u;
    const size_t RAW_CAP = GUARD + 16u + 4u + PAD_SPAN + GUARD;

    float *raw_a = (float *)malloc(RAW_CAP * sizeof(float));
    float *raw_c = (float *)malloc(RAW_CAP * sizeof(float));
    float *row_b = (float *)malloc((size_t)N * sizeof(float));
    float *col_a = (float *)malloc((size_t)M * sizeof(float));
    float *col_b = (float *)malloc((size_t)M * sizeof(float));
    float sc_a_buf[1] = {3.25f};
    float sc_b_buf[1] = {-1.5f};
    if (!raw_a || !raw_c || !row_b || !col_a || !col_b) {
      fprintf(stderr, "FAIL [test_ew2_broadcast NT]: allocation failed\n");
      ++g_failures;
      free(raw_a);
      free(raw_c);
      free(row_b);
      free(col_a);
      free(col_b);
      return;
    }

    float *a_ptr = nt2_align64_guard_base(raw_a, GUARD) + 1u; // +4B unaligned
    float *c_ptr = nt2_align64_guard_base(raw_c, GUARD) + 1u; // +4B unaligned

    // Exact dyadic values so add/sub/mul are bit-exact.
    for (uint32_t j = 0; j < N; ++j)
      row_b[j] = (float)((int32_t)(j % 31u) - 15) * 0.5f;
    for (uint32_t i = 0; i < M; ++i) {
      col_a[i] = (float)((int32_t)(i % 29u) - 14) * 0.25f;
      col_b[i] = (float)((int32_t)(i % 23u) - 11) * 0.5f;
    }
    for (uint32_t i = 0; i < M; ++i) {
      float *rp = a_ptr + (size_t)i * RS;
      float base_i = (float)((int32_t)(i % 17u) - 8) * 0.125f;
      for (uint32_t j = 0; j < N; ++j)
        rp[j] = base_i + (float)((int32_t)(j % 19u) - 9) * 0.25f;
    }

    Mat2 A_pad = {M, N, RS, 1u, a_ptr};
    Mat2 C_pad = {M, N, RS, 1u, c_ptr};
    Mat2 RowB = {1u, N, N, 1u, row_b};
    Mat2 ColA = {M, 1u, 1u, 1u, col_a};
    Mat2 ColB = {M, 1u, 1u, 1u, col_b};
    Mat2 ScA = {1u, 1u, 1u, 1u, sc_a_buf};
    Mat2 ScB = {1u, 1u, 1u, 1u, sc_b_buf};

    nt2_set_guards(c_ptr, PAD_SPAN, GUARD, SENT);
    nt2_set_row_pad(c_ptr, M, N, RS, SENT);

    // 6 NT broadcast checks on padded +1 unaligned view.
    for (int tc = 0; tc < 6; ++tc) {
      if (tc == 0)
        addMat2(&C_pad, &A_pad, &RowB);
      else if (tc == 1)
        subtractMat2(&C_pad, &A_pad, &ColB);
      else if (tc == 2)
        subtractMat2(&C_pad, &ColA, &A_pad);
      else if (tc == 3)
        mulElemMat2(&C_pad, &A_pad, &ScB);
      else if (tc == 4)
        addMat2(&C_pad, &ColA, &ColB);
      else
        addMat2(&C_pad, &ScA, &ScB);

      // Verify dense strided grid + all corners/edges.
      const uint32_t r_edges[6] = {0u, 1u, 2u, M / 2u, M - 2u, M - 1u};
      const uint32_t c_edges[8] = {0u,  1u,     7u,     15u,
                                   16u, N / 2u, N - 2u, N - 1u};
      int errs = 0;
      for (uint32_t ri = 0; ri < M && errs < 3; ri += 97u) {
        for (uint32_t cj = 0; cj < N && errs < 3; cj += 131u) {
          float av = get_elem(&A_pad, ri, cj);
          float exp;
          if (tc == 0)
            exp = av + row_b[cj];
          else if (tc == 1)
            exp = av - col_b[ri];
          else if (tc == 2)
            exp = col_a[ri] - av;
          else if (tc == 3)
            exp = av * sc_b_buf[0];
          else if (tc == 4)
            exp = col_a[ri] + col_b[ri];
          else
            exp = sc_a_buf[0] + sc_b_buf[0];
          float got = get_elem(&C_pad, ri, cj);
          if (!float_bits_eq(got, exp)) {
            check_fail("ew2_bcast_nt_pad", got, exp, ri, cj);
            ++errs;
          }
        }
      }
      for (size_t ei = 0; ei < 6u && errs < 3; ++ei) {
        for (size_t ej = 0; ej < 8u && errs < 3; ++ej) {
          uint32_t ri = r_edges[ei], cj = c_edges[ej];
          float av = get_elem(&A_pad, ri, cj);
          float exp;
          if (tc == 0)
            exp = av + row_b[cj];
          else if (tc == 1)
            exp = av - col_b[ri];
          else if (tc == 2)
            exp = col_a[ri] - av;
          else if (tc == 3)
            exp = av * sc_b_buf[0];
          else if (tc == 4)
            exp = col_a[ri] + col_b[ri];
          else
            exp = sc_a_buf[0] + sc_b_buf[0];
          float got = get_elem(&C_pad, ri, cj);
          if (!float_bits_eq(got, exp)) {
            check_fail("ew2_bcast_nt_pad_edge", got, exp, ri, cj);
            ++errs;
          }
        }
      }
    }
    nt2_check_guards("ew2_bcast_nt_pad_guard", c_ptr, PAD_SPAN, GUARD, SENT);
    nt2_check_row_pad("ew2_bcast_nt_pad_rpad", c_ptr, M, N, RS, SENT);

    // Compact packed +1 unaligned NT check reusing the same buffer.
    Mat2 A_cmp = {M, N, N, 1u, a_ptr};
    Mat2 C_cmp = {M, N, N, 1u, c_ptr};
    nt2_set_guards(c_ptr, COMPACT_SPAN, GUARD, SENT);
    mulElemMat2(&C_cmp, &A_cmp, &ScB);
    for (uint32_t ri = 0; ri < M; ri += 137u) {
      for (uint32_t cj = 0; cj < N; cj += 173u) {
        float exp = get_elem(&A_cmp, ri, cj) * sc_b_buf[0];
        if (!float_bits_eq(get_elem(&C_cmp, ri, cj), exp)) {
          check_fail("ew2_bcast_nt_compact", get_elem(&C_cmp, ri, cj), exp, ri,
                     cj);
          break;
        }
      }
    }
    nt2_check_guards("ew2_bcast_nt_compact_guard", c_ptr, COMPACT_SPAN, GUARD,
                     SENT);

    free(raw_a);
    free(raw_c);
    free(row_b);
    free(col_a);
    free(col_b);
  }
}

typedef struct {
  uint64_t pos;
  const float *exp_a;
  const float *exp_b;
  int check_disjoint;
  int errors;
} MapBlock2SeqCtx;

static void mb2_unary_seq_cb(float *dst, const float *src, uint32_t n,
                             void *ctx) {
  MapBlock2SeqCtx *c = (MapBlock2SeqCtx *)ctx;
  if (n == 0u) {
    ++c->errors;
    return;
  }
  if (c->check_disjoint && !ptr_ranges_disjoint2(dst, n, src, n))
    ++c->errors;
  for (uint32_t k = 0; k < n; ++k) {
    if (!float_bits_eq(src[k], c->exp_a[c->pos]))
      ++c->errors;
    dst[k] = src[k] * 2.0f + (float)((c->pos % 97u) + 1u) * 0.25f;
    ++c->pos;
  }
}

static void mb2_binary_seq_cb(float *dst, const float *a, const float *b,
                              uint32_t n, void *ctx) {
  MapBlock2SeqCtx *c = (MapBlock2SeqCtx *)ctx;
  if (n == 0u) {
    ++c->errors;
    return;
  }
  if (c->check_disjoint && (!ptr_ranges_disjoint2(dst, n, a, n) ||
                            !ptr_ranges_disjoint2(dst, n, b, n)))
    ++c->errors;
  for (uint32_t k = 0; k < n; ++k) {
    if (!float_bits_eq(a[k], c->exp_a[c->pos]) ||
        !float_bits_eq(b[k], c->exp_b[c->pos]))
      ++c->errors;
    dst[k] = (a[k] - b[k]) + (float)((c->pos % 89u) + 1u) * 0.125f;
    ++c->pos;
  }
}

typedef struct {
  int check_disjoint;
  int mode; // 0: affine/sub, 1: softmax-style expf(a-b), 2: relu_bwd (b>0?a:0)
  float scale;
} MapBlock2ParCtx;

static void mb2_unary_par_cb(float *dst, const float *src, uint32_t n,
                             void *ctx) {
  const MapBlock2ParCtx *c = (const MapBlock2ParCtx *)ctx;
  if (n == 0u)
    return;
  if (c->check_disjoint && !ptr_ranges_disjoint2(dst, n, src, n)) {
    dst[0] = NAN;
    return;
  }
  for (uint32_t k = 0; k < n; ++k)
    dst[k] = src[k] * c->scale + 0.5f;
}

static void mb2_binary_par_cb(float *dst, const float *a, const float *b,
                              uint32_t n, void *ctx) {
  const MapBlock2ParCtx *c = (const MapBlock2ParCtx *)ctx;
  if (n == 0u)
    return;
  if (c->check_disjoint && (!ptr_ranges_disjoint2(dst, n, a, n) ||
                            !ptr_ranges_disjoint2(dst, n, b, n))) {
    dst[0] = NAN;
    return;
  }
  if (c->mode == 1) {
    for (uint32_t k = 0; k < n; ++k)
      dst[k] = expf(a[k] - b[k]);
  } else if (c->mode == 2) {
    for (uint32_t k = 0; k < n; ++k)
      dst[k] = (b[k] > 0.0f) ? a[k] : 0.0f;
  } else {
    for (uint32_t k = 0; k < n; ++k)
      dst[k] = a[k] - c->scale * b[k];
  }
}

static void test_map_block2(Rng *rng) {
  const float SENT = 12345.625f;

  // 1) Serial row-major ordering + disjoint-pointer guarantee across packed,
  //    row-padded, strided/transposed, and broadcast [1,N], [M,1], [1,1].
  {
    const uint32_t M = 7u, N = 263u; // > MAT2_MAP_BLOCK_STAGE_LEN (256)
    const uint32_t r_opts[4] = {M, 1u, M, 1u};
    const uint32_t c_opts[4] = {N, N, 1u, 1u};
    float *exp_a = (float *)malloc((size_t)M * N * sizeof(float));
    float *exp_b = (float *)malloc((size_t)M * N * sizeof(float));

    const uint32_t pads[3] = {0u, 5u, 3u};
    const int trans_flags[3] = {0, 0, 1};
    for (int lay = 0; lay < 3; ++lay) {
      GuardedMat2 C =
          alloc_guarded_mat2(M, N, pads[lay], trans_flags[lay], SENT);
      for (int s = 0; s < 4; ++s) {
        GuardedMat2 S = alloc_guarded_mat2(r_opts[s], c_opts[s], pads[lay],
                                           trans_flags[lay], SENT);
        fill_rand(&S.view, rng);
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j)
            exp_a[(size_t)i * N + j] = get_bcast2(&S.view, i, j);

        MapBlock2SeqCtx sctx = {0u, exp_a, NULL, 1, 0};
        mapBlockMat2(&C.view, &S.view, mb2_unary_seq_cb, &sctx);
        if (sctx.errors != 0 || sctx.pos != (uint64_t)M * N) {
          fprintf(stderr,
                  "FAIL [mapBlockMat2 seq lay=%d s=%d]: errs=%d pos=%llu\n",
                  lay, s, sctx.errors, (unsigned long long)sctx.pos);
          ++g_failures;
        } else {
          for (uint32_t i = 0; i < M; ++i) {
            for (uint32_t j = 0; j < N; ++j) {
              uint64_t idx = (uint64_t)i * N + j;
              float exp = exp_a[idx] * 2.0f + (float)((idx % 97u) + 1u) * 0.25f;
              if (!float_bits_eq(get_elem(&C.view, i, j), exp)) {
                check_fail("mapBlockMat2_seq", get_elem(&C.view, i, j), exp, i,
                           j);
                goto unary_lay_next;
              }
            }
          }
        }
      unary_lay_next:
        // Also verify parallel disjoint-pointer guarantee on same views.
        {
          MapBlock2ParCtx pctx = {1, 0, -1.5f};
          mapBlockMat2Parallel(&C.view, &S.view, mb2_unary_par_cb, &pctx);
          for (uint32_t i = 0; i < M; ++i) {
            for (uint32_t j = 0; j < N; ++j) {
              float exp = exp_a[(size_t)i * N + j] * (-1.5f) + 0.5f;
              if (!float_bits_eq(get_elem(&C.view, i, j), exp)) {
                check_fail("mapBlockMat2Parallel_disjoint",
                           get_elem(&C.view, i, j), exp, i, j);
                goto unary_free_s;
              }
            }
          }
        }
      unary_free_s:
        free_guarded_mat2(&S);
      }

      // Binary serial ordering + disjoint check across key broadcast combos.
      const int bin_pairs[5][2] = {{0, 0}, {0, 1}, {2, 0}, {2, 1}, {3, 3}};
      for (int bp = 0; bp < 5; ++bp) {
        int sa = bin_pairs[bp][0], sb = bin_pairs[bp][1];
        GuardedMat2 A = alloc_guarded_mat2(r_opts[sa], c_opts[sa], pads[lay],
                                           trans_flags[lay], SENT);
        GuardedMat2 B = alloc_guarded_mat2(r_opts[sb], c_opts[sb], pads[lay],
                                           trans_flags[lay], SENT);
        fill_rand(&A.view, rng);
        fill_rand(&B.view, rng);
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j) {
            exp_a[(size_t)i * N + j] = get_bcast2(&A.view, i, j);
            exp_b[(size_t)i * N + j] = get_bcast2(&B.view, i, j);
          }
        MapBlock2SeqCtx sctx = {0u, exp_a, exp_b, 1, 0};
        mapBlock2Mat2(&C.view, &A.view, &B.view, mb2_binary_seq_cb, &sctx);
        if (sctx.errors != 0 || sctx.pos != (uint64_t)M * N) {
          fprintf(stderr,
                  "FAIL [mapBlock2Mat2 seq lay=%d bp=%d]: errs=%d pos=%llu\n",
                  lay, bp, sctx.errors, (unsigned long long)sctx.pos);
          ++g_failures;
        } else {
          for (uint32_t i = 0; i < M; ++i) {
            for (uint32_t j = 0; j < N; ++j) {
              uint64_t idx = (uint64_t)i * N + j;
              float exp = (exp_a[idx] - exp_b[idx]) +
                          (float)((idx % 89u) + 1u) * 0.125f;
              if (!float_bits_eq(get_elem(&C.view, i, j), exp)) {
                check_fail("mapBlock2Mat2_seq", get_elem(&C.view, i, j), exp, i,
                           j);
                goto bin_free;
              }
            }
          }
        }
      bin_free:
        free_guarded_mat2(&A);
        free_guarded_mat2(&B);
      }
      check_guarded_mat2("mapBlock2_lay_guard", &C, SENT);
      free_guarded_mat2(&C);
    }
    free(exp_a);
    free(exp_b);
  }

  // 2) Exact same-view in-place (dst==src, dst==a, dst==b, dst==a==b) on
  //    packed, row-padded, and strided views (serial & parallel, small & >64K).
  {
    const uint32_t dims[2][2] = {{13u, 261u}, {263u, 269u}};
    const uint32_t pads[3] = {0u, 5u, 3u};
    const int trans[3] = {0, 0, 1};
    for (int di = 0; di < 2; ++di) {
      uint32_t M = dims[di][0], N = dims[di][1];
      float *orig_a = (float *)malloc((size_t)M * N * sizeof(float));
      float *orig_b = (float *)malloc((size_t)M * N * sizeof(float));
      for (int lay = 0; lay < 3; ++lay) {
        GuardedMat2 A = alloc_guarded_mat2(M, N, pads[lay], trans[lay], SENT);
        GuardedMat2 B = alloc_guarded_mat2(M, N, pads[lay], trans[lay], SENT);
        GuardedMat2 Row =
            alloc_guarded_mat2(1u, N, pads[lay], trans[lay], SENT);
        fill_rand(&A.view, rng);
        fill_rand(&B.view, rng);
        fill_rand(&Row.view, rng);
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j) {
            orig_a[(size_t)i * N + j] = get_elem(&A.view, i, j);
            orig_b[(size_t)i * N + j] = get_elem(&B.view, i, j);
          }

        MapBlock2ParCtx pctx = {0, 0, 2.0f};
        // Unary in-place: dst == src
        if (di == 0)
          mapBlockMat2(&A.view, &A.view, mb2_unary_par_cb, &pctx);
        else
          mapBlockMat2Parallel(&A.view, &A.view, mb2_unary_par_cb, &pctx);
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j) {
            float exp = orig_a[(size_t)i * N + j] * 2.0f + 0.5f;
            if (!float_bits_eq(get_elem(&A.view, i, j), exp)) {
              check_fail("mb2_ip_unary", get_elem(&A.view, i, j), exp, i, j);
              goto ip_next_lay;
            }
          }

        // Binary in-place: dst == a (with non-broadcast B), dst == b (with
        // broadcast Row), and dst == a == b.
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j)
            A.view.data[(size_t)i * A.view.row_stride +
                        (size_t)j * A.view.col_stride] =
                orig_a[(size_t)i * N + j];
        if (di == 0)
          mapBlock2Mat2(&A.view, &A.view, &B.view, mb2_binary_par_cb, &pctx);
        else
          mapBlock2Mat2Parallel(&A.view, &A.view, &B.view, mb2_binary_par_cb,
                                &pctx);
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j) {
            float exp =
                orig_a[(size_t)i * N + j] - 2.0f * orig_b[(size_t)i * N + j];
            if (!float_bits_eq(get_elem(&A.view, i, j), exp)) {
              check_fail("mb2_ip_dst_eq_a", get_elem(&A.view, i, j), exp, i, j);
              goto ip_next_lay;
            }
          }

        // dst == b with broadcast Row as `a`.
        if (di == 0)
          mapBlock2Mat2(&B.view, &Row.view, &B.view, mb2_binary_par_cb, &pctx);
        else
          mapBlock2Mat2Parallel(&B.view, &Row.view, &B.view, mb2_binary_par_cb,
                                &pctx);
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j) {
            float exp =
                get_elem(&Row.view, 0u, j) - 2.0f * orig_b[(size_t)i * N + j];
            if (!float_bits_eq(get_elem(&B.view, i, j), exp)) {
              check_fail("mb2_ip_dst_eq_b", get_elem(&B.view, i, j), exp, i, j);
              goto ip_next_lay;
            }
          }

        // dst == a == b.
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j)
            A.view.data[(size_t)i * A.view.row_stride +
                        (size_t)j * A.view.col_stride] =
                orig_a[(size_t)i * N + j];
        if (di == 0)
          mapBlock2Mat2(&A.view, &A.view, &A.view, mb2_binary_par_cb, &pctx);
        else
          mapBlock2Mat2Parallel(&A.view, &A.view, &A.view, mb2_binary_par_cb,
                                &pctx);
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j) {
            float v = orig_a[(size_t)i * N + j];
            float exp = v - 2.0f * v;
            if (!float_bits_eq(get_elem(&A.view, i, j), exp)) {
              check_fail("mb2_ip_dst_eq_ab", get_elem(&A.view, i, j), exp, i,
                         j);
              goto ip_next_lay;
            }
          }

      ip_next_lay:
        check_guarded_mat2("mb2_ip_A", &A, SENT);
        check_guarded_mat2("mb2_ip_B", &B, SENT);
        free_guarded_mat2(&A);
        free_guarded_mat2(&B);
        free_guarded_mat2(&Row);
      }
      free(orig_a);
      free(orig_b);
    }
  }

  // 3) All 16 broadcast combos on mapBlock2Mat2[Parallel] (Softmax-style
  //    expf(x - row_max) and ReLU backward dA * (z > 0)) + odd sizes around
  //    stage length 256 ({0, 1, 255, 256, 257, 513}).
  {
    const uint32_t odd_cols[6] = {0u, 1u, 255u, 256u, 257u, 513u};
    for (size_t ci = 0; ci < 6u; ++ci) {
      uint32_t M = (ci == 0u) ? 5u : ((ci == 1u) ? 1u : 5u);
      uint32_t N = odd_cols[ci];
      GuardedMat2 C = alloc_guarded_mat2(M, N, 3u, 0, SENT);
      if (N == 0u) {
        GuardedMat2 Z = alloc_guarded_mat2(1u, 1u, 0u, 0, SENT);
        Z.view.data[0] = 1.0f;
        MapBlock2ParCtx pctx = {1, 2, 1.0f};
        mapBlockMat2(&C.view, &Z.view, mb2_unary_par_cb, &pctx);
        mapBlockMat2Parallel(&C.view, &Z.view, mb2_unary_par_cb, &pctx);
        mapBlock2Mat2(&C.view, &Z.view, &Z.view, mb2_binary_par_cb, &pctx);
        mapBlock2Mat2Parallel(&C.view, &Z.view, &Z.view, mb2_binary_par_cb,
                              &pctx);
        check_guarded_mat2("mb2_zero_N", &C, SENT);
        free_guarded_mat2(&Z);
        free_guarded_mat2(&C);
        continue;
      }
      const uint32_t r_opts[4] = {M, 1u, M, 1u};
      const uint32_t c_opts[4] = {N, N, 1u, 1u};
      GuardedMat2 A[4], B[4];
      for (int s = 0; s < 4; ++s) {
        A[s] = alloc_guarded_mat2(r_opts[s], c_opts[s], 3u, 0, SENT);
        B[s] = alloc_guarded_mat2(r_opts[s], c_opts[s], 3u, 0, SENT);
        fill_rand(&A[s].view, rng);
        fill_rand(&B[s].view, rng);
      }
      for (int sa = 0; sa < 4; ++sa) {
        for (int sb = 0; sb < 4; ++sb) {
          // Softmax-style expf(a - b) via serial, ReLU-bwd via parallel.
          MapBlock2ParCtx sm_ctx = {1, 1, 1.0f};
          mapBlock2Mat2(&C.view, &A[sa].view, &B[sb].view, mb2_binary_par_cb,
                        &sm_ctx);
          for (uint32_t i = 0; i < M; ++i)
            for (uint32_t j = 0; j < N; ++j) {
              float exp = expf(get_bcast2(&A[sa].view, i, j) -
                               get_bcast2(&B[sb].view, i, j));
              if (!finite_close(get_elem(&C.view, i, j), exp, 1e-6f)) {
                check_fail("mb2_bcast16_softmax", get_elem(&C.view, i, j), exp,
                           i, j);
                goto odd_done;
              }
            }

          MapBlock2ParCtx rb_ctx = {1, 2, 1.0f};
          mapBlock2Mat2Parallel(&C.view, &A[sa].view, &B[sb].view,
                                mb2_binary_par_cb, &rb_ctx);
          for (uint32_t i = 0; i < M; ++i)
            for (uint32_t j = 0; j < N; ++j) {
              float av = get_bcast2(&A[sa].view, i, j);
              float bv = get_bcast2(&B[sb].view, i, j);
              float exp = (bv > 0.0f) ? av : 0.0f;
              if (!float_bits_eq(get_elem(&C.view, i, j), exp)) {
                check_fail("mb2_bcast16_relubwd", get_elem(&C.view, i, j), exp,
                           i, j);
                goto odd_done;
              }
            }
        }
      }
    odd_done:
      check_guarded_mat2("mb2_odd_guard", &C, SENT);
      for (int s = 0; s < 4; ++s) {
        free_guarded_mat2(&A[s]);
        free_guarded_mat2(&B[s]);
      }
      free_guarded_mat2(&C);
    }

    // Zero rows check too.
    GuardedMat2 C0 = alloc_guarded_mat2(0u, 17u, 0u, 0, SENT);
    GuardedMat2 R1 = alloc_guarded_mat2(1u, 17u, 0u, 0, SENT);
    fill_rand(&R1.view, rng);
    MapBlock2ParCtx pctx = {1, 0, 1.0f};
    mapBlockMat2(&C0.view, &R1.view, mb2_unary_par_cb, &pctx);
    mapBlock2Mat2Parallel(&C0.view, &R1.view, &R1.view, mb2_binary_par_cb,
                          &pctx);
    check_guarded_mat2("mb2_zero_M", &C0, SENT);
    free_guarded_mat2(&C0);
    free_guarded_mat2(&R1);
  }

  // 3b) Multi-row parallel (> 64K: 263 x 269 = 70,747) disjoint broadcast
  //     paths across unary & binary ([1,N], [M,1], [1,1]).
  {
    mat2SetNumThreads(4u);
    const uint32_t M = 263u, N = 269u;
    GuardedMat2 C = alloc_guarded_mat2(M, N, 3u, 0, SENT);
    GuardedMat2 A = alloc_guarded_mat2(M, N, 3u, 0, SENT);
    GuardedMat2 R = alloc_guarded_mat2(1u, N, 3u, 0, SENT);
    GuardedMat2 K = alloc_guarded_mat2(M, 1u, 3u, 0, SENT);
    GuardedMat2 S = alloc_guarded_mat2(1u, 1u, 0u, 0, SENT);
    HashInitCtx ha = {0x33330001ULL, -2.0f, 2.0f};
    HashInitCtx hr = {0x33330002ULL, -2.0f, 2.0f};
    HashInitCtx hk = {0x33330003ULL, -2.0f, 2.0f};
    initMat2Parallel(&A.view, hash_coord_init, &ha);
    initMat2(&R.view, hash_coord_init, &hr);
    initMat2(&K.view, hash_coord_init, &hk);
    S.view.data[0] = 0.75f;

    MapBlock2ParCtx u_ctx = {1, 0, -1.25f};
    const Mat2 *usrcs[3] = {&R.view, &K.view, &S.view};
    for (int ui = 0; ui < 3; ++ui) {
      mapBlockMat2Parallel(&C.view, usrcs[ui], mb2_unary_par_cb, &u_ctx);
      for (uint32_t i = 0; i < M; i += 17u)
        for (uint32_t j = 0; j < N; j += 19u) {
          float exp = get_bcast2(usrcs[ui], i, j) * (-1.25f) + 0.5f;
          if (!float_bits_eq(get_elem(&C.view, i, j), exp))
            check_fail("mb2_par_multirow_u", get_elem(&C.view, i, j), exp, i,
                       j);
        }
    }
    MapBlock2ParCtx b_ctx = {1, 0, 1.5f};
    const Mat2 *bpairs[4][2] = {
        {&A.view, &R.view},
        {&K.view, &A.view},
        {&K.view, &R.view},
        {&A.view, &S.view},
    };
    for (int bi = 0; bi < 4; ++bi) {
      mapBlock2Mat2Parallel(&C.view, bpairs[bi][0], bpairs[bi][1],
                            mb2_binary_par_cb, &b_ctx);
      for (uint32_t i = 0; i < M; i += 17u)
        for (uint32_t j = 0; j < N; j += 19u) {
          float exp = get_bcast2(bpairs[bi][0], i, j) -
                      1.5f * get_bcast2(bpairs[bi][1], i, j);
          if (!float_bits_eq(get_elem(&C.view, i, j), exp))
            check_fail("mb2_par_multirow_b", get_elem(&C.view, i, j), exp, i,
                       j);
        }
    }
    check_guarded_mat2("mb2_par_multirow_guard", &C, SENT);
    free_guarded_mat2(&C);
    free_guarded_mat2(&A);
    free_guarded_mat2(&R);
    free_guarded_mat2(&K);
    free_guarded_mat2(&S);
    mat2SetNumThreads(0u);
  }

  // 4) Wide single-row parallelization [1, 131072] and odd [1, 131111]
  //    (> MAT2_MAP_BLOCK_THREAD_MIN_WORK = 65536; verifies 64-float-aligned
  //    1-D parallel split + tail!).
  {
    mat2SetNumThreads(4u);
    const uint32_t widths[2] = {131072u, 131111u};
    for (int wi = 0; wi < 2; ++wi) {
      uint32_t N = widths[wi];
      GuardedMat2 A = alloc_guarded_mat2(1u, N, 0u, 0, SENT);
      GuardedMat2 B = alloc_guarded_mat2(1u, N, 0u, 0, SENT);
      GuardedMat2 C = alloc_guarded_mat2(1u, N, 0u, 0, SENT);
      GuardedMat2 S = alloc_guarded_mat2(1u, 1u, 0u, 0, SENT);
      HashInitCtx ha = {0x11110000ULL + (uint64_t)wi, -2.0f, 2.0f};
      HashInitCtx hb = {0x22220000ULL + (uint64_t)wi, -2.0f, 2.0f};
      initMat2Parallel(&A.view, hash_coord_init, &ha);
      initMat2Parallel(&B.view, hash_coord_init, &hb);
      S.view.data[0] = -0.75f;

      MapBlock2ParCtx u_ctx = {1, 0, 1.5f};
      mapBlockMat2Parallel(&C.view, &A.view, mb2_unary_par_cb, &u_ctx);
      for (uint32_t j = 0; j < N; ++j) {
        float exp = A.view.data[j] * 1.5f + 0.5f;
        if (!float_bits_eq(C.view.data[j], exp)) {
          check_fail("mb2_wide1d_unary", C.view.data[j], exp, 0u, j);
          break;
        }
      }
      mapBlockMat2Parallel(&C.view, &S.view, mb2_unary_par_cb, &u_ctx);
      for (uint32_t j = 0; j < N; ++j) {
        float exp = S.view.data[0] * 1.5f + 0.5f;
        if (!float_bits_eq(C.view.data[j], exp)) {
          check_fail("mb2_wide1d_unary_sc", C.view.data[j], exp, 0u, j);
          break;
        }
      }

      MapBlock2ParCtx b_ctx = {1, 0, 2.0f};
      // packed + packed
      mapBlock2Mat2Parallel(&C.view, &A.view, &B.view, mb2_binary_par_cb,
                            &b_ctx);
      for (uint32_t j = 0; j < N; ++j) {
        float exp = A.view.data[j] - 2.0f * B.view.data[j];
        if (!float_bits_eq(C.view.data[j], exp)) {
          check_fail("mb2_wide1d_pp", C.view.data[j], exp, 0u, j);
          break;
        }
      }
      // packed + [1,1]
      mapBlock2Mat2Parallel(&C.view, &A.view, &S.view, mb2_binary_par_cb,
                            &b_ctx);
      for (uint32_t j = 0; j < N; ++j) {
        float exp = A.view.data[j] - 2.0f * S.view.data[0];
        if (!float_bits_eq(C.view.data[j], exp)) {
          check_fail("mb2_wide1d_ps", C.view.data[j], exp, 0u, j);
          break;
        }
      }
      // [1,1] + packed
      mapBlock2Mat2Parallel(&C.view, &S.view, &B.view, mb2_binary_par_cb,
                            &b_ctx);
      for (uint32_t j = 0; j < N; ++j) {
        float exp = S.view.data[0] - 2.0f * B.view.data[j];
        if (!float_bits_eq(C.view.data[j], exp)) {
          check_fail("mb2_wide1d_sp", C.view.data[j], exp, 0u, j);
          break;
        }
      }
      // [1,1] + [1,1]
      mapBlock2Mat2Parallel(&C.view, &S.view, &S.view, mb2_binary_par_cb,
                            &b_ctx);
      for (uint32_t j = 0; j < N; ++j) {
        float exp = S.view.data[0] - 2.0f * S.view.data[0];
        if (!float_bits_eq(C.view.data[j], exp)) {
          check_fail("mb2_wide1d_ss", C.view.data[j], exp, 0u, j);
          break;
        }
      }

      check_guarded_mat2("mb2_wide1d_guard", &C, SENT);
      free_guarded_mat2(&A);
      free_guarded_mat2(&B);
      free_guarded_mat2(&C);
      free_guarded_mat2(&S);
    }
    mat2SetNumThreads(0u);
  }
}

static void ref_gemm2_bias(double *ref, const Mat2 *A, const Mat2 *B,
                           float alpha, const Mat2 *D, float beta, uint32_t M,
                           uint32_t N, uint32_t K) {
  for (uint32_t i = 0; i < M; ++i) {
    uint32_t di = (D && D->rows == 1u) ? 0u : i;
    for (uint32_t j = 0; j < N; ++j) {
      double acc = 0.0;
      if (alpha != 0.0f) {
        for (uint32_t k = 0; k < K; ++k)
          acc += (double)get_elem(A, i, k) * (double)get_elem(B, k, j);
        acc *= (double)alpha;
      }
      if (D && beta != 0.0f)
        acc += (double)beta * (double)get_elem(D, di, j);
      ref[(size_t)i * N + j] = acc;
    }
  }
}

// d_mode: 0=NULL, 1=D[1,N] row-bias, 2=in-place D==C (non-broadcast [M,N]).
// cmp_1t: if nonzero, also runs with 1 thread and verifies MT vs 1T match.
static void verify_gemm2_bias_case(const char *tag, uint32_t M, uint32_t N,
                                   uint32_t K, int transA, int transB,
                                   int transC, int stridedD, int d_mode,
                                   float alpha, float beta, int cmp_1t,
                                   Rng *rng) {
  const float SENT = 12345.625f;
  const uint32_t pad = 5u;
  GuardedMat2 A = alloc_guarded_mat2(M, K, pad, transA, SENT);
  GuardedMat2 B = alloc_guarded_mat2(K, N, pad, transB, SENT);
  GuardedMat2 C = alloc_guarded_mat2(M, N, pad, transC, SENT);
  // For d_mode==1 with stridedD==1, transpose [N, 1] -> [1, N] (col_stride>1).
  GuardedMat2 D =
      alloc_guarded_mat2(1u, N, stridedD ? 4u : pad, stridedD, SENT);

  if (alpha == 0.0f) {
    fillMat2(&A.view, NAN);
    fillMat2(&B.view, NAN);
  } else {
    fill_rand(&A.view, rng);
    fill_rand(&B.view, rng);
  }
  fill_rand(&D.view, rng);

  float *c_init = NULL;
  if (d_mode == 2) {
    fill_rand(&C.view, rng);
    c_init = (float *)malloc((size_t)M * N * sizeof(float));
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t j = 0; j < N; ++j)
        c_init[(size_t)i * N + j] = get_elem(&C.view, i, j);
  } else if (beta == 0.0f) {
    fillMat2(&C.view, NAN);
  }

  const Mat2 *D_ptr =
      (d_mode == 0) ? NULL : ((d_mode == 2) ? &C.view : &D.view);
  double *ref = (double *)calloc((size_t)M * N + 1u, sizeof(double));
  ref_gemm2_bias(ref, &A.view, &B.view, alpha, D_ptr, beta, M, N, K);

  gemmMat2(&C.view, &A.view, &B.view, alpha, D_ptr, beta);

  float tol = 1e-4f * (1.0f + sqrtf((float)(K > 0u ? K : 1u)) *
                                  (fabsf(alpha) + fabsf(beta) + 1.0f));
  int errs = 0;
  for (uint32_t i = 0; i < M && errs < 3; ++i) {
    for (uint32_t j = 0; j < N && errs < 3; ++j) {
      float got = get_elem(&C.view, i, j);
      float exp = (float)ref[(size_t)i * N + j];
      if (!finite_close(got, exp, tol)) {
        check_fail(tag, got, exp, i, j);
        ++errs;
      }
    }
  }

  if (cmp_1t && errs == 0) {
    float *mt_snap = (float *)malloc((size_t)M * N * sizeof(float));
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t j = 0; j < N; ++j)
        mt_snap[(size_t)i * N + j] = get_elem(&C.view, i, j);
    if (d_mode == 2) {
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j)
          C.view.data[(size_t)i * C.view.row_stride +
                      (size_t)j * C.view.col_stride] =
              c_init[(size_t)i * N + j];
    } else if (beta == 0.0f) {
      fillMat2(&C.view, NAN);
    }
    uint32_t prev_t = mat2GetNumThreads();
    mat2SetNumThreads(1u);
    gemmMat2(&C.view, &A.view, &B.view, alpha, D_ptr, beta);
    mat2SetNumThreads(prev_t);
    for (uint32_t i = 0; i < M && errs < 3; ++i) {
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        float st = get_elem(&C.view, i, j);
        float mt = mt_snap[(size_t)i * N + j];
        if (!finite_close(mt, st, tol)) {
          check_fail(tag, mt, st, i, j);
          ++errs;
        }
      }
    }
    free(mt_snap);
  }

  check_guarded_mat2(tag, &C, SENT);
  check_guarded_mat2(tag, &D, SENT);
  free(c_init);
  free(ref);
  free_guarded_mat2(&A);
  free_guarded_mat2(&B);
  free_guarded_mat2(&C);
  free_guarded_mat2(&D);
}

static void test_gemm2_bias_and_skinny(Rng *rng) {
  const float SENT = 12345.625f;

  // 1) alpha == 0 / K == 0 with D[1, N] (small, strided, NAN-poisoned A/B).
  verify_gemm2_bias_case("gemm2_bias_a0_contig", 13u, 29u, 11u, 0, 0, 0, 0, 1,
                         0.0f, -1.75f, 0, rng);
  verify_gemm2_bias_case("gemm2_bias_a0_strided", 13u, 29u, 11u, 0, 0, 1, 1, 1,
                         0.0f, 2.25f, 0, rng);
  verify_gemm2_bias_case("gemm2_bias_k0_contig", 13u, 29u, 0u, 0, 0, 0, 0, 1,
                         1.5f, -0.75f, 0, rng);
  verify_gemm2_bias_case("gemm2_bias_k0_strided", 13u, 29u, 0u, 0, 0, 1, 1, 1,
                         1.5f, 1.0f, 0, rng);

  // Large 2049 x 4101 NT path for alpha == 0 with D[1, N] (contiguous &
  // strided) and NAN-poisoned A[2049,1] / B[1,4101].
  {
    const uint32_t M = 2049u, N = 4101u, PAD = 5u, RS = N + PAD;
    const size_t SPAN = (size_t)M * RS;
    const size_t GUARD = 32u;
    float *raw_c =
        (float *)malloc((GUARD + 16u + 4u + SPAN + GUARD) * sizeof(float));
    float *a_nan = (float *)malloc((size_t)M * sizeof(float));
    float *b_nan = (float *)malloc((size_t)N * sizeof(float));
    float *d_ctg = (float *)malloc((size_t)N * sizeof(float));
    float *d_str = (float *)malloc((size_t)N * 3u * sizeof(float));
    if (raw_c && a_nan && b_nan && d_ctg && d_str) {
      float *c_ptr = nt2_align64_guard_base(raw_c, GUARD) + 1u;
      for (uint32_t i = 0; i < M; ++i)
        a_nan[i] = NAN;
      for (uint32_t j = 0; j < N; ++j) {
        b_nan[j] = NAN;
        d_ctg[j] = (float)((int32_t)(j % 37u) - 18) * 0.25f;
        d_str[(size_t)j * 3u] = d_ctg[j];
      }
      Mat2 A = {M, 1u, 1u, 1u, a_nan};
      Mat2 B = {1u, N, N, 1u, b_nan};
      Mat2 C = {M, N, RS, 1u, c_ptr};
      Mat2 Dc = {1u, N, N, 1u, d_ctg};
      Mat2 Ds_base = {N, 1u, 3u, 1u, d_str};
      Mat2 Ds = transposeMat2(&Ds_base);

      nt2_set_guards(c_ptr, SPAN, GUARD, SENT);
      nt2_set_row_pad(c_ptr, M, N, RS, SENT);
      const Mat2 *ds[2] = {&Dc, &Ds};
      for (int di = 0; di < 2; ++di) {
        gemmMat2(&C, &A, &B, 0.0f, ds[di], -1.5f);
        for (uint32_t i = 0; i < M; i += 127u) {
          for (uint32_t j = 0; j < N; j += 149u) {
            float exp = -1.5f * d_ctg[j];
            if (!float_bits_eq(get_elem(&C, i, j), exp)) {
              check_fail("gemm2_bias_a0_nt", get_elem(&C, i, j), exp, i, j);
              goto a0_nt_done;
            }
          }
        }
      }
    a0_nt_done:
      nt2_check_guards("gemm2_bias_a0_nt_guard", c_ptr, SPAN, GUARD, SENT);
      nt2_check_row_pad("gemm2_bias_a0_nt_rpad", c_ptr, M, N, RS, SENT);
    }
    free(raw_c);
    free(a_nan);
    free(b_nan);
    free(d_ctg);
    free(d_str);
  }

  // 2) M == 1 Row-GEMV (small N=13 and MT N=1037, K=600 -> 622K >= 524K).
  verify_gemm2_bias_case("gemm2_bias_rgemv_13_rm", 1u, 13u, 29u, 0, 0, 0, 0, 1,
                         1.25f, -0.75f, 0, rng);
  verify_gemm2_bias_case("gemm2_bias_rgemv_13_cm_strD", 1u, 13u, 29u, 0, 1, 1,
                         1, 1, -0.5f, 1.5f, 0, rng);
  verify_gemm2_bias_case("gemm2_bias_rgemv_1037_rm", 1u, 1037u, 600u, 0, 0, 0,
                         0, 1, 1.25f, -0.75f, 1, rng);
  verify_gemm2_bias_case("gemm2_bias_rgemv_1037_cm_strD", 1u, 1037u, 600u, 0, 1,
                         0, 1, 1, 0.75f, 1.25f, 1, rng);

  // 3) N == 1 Col-GEMV: D[1,1] broadcast to C[M,1] across M=13 & MT M=1037,
  //    row-major, col-major, and double-strided A, plus transposed C.
  verify_gemm2_bias_case("gemm2_bias_cgemv_13_rm", 13u, 1u, 29u, 0, 0, 0, 0, 1,
                         1.25f, -0.5f, 0, rng);
  verify_gemm2_bias_case("gemm2_bias_cgemv_13_cm_tC", 13u, 1u, 29u, 1, 0, 1, 1,
                         1, -0.75f, 1.5f, 0, rng);
  verify_gemm2_bias_case("gemm2_bias_cgemv_1037_rm", 1037u, 1u, 600u, 0, 0, 0,
                         0, 1, 1.25f, -0.5f, 1, rng);
  verify_gemm2_bias_case("gemm2_bias_cgemv_1037_cm_tC", 1037u, 1u, 600u, 1, 0,
                         1, 0, 1, 0.5f, -1.25f, 1, rng);
  // Explicit double-strided A for Col-GEMV with D[1,1].
  {
    const uint32_t M = 37u, K = 23u;
    const uint32_t ars = 3u, acs = M * ars + 5u;
    size_t acap = (size_t)M * ars + (size_t)K * acs + 8u;
    float *ab = (float *)calloc(acap, sizeof(float));
    float *bb = (float *)calloc((size_t)K * 2u, sizeof(float));
    float *cb = (float *)malloc((size_t)(M * 3u + 32u) * sizeof(float));
    float d_val[1] = {-2.25f};
    for (size_t idx = 0; idx < (size_t)(M * 3u + 32u); ++idx)
      cb[idx] = SENT;
    Mat2 A = {M, K, ars, acs, ab};
    Mat2 B = {K, 1u, 2u, 1u, bb};
    Mat2 C = {M, 1u, 3u, 1u, cb + 16u};
    Mat2 D = {1u, 1u, 1u, 1u, d_val};
    fill_rand(&A, rng);
    fill_rand(&B, rng);
    double *ref = (double *)calloc(M, sizeof(double));
    ref_gemm2_bias(ref, &A, &B, 1.5f, &D, -0.75f, M, 1u, K);
    gemmMat2(&C, &A, &B, 1.5f, &D, -0.75f);
    for (uint32_t i = 0; i < M; ++i)
      if (!finite_close(get_elem(&C, i, 0u), (float)ref[i], 1e-4f))
        check_fail("gemm2_bias_cgemv_dblstr", get_elem(&C, i, 0u),
                   (float)ref[i], i, 0u);
    nt2_check_guards("gemm2_bias_cgemv_dblstr_g", cb + 16u, (size_t)M * 3u, 16u,
                     SENT);
    free(ab);
    free(bb);
    free(cb);
    free(ref);
  }

  // 4) Tiny GEMM with [1, N] bias (transposed A/B/C and strided D).
  verify_gemm2_bias_case("gemm2_bias_tiny_4x2", 4u, 2u, 3u, 0, 0, 0, 0, 1, 1.5f,
                         -0.75f, 0, rng);
  verify_gemm2_bias_case("gemm2_bias_tiny_4x2_t", 4u, 2u, 3u, 1, 1, 1, 1, 1,
                         -1.25f, 1.0f, 0, rng);
  verify_gemm2_bias_case("gemm2_bias_tiny_8x8", 8u, 8u, 8u, 0, 1, 0, 1, 1, 2.0f,
                         -0.5f, 0, rng);
  verify_gemm2_bias_case("gemm2_bias_tiny_16x16", 16u, 16u, 16u, 1, 0, 1, 1, 1,
                         1.25f, 0.75f, 0, rng);
  verify_gemm2_bias_case("gemm2_bias_tiny_b0_nan", 8u, 8u, 8u, 0, 0, 0, 0, 1,
                         1.0f, 0.0f, 0, rng);

  // 5) Skinny GEMM N-parallel (mat2SetNumThreads(4), compared vs 1-thread &
  //    exact double reference).
  mat2SetNumThreads(4u);
  // M in {2, 4, 7, 8, 9, 12, 15, 16}, N in {36 (n_panels=3), 48 (4), 385 (33),
  // 517}, K in {1, 255, 256, 257, 520}, beta in {0 (NAN C), 1.0, -0.5},
  // alpha = 2.25, D==C in-place, transposed A/B/C/strided D.
  verify_gemm2_bias_case("skinny_m2_n517_k520", 2u, 517u, 520u, 0, 0, 0, 0, 1,
                         2.25f, -0.5f, 1, rng);
  verify_gemm2_bias_case("skinny_m4_n385_k520_b0", 4u, 385u, 520u, 0, 1, 0, 0,
                         1, 2.25f, 0.0f, 1, rng);
  verify_gemm2_bias_case("skinny_m7_n385_k257_ipDC", 7u, 385u, 257u, 0, 0, 0, 0,
                         2, 2.25f, -0.5f, 1, rng);
  verify_gemm2_bias_case("skinny_m8_n517_k255_strD", 8u, 517u, 255u, 1, 0, 0, 1,
                         1, 1.5f, 1.0f, 1, rng);
  verify_gemm2_bias_case("skinny_m9_n385_k256_tABC", 9u, 385u, 256u, 1, 1, 1, 1,
                         1, 2.25f, -0.5f, 1, rng);
  verify_gemm2_bias_case("skinny_m12_n385_k257", 12u, 385u, 257u, 0, 1, 0, 0, 1,
                         -1.25f, 1.0f, 1, rng);
  verify_gemm2_bias_case("skinny_m15_n385_k520_tC", 15u, 385u, 520u, 0, 0, 1, 1,
                         1, 2.25f, -0.5f, 1, rng);
  verify_gemm2_bias_case("skinny_m16_n48_k700_4pan", 16u, 48u, 700u, 0, 0, 0, 0,
                         1, 2.25f, -0.5f, 1, rng);
  verify_gemm2_bias_case("skinny_m16_n36_k1000_3pan", 16u, 36u, 1000u, 0, 1, 0,
                         1, 1, 2.25f, 1.0f, 1, rng);
  verify_gemm2_bias_case("skinny_m8_n385_k1", 8u, 385u, 1u, 0, 0, 0, 1, 1,
                         2.25f, -0.5f, 1, rng);
  // K=1 hitting Skinny N-parallel (>= 524,288): M=16, N=32768, K=1.
  verify_gemm2_bias_case("skinny_m16_n32768_k1", 16u, 32768u, 1u, 0, 0, 0, 0, 1,
                         2.25f, -0.5f, 1, rng);

  // 6) Packed GEMM (M=37,64; N=45,259; K=400 > KC=384; Full + Edge tiles,
  //    C^T, strided D[1,N], beta==0 NAN-poisoned C).
  verify_gemm2_bias_case("packed_bias_37x45_k400", 37u, 45u, 400u, 0, 0, 0, 0,
                         1, 1.5f, -0.75f, 0, rng);
  verify_gemm2_bias_case("packed_bias_64x259_k400_tC", 64u, 259u, 400u, 0, 1, 1,
                         1, 1, 1.25f, 0.5f, 0, rng);
  verify_gemm2_bias_case("packed_bias_37x259_k400_b0", 37u, 259u, 400u, 1, 0, 0,
                         1, 1, -1.5f, 0.0f, 0, rng);
  mat2SetNumThreads(0u);
}

static void concurrent_block2_fn(float *dst, const float *a, const float *b,
                                 uint32_t n, void *ctx) {
  (void)ctx;
  for (uint32_t i = 0; i < n; ++i)
    dst[i] = b[i] > 0.0f ? a[i] : 0.0f;
}

typedef struct {
  int tid;
  int errors;
} ConcurrentArg;

static TEST_THREAD_RET concurrent_worker(void *arg) {
  ConcurrentArg *ca = (ConcurrentArg *)arg;
  const uint32_t N = 140;
  const uint32_t PN =
      260; // 260 * 260 = 67600 > 64K init/map parallel threshold
  const uint32_t CM = 523, CN = 1019; // 532937 > 512K, non-multiple of 32
  const uint32_t SQN = 737;           // 543169 > 512K, odd in-place square
  const uint32_t OR = 37, OC = 43, OS = 48;
  const uint32_t GK = 769u, GN = 700u; // 538,300 >= 524,288 MT GEMV
  const uint32_t TM = 7u, TN = 9u, TK = 13u;
  float *a = (float *)malloc((size_t)N * N * sizeof(float));
  float *b = (float *)malloc((size_t)N * N * sizeof(float));
  float *c = (float *)malloc((size_t)N * N * sizeof(float));
  float *d = (float *)malloc((size_t)N * N * sizeof(float));
  float *p = (float *)malloc((size_t)PN * PN * sizeof(float));
  float *p_map = (float *)malloc((size_t)PN * PN * sizeof(float));
  float *cp_s = (float *)malloc((size_t)CM * CN * sizeof(float));
  float *cp_d = (float *)malloc((size_t)CM * CN * sizeof(float));
  float *cp_dt = (float *)malloc((size_t)CN * CM * sizeof(float));
  float *sq = (float *)malloc((size_t)SQN * SQN * sizeof(float));
  float *ov = (float *)malloc((size_t)OR * OS * sizeof(float));
  float *ov_snap = (float *)malloc((size_t)OR * OC * sizeof(float));
  float *gv_a = (float *)malloc((size_t)GK * sizeof(float));
  float *gv_b = (float *)malloc((size_t)GK * GN * sizeof(float));
  float *gv_c = (float *)malloc((size_t)GN * sizeof(float));
  float *gv_d = (float *)malloc((size_t)GN * sizeof(float));
  float *ta = (float *)malloc((size_t)TM * TK * sizeof(float));
  float *tb = (float *)malloc((size_t)TK * TN * sizeof(float));
  float *tc = (float *)malloc((size_t)TM * TN * sizeof(float));
  float *td = (float *)malloc((size_t)TM * TN * sizeof(float));
  float *ew_b = (float *)malloc((size_t)CM * CN * sizeof(float));
  float *ew_c = (float *)malloc((size_t)CM * CN * sizeof(float));
  float *red_rsum0 = (float *)malloc((size_t)CN * sizeof(float));
  float *red_rmax1 = (float *)malloc((size_t)CM * sizeof(float));
  uint32_t *red_arg0 = (uint32_t *)malloc((size_t)CN * sizeof(uint32_t));
  uint32_t *red_arg1 = (uint32_t *)malloc((size_t)CM * sizeof(uint32_t));
  const uint32_t SKM = 8u, SKN = 257u, SKK = 260u; // 534,560 >= 524,288 skinny
  float *bc_row = (float *)malloc((size_t)CN * sizeof(float));
  float *bc_col = (float *)malloc((size_t)CM * sizeof(float));
  float *p_row = (float *)malloc((size_t)PN * sizeof(float));
  float *d_bias = (float *)malloc((size_t)N * sizeof(float));
  float *sk_a = (float *)malloc((size_t)SKM * SKK * sizeof(float));
  float *sk_b = (float *)malloc((size_t)SKK * SKN * sizeof(float));
  float *sk_c = (float *)malloc((size_t)SKM * SKN * sizeof(float));
  float *sk_d = (float *)malloc((size_t)SKN * sizeof(float));
  Mat2 A = {N, N, N, 1, a};
  Mat2 B = {N, N, N, 1, b};
  Mat2 C = {N, N, N, 1, c};
  Mat2 D = {N, N, N, 1, d};
  Mat2 P = {PN, PN, PN, 1, p};
  Mat2 P_map = {PN, PN, PN, 1, p_map};
  Mat2 CP_S = {CM, CN, CN, 1, cp_s};
  Mat2 CP_D = {CM, CN, CN, 1, cp_d};
  Mat2 CP_DT = {CN, CM, CM, 1, cp_dt};
  Mat2 CP_ST = transposeMat2(&CP_S);
  Mat2 SQ = {SQN, SQN, SQN, 1, sq};
  Mat2 SQT = transposeMat2(&SQ);
  Mat2 OV = {OR, OC, OS, 1, ov};
  Mat2 GV_A = {1u, GK, GK, 1u, gv_a};
  Mat2 GV_B_RM = {GK, GN, GN, 1u, gv_b};
  Mat2 GV_B_CM_BASE = {GN, GK, GK, 1u, gv_b};
  Mat2 GV_B_CM = transposeMat2(&GV_B_CM_BASE);
  Mat2 GV_C = {1u, GN, GN, 1u, gv_c};
  Mat2 GV_D = {1u, GN, GN, 1u, gv_d};
  Mat2 CGV_A = {GN, GK, GK, 1u, gv_b};
  Mat2 CGV_B = {GK, 1u, 1u, 1u, gv_a};
  Mat2 CGV_C = {GN, 1u, 1u, 1u, gv_c};
  Mat2 CGV_D = {GN, 1u, 1u, 1u, gv_d};
  Mat2 TA = {TM, TK, TK, 1u, ta};
  Mat2 TB = {TK, TN, TN, 1u, tb};
  Mat2 TC = {TM, TN, TN, 1u, tc};
  Mat2 TD = {TM, TN, TN, 1u, td};
  Mat2 EW_B = {CM, CN, CN, 1u, ew_b};
  Mat2 EW_C = {CM, CN, CN, 1u, ew_c};
  Mat2 RED_RSUM0 = {1u, CN, CN, 1u, red_rsum0};
  Mat2 RED_RMAX1 = {CM, 1u, 1u, 1u, red_rmax1};
  Mat2 BC_ROW = {1u, CN, CN, 1u, bc_row};
  Mat2 BC_COL = {CM, 1u, 1u, 1u, bc_col};
  Mat2 P_ROW = {1u, PN, PN, 1u, p_row};
  Mat2 D_BIAS = {1u, N, N, 1u, d_bias};
  Mat2 SK_A = {SKM, SKK, SKK, 1u, sk_a};
  Mat2 SK_B = {SKK, SKN, SKN, 1u, sk_b};
  Mat2 SK_C = {SKM, SKN, SKN, 1u, sk_c};
  Mat2 SK_D = {1u, SKN, SKN, 1u, sk_d};

  uint64_t base = 0x12345678ULL + (uint64_t)ca->tid * 997ULL;
  HashInitCtx ctx_a = {base + 1u, -1.0f, 1.0f};
  HashInitCtx ctx_b = {base + 2u, -1.0f, 1.0f};
  HashInitCtx ctx_d = {base + 3u, -1.0f, 1.0f};
  HashInitCtx ctx_cp = {base + 4u, -5.0f, 5.0f};
  HashInitCtx ctx_sq = {base + 5u, -5.0f, 5.0f};
  HashInitCtx ctx_gv_a = {base + 6u, -1.0f, 1.0f};
  HashInitCtx ctx_gv_b = {base + 7u, -1.0f, 1.0f};
  HashInitCtx ctx_gv_d = {base + 8u, -1.0f, 1.0f};
  HashInitCtx ctx_ew_b = {base + 9u, -2.0f, 2.0f};
  HashInitCtx ctx_p1 = {base + 10u, -2.0f, 2.0f};
  initMat2Parallel(&A, hash_coord_init, &ctx_a);
  initMat2Parallel(&B, hash_coord_init, &ctx_b);
  initMat2Parallel(&D, hash_coord_init, &ctx_d);
  initMat2Parallel(&CP_S, hash_coord_init, &ctx_cp);
  initMat2Parallel(&SQ, hash_coord_init, &ctx_sq);
  initMat2(&GV_A, hash_coord_init, &ctx_gv_a);
  initMat2Parallel(&GV_B_RM, hash_coord_init, &ctx_gv_b);
  initMat2(&GV_D, hash_coord_init, &ctx_gv_d);
  initMat2(&TA, hash_coord_init, &ctx_a);
  initMat2(&TB, hash_coord_init, &ctx_b);
  initMat2(&TD, hash_coord_init, &ctx_d);
  initMat2Parallel(&EW_B, hash_coord_init, &ctx_ew_b);
  initMat2(&BC_ROW, hash_coord_init, &ctx_p1);
  initMat2(&BC_COL, hash_coord_init, &ctx_ew_b);
  initMat2(&P_ROW, hash_coord_init, &ctx_p1);
  initMat2(&D_BIAS, hash_coord_init, &ctx_d);
  initMat2(&SK_A, hash_coord_init, &ctx_a);
  initMat2(&SK_B, hash_coord_init, &ctx_b);
  initMat2(&SK_D, hash_coord_init, &ctx_d);

  double *ref = (double *)malloc((size_t)N * N * sizeof(double));
  double *ref_bias = (double *)malloc((size_t)N * N * sizeof(double));
  double *ref_sk = (double *)malloc((size_t)SKM * SKN * sizeof(double));
  double *ref_rg_rm = (double *)malloc((size_t)GN * sizeof(double));
  double *ref_rg_cm = (double *)malloc((size_t)GN * sizeof(double));
  double *ref_tiny = (double *)malloc((size_t)TM * TN * sizeof(double));
  double *ref_rsum0 = (double *)malloc((size_t)CN * sizeof(double));
  double *ref_rmean0 = (double *)malloc((size_t)CN * sizeof(double));
  float *ref_rmax0 = (float *)malloc((size_t)CN * sizeof(float));
  uint32_t *ref_arg0 = (uint32_t *)malloc((size_t)CN * sizeof(uint32_t));
  double *ref_rsum1 = (double *)malloc((size_t)CM * sizeof(double));
  double *ref_rmean1 = (double *)malloc((size_t)CM * sizeof(double));
  float *ref_rmax1 = (float *)malloc((size_t)CM * sizeof(float));
  uint32_t *ref_arg1 = (uint32_t *)malloc((size_t)CM * sizeof(uint32_t));
  ref_gemm(ref, &A, &B, 1.5f, &D, -0.5f, N, N, N);
  ref_gemm2_bias(ref_bias, &A, &B, 1.25f, &D_BIAS, 0.75f, N, N, N);
  ref_gemm2_bias(ref_sk, &SK_A, &SK_B, 1.5f, &SK_D, -0.5f, SKM, SKN, SKK);
  ref_gemm(ref_rg_rm, &GV_A, &GV_B_RM, -1.25f, &GV_D, 0.5f, 1u, GN, GK);
  ref_gemm(ref_rg_cm, &GV_A, &GV_B_CM, -1.25f, &GV_D, 0.5f, 1u, GN, GK);
  ref_gemm(ref_tiny, &TA, &TB, 1.25f, &TD, -0.75f, TM, TN, TK);
  double ref_cp_sum = 0.0, ref_cp_mean = 0.0;
  float ref_cp_max = 0.0f;
  ref_reduce2_full(&CP_S, &ref_cp_sum, &ref_cp_mean, &ref_cp_max);
  ref_reduce2_axis(&CP_S, 0u, ref_rsum0, ref_rmean0, ref_rmax0, ref_arg0);
  ref_reduce2_axis(&CP_S, 1u, ref_rsum1, ref_rmean1, ref_rmax1, ref_arg1);

  const int ov_dirs[8][2] = {
      {-5, 0}, {5, 0}, {0, -7}, {0, 7}, {-5, -7}, {-5, 7}, {5, -7}, {5, 7},
  };

  for (int iter = 0; iter < 15; ++iter) {
    HashInitCtx ctx_p = {base + 100u + (uint64_t)iter, -2.0f, 2.0f};
    initMat2Parallel(&P, hash_coord_init, &ctx_p);
    mapMat2Parallel(&P_map, &P, map_sigmoid, NULL);
    for (uint32_t i = 0; i < PN; i += 13) {
      for (uint32_t j = 0; j < PN; j += 17) {
        float p_got = get_elem(&P, i, j);
        float p_exp = hash_coord_init(i, j, &ctx_p);
        float m_got = get_elem(&P_map, i, j);
        float m_exp = map_sigmoid(p_exp, NULL);
        if (!float_bits_eq(p_got, p_exp) || !float_bits_eq(m_got, m_exp))
          ++ca->errors;
      }
    }

    // Disjoint multi-threaded copyMat2 (contiguous + transposed > 512K) and
    // multi-threaded in-place square transpose.
    copyMat2(&CP_D, &CP_S);
    copyMat2(&CP_DT, &CP_ST);
    copyMat2(&SQ, &SQT);
    for (uint32_t i = 0; i < CM; i += 19) {
      for (uint32_t j = 0; j < CN; j += 31) {
        if (!float_bits_eq(get_elem(&CP_D, i, j), get_elem(&CP_S, i, j)) ||
            !float_bits_eq(get_elem(&CP_DT, j, i), get_elem(&CP_S, i, j)))
          ++ca->errors;
      }
    }
    const int sq_transposed = ((iter & 1) == 0);
    for (uint32_t i = 0; i < SQN; i += 29) {
      for (uint32_t j = 0; j < SQN; j += 37) {
        float exp = sq_transposed ? hash_coord_init(j, i, &ctx_sq)
                                  : hash_coord_init(i, j, &ctx_sq);
        if (!float_bits_eq(get_elem(&SQ, i, j), exp))
          ++ca->errors;
      }
    }

    // Overlapping shift via copySubMat2 cycling across all 8 directions.
    HashInitCtx ctx_ov = {base + 200u + (uint64_t)iter, -3.0f, 3.0f};
    initMat2(&OV, hash_coord_init, &ctx_ov);
    for (uint32_t i = 0; i < OR; ++i)
      for (uint32_t j = 0; j < OC; ++j)
        ov_snap[(size_t)i * OC + j] = get_elem(&OV, i, j);
    const uint32_t sr = 7, sc = 9, sh = 21, sw = 25;
    uint32_t dr = (uint32_t)((int32_t)sr + ov_dirs[iter % 8][0]);
    uint32_t dc = (uint32_t)((int32_t)sc + ov_dirs[iter % 8][1]);
    copySubMat2(&OV, dr, dc, &OV, sr, sc, sh, sw);
    for (uint32_t i = 0; i < OR; ++i) {
      for (uint32_t j = 0; j < OC; ++j) {
        float exp =
            (i >= dr && i < dr + sh && j >= dc && j < dc + sw)
                ? ov_snap[(size_t)(sr + (i - dr)) * OC + (sc + (j - dc))]
                : ov_snap[(size_t)i * OC + j];
        if (!float_bits_eq(get_elem(&OV, i, j), exp))
          ++ca->errors;
      }
    }

    gemmMat2(&C, &A, &B, 1.5f, &D, -0.5f);
    for (uint32_t i = 0; i < N; i += 7) {
      for (uint32_t j = 0; j < N; j += 11) {
        float got = get_elem(&C, i, j);
        float exp = (float)ref[(size_t)i * N + j];
        if (!finite_close(got, exp, 1e-3f))
          ++ca->errors;
      }
    }

    // Concurrent P0-2: Row-GEMV (G1 & G2), Col-GEMV, Tiny GEMM.
    gemmMat2(&GV_C, &GV_A, &GV_B_RM, -1.25f, &GV_D, 0.5f);
    for (uint32_t j = 0; j < GN; j += 19u) {
      if (!finite_close(gv_c[j], (float)ref_rg_rm[j], 5e-3f))
        ++ca->errors;
    }
    gemmMat2(&GV_C, &GV_A, &GV_B_CM, -1.25f, &GV_D, 0.5f);
    for (uint32_t j = 0; j < GN; j += 19u) {
      if (!finite_close(gv_c[j], (float)ref_rg_cm[j], 5e-3f))
        ++ca->errors;
    }
    // Col-GEMV: CGV_A is identical to GV_B_CM^T, so CGV_A * CGV_B == ref_rg_cm.
    gemmMat2(&CGV_C, &CGV_A, &CGV_B, -1.25f, &CGV_D, 0.5f);
    for (uint32_t i = 0; i < GN; i += 19u) {
      if (!finite_close(gv_c[i], (float)ref_rg_cm[i], 5e-3f))
        ++ca->errors;
    }
    gemmMat2(&TC, &TA, &TB, 1.25f, &TD, -0.75f);
    for (uint32_t i = 0; i < TM; ++i) {
      for (uint32_t j = 0; j < TN; ++j) {
        if (!finite_close(get_elem(&TC, i, j),
                          (float)ref_tiny[(size_t)i * TN + j], 1e-3f))
          ++ca->errors;
      }
    }

    // Concurrent P0-3: subtractMat2[InPlace] & mulElemMat2[InPlace] (>512K).
    subtractMat2(&EW_C, &CP_S, &EW_B);
    subtractMat2InPlace(&EW_C, &EW_B);
    for (uint32_t i = 0; i < CM; i += 37u) {
      for (uint32_t j = 0; j < CN; j += 53u) {
        float exp = (get_elem(&CP_S, i, j) - get_elem(&EW_B, i, j)) -
                    get_elem(&EW_B, i, j);
        if (!finite_close(get_elem(&EW_C, i, j), exp, 1e-5f))
          ++ca->errors;
      }
    }
    mulElemMat2(&EW_C, &CP_S, &EW_B);
    mulElemMat2InPlace(&EW_C, &EW_B);
    for (uint32_t i = 0; i < CM; i += 37u) {
      for (uint32_t j = 0; j < CN; j += 53u) {
        float exp = (get_elem(&CP_S, i, j) * get_elem(&EW_B, i, j)) *
                    get_elem(&EW_B, i, j);
        if (!finite_close(get_elem(&EW_C, i, j), exp, 1e-4f))
          ++ca->errors;
      }
    }

    // Concurrent P0-4: sumMat2 / meanMat2 / maxMat2 / reduceSum / reduceMax /
    // argmax (>512K).
    if (!float_reduce_eq(sumMat2(&CP_S), ref_cp_sum, 1e-5, 1e-4) ||
        !float_reduce_eq(meanMat2(&CP_S), ref_cp_mean, 1e-5, 1e-5) ||
        !float_bits_eq(maxMat2(&CP_S), ref_cp_max))
      ++ca->errors;
    reduceSumMat2(&RED_RSUM0, &CP_S, 0u);
    reduceMaxMat2(&RED_RMAX1, &CP_S, 1u);
    argmaxMat2(red_arg0, &CP_S, 0u);
    argmaxMat2(red_arg1, &CP_S, 1u);
    for (uint32_t j = 0; j < CN; j += 29u) {
      if (!float_reduce_eq(red_rsum0[j], ref_rsum0[j], 1e-5, 1e-4) ||
          red_arg0[j] != ref_arg0[j])
        ++ca->errors;
    }
    for (uint32_t i = 0; i < CM; i += 23u) {
      if (!float_bits_eq(red_rmax1[i], ref_rmax1[i]) ||
          red_arg1[i] != ref_arg1[i])
        ++ca->errors;
    }

    // Concurrent P1: broadcast addMat2, mapBlock2Mat2Parallel, gemmMat2 bias &
    // skinny N-parallel.
    addMat2(&EW_C, &CP_S, &BC_ROW);
    addMat2InPlace(&EW_C, &BC_COL);
    for (uint32_t i = 0; i < CM; i += 37u) {
      for (uint32_t j = 0; j < CN; j += 53u) {
        float exp = (get_elem(&CP_S, i, j) + bc_row[j]) + bc_col[i];
        if (!finite_close(get_elem(&EW_C, i, j), exp, 1e-5f))
          ++ca->errors;
      }
    }
    mapBlock2Mat2Parallel(&P_map, &P, &P_ROW, concurrent_block2_fn, NULL);
    for (uint32_t i = 0; i < PN; i += 19u) {
      for (uint32_t j = 0; j < PN; j += 23u) {
        float exp = p_row[j] > 0.0f ? get_elem(&P, i, j) : 0.0f;
        if (!float_bits_eq(get_elem(&P_map, i, j), exp))
          ++ca->errors;
      }
    }
    gemmMat2(&C, &A, &B, 1.25f, &D_BIAS, 0.75f);
    for (uint32_t i = 0; i < N; i += 11u) {
      for (uint32_t j = 0; j < N; j += 13u) {
        if (!finite_close(get_elem(&C, i, j),
                          (float)ref_bias[(size_t)i * N + j], 1e-3f))
          ++ca->errors;
      }
    }
    gemmMat2(&SK_C, &SK_A, &SK_B, 1.5f, &SK_D, -0.5f);
    for (uint32_t i = 0; i < SKM; ++i) {
      for (uint32_t j = 0; j < SKN; j += 17u) {
        if (!finite_close(get_elem(&SK_C, i, j),
                          (float)ref_sk[(size_t)i * SKN + j], 2e-3f))
          ++ca->errors;
      }
    }
  }
  free(a);
  free(b);
  free(c);
  free(d);
  free(p);
  free(p_map);
  free(cp_s);
  free(cp_d);
  free(cp_dt);
  free(sq);
  free(ov);
  free(ov_snap);
  free(gv_a);
  free(gv_b);
  free(gv_c);
  free(gv_d);
  free(ta);
  free(tb);
  free(tc);
  free(td);
  free(ew_b);
  free(ew_c);
  free(red_rsum0);
  free(red_rmax1);
  free(red_arg0);
  free(red_arg1);
  free(bc_row);
  free(bc_col);
  free(p_row);
  free(d_bias);
  free(sk_a);
  free(sk_b);
  free(sk_c);
  free(sk_d);
  free(ref);
  free(ref_bias);
  free(ref_sk);
  free(ref_rg_rm);
  free(ref_rg_cm);
  free(ref_tiny);
  free(ref_rsum0);
  free(ref_rmean0);
  free(ref_rmax0);
  free(ref_arg0);
  free(ref_rsum1);
  free(ref_rmean1);
  free(ref_rmax1);
  free(ref_arg1);
  TEST_THREAD_RETURN;
}

static void test_copy_sub_null_data_guards(void) {
  // Empty view with NULL data must not compute NULL + offset in printMat2.
  Mat2 empty_cols = {2, 0, 1, 1, NULL};
  printMat2(&empty_cols);

  // Empty sub-view on NULL data must preserve NULL without pointer addition.
  Mat2 empty_sub = subMat2(&empty_cols, 1, 0, 1, 0);
  if (empty_sub.rows != 1u || empty_sub.cols != 0u || empty_sub.data != NULL) {
    fprintf(stderr, "FAIL [subMat2_empty_null]: unexpected view\n");
    ++g_failures;
  }

#ifdef NDEBUG
  // Release defensive guards must reject non-empty data == NULL without UB.
  Mat2 bad = {2, 1, 1, 1, NULL};
  Mat2 sub1 = subMat2(&bad, 1, 0, 1, 1);
  if (sub1.rows != 0u || sub1.cols != 0u || sub1.data != NULL) {
    fprintf(stderr, "FAIL [subMat2_null_data_off]: got (%u,%u,%p)\n", sub1.rows,
            sub1.cols, (void *)sub1.data);
    ++g_failures;
  }
  Mat2 sub0 = subMat2(&bad, 0, 0, 1, 1);
  if (sub0.rows != 0u || sub0.cols != 0u || sub0.data != NULL) {
    fprintf(stderr, "FAIL [subMat2_null_data_zero]: got (%u,%u,%p)\n",
            sub0.rows, sub0.cols, (void *)sub0.data);
    ++g_failures;
  }

  float valid_buf[2] = {11.5f, 22.5f};
  Mat2 valid = {2, 1, 1, 1, valid_buf};

  // src->data == NULL to valid dst (must leave dst untouched, no NULL+offset).
  copySubMat2(&valid, 0, 0, &bad, 1, 0, 1, 1);
  copySubMat2(&valid, 1, 0, &bad, 1, 0, 1, 1);
  if (!float_bits_eq(valid_buf[0], 11.5f) ||
      !float_bits_eq(valid_buf[1], 22.5f)) {
    fprintf(stderr, "FAIL [copySubMat2_null_src]: dst modified\n");
    ++g_failures;
  }

  // valid src to dst->data == NULL (must no-op without NULL+offset or write).
  copySubMat2(&bad, 1, 0, &valid, 0, 0, 1, 1);
  copySubMat2(&bad, 1, 0, &valid, 1, 0, 1, 1);
  if (!float_bits_eq(valid_buf[0], 11.5f) ||
      !float_bits_eq(valid_buf[1], 22.5f)) {
    fprintf(stderr, "FAIL [copySubMat2_null_dst]: src modified\n");
    ++g_failures;
  }
#endif
}

int main(void) {
  if (finite_close(NAN, 1.0, 1e-3) || finite_close(1.0, NAN, 1e-3) ||
      finite_close(INFINITY, 1.0, 1e-3) ||
      finite_close(INFINITY, INFINITY, 1e-3) || finite_close(1.0, 1.0, NAN) ||
      finite_close(1.0, 1.0, INFINITY) || finite_close(1.0, 1.5, 0.25) ||
      !finite_close(1.0, 1.25, 0.25)) {
    fprintf(stderr, "FAIL [finite_close]: non-finite or boundary check\n");
    return 1;
  }

  Rng rng;
  rng_seed(&rng, 42);

  uint32_t shapes[][3] = {
      {0, 0, 0},    {0, 10, 5},   {10, 0, 5},      {5, 7, 0},       {1, 1, 1},
      {1, 13, 1},   {13, 1, 17},  {7, 11, 5},      {8, 12, 4},      {9, 13, 7},
      {15, 25, 17}, {33, 49, 65}, {129, 257, 259}, {391, 403, 275},
  };
  for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); ++s) {
    uint32_t M = shapes[s][0], N = shapes[s][1], K = shapes[s][2];
    verify_gemm_case("mul_NN", M, N, K, 0, 0, 0, 0, 0, 1.0f, 0.0f, &rng);
    verify_gemm_case("mul_NT", M, N, K, 0, 1, 0, 0, 0, 1.0f, 0.0f, &rng);
    verify_gemm_case("mul_TN", M, N, K, 1, 0, 0, 0, 0, 1.0f, 0.0f, &rng);
    verify_gemm_case("mul_TT", M, N, K, 1, 1, 0, 0, 0, 1.0f, 0.0f, &rng);
  }

  verify_gemm_case("transC_NT", 67, 83, 261, 0, 1, 1, 0, 0, 1.0f, 0.0f, &rng);
  verify_gemm_case("gemm_fused_D", 73, 97, 270, 0, 0, 0, 0, 1, 1.25f, -0.75f,
                   &rng);
  verify_gemm_case("gemm_fused_DT", 73, 97, 270, 1, 1, 0, 1, 1, -2.0f, 0.5f,
                   &rng);
  verify_gemm_case("gemm_inplace_DC", 73, 97, 270, 0, 1, 0, 0, 2, 0.5f, 1.5f,
                   &rng);
  verify_gemm_case("gemm_inplace_DC_transC", 45, 53, 260, 1, 0, 1, 1, 2, 1.5f,
                   0.25f, &rng);
  verify_gemm_case("gemm_alpha0_D", 50, 60, 40, 0, 0, 0, 1, 1, 0.0f, 2.0f,
                   &rng);
  verify_gemm_case("gemm_alpha0_DC", 50, 60, 40, 0, 0, 0, 0, 2, 0.0f, 2.0f,
                   &rng);
  verify_gemm_case("gemm_alpha0_beta0", 50, 60, 40, 0, 0, 1, 0, 0, 0.0f, 0.0f,
                   &rng);
  verify_gemm_case("gemm_beta0_nanC", 37, 43, 29, 0, 0, 0, 0, 0, 1.0f, 0.0f,
                   &rng);

  mat2SetNumThreads(1);
  verify_gemm_case("threads_1", 131, 145, 263, 0, 1, 0, 0, 1, 1.0f, 1.0f, &rng);
  mat2SetNumThreads(4);
  verify_gemm_case("threads_4", 265, 277, 263, 1, 1, 1, 0, 1, 1.5f, -0.5f,
                   &rng);
  mat2SetNumThreads(0);
  verify_gemm_case("threads_auto", 397, 401, 271, 0, 0, 0, 0, 2, 1.0f, 1.0f,
                   &rng);

  test_elementwise(&rng);
  test_sub_mul_elem2(&rng);
  test_init_fill2(&rng);
  test_copy_sub2(&rng);
  test_copy_sub_null_data_guards();
  test_map2(&rng);
  test_submat2_composition(&rng);
  test_gemm_tight_boundaries(&rng);
  test_gemm_precision(&rng);
  test_gemm2_same_view_degenerate();
  test_tiny_and_gemv2(&rng);
  test_large_nt_streaming2();
  test_ew2_wide_and_tall_flat();
  test_reduce2(&rng);
  test_ew2_broadcast(&rng);
  test_map_block2(&rng);
  test_gemm2_bias_and_skinny(&rng);

  // Arbitrary double-non-1 strides (both inline and multi-threaded paths).
  {
    const float SENTINEL = 12345.625f;
    // 1) Multi-threaded arbitrary-stride GEMM: 96*112*96 = 1.03M > 512K.
    const uint32_t M = 96, N = 112, K = 96;
    const uint32_t rs = 3, cs = M * rs + 5;
    size_t cap_a = (size_t)M * rs + (size_t)K * (M * rs + 2) + 8;
    size_t cap_b = (size_t)K * 2 + (size_t)N * (K * 2 + 3) + 8;
    size_t cap_c = (size_t)M * rs + (size_t)N * cs + 8;
    float *ab = (float *)calloc(cap_a, sizeof(float));
    float *bb = (float *)calloc(cap_b, sizeof(float));
    float *cb = (float *)malloc(cap_c * sizeof(float));
    float *db = (float *)calloc(cap_c, sizeof(float));
    float *ref = (float *)calloc((size_t)M * N, sizeof(float));
    unsigned char *in_view = (unsigned char *)calloc(cap_c, 1);
    for (size_t idx = 0; idx < cap_c; ++idx)
      cb[idx] = SENTINEL;
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t j = 0; j < N; ++j)
        in_view[(size_t)i * rs + (size_t)j * cs] = 1;

    Mat2 A = {M, K, rs, M * rs + 2, ab};
    Mat2 B = {K, N, 2, K * 2 + 3, bb};
    Mat2 C = {M, N, rs, cs, cb};
    Mat2 D = {M, N, rs, cs, db};
    fill_rand(&A, &rng);
    fill_rand(&B, &rng);
    fill_rand(&D, &rng);
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        double acc = 0.0;
        for (uint32_t k = 0; k < K; ++k)
          acc += (double)get_elem(&A, i, k) * (double)get_elem(&B, k, j);
        ref[(size_t)i * N + j] = (float)(1.25 * acc - 0.5 * get_elem(&D, i, j));
      }
    }
    gemmMat2(&C, &A, &B, 1.25f, &D, -0.5f);
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t j = 0; j < N; ++j)
        if (!finite_close(get_elem(&C, i, j), ref[(size_t)i * N + j], 1e-4f))
          check_fail("arbitrary_stride_gemm2_mt", get_elem(&C, i, j),
                     ref[(size_t)i * N + j], i, j);
    for (size_t idx = 0; idx < cap_c; ++idx)
      if (!in_view[idx] && cb[idx] != SENTINEL)
        check_fail("arbitrary_stride_gemm2_sentinel", cb[idx], SENTINEL,
                   (uint32_t)idx, 0);

    addMat2(&C, &D, &D);
    addMat2InPlace(&C, &D);
    axpyMat2(&C, -0.5f, &D);
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t j = 0; j < N; ++j)
        if (!finite_close(get_elem(&C, i, j), 2.5f * get_elem(&D, i, j), 1e-5f))
          check_fail("arbitrary_stride_ew2", get_elem(&C, i, j),
                     2.5f * get_elem(&D, i, j), i, j);
    for (size_t idx = 0; idx < cap_c; ++idx)
      if (!in_view[idx] && cb[idx] != SENTINEL)
        check_fail("arbitrary_stride_ew2_sentinel", cb[idx], SENTINEL,
                   (uint32_t)idx, 0);

    free(in_view);
    free(ab);
    free(bb);
    free(cb);
    free(db);
    free(ref);

    // 2) Multi-threaded arbitrary-stride EW: 768*768 = 589K > 512K.
    const uint32_t EM = 768, EN = 768;
    const uint32_t ers = 2, ecs = EM * ers + 3;
    size_t ecap = (size_t)EM * ers + (size_t)EN * ecs + 8;
    float *ec = (float *)malloc(ecap * sizeof(float));
    float *ed = (float *)calloc(ecap, sizeof(float));
    unsigned char *ein = (unsigned char *)calloc(ecap, 1);
    for (size_t idx = 0; idx < ecap; ++idx)
      ec[idx] = SENTINEL;
    for (uint32_t i = 0; i < EM; ++i)
      for (uint32_t j = 0; j < EN; ++j)
        ein[(size_t)i * ers + (size_t)j * ecs] = 1;
    Mat2 EC = {EM, EN, ers, ecs, ec};
    Mat2 ED = {EM, EN, ers, ecs, ed};
    fill_rand(&ED, &rng);
    addMat2(&EC, &ED, &ED);
    axpyMat2(&EC, 0.5f, &ED);
    for (uint32_t i = 0; i < EM; ++i)
      for (uint32_t j = 0; j < EN; ++j)
        if (!finite_close(get_elem(&EC, i, j), 2.5f * get_elem(&ED, i, j),
                          1e-5f))
          check_fail("arbitrary_stride_ew2_mt", get_elem(&EC, i, j),
                     2.5f * get_elem(&ED, i, j), i, j);
    subtractMat2(&EC, &ED, &ED);
    subtractMat2InPlace(&EC, &ED);
    for (uint32_t i = 0; i < EM; ++i)
      for (uint32_t j = 0; j < EN; ++j)
        if (!finite_close(get_elem(&EC, i, j), (-get_elem(&ED, i, j)), 1e-5f))
          check_fail("arbitrary_stride_sub2_mt", get_elem(&EC, i, j),
                     -get_elem(&ED, i, j), i, j);
    mulElemMat2(&EC, &ED, &ED);
    mulElemMat2InPlace(&EC, &ED);
    for (uint32_t i = 0; i < EM; ++i)
      for (uint32_t j = 0; j < EN; ++j) {
        float d = get_elem(&ED, i, j);
        if (!finite_close(get_elem(&EC, i, j), (d * d) * d, 1e-5f))
          check_fail("arbitrary_stride_mul2_mt", get_elem(&EC, i, j),
                     (d * d) * d, i, j);
      }
    for (size_t idx = 0; idx < ecap; ++idx)
      if (!ein[idx] && ec[idx] != SENTINEL)
        check_fail("arbitrary_stride_ew2_mt_sentinel", ec[idx], SENTINEL,
                   (uint32_t)idx, 0);
    free(ein);
    free(ec);
    free(ed);
  }

  // MAT2_NUM_THREADS env var + repeated thread-pool teardown/rebuild.
  test_env_num_threads_parsing(&rng);
  {
    const char *prev_env = getenv("MAT2_NUM_THREADS");
    char *saved_env = NULL;
    if (prev_env) {
      size_t len = strlen(prev_env) + 1;
      saved_env = (char *)malloc(len);
      if (saved_env)
        memcpy(saved_env, prev_env, len);
    }

    test_set_env("MAT2_NUM_THREADS", "3");
    mat2SetNumThreads(0);
    if (mat2GetNumThreads() != 3u) {
      fprintf(stderr, "FAIL [env MAT2_NUM_THREADS=3]: got=%u exp=3\n",
              mat2GetNumThreads());
      ++g_failures;
    }
    verify_gemm_case("env_threads_3", 128, 128, 128, 0, 0, 0, 0, 0, 1.0f, 0.0f,
                     &rng);
    if (mat2GetNumThreads() != 3u) {
      fprintf(stderr, "FAIL [env MAT2_NUM_THREADS=3 post-init]: got=%u exp=3\n",
              mat2GetNumThreads());
      ++g_failures;
    }

    const uint32_t seq[] = {2u, 4u, 1u, 3u};
    for (size_t s = 0; s < sizeof(seq) / sizeof(seq[0]); ++s) {
      mat2SetNumThreads(seq[s]);
      if (mat2GetNumThreads() != seq[s]) {
        fprintf(stderr, "FAIL [pool_rebuild pre]: got=%u exp=%u\n",
                mat2GetNumThreads(), seq[s]);
        ++g_failures;
      }
      verify_gemm_case("pool_rebuild", 104, 112, 96, 0, 1, 0, 0, 1, 1.0f, 0.5f,
                       &rng);
      if (mat2GetNumThreads() != seq[s]) {
        fprintf(stderr, "FAIL [pool_rebuild post]: got=%u exp=%u\n",
                mat2GetNumThreads(), seq[s]);
        ++g_failures;
      }
    }

    test_set_env("MAT2_NUM_THREADS", saved_env);
    free(saved_env);
    mat2SetNumThreads(0);
  }

  test_thread_t tids[6];
  int created[6] = {0};
  ConcurrentArg args[6];
  for (int i = 0; i < 6; ++i) {
    args[i].tid = i;
    args[i].errors = 0;
    if (test_thread_create(&tids[i], concurrent_worker, &args[i]) == 0) {
      created[i] = 1;
    } else {
      fprintf(stderr, "FAIL [concurrent_worker]: thread %d create failed\n", i);
      ++g_failures;
    }
  }
  for (int i = 0; i < 6; ++i) {
    if (created[i])
      test_thread_join(tids[i]);
    g_failures += args[i].errors;
  }

  if (g_failures == 0) {
    printf("ALL TESTS PASSED (default threads=%u)\n", mat2GetNumThreads());
    return 0;
  }
  fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
  return 1;
}
