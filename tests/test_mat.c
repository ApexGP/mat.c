#include "elementwise.h"
#include "mul.h"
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
      if (isnan(got) || fabsf(got - exp) > tol) {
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
        if (fabsf(get_elem(&C, i, j) - exp) > 1e-6f) {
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
        if (fabsf(get_elem(&A, i, j) - exp) > 1e-6f) {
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
        if (fabsf(get_elem(&A, i, j) - exp) > 1e-5f) {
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
          if (fabsf(get_elem(&CT, i, j) - exp) > 1e-6f) {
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
          fabs(mc.sum - exp_sum) > 1e-12) {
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
        fabs(mc.sum - exp_sum) > 1e-12) {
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
        if (isnan(got) || fabsf(got - exp) > tol_mul) {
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
        if (isnan(got) || fabsf(got - exp) > tol_gemm) {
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
        if (isnan(got) || fabsf(got - exp) > tol_gemm) {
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
        if (fabsf(got - exp) > 1e-6f) {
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
        if (fabsf(got - exp) > 1e-5f) {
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
        if (fabsf(got - exp) > 1e-5f) {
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
        if (isnan(got) || fabsf(got - exp) > tol_mul) {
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
        if (isnan(got) || fabsf(got - exp) > tol_mul) {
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
        if (isnan(got) || fabsf(got - exp) > tol_gemm) {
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
        if (fabsf(got - exp) > 1e-5f) {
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
        if (isnan(got) || isinf(got) || fabs((double)got - ref_v) > tol) {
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
    if (isnan(got) || isinf(got) || fabs((double)got - ref) > tol) {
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
    if (isnan(got) || isinf(got) || fabs((double)got - ref) > tol) {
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
      if (isnan(got) || isinf(got) || fabs((double)got - ref_v) > tol) {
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
//     4=scale(scalar*B)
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
  } else {
    float vb = pat_b[(off_b + (size_t)i * rs_b + j) % NT2_PAT_LEN];
    exp = scalar * vb;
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

static void verify_ew2_inplace_flat_case(const char *tag, uint32_t M,
                                         uint32_t N, uint32_t pad, size_t off_a,
                                         size_t off_b, float scale_beta,
                                         float *base_a, float *base_b,
                                         const float *pat_a, const float *pat_b,
                                         float *nan_buf, size_t guard) {
  const float SENTINEL = 12345.625f;
  const float AXPY_ALPHA = -1.5f;
  const uint32_t rs = N + pad;
  const size_t span = (size_t)M * rs;
  float *ap = base_a + off_a;
  float *bp = base_b + off_b;
  char step_tag[96];

  nt2_fill_repeat(ap, span, pat_a, NT2_PAT_LEN);
  nt2_fill_repeat(bp, span, pat_b, NT2_PAT_LEN);
  nt2_set_guards(ap, span, guard, SENTINEL);
  nt2_set_guards(bp, span, guard, SENTINEL);
  if (pad > 0u) {
    nt2_set_row_pad(ap, M, N, rs, SENTINEL);
    nt2_set_row_pad(bp, M, N, rs, SENTINEL);
  }

  Mat2 A = {M, N, rs, 1u, ap};
  Mat2 B = {M, N, rs, 1u, bp};
  Mat2 Ga = {M, 1u, 1u, 1u, nan_buf};
  Mat2 Gb = {1u, N, N, 1u, nan_buf};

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
  float *pat_a = (float *)malloc((size_t)NT2_PAT_LEN * sizeof(float));
  float *pat_b = (float *)malloc((size_t)NT2_PAT_LEN * sizeof(float));
  float *nan_buf = (float *)malloc((size_t)WIDE_N * sizeof(float));
  if (!raw_a || !raw_b || !pat_a || !pat_b || !nan_buf) {
    fprintf(stderr, "FAIL [test_ew2_wide_and_tall_flat]: allocation failed\n");
    ++g_failures;
    free(raw_a);
    free(raw_b);
    free(pat_a);
    free(pat_b);
    free(nan_buf);
    return;
  }

  // Exact dyadic patterns (odd/16 and non-zero halves) guarantee bit-exact
  // results across addInPlace, axpy(-1.5f), and scaleInPlace(1.75f / -2.25f)
  // regardless of FMA contraction.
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

  // 1) Wide-short matrices (8 x 131072 = 1M > MAT2_ELEMENTWISE_THREAD_MIN_WORK)
  //    in both compact and row-padded layouts.
  verify_ew2_inplace_flat_case("ew2_wide_compact_8x131072", WIDE_M, WIDE_N, 0u,
                               1u, 4u, 1.75f, base_a, base_b, pat_a, pat_b,
                               nan_buf, GUARD);
  verify_ew2_inplace_flat_case("ew2_wide_padded_8x131072", WIDE_M, WIDE_N,
                               WIDE_PAD, 1u, 4u, 1.75f, base_a, base_b, pat_a,
                               pat_b, nan_buf, GUARD);

  // 2) Compact tall-skinny matrices with odd short columns (> 512K -> MT)
  //    exercising 1D flattening and unaligned starts / odd scalar tails.
  verify_ew2_inplace_flat_case("ew2_tall_131072x5", 131072u, 5u, 0u, 1u, 1u,
                               -2.25f, base_a, base_b, pat_a, pat_b, nan_buf,
                               GUARD);
  verify_ew2_inplace_flat_case("ew2_tall_131072x7", 131072u, 7u, 0u, 4u, 1u,
                               -2.25f, base_a, base_b, pat_a, pat_b, nan_buf,
                               GUARD);
  verify_ew2_inplace_flat_case("ew2_tall_65537x9_odd", 65537u, 9u, 0u, 3u, 2u,
                               -2.25f, base_a, base_b, pat_a, pat_b, nan_buf,
                               GUARD);

  free(raw_a);
  free(raw_b);
  free(pat_a);
  free(pat_b);
  free(nan_buf);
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

  uint64_t base = 0x12345678ULL + (uint64_t)ca->tid * 997ULL;
  HashInitCtx ctx_a = {base + 1u, -1.0f, 1.0f};
  HashInitCtx ctx_b = {base + 2u, -1.0f, 1.0f};
  HashInitCtx ctx_d = {base + 3u, -1.0f, 1.0f};
  HashInitCtx ctx_cp = {base + 4u, -5.0f, 5.0f};
  HashInitCtx ctx_sq = {base + 5u, -5.0f, 5.0f};
  initMat2Parallel(&A, hash_coord_init, &ctx_a);
  initMat2Parallel(&B, hash_coord_init, &ctx_b);
  initMat2Parallel(&D, hash_coord_init, &ctx_d);
  initMat2Parallel(&CP_S, hash_coord_init, &ctx_cp);
  initMat2Parallel(&SQ, hash_coord_init, &ctx_sq);

  double *ref = (double *)malloc((size_t)N * N * sizeof(double));
  ref_gemm(ref, &A, &B, 1.5f, &D, -0.5f, N, N, N);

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
        if (fabsf(got - exp) > 1e-3f)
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
  free(ref);
  TEST_THREAD_RETURN;
}

int main(void) {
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
  test_init_fill2(&rng);
  test_copy_sub2(&rng);
  test_map2(&rng);
  test_submat2_composition(&rng);
  test_gemm_tight_boundaries(&rng);
  test_gemm_precision(&rng);
  test_gemm2_same_view_degenerate();
  test_large_nt_streaming2();
  test_ew2_wide_and_tall_flat();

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
        if (fabsf(get_elem(&C, i, j) - ref[(size_t)i * N + j]) > 1e-4f)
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
        if (fabsf(get_elem(&C, i, j) - 2.5f * get_elem(&D, i, j)) > 1e-5f)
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
        if (fabsf(get_elem(&EC, i, j) - 2.5f * get_elem(&ED, i, j)) > 1e-5f)
          check_fail("arbitrary_stride_ew2_mt", get_elem(&EC, i, j),
                     2.5f * get_elem(&ED, i, j), i, j);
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
