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
}

typedef struct {
  int tid;
  int errors;
} ConcurrentArg;

static TEST_THREAD_RET concurrent_worker(void *arg) {
  ConcurrentArg *ca = (ConcurrentArg *)arg;
  const uint32_t N = 140;
  const uint32_t PN = 260; // 260 * 260 = 67600 > 64K init parallel threshold
  float *a = (float *)malloc((size_t)N * N * sizeof(float));
  float *b = (float *)malloc((size_t)N * N * sizeof(float));
  float *c = (float *)malloc((size_t)N * N * sizeof(float));
  float *d = (float *)malloc((size_t)N * N * sizeof(float));
  float *p = (float *)malloc((size_t)PN * PN * sizeof(float));
  Mat2 A = {N, N, N, 1, a};
  Mat2 B = {N, N, N, 1, b};
  Mat2 C = {N, N, N, 1, c};
  Mat2 D = {N, N, N, 1, d};
  Mat2 P = {PN, PN, PN, 1, p};

  uint64_t base = 0x12345678ULL + (uint64_t)ca->tid * 997ULL;
  HashInitCtx ctx_a = {base + 1u, -1.0f, 1.0f};
  HashInitCtx ctx_b = {base + 2u, -1.0f, 1.0f};
  HashInitCtx ctx_d = {base + 3u, -1.0f, 1.0f};
  initMat2Parallel(&A, hash_coord_init, &ctx_a);
  initMat2Parallel(&B, hash_coord_init, &ctx_b);
  initMat2Parallel(&D, hash_coord_init, &ctx_d);

  double *ref = (double *)malloc((size_t)N * N * sizeof(double));
  ref_gemm(ref, &A, &B, 1.5f, &D, -0.5f, N, N, N);

  for (int iter = 0; iter < 15; ++iter) {
    HashInitCtx ctx_p = {base + 100u + (uint64_t)iter, -2.0f, 2.0f};
    initMat2Parallel(&P, hash_coord_init, &ctx_p);
    for (uint32_t i = 0; i < PN; i += 13) {
      for (uint32_t j = 0; j < PN; j += 17) {
        float got = get_elem(&P, i, j);
        float exp = hash_coord_init(i, j, &ctx_p);
        if (!float_bits_eq(got, exp))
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
  test_gemm_precision(&rng);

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
