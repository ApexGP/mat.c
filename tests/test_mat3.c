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

static int g_failures = 0;

static void check_fail(const char *msg, float got, float exp, uint32_t b,
                       uint32_t i, uint32_t j) {
  fprintf(stderr, "FAIL [%s] at (%u,%u,%u): got=%.6f exp=%.6f diff=%.6e\n", msg,
          b, i, j, got, exp, fabsf(got - exp));
  ++g_failures;
}

static float get3(const Mat3 *m, uint32_t b, uint32_t i, uint32_t j) {
  return m->data[(size_t)b * m->batch_stride + (size_t)i * m->row_stride +
                 (size_t)j * m->col_stride];
}

static float init_rand3_cb(uint32_t b, uint32_t i, uint32_t j, void *ctx) {
  (void)b;
  (void)i;
  (void)j;
  return rng_f((Rng *)ctx) * 2.0f - 1.0f;
}

static float init_seq3_cb(uint32_t b, uint32_t i, uint32_t j, void *ctx) {
  (void)b;
  (void)i;
  (void)j;
  uint32_t *counter = (uint32_t *)ctx;
  return (float)(*counter)++;
}

static float init_coord_null_cb(uint32_t b, uint32_t i, uint32_t j, void *ctx) {
  (void)ctx;
  return (float)b * 100.0f + (float)i * 10.0f + (float)j * 0.25f;
}

typedef struct {
  uint64_t seed;
} HashInitCtx;

static float init_hash3_cb(uint32_t b, uint32_t i, uint32_t j, void *ctx) {
  const HashInitCtx *hc = (const HashInitCtx *)ctx;
  uint64_t x = (hc ? hc->seed : 0x9E3779B97F4A7C15ULL) ^
               ((uint64_t)b * 0xBF58476D1CE4E5B9ULL) ^
               ((uint64_t)i * 0x94D049BB133111EBULL) ^
               ((uint64_t)j * 0xD6E8FEB86659FD93ULL);
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  x = x ^ (x >> 31);
  return (float)(x >> 40) * (1.0f / 16777216.0f) * 2.0f - 1.0f;
}

static int float_bit_eq(float a, float b) {
  uint32_t ua, ub;
  memcpy(&ua, &a, sizeof(ua));
  memcpy(&ub, &b, sizeof(ub));
  return ua == ub;
}

static void fill_rand3(Mat3 *m, Rng *rng) {
  initMat3(m, init_rand3_cb, rng);
}

static void ref_gemm3(double *ref, const Mat3 *A, const Mat3 *B, float alpha,
                      const Mat3 *D, float beta, uint32_t batch, uint32_t M,
                      uint32_t N, uint32_t K) {
  for (uint32_t b = 0; b < batch; ++b) {
    uint32_t ba = A->batch == 1 ? 0 : b;
    uint32_t bb = B->batch == 1 ? 0 : b;
    uint32_t bd = (D && D->batch == 1) ? 0 : b;
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        double acc = 0.0;
        if (alpha != 0.0f) {
          for (uint32_t k = 0; k < K; ++k)
            acc += (double)get3(A, ba, i, k) * (double)get3(B, bb, k, j);
          acc *= (double)alpha;
        }
        if (D && beta != 0.0f)
          acc += (double)beta * (double)get3(D, bd, i, j);
        ref[((size_t)b * M + i) * N + j] = acc;
      }
    }
  }
}

static void test_views(void) {
  const uint32_t B = 3, M = 4, N = 5;
  float buf[3 * 4 * 5];
  Mat3 X = {B, M, N, M * N, N, 1, buf};
  uint32_t seq = 0;
  initMat3(&X, init_seq3_cb, &seq);

  // sliceMat3
  for (uint32_t b = 0; b < B; ++b) {
    Mat2 s = sliceMat3(&X, b);
    if (s.rows != M || s.cols != N || s.row_stride != N || s.col_stride != 1) {
      check_fail("sliceMat3_meta", (float)s.rows, (float)M, b, 0, 0);
      return;
    }
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        float got = s.data[(size_t)i * s.row_stride + (size_t)j * s.col_stride];
        float exp = get3(&X, b, i, j);
        if (got != exp)
          check_fail("sliceMat3_val", got, exp, b, i, j);
      }
    }
  }

  // transposeMat3
  Mat3 XT = transposeMat3(&X);
  for (uint32_t b = 0; b < B; ++b)
    for (uint32_t i = 0; i < N; ++i)
      for (uint32_t j = 0; j < M; ++j)
        if (get3(&XT, b, i, j) != get3(&X, b, j, i))
          check_fail("transposeMat3", get3(&XT, b, i, j), get3(&X, b, j, i), b,
                     i, j);

  // All 6 axis permutations
  const uint32_t perms[6][3] = {
      {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0},
  };
  for (int p = 0; p < 6; ++p) {
    uint32_t d0 = perms[p][0], d1 = perms[p][1], d2 = perms[p][2];
    Mat3 P = permuteMat3(&X, d0, d1, d2);
    for (uint32_t i0 = 0; i0 < P.batch; ++i0) {
      for (uint32_t i1 = 0; i1 < P.rows; ++i1) {
        for (uint32_t i2 = 0; i2 < P.cols; ++i2) {
          uint32_t src[3];
          src[d0] = i0;
          src[d1] = i1;
          src[d2] = i2;
          float got = get3(&P, i0, i1, i2);
          float exp = get3(&X, src[0], src[1], src[2]);
          if (got != exp)
            check_fail("permuteMat3", got, exp, i0, i1, i2);
        }
      }
    }
  }
}

static void verify_gemm3_case(const char *name, uint32_t batch, uint32_t M,
                              uint32_t N, uint32_t K, uint32_t ba, uint32_t bb,
                              uint32_t bd, int transA, int transB, int transC,
                              int transD, int d_mode, float alpha, float beta,
                              Rng *rng) {
  const uint32_t row_pad = 5;
  const uint32_t batch_pad = 13;

  uint32_t a_rows = transA ? K : M;
  uint32_t a_cols = transA ? M : K;
  uint32_t a_rs = a_cols + row_pad;
  uint32_t a_bs = a_rows * a_rs + batch_pad;
  float *a_buf = (float *)calloc((size_t)(ba + 1) * a_bs + 1, sizeof(float));

  uint32_t b_rows = transB ? N : K;
  uint32_t b_cols = transB ? K : N;
  uint32_t b_rs = b_cols + row_pad;
  uint32_t b_bs = b_rows * b_rs + batch_pad;
  float *b_buf = (float *)calloc((size_t)(bb + 1) * b_bs + 1, sizeof(float));

  uint32_t c_rows = transC ? N : M;
  uint32_t c_cols = transC ? M : N;
  uint32_t c_rs = c_cols + row_pad;
  uint32_t c_bs = c_rows * c_rs + batch_pad;
  size_t c_total = (size_t)(batch + 1) * c_bs + 1;
  float *c_buf = (float *)malloc(c_total * sizeof(float));
  const float SENTINEL = 54321.125f;
  for (size_t idx = 0; idx < c_total; ++idx)
    c_buf[idx] = SENTINEL;

  uint32_t d_rows = transD ? N : M;
  uint32_t d_cols = transD ? M : N;
  uint32_t d_rs = d_cols + row_pad;
  uint32_t d_bs = d_rows * d_rs + batch_pad;
  float *d_buf = (float *)calloc((size_t)(bd + 1) * d_bs + 1, sizeof(float));

  Mat3 A_base = {ba, a_rows, a_cols, a_bs, a_rs, 1, a_buf};
  Mat3 B_base = {bb, b_rows, b_cols, b_bs, b_rs, 1, b_buf};
  Mat3 C_base = {batch, c_rows, c_cols, c_bs, c_rs, 1, c_buf};
  Mat3 D_base = {bd, d_rows, d_cols, d_bs, d_rs, 1, d_buf};

  fill_rand3(&A_base, rng);
  fill_rand3(&B_base, rng);
  fill_rand3(&D_base, rng);

  Mat3 A = transA ? transposeMat3(&A_base) : A_base;
  Mat3 B = transB ? transposeMat3(&B_base) : B_base;
  Mat3 C = transC ? transposeMat3(&C_base) : C_base;
  Mat3 D = transD ? transposeMat3(&D_base) : D_base;

  if (d_mode == 2) {
    fill_rand3(&C, rng);
  } else if (beta == 0.0f) {
    fillMat3(&C, NAN);
  }

  if (alpha == 0.0f) {
    fillMat3(&A, NAN);
    fillMat3(&B, NAN);
  }

  const Mat3 *D_ptr = (d_mode == 0) ? NULL : (d_mode == 2 ? &C : &D);

  double *ref = (double *)calloc((size_t)batch * M * N + 1, sizeof(double));
  ref_gemm3(ref, &A, &B, alpha, D_ptr, beta, batch, M, N, K);

  if (alpha == 1.0f && d_mode == 0 && beta == 0.0f)
    mulMat3(&C, &A, &B);
  else
    gemmMat3(&C, &A, &B, alpha, D_ptr, beta);

  float tol = 1e-4f * (1.0f + sqrtf((float)K) * (fabsf(alpha) + 1.0f));
  int local_err = 0;
  for (uint32_t b = 0; b < batch && local_err < 3; ++b) {
    for (uint32_t i = 0; i < M && local_err < 3; ++i) {
      for (uint32_t j = 0; j < N && local_err < 3; ++j) {
        float got = get3(&C, b, i, j);
        float exp = (float)ref[((size_t)b * M + i) * N + j];
        if (isnan(got) || fabsf(got - exp) > tol) {
          check_fail(name, got, exp, b, i, j);
          ++local_err;
        }
      }
    }
  }

  // Verify row and batch padding sentinels remain untouched.
  for (uint32_t b = 0; b < batch; ++b) {
    for (uint32_t i = 0; i < c_rows; ++i) {
      for (uint32_t j = c_cols; j < c_rs; ++j) {
        if (c_buf[(size_t)b * c_bs + (size_t)i * c_rs + j] != SENTINEL) {
          check_fail("row_pad_corrupt",
                     c_buf[(size_t)b * c_bs + (size_t)i * c_rs + j], SENTINEL,
                     b, i, j);
          goto done;
        }
      }
    }
    for (uint32_t p = c_rows * c_rs; p < c_bs; ++p) {
      if (c_buf[(size_t)b * c_bs + p] != SENTINEL) {
        check_fail("batch_pad_corrupt", c_buf[(size_t)b * c_bs + p], SENTINEL,
                   b, p, 0);
        goto done;
      }
    }
  }

done:
  free(a_buf);
  free(b_buf);
  free(c_buf);
  free(d_buf);
  free(ref);
}

static void test_permuted_gemm3(Rng *rng) {
  // Test GEMM where row_stride != 1 AND col_stride != 1 (batch axis is
  // innermost after permuteMat3(2, 0, 1)).
  const uint32_t B = 7, M = 17, N = 19, K = 23;
  float *a_buf = (float *)malloc((size_t)M * K * B * sizeof(float));
  float *b_buf = (float *)malloc((size_t)K * N * B * sizeof(float));
  float *c_buf = (float *)calloc((size_t)M * N * B, sizeof(float));
  float *d_buf = (float *)malloc((size_t)M * N * B * sizeof(float));

  Mat3 A_raw = {M, K, B, K * B, B, 1, a_buf};
  Mat3 B_raw = {K, N, B, N * B, B, 1, b_buf};
  Mat3 C_raw = {M, N, B, N * B, B, 1, c_buf};
  Mat3 D_raw = {M, N, B, N * B, B, 1, d_buf};
  fill_rand3(&A_raw, rng);
  fill_rand3(&B_raw, rng);
  fill_rand3(&D_raw, rng);

  // Permute (2, 0, 1): [M, K, B] -> [B, M, K] with strides [1, K*B, B].
  Mat3 A = permuteMat3(&A_raw, 2, 0, 1);
  Mat3 Bv = permuteMat3(&B_raw, 2, 0, 1);
  Mat3 C = permuteMat3(&C_raw, 2, 0, 1);
  Mat3 D = permuteMat3(&D_raw, 2, 0, 1);

  double *ref = (double *)calloc((size_t)B * M * N, sizeof(double));
  ref_gemm3(ref, &A, &Bv, 1.25f, &D, -0.5f, B, M, N, K);
  gemmMat3(&C, &A, &Bv, 1.25f, &D, -0.5f);

  for (uint32_t b = 0; b < B; ++b) {
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        float got = get3(&C, b, i, j);
        float exp = (float)ref[((size_t)b * M + i) * N + j];
        if (fabsf(got - exp) > 1e-3f)
          check_fail("permuted_gemm3", got, exp, b, i, j);
      }
    }
  }

  free(a_buf);
  free(b_buf);
  free(c_buf);
  free(d_buf);
  free(ref);
}

static void test_elementwise3(Rng *rng) {
  uint32_t dims[][3] = {
      {0, 5, 5},  {3, 0, 5},    {3, 5, 0},      {1, 1, 1},
      {5, 7, 19}, {17, 13, 35}, {32, 129, 131},
  };
  for (size_t t = 0; t < sizeof(dims) / sizeof(dims[0]); ++t) {
    uint32_t B = dims[t][0], M = dims[t][1], N = dims[t][2];
    uint32_t rs = N + 3;
    uint32_t bs = M * rs + 7;
    size_t sz = (size_t)(B + 1) * bs + 1;

    float *a = (float *)calloc(sz, sizeof(float));
    float *b = (float *)calloc(sz, sizeof(float));
    float *b1 = (float *)calloc((size_t)bs + 1, sizeof(float));
    float *c = (float *)calloc(sz, sizeof(float));
    Mat3 A = {B, M, N, bs, rs, 1, a};
    Mat3 Bm = {B, M, N, bs, rs, 1, b};
    Mat3 B1 = {1, M, N, bs, rs, 1, b1};
    Mat3 C = {B, M, N, bs, rs, 1, c};
    fill_rand3(&A, rng);
    fill_rand3(&Bm, rng);
    fill_rand3(&B1, rng);

    // C = A + Bm
    addMat3(&C, &A, &Bm);
    for (uint32_t k = 0; k < B; ++k)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j)
          if (fabsf(get3(&C, k, i, j) -
                    (get3(&A, k, i, j) + get3(&Bm, k, i, j))) > 1e-6f) {
            check_fail("addMat3", get3(&C, k, i, j),
                       get3(&A, k, i, j) + get3(&Bm, k, i, j), k, i, j);
            goto next_case;
          }

    // Broadcast C = A + B1 (B1.batch == 1)
    addMat3(&C, &A, &B1);
    for (uint32_t k = 0; k < B; ++k)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j)
          if (fabsf(get3(&C, k, i, j) -
                    (get3(&A, k, i, j) + get3(&B1, 0, i, j))) > 1e-6f) {
            check_fail("addMat3_bcast", get3(&C, k, i, j),
                       get3(&A, k, i, j) + get3(&B1, 0, i, j), k, i, j);
            goto next_case;
          }

    // In-place A += B1 (broadcast)
    float *a_copy = (float *)malloc(sz * sizeof(float));
    memcpy(a_copy, a, sz * sizeof(float));
    addMat3InPlace(&A, &B1);
    for (uint32_t k = 0; k < B; ++k)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j) {
          float exp =
              a_copy[(size_t)k * bs + (size_t)i * rs + j] + get3(&B1, 0, i, j);
          if (fabsf(get3(&A, k, i, j) - exp) > 1e-6f) {
            check_fail("addMat3InPlace_bcast", get3(&A, k, i, j), exp, k, i, j);
            free(a_copy);
            goto next_case;
          }
        }

    // axpyMat3 with broadcast
    memcpy(a_copy, a, sz * sizeof(float));
    axpyMat3(&A, -1.25f, &B1);
    for (uint32_t k = 0; k < B; ++k)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j) {
          float exp = a_copy[(size_t)k * bs + (size_t)i * rs + j] -
                      1.25f * get3(&B1, 0, i, j);
          if (fabsf(get3(&A, k, i, j) - exp) > 1e-5f) {
            check_fail("axpyMat3_bcast", get3(&A, k, i, j), exp, k, i, j);
            free(a_copy);
            goto next_case;
          }
        }
    free(a_copy);

    // Transposed / permuted elementwise
    if (B > 0 && M > 0 && N > 0 && B * M * N <= 8192) {
      Mat3 AP = permuteMat3(&A, 2, 0, 1);
      Mat3 BP = permuteMat3(&Bm, 2, 0, 1);
      Mat3 CP = permuteMat3(&C, 2, 0, 1);
      addMat3(&CP, &AP, &BP);
      for (uint32_t k = 0; k < CP.batch; ++k)
        for (uint32_t i = 0; i < CP.rows; ++i)
          for (uint32_t j = 0; j < CP.cols; ++j)
            if (fabsf(get3(&CP, k, i, j) -
                      (get3(&AP, k, i, j) + get3(&BP, k, i, j))) > 1e-6f) {
              check_fail("addMat3_perm", get3(&CP, k, i, j),
                         get3(&AP, k, i, j) + get3(&BP, k, i, j), k, i, j);
              goto next_case;
            }
    }

  next_case:
    free(a);
    free(b);
    free(b1);
    free(c);
  }
}

static void fill_sentinel_buf(float *buf, size_t n, float sentinel) {
  for (size_t i = 0; i < n; ++i)
    buf[i] = sentinel;
}

static void verify_pad_sentinels3(const char *name, const float *buf,
                                  uint32_t B, uint32_t rows, uint32_t cols,
                                  uint32_t rs, uint32_t bs, float sentinel) {
  for (uint32_t b = 0; b < B; ++b) {
    for (uint32_t i = 0; i < rows; ++i) {
      for (uint32_t j = cols; j < rs; ++j) {
        float v = buf[(size_t)b * bs + (size_t)i * rs + j];
        if (v != sentinel) {
          check_fail(name, v, sentinel, b, i, j);
          return;
        }
      }
    }
    for (uint32_t p = rows * rs; p < bs; ++p) {
      float v = buf[(size_t)b * bs + p];
      if (v != sentinel) {
        check_fail(name, v, sentinel, b, p, 0);
        return;
      }
    }
  }
  if (buf[(size_t)B * bs] != sentinel)
    check_fail(name, buf[(size_t)B * bs], sentinel, B, 0, 0);
}

static void verify_init3_parallel_case(const char *name, uint32_t B, uint32_t M,
                                       uint32_t N, uint32_t row_pad,
                                       uint32_t batch_pad, int view_mode,
                                       void *ctx) {
  const float SENTINEL = 88888.375f;
  uint32_t base_B = B, base_M = M, base_N = N;
  if (view_mode == 1) {
    // transposeMat3: base is [B, N, M] -> view is [B, M, N]
    base_M = N;
    base_N = M;
  } else if (view_mode == 2) {
    // permuteMat3(2, 0, 1): base is [M, N, B] -> view is [B, M, N]
    base_B = M;
    base_M = N;
    base_N = B;
  }

  uint32_t rs = base_N + row_pad;
  uint32_t bs = base_M * rs + batch_pad;
  size_t total = (size_t)(base_B + 1) * bs + 1;
  float *seq_buf = (float *)malloc(total * sizeof(float));
  float *par_buf = (float *)malloc(total * sizeof(float));
  fill_sentinel_buf(seq_buf, total, SENTINEL);
  fill_sentinel_buf(par_buf, total, SENTINEL);

  Mat3 S_base = {base_B, base_M, base_N, bs, rs, 1, seq_buf};
  Mat3 P_base = {base_B, base_M, base_N, bs, rs, 1, par_buf};
  Mat3 S = S_base;
  Mat3 P = P_base;
  if (view_mode == 1) {
    S = transposeMat3(&S_base);
    P = transposeMat3(&P_base);
  } else if (view_mode == 2) {
    S = permuteMat3(&S_base, 2, 0, 1);
    P = permuteMat3(&P_base, 2, 0, 1);
  }

  initMat3(&S, init_hash3_cb, ctx);
  initMat3Parallel(&P, init_hash3_cb, ctx);

  int errs = 0;
  for (uint32_t b = 0; b < B && errs < 3; ++b) {
    for (uint32_t i = 0; i < M && errs < 3; ++i) {
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        float got = get3(&P, b, i, j);
        float exp = get3(&S, b, i, j);
        if (!float_bit_eq(got, exp)) {
          check_fail(name, got, exp, b, i, j);
          ++errs;
        }
      }
    }
  }

  if (row_pad > 0 || batch_pad > 0) {
    verify_pad_sentinels3(name, par_buf, base_B, base_M, base_N, rs, bs,
                          SENTINEL);
  } else if (par_buf[(size_t)base_B * bs] != SENTINEL) {
    check_fail(name, par_buf[(size_t)base_B * bs], SENTINEL, base_B, 0, 0);
  }

  free(seq_buf);
  free(par_buf);
}

static void test_init_fill3(Rng *rng) {
  const float SENTINEL = 77777.25f;

  // 1. Zero dimensions: fillMat3 safely no-ops; initMat3 & initMat3Parallel
  // invoke callback 0 times.
  const uint32_t zdims[3][3] = {{0, 5, 5}, {3, 0, 5}, {3, 5, 0}};
  for (size_t t = 0; t < 3; ++t) {
    float guard = 123.5f;
    Mat3 Z = {zdims[t][0], zdims[t][1], zdims[t][2], 25, 5, 1, &guard};
    fillMat3(&Z, 9.0f);
    if (guard != 123.5f)
      check_fail("fillMat3_zero", guard, 123.5f, zdims[t][0], zdims[t][1],
                 zdims[t][2]);

    uint32_t calls = 0;
    initMat3(&Z, init_seq3_cb, &calls);
    if (calls != 0 || guard != 123.5f)
      check_fail("initMat3_zero", (float)calls, 0.0f, zdims[t][0], zdims[t][1],
                 zdims[t][2]);

    calls = 0;
    initMat3Parallel(&Z, init_seq3_cb, &calls);
    if (calls != 0 || guard != 123.5f)
      check_fail("initMat3Parallel_zero", (float)calls, 0.0f, zdims[t][0],
                 zdims[t][1], zdims[t][2]);
  }

  // 2. fillMat3: contiguous, -0.0f, NAN
  {
    const uint32_t B = 4, M = 7, N = 35;
    size_t n = (size_t)B * M * N;
    float *buf = (float *)malloc(n * sizeof(float));
    Mat3 X = {B, M, N, M * N, N, 1, buf};

    fillMat3(&X, 3.25f);
    for (uint32_t b = 0; b < B; ++b)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j)
          if (get3(&X, b, i, j) != 3.25f)
            check_fail("fillMat3_contig", get3(&X, b, i, j), 3.25f, b, i, j);

    fillMat3(&X, -0.0f);
    for (uint32_t b = 0; b < B; ++b)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j) {
          float got = get3(&X, b, i, j);
          if (!(signbit(got) != 0 && got == 0.0f))
            check_fail("fillMat3_negzero_contig", got, -0.0f, b, i, j);
        }

    fillMat3(&X, NAN);
    for (uint32_t b = 0; b < B; ++b)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j)
          if (!isnan(get3(&X, b, i, j)))
            check_fail("fillMat3_nan_contig", get3(&X, b, i, j), NAN, b, i, j);

    free(buf);
  }

  // 3. fillMat3: padded & transposeMat3 with sentinel checks, -0.0f, NAN
  {
    const uint32_t B = 5, M = 11, N = 17, row_pad = 5, batch_pad = 13;
    uint32_t rs = N + row_pad;
    uint32_t bs = M * rs + batch_pad;
    size_t total = (size_t)(B + 1) * bs + 1;
    float *buf = (float *)malloc(total * sizeof(float));
    Mat3 P = {B, M, N, bs, rs, 1, buf};

    fill_sentinel_buf(buf, total, SENTINEL);
    fillMat3(&P, -4.5f);
    for (uint32_t b = 0; b < B; ++b)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j)
          if (get3(&P, b, i, j) != -4.5f)
            check_fail("fillMat3_padded", get3(&P, b, i, j), -4.5f, b, i, j);
    verify_pad_sentinels3("fillMat3_padded_pad", buf, B, M, N, rs, bs,
                          SENTINEL);

    fill_sentinel_buf(buf, total, SENTINEL);
    Mat3 PT = transposeMat3(&P);
    fillMat3(&PT, 6.75f);
    for (uint32_t b = 0; b < PT.batch; ++b)
      for (uint32_t i = 0; i < PT.rows; ++i)
        for (uint32_t j = 0; j < PT.cols; ++j)
          if (get3(&PT, b, i, j) != 6.75f)
            check_fail("fillMat3_trans", get3(&PT, b, i, j), 6.75f, b, i, j);
    verify_pad_sentinels3("fillMat3_trans_pad", buf, B, M, N, rs, bs, SENTINEL);

    fillMat3(&PT, -0.0f);
    for (uint32_t b = 0; b < PT.batch; ++b)
      for (uint32_t i = 0; i < PT.rows; ++i)
        for (uint32_t j = 0; j < PT.cols; ++j) {
          float got = get3(&PT, b, i, j);
          if (!(signbit(got) != 0 && got == 0.0f))
            check_fail("fillMat3_negzero_trans", got, -0.0f, b, i, j);
        }
    verify_pad_sentinels3("fillMat3_negzero_trans_pad", buf, B, M, N, rs, bs,
                          SENTINEL);

    fillMat3(&PT, NAN);
    for (uint32_t b = 0; b < PT.batch; ++b)
      for (uint32_t i = 0; i < PT.rows; ++i)
        for (uint32_t j = 0; j < PT.cols; ++j)
          if (!isnan(get3(&PT, b, i, j)))
            check_fail("fillMat3_nan_trans", get3(&PT, b, i, j), NAN, b, i, j);
    verify_pad_sentinels3("fillMat3_nan_trans_pad", buf, B, M, N, rs, bs,
                          SENTINEL);

    free(buf);
  }

  // 4. fillMat3: permuteMat3(2, 0, 1) (double non-1 strides) + sentinels
  {
    const uint32_t B = 5, M = 11, N = 13, row_pad = 3, batch_pad = 9;
    uint32_t rs = B + row_pad;
    uint32_t bs = N * rs + batch_pad;
    size_t total = (size_t)(M + 1) * bs + 1;
    float *buf = (float *)malloc(total * sizeof(float));
    Mat3 Raw = {M, N, B, bs, rs, 1, buf};
    Mat3 Perm = permuteMat3(&Raw, 2, 0, 1); // [B, M, N], strides [1, bs, rs]

    fill_sentinel_buf(buf, total, SENTINEL);
    fillMat3(&Perm, -8.125f);
    for (uint32_t b = 0; b < B; ++b)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j)
          if (get3(&Perm, b, i, j) != -8.125f)
            check_fail("fillMat3_perm", get3(&Perm, b, i, j), -8.125f, b, i, j);
    verify_pad_sentinels3("fillMat3_perm_pad", buf, M, N, B, rs, bs, SENTINEL);

    fillMat3(&Perm, -0.0f);
    for (uint32_t b = 0; b < B; ++b)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j) {
          float got = get3(&Perm, b, i, j);
          if (!(signbit(got) != 0 && got == 0.0f))
            check_fail("fillMat3_negzero_perm", got, -0.0f, b, i, j);
        }
    verify_pad_sentinels3("fillMat3_negzero_perm_pad", buf, M, N, B, rs, bs,
                          SENTINEL);

    fillMat3(&Perm, NAN);
    for (uint32_t b = 0; b < B; ++b)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j)
          if (!isnan(get3(&Perm, b, i, j)))
            check_fail("fillMat3_nan_perm", get3(&Perm, b, i, j), NAN, b, i, j);
    verify_pad_sentinels3("fillMat3_nan_perm_pad", buf, M, N, B, rs, bs,
                          SENTINEL);

    free(buf);
  }

  // 5. fillMat3: large multi-threaded ([16, 200, 200] > 512K) &
  // wide-short ([2, 4, 80000] > 512K)
  {
    const uint32_t B = 16, M = 200, N = 200, row_pad = 3, batch_pad = 5;
    uint32_t rs = N + row_pad;
    uint32_t bs = M * rs + batch_pad;
    size_t total = (size_t)(B + 1) * bs + 1;
    float *buf = (float *)malloc(total * sizeof(float));
    fill_sentinel_buf(buf, total, SENTINEL);
    Mat3 Big = {B, M, N, bs, rs, 1, buf};

    fillMat3(&Big, 2.625f);
    int errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < M && errs < 3; ++i)
        for (uint32_t j = 0; j < N && errs < 3; ++j)
          if (get3(&Big, b, i, j) != 2.625f) {
            check_fail("fillMat3_large", get3(&Big, b, i, j), 2.625f, b, i, j);
            ++errs;
          }
    verify_pad_sentinels3("fillMat3_large_pad", buf, B, M, N, rs, bs, SENTINEL);

    fillMat3(&Big, -0.0f);
    errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < M && errs < 3; ++i)
        for (uint32_t j = 0; j < N && errs < 3; ++j) {
          float got = get3(&Big, b, i, j);
          if (!(signbit(got) != 0 && got == 0.0f)) {
            check_fail("fillMat3_large_negzero", got, -0.0f, b, i, j);
            ++errs;
          }
        }
    free(buf);
  }
  {
    const uint32_t B = 2, M = 4, N = 80000, row_pad = 3, batch_pad = 5;
    uint32_t rs = N + row_pad;
    uint32_t bs = M * rs + batch_pad;
    size_t total = (size_t)(B + 1) * bs + 1;
    float *buf = (float *)malloc(total * sizeof(float));
    fill_sentinel_buf(buf, total, SENTINEL);
    Mat3 Wide = {B, M, N, bs, rs, 1, buf};

    fillMat3(&Wide, -1.375f);
    int errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < M && errs < 3; ++i)
        for (uint32_t j = 0; j < N && errs < 3; ++j)
          if (get3(&Wide, b, i, j) != -1.375f) {
            check_fail("fillMat3_wide_short", get3(&Wide, b, i, j), -1.375f, b,
                       i, j);
            ++errs;
          }
    verify_pad_sentinels3("fillMat3_wide_short_pad", buf, B, M, N, rs, bs,
                          SENTINEL);
    free(buf);
  }

  // 6. initMat3: deterministic (batch, row, col) order, ctx == NULL,
  // padded/transposed/permuted views with sentinel preservation
  {
    const uint32_t B = 4, M = 5, N = 7;
    float buf[4 * 5 * 7];
    Mat3 X = {B, M, N, M * N, N, 1, buf};
    uint32_t seq = 0;
    initMat3(&X, init_seq3_cb, &seq);
    if (seq != B * M * N)
      check_fail("initMat3_seq_count", (float)seq, (float)(B * M * N), B, M, N);
    for (uint32_t b = 0; b < B; ++b)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j) {
          float exp = (float)((b * M + i) * N + j);
          if (get3(&X, b, i, j) != exp)
            check_fail("initMat3_seq_order", get3(&X, b, i, j), exp, b, i, j);
        }

    initMat3(&X, init_coord_null_cb, NULL);
    for (uint32_t b = 0; b < B; ++b)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j) {
          float exp = (float)b * 100.0f + (float)i * 10.0f + (float)j * 0.25f;
          if (get3(&X, b, i, j) != exp)
            check_fail("initMat3_null_ctx", get3(&X, b, i, j), exp, b, i, j);
        }
  }
  {
    const uint32_t B = 4, M = 6, N = 9, row_pad = 5, batch_pad = 11;
    uint32_t rs = N + row_pad;
    uint32_t bs = M * rs + batch_pad;
    size_t total = (size_t)(B + 1) * bs + 1;
    float *buf = (float *)malloc(total * sizeof(float));
    Mat3 P = {B, M, N, bs, rs, 1, buf};

    fill_sentinel_buf(buf, total, SENTINEL);
    uint32_t seq = 0;
    initMat3(&P, init_seq3_cb, &seq);
    if (seq != B * M * N)
      check_fail("initMat3_padded_cnt", (float)seq, (float)(B * M * N), B, M,
                 N);
    for (uint32_t b = 0; b < B; ++b)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j) {
          float exp = (float)((b * M + i) * N + j);
          if (get3(&P, b, i, j) != exp)
            check_fail("initMat3_padded", get3(&P, b, i, j), exp, b, i, j);
        }
    verify_pad_sentinels3("initMat3_padded_pad", buf, B, M, N, rs, bs,
                          SENTINEL);

    fill_sentinel_buf(buf, total, SENTINEL);
    Mat3 PT = transposeMat3(&P); // [B, N, M]
    seq = 0;
    initMat3(&PT, init_seq3_cb, &seq);
    if (seq != B * N * M)
      check_fail("initMat3_trans_cnt", (float)seq, (float)(B * N * M), B, N, M);
    for (uint32_t b = 0; b < PT.batch; ++b)
      for (uint32_t i = 0; i < PT.rows; ++i)
        for (uint32_t j = 0; j < PT.cols; ++j) {
          float exp = (float)((b * PT.rows + i) * PT.cols + j);
          if (get3(&PT, b, i, j) != exp)
            check_fail("initMat3_trans", get3(&PT, b, i, j), exp, b, i, j);
        }
    verify_pad_sentinels3("initMat3_trans_pad", buf, B, M, N, rs, bs, SENTINEL);
    free(buf);
  }
  {
    const uint32_t B = 4, M = 6, N = 9, row_pad = 3, batch_pad = 7;
    uint32_t rs = B + row_pad;
    uint32_t bs = N * rs + batch_pad;
    size_t total = (size_t)(M + 1) * bs + 1;
    float *buf = (float *)malloc(total * sizeof(float));
    fill_sentinel_buf(buf, total, SENTINEL);
    Mat3 Raw = {M, N, B, bs, rs, 1, buf};
    Mat3 Perm = permuteMat3(&Raw, 2, 0, 1); // [B, M, N]
    uint32_t seq = 0;
    initMat3(&Perm, init_seq3_cb, &seq);
    if (seq != B * M * N)
      check_fail("initMat3_perm_cnt", (float)seq, (float)(B * M * N), B, M, N);
    for (uint32_t b = 0; b < B; ++b)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j) {
          float exp = (float)((b * M + i) * N + j);
          if (get3(&Perm, b, i, j) != exp)
            check_fail("initMat3_perm", get3(&Perm, b, i, j), exp, b, i, j);
        }
    verify_pad_sentinels3("initMat3_perm_pad", buf, M, N, B, rs, bs, SENTINEL);
    free(buf);
  }

  // 7. initMat3Parallel: bit-exact match with initMat3 across inline,
  // multi-threaded (>64K, >512K, wide-short), padded, transposed, and permuted
  // views with sentinel checks.
  HashInitCtx hc = {rng_u(rng)};
  verify_init3_parallel_case("initPar_small_inline", 3, 7, 11, 0, 0, 0, &hc);
  verify_init3_parallel_case("initPar_small_null_ctx", 3, 7, 11, 0, 0, 0, NULL);
  verify_init3_parallel_case("initPar_mt_64k", 8, 128, 128, 0, 0, 0, &hc);
  verify_init3_parallel_case("initPar_mt_512k", 16, 200, 200, 0, 0, 0, &hc);
  verify_init3_parallel_case("initPar_wide_short", 2, 4, 20000, 0, 0, 0, &hc);
  verify_init3_parallel_case("initPar_padded_mt", 8, 100, 100, 5, 11, 0, &hc);
  verify_init3_parallel_case("initPar_trans_mt", 8, 100, 100, 5, 11, 1, &hc);
  verify_init3_parallel_case("initPar_perm_mt", 8, 100, 100, 3, 7, 2, &hc);
}

typedef struct {
  Rng *rng;
  float lo;
  float hi;
} RangeRngCtx;

static float init_range_rng3_cb(uint32_t b, uint32_t i, uint32_t j, void *ctx) {
  (void)b;
  (void)i;
  (void)j;
  RangeRngCtx *rc = (RangeRngCtx *)ctx;
  return rc->lo + rng_f(rc->rng) * (rc->hi - rc->lo);
}

typedef struct {
  Rng *rng;
  int32_t lo;
  int32_t hi;
} IntRangeRngCtx;

static float init_int_range_rng3_cb(uint32_t b, uint32_t i, uint32_t j,
                                    void *ctx) {
  (void)b;
  (void)i;
  (void)j;
  IntRangeRngCtx *ic = (IntRangeRngCtx *)ctx;
  uint64_t span = (uint64_t)(ic->hi - ic->lo) + 1u;
  return (float)(ic->lo + (int32_t)(rng_u(ic->rng) % span));
}

typedef struct {
  uint64_t seed;
  float scale;
} ScaledHashInitCtx;

static float init_scaled_hash3_cb(uint32_t b, uint32_t i, uint32_t j,
                                  void *ctx) {
  const ScaledHashInitCtx *sc = (const ScaledHashInitCtx *)ctx;
  HashInitCtx hc = {sc->seed};
  return init_hash3_cb(b, i, j, &hc) * sc->scale;
}

typedef struct {
  Rng *rng;
  uint32_t K;
} CancelInitCtx;

static float init_cancel_a_cb(uint32_t b, uint32_t i, uint32_t k, void *ctx) {
  (void)i;
  CancelInitCtx *cc = (CancelInitCtx *)ctx;
  float big =
      (b < 2u) ? ((k & 1u) ? -1e4f : 1e4f) : (k < cc->K / 2u ? 1e4f : -1e4f);
  return big + (rng_f(cc->rng) * 2.0f - 1.0f);
}

static float init_cancel_b_cb(uint32_t b, uint32_t k, uint32_t j, void *ctx) {
  (void)b;
  (void)k;
  (void)j;
  Rng *rng = (Rng *)ctx;
  return 1e4f + (rng_f(rng) * 2.0f - 1.0f);
}

static void ref_elem_bound3(const Mat3 *A, const Mat3 *B, float alpha,
                            const Mat3 *D, float beta, uint32_t b, uint32_t i,
                            uint32_t j, uint32_t K, double *out_ref,
                            double *out_abs_bound) {
  uint32_t ba = A->batch == 1 ? 0 : b;
  uint32_t bb = B->batch == 1 ? 0 : b;
  uint32_t bd = (D && D->batch == 1) ? 0 : b;
  double ref = 0.0;
  double abs_bound = 0.0;
  if (alpha != 0.0f) {
    for (uint32_t k = 0; k < K; ++k) {
      double av = (double)get3(A, ba, i, k);
      double bv = (double)get3(B, bb, k, j);
      ref += av * bv;
      abs_bound += fabs(av) * fabs(bv);
    }
    ref *= (double)alpha;
    abs_bound *= fabs((double)alpha);
  }
  if (D && beta != 0.0f) {
    double dv = (double)get3(D, bd, i, j);
    ref += (double)beta * dv;
    abs_bound += fabs((double)beta) * fabs(dv);
  }
  *out_ref = ref;
  *out_abs_bound = abs_bound;
}

static int check_gemm3_elem_higham(const char *name, const Mat3 *C,
                                   const Mat3 *A, const Mat3 *B, float alpha,
                                   const Mat3 *D, float beta, uint32_t b,
                                   uint32_t i, uint32_t j, uint32_t K) {
  double ref = 0.0, abs_bound = 0.0;
  ref_elem_bound3(A, B, alpha, D, beta, b, i, j, K, &ref, &abs_bound);
  double tol = (double)(K + 4u) * (double)FLT_EPSILON * abs_bound +
               4.0 * (double)FLT_MIN;
  float got = get3(C, b, i, j);
  if (isnan(got) || isinf(got) || fabs((double)got - ref) > tol) {
    fprintf(stderr,
            "FAIL [%s] at (%u,%u,%u): got=%.9g ref=%.9g diff=%.6e tol=%.6e\n",
            name, b, i, j, (double)got, ref, fabs((double)got - ref), tol);
    ++g_failures;
    return 1;
  }
  return 0;
}

static void verify_gemm3_all_higham(const char *name, const Mat3 *C,
                                    const Mat3 *A, const Mat3 *B, float alpha,
                                    const Mat3 *D, float beta, uint32_t batch,
                                    uint32_t M, uint32_t N, uint32_t K) {
  int errs = 0;
  for (uint32_t b = 0; b < batch && errs < 3; ++b)
    for (uint32_t i = 0; i < M && errs < 3; ++i)
      for (uint32_t j = 0; j < N && errs < 3; ++j)
        errs +=
            check_gemm3_elem_higham(name, C, A, B, alpha, D, beta, b, i, j, K);
}

static void test_gemm3_precision(Rng *rng) {
  // 1. Mode 1 (B->batch == 1, K > MATMUL_KC = 384 -> pc > 0):
  // batch=6, M=19, N=29, K=420, [-1e3, 1e3] + broadcast D
  {
    const uint32_t B = 6, M = 19, N = 29, K = 420;
    float *a = (float *)malloc((size_t)B * M * K * sizeof(float));
    float *b = (float *)malloc((size_t)K * N * sizeof(float));
    float *c = (float *)malloc((size_t)B * M * N * sizeof(float));
    float *d = (float *)malloc((size_t)M * N * sizeof(float));
    Mat3 A = {B, M, K, M * K, K, 1, a};
    Mat3 Bm = {1, K, N, K * N, N, 1, b};
    Mat3 C = {B, M, N, M * N, N, 1, c};
    Mat3 D = {1, M, N, M * N, N, 1, d};

    RangeRngCtx rc = {rng, -1e3f, 1e3f};
    initMat3(&A, init_range_rng3_cb, &rc);
    initMat3(&Bm, init_range_rng3_cb, &rc);
    initMat3(&D, init_range_rng3_cb, &rc);
    fillMat3(&C, NAN);

    gemmMat3(&C, &A, &Bm, 1.25f, &D, -0.75f);
    verify_gemm3_all_higham("prec_mode1_k420", &C, &A, &Bm, 1.25f, &D, -0.75f,
                            B, M, N, K);

    free(a);
    free(b);
    free(c);
    free(d);
  }

  // 2. Mode 2 (Batch-parallel, K > MAT3_BATCH_KC = 256 AND N > MAT3_BATCH_NC =
  // 384 -> both pc > 0 and jc > 0): batch=12, M=17, N=400, K=280, [-1e4, 1e4]
  // + D != NULL
  {
    const uint32_t B = 12, M = 17, N = 400, K = 280;
    float *a = (float *)malloc((size_t)B * M * K * sizeof(float));
    float *b = (float *)malloc((size_t)B * K * N * sizeof(float));
    float *c = (float *)malloc((size_t)B * M * N * sizeof(float));
    float *d = (float *)malloc((size_t)B * M * N * sizeof(float));
    Mat3 A = {B, M, K, M * K, K, 1, a};
    Mat3 Bm = {B, K, N, K * N, N, 1, b};
    Mat3 C = {B, M, N, M * N, N, 1, c};
    Mat3 D = {B, M, N, M * N, N, 1, d};

    RangeRngCtx rc = {rng, -1e4f, 1e4f};
    initMat3(&A, init_range_rng3_cb, &rc);
    initMat3(&Bm, init_range_rng3_cb, &rc);
    initMat3(&D, init_range_rng3_cb, &rc);
    fillMat3(&C, NAN);

    gemmMat3(&C, &A, &Bm, 1.25f, &D, -0.5f);
    verify_gemm3_all_higham("prec_mode2_k280_n400", &C, &A, &Bm, 1.25f, &D,
                            -0.5f, B, M, N, K);

    free(a);
    free(b);
    free(c);
    free(d);
  }

  // 3. Mode 3 (slice_saturates >= 2^27 specifically):
  // threads=2, batch=3 (>= threads so few_large_batches is false),
  // M=N=K=512 (512^3 == 2^27, K=512 > 384 -> pc > 0), [-1e3, 1e3] + fused D.
  {
    const uint32_t B = 3, M = 512, N = 512, K = 512;
    size_t sz = (size_t)B * M * N;
    float *a = (float *)malloc(sz * sizeof(float));
    float *b = (float *)malloc(sz * sizeof(float));
    float *c = (float *)malloc(sz * sizeof(float));
    float *d = (float *)malloc(sz * sizeof(float));
    Mat3 A = {B, M, K, M * K, K, 1, a};
    Mat3 Bm = {B, K, N, K * N, N, 1, b};
    Mat3 C = {B, M, N, M * N, N, 1, c};
    Mat3 D = {B, M, N, M * N, N, 1, d};

    ScaledHashInitCtx sa = {rng_u(rng), 1e3f};
    ScaledHashInitCtx sb = {rng_u(rng), 1e3f};
    ScaledHashInitCtx sd = {rng_u(rng), 1e3f};
    initMat3Parallel(&A, init_scaled_hash3_cb, &sa);
    initMat3Parallel(&Bm, init_scaled_hash3_cb, &sb);
    initMat3Parallel(&D, init_scaled_hash3_cb, &sd);
    fillMat3(&C, NAN);

    mat2SetNumThreads(2);
    gemmMat3(&C, &A, &Bm, 1.25f, &D, -0.75f);
    mat2SetNumThreads(0);

    const uint32_t sample_rows[] = {0,   1,   3,   4,   5,   6,   7,
                                    8,   9,   15,  16,  127, 128, 255,
                                    256, 383, 384, 503, 504, 510, 511};
    const uint32_t sample_cols[] = {0,   1,   7,   8,   11,  12,  15,
                                    16,  23,  24,  127, 128, 255, 256,
                                    383, 384, 499, 500, 504, 510, 511};
    const size_t n_sr = sizeof(sample_rows) / sizeof(sample_rows[0]);
    const size_t n_sc = sizeof(sample_cols) / sizeof(sample_cols[0]);
    int errs = 0;
    for (uint32_t bi = 0; bi < B && errs < 3; ++bi) {
      for (size_t ri = 0; ri < n_sr && errs < 3; ++ri)
        for (size_t ci = 0; ci < n_sc && errs < 3; ++ci)
          errs += check_gemm3_elem_higham("prec_mode3_512", &C, &A, &Bm, 1.25f,
                                          &D, -0.75f, bi, sample_rows[ri],
                                          sample_cols[ci], K);
      for (int s = 0; s < 32 && errs < 3; ++s) {
        uint32_t ri = 1u + (uint32_t)(rng_u(rng) % (M - 2u));
        uint32_t ci = 1u + (uint32_t)(rng_u(rng) % (N - 2u));
        errs += check_gemm3_elem_higham("prec_mode3_512_rand", &C, &A, &Bm,
                                        1.25f, &D, -0.75f, bi, ri, ci, K);
      }
    }

    free(a);
    free(b);
    free(c);
    free(d);
  }

  // 4. Large positive-only [500, 1500] (batch=4, M=17, N=19, K=400, pc > 0):
  // linear O(K) accumulation growth across pc > 0.
  {
    const uint32_t B = 4, M = 17, N = 19, K = 400;
    float *a = (float *)malloc((size_t)B * M * K * sizeof(float));
    float *b = (float *)malloc((size_t)B * K * N * sizeof(float));
    float *c = (float *)malloc((size_t)B * M * N * sizeof(float));
    float *d = (float *)malloc((size_t)B * M * N * sizeof(float));
    Mat3 A = {B, M, K, M * K, K, 1, a};
    Mat3 Bm = {B, K, N, K * N, N, 1, b};
    Mat3 C = {B, M, N, M * N, N, 1, c};
    Mat3 D = {B, M, N, M * N, N, 1, d};

    RangeRngCtx rc = {rng, 500.0f, 1500.0f};
    initMat3(&A, init_range_rng3_cb, &rc);
    initMat3(&Bm, init_range_rng3_cb, &rc);
    initMat3(&D, init_range_rng3_cb, &rc);
    fillMat3(&C, NAN);

    gemmMat3(&C, &A, &Bm, 1.25f, &D, 0.75f);
    verify_gemm3_all_higham("prec_pos_growth", &C, &A, &Bm, 1.25f, &D, 0.75f, B,
                            M, N, K);

    free(a);
    free(b);
    free(c);
    free(d);
  }

  // 5. Catastrophic cancellation (batch=4, M=17, N=19, K=400, pc > 0):
  // alternating +/-1e4 (and cross-block +/-1e4) + O(1) perturbation.
  {
    const uint32_t B = 4, M = 17, N = 19, K = 400;
    float *a = (float *)malloc((size_t)B * M * K * sizeof(float));
    float *b = (float *)malloc((size_t)B * K * N * sizeof(float));
    float *c = (float *)malloc((size_t)B * M * N * sizeof(float));
    float *d = (float *)malloc((size_t)B * M * N * sizeof(float));
    Mat3 A = {B, M, K, M * K, K, 1, a};
    Mat3 Bm = {B, K, N, K * N, N, 1, b};
    Mat3 C = {B, M, N, M * N, N, 1, c};
    Mat3 D = {B, M, N, M * N, N, 1, d};

    CancelInitCtx cc = {rng, K};
    RangeRngCtx dc = {rng, -1e3f, 1e3f};
    initMat3(&A, init_cancel_a_cb, &cc);
    initMat3(&Bm, init_cancel_b_cb, rng);
    initMat3(&D, init_range_rng3_cb, &dc);
    fillMat3(&C, NAN);

    gemmMat3(&C, &A, &Bm, 1.0f, &D, -0.5f);
    verify_gemm3_all_higham("prec_cancel", &C, &A, &Bm, 1.0f, &D, -0.5f, B, M,
                            N, K);

    free(a);
    free(b);
    free(c);
    free(d);
  }

  // 6. Exact large integers (batch=4, M=17, N=19, K=400, pc > 0):
  // A in [-20, 20], B in [50, 150], D in [-1000, 1000], alpha=2, beta=-3
  // (max intermediate <= 2.403e6 < 2^24) -> bit-exact got == (float)ref.
  {
    const uint32_t B = 4, M = 17, N = 19, K = 400;
    float *a = (float *)malloc((size_t)B * M * K * sizeof(float));
    float *b = (float *)malloc((size_t)B * K * N * sizeof(float));
    float *c = (float *)malloc((size_t)B * M * N * sizeof(float));
    float *d = (float *)malloc((size_t)B * M * N * sizeof(float));
    Mat3 A = {B, M, K, M * K, K, 1, a};
    Mat3 Bm = {B, K, N, K * N, N, 1, b};
    Mat3 C = {B, M, N, M * N, N, 1, c};
    Mat3 D = {B, M, N, M * N, N, 1, d};

    IntRangeRngCtx ia = {rng, -20, 20};
    IntRangeRngCtx ib = {rng, 50, 150};
    IntRangeRngCtx id = {rng, -1000, 1000};
    initMat3(&A, init_int_range_rng3_cb, &ia);
    initMat3(&Bm, init_int_range_rng3_cb, &ib);
    initMat3(&D, init_int_range_rng3_cb, &id);
    fillMat3(&C, NAN);

    gemmMat3(&C, &A, &Bm, 2.0f, &D, -3.0f);

    int errs = 0;
    for (uint32_t bi = 0; bi < B && errs < 3; ++bi) {
      for (uint32_t i = 0; i < M && errs < 3; ++i) {
        for (uint32_t j = 0; j < N && errs < 3; ++j) {
          double ref = 0.0, abs_bound = 0.0;
          ref_elem_bound3(&A, &Bm, 2.0f, &D, -3.0f, bi, i, j, K, &ref,
                          &abs_bound);
          float got = get3(&C, bi, i, j);
          float exp = (float)ref;
          if (isnan(got) || isinf(got) || got != exp) {
            check_fail("prec_exact_int", got, exp, bi, i, j);
            ++errs;
          }
        }
      }
    }

    free(a);
    free(b);
    free(c);
    free(d);
  }
}

typedef struct {
  int tid;
  int errors;
} Concurrent3Arg;

static TEST_THREAD_RET concurrent3_worker(void *arg) {
  Concurrent3Arg *ca = (Concurrent3Arg *)arg;
  Rng rng;
  rng_seed(&rng, 0xCAFEBABEULL + (uint64_t)ca->tid * 313ULL);
  const uint32_t B = 12, M = 33, N = 37, K = 41;
  const uint32_t WB = 8, WM = 96, WN = 96; // 73,728 > 64K -> parallel init
  float *a = (float *)malloc((size_t)B * M * K * sizeof(float));
  float *b = (float *)malloc((size_t)B * K * N * sizeof(float));
  float *b1 = (float *)malloc((size_t)K * N * sizeof(float));
  float *c = (float *)malloc((size_t)B * M * N * sizeof(float));
  float *d = (float *)malloc((size_t)M * N * sizeof(float));
  float *w = (float *)malloc((size_t)WB * WM * WN * sizeof(float));

  Mat3 A = {B, M, K, M * K, K, 1, a};
  Mat3 Bm = {B, K, N, K * N, N, 1, b};
  Mat3 B1 = {1, K, N, K * N, N, 1, b1};
  Mat3 C = {B, M, N, M * N, N, 1, c};
  Mat3 D1 = {1, M, N, M * N, N, 1, d};
  Mat3 W = {WB, WM, WN, WM * WN, WN, 1, w};
  HashInitCtx ha = {0xA5A50000ULL + (uint64_t)ca->tid * 97ULL};
  initMat3Parallel(&A, init_hash3_cb, &ha);
  fill_rand3(&Bm, &rng);
  fill_rand3(&B1, &rng);
  fill_rand3(&D1, &rng);

  const Mat3 *B_use = (ca->tid % 2 == 0) ? &B1 : &Bm;
  double *ref = (double *)malloc((size_t)B * M * N * sizeof(double));
  ref_gemm3(ref, &A, B_use, 1.5f, &D1, -0.25f, B, M, N, K);

  for (int iter = 0; iter < 12; ++iter) {
    HashInitCtx hw = {0xBEEF0000ULL + (uint64_t)ca->tid * 1009ULL +
                      (uint64_t)iter * 17ULL};
    initMat3Parallel(&W, init_hash3_cb, &hw);
    for (uint32_t k = 0; k < WB; k += 3)
      for (uint32_t i = 0; i < WM; i += 19)
        for (uint32_t j = 0; j < WN; j += 23) {
          float got = get3(&W, k, i, j);
          float exp = init_hash3_cb(k, i, j, &hw);
          if (!float_bit_eq(got, exp))
            ++ca->errors;
        }

    gemmMat3(&C, &A, B_use, 1.5f, &D1, -0.25f);
    for (uint32_t k = 0; k < B; k += 3)
      for (uint32_t i = 0; i < M; i += 5)
        for (uint32_t j = 0; j < N; j += 7) {
          float got = get3(&C, k, i, j);
          float exp = (float)ref[((size_t)k * M + i) * N + j];
          if (fabsf(got - exp) > 1e-3f)
            ++ca->errors;
        }
  }

  free(a);
  free(b);
  free(b1);
  free(c);
  free(d);
  free(w);
  free(ref);
  TEST_THREAD_RETURN;
}

int main(void) {
  Rng rng;
  rng_seed(&rng, 2026);

  // 1. Views & axis permutations
  test_views();

  // 2. fillMat3, initMat3, initMat3Parallel
  test_init_fill3(&rng);

  // 3. Zero dims & single-batch delegation
  verify_gemm3_case("zero_B", 0, 5, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0, 1.0f, 0.0f,
                    &rng);
  verify_gemm3_case("zero_M", 3, 0, 5, 5, 3, 3, 3, 0, 0, 0, 0, 0, 1.0f, 0.0f,
                    &rng);
  verify_gemm3_case("zero_N", 3, 5, 0, 5, 3, 3, 3, 0, 0, 0, 0, 0, 1.0f, 0.0f,
                    &rng);
  verify_gemm3_case("zero_K", 4, 9, 11, 0, 4, 4, 1, 0, 0, 0, 0, 1, 1.0f, 2.0f,
                    &rng);
  verify_gemm3_case("batch_1", 1, 17, 25, 19, 1, 1, 1, 0, 1, 0, 0, 1, 1.25f,
                    -0.5f, &rng);

  // 4. Mode 1: broadcast B (B->batch == 1)
  verify_gemm3_case("bcastB_NN", 24, 17, 131, 97, 24, 1, 1, 0, 0, 0, 0, 1, 1.0f,
                    0.5f, &rng);
  verify_gemm3_case("bcastB_NT_transC", 16, 13, 29, 31, 16, 1, 16, 0, 1, 1, 0,
                    2, -1.5f, 0.75f, &rng);
  verify_gemm3_case("bcastAB", 12, 11, 15, 19, 1, 1, 12, 1, 1, 0, 1, 1, 0.75f,
                    1.25f, &rng);

  // 5. Mode 2: batch-parallel (many slices)
  verify_gemm3_case("batchPar_NN", 28, 65, 53, 47, 28, 28, 28, 0, 0, 0, 0, 0,
                    1.0f, 0.0f, &rng);
  verify_gemm3_case("batchPar_TT_bcastA_D", 20, 37, 41, 33, 1, 20, 1, 1, 1, 0,
                    1, 1, 1.5f, -0.5f, &rng);
  verify_gemm3_case("batchPar_inplace_transC", 18, 25, 29, 27, 18, 18, 18, 0, 1,
                    1, 1, 2, 0.5f, 1.5f, &rng);

  // 6. Mode 3: few batches of large matrices (intra-slice parallel)
  verify_gemm3_case("largeSlice_2", 2, 265, 277, 263, 2, 2, 1, 0, 1, 0, 0, 1,
                    1.0f, -0.5f, &rng);

  // 7. alpha == 0 & NaN protection
  verify_gemm3_case("alpha0_bcastD", 16, 21, 23, 19, 16, 16, 1, 0, 0, 0, 1, 1,
                    0.0f, 2.5f, &rng);
  verify_gemm3_case("alpha0_inplace", 16, 21, 23, 19, 16, 16, 16, 0, 0, 1, 1, 2,
                    0.0f, -1.5f, &rng);
  verify_gemm3_case("alpha0_beta0", 12, 19, 23, 17, 12, 12, 12, 0, 0, 1, 0, 0,
                    0.0f, 0.0f, &rng);

  // 8. Arbitrary axis permutation GEMM (row_stride != 1 && col_stride != 1)
  test_permuted_gemm3(&rng);

  // 9. 3D elementwise
  test_elementwise3(&rng);

  // 10. Large-magnitude & multi-block Mat3 GEMM precision
  test_gemm3_precision(&rng);

  // 11. Concurrent multi-caller reentrancy
  test_thread_t tids[6];
  int created[6] = {0};
  Concurrent3Arg args[6];
  for (int i = 0; i < 6; ++i) {
    args[i].tid = i;
    args[i].errors = 0;
    if (test_thread_create(&tids[i], concurrent3_worker, &args[i]) == 0) {
      created[i] = 1;
    } else {
      fprintf(stderr, "FAIL [concurrent3_worker]: thread %d create failed\n",
              i);
      ++g_failures;
    }
  }
  for (int i = 0; i < 6; ++i) {
    if (created[i])
      test_thread_join(tids[i]);
    g_failures += args[i].errors;
  }

  if (g_failures == 0) {
    printf("ALL MAT3 TESTS PASSED (default threads=%u)\n", mat2GetNumThreads());
    return 0;
  }
  fprintf(stderr, "MAT3 TOTAL FAILURES: %d\n", g_failures);
  return 1;
}
