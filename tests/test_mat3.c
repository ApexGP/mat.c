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

static void test_empty_slices(void) {
  Mat3 empty[] = {{2, 0, 3, 3, 3, 1, NULL}, {2, 2, 0, 2, 1, 1, NULL}};
  for (size_t i = 0; i < sizeof(empty) / sizeof(empty[0]); ++i) {
    Mat2 slice = sliceMat3(&empty[i], 1);
    if (slice.data != NULL || slice.rows != empty[i].rows ||
        slice.cols != empty[i].cols ||
        slice.row_stride != empty[i].row_stride ||
        slice.col_stride != empty[i].col_stride) {
      fprintf(stderr, "FAIL [sliceMat3]: invalid empty slice at batch 1\n");
      ++g_failures;
      continue;
    }
    printMat2(&slice); // UBSan checks row addressing for zero columns.
  }
}

static void test_copy_sub3_null_data_guards(void) {
  // Empty sub-view on NULL data must preserve NULL without pointer addition.
  Mat3 empty_rows = {2, 0, 1, 1, 1, 1, NULL};
  Mat3 empty_sub = subMat3(&empty_rows, 1, 0, 0, 1, 0, 1);
  if (empty_sub.batch != 1u || empty_sub.rows != 0u || empty_sub.cols != 1u ||
      empty_sub.data != NULL) {
    fprintf(stderr, "FAIL [subMat3_empty_null]: unexpected view\n");
    ++g_failures;
  }

#ifdef NDEBUG
  // Release defensive guards must reject non-empty data == NULL without UB.
  Mat3 bad = {2, 1, 1, 1, 1, 1, NULL};
  Mat3 sub1 = subMat3(&bad, 1, 0, 0, 1, 1, 1);
  if (sub1.batch != 0u || sub1.rows != 0u || sub1.cols != 0u ||
      sub1.data != NULL) {
    fprintf(stderr, "FAIL [subMat3_null_data_off]: got (%u,%u,%u,%p)\n",
            sub1.batch, sub1.rows, sub1.cols, (void *)sub1.data);
    ++g_failures;
  }
  Mat3 sub0 = subMat3(&bad, 0, 0, 0, 1, 1, 1);
  if (sub0.batch != 0u || sub0.rows != 0u || sub0.cols != 0u ||
      sub0.data != NULL) {
    fprintf(stderr, "FAIL [subMat3_null_data_zero]: got (%u,%u,%u,%p)\n",
            sub0.batch, sub0.rows, sub0.cols, (void *)sub0.data);
    ++g_failures;
  }

  // sliceMat3 at both b = 0 (NULL + 0) and b = 1 (NULL + offset) must not UB.
  Mat2 sl0 = sliceMat3(&bad, 0);
  Mat2 sl1 = sliceMat3(&bad, 1);
  if (sl0.data != NULL || sl1.data != NULL) {
    fprintf(stderr, "FAIL [sliceMat3_null_data]: got (%p,%p)\n",
            (void *)sl0.data, (void *)sl1.data);
    ++g_failures;
  }

  float valid_buf[2] = {13.25f, 27.75f};
  Mat3 valid = {2, 1, 1, 1, 1, 1, valid_buf};

  // src->data == NULL to valid dst (copying 1x1x1 from batch 1).
  copySubMat3(&valid, 0, 0, 0, &bad, 1, 0, 0, 1, 1, 1);
  copySubMat3(&valid, 1, 0, 0, &bad, 1, 0, 0, 1, 1, 1);
  if (!float_bit_eq(valid_buf[0], 13.25f) ||
      !float_bit_eq(valid_buf[1], 27.75f)) {
    fprintf(stderr, "FAIL [copySubMat3_null_src]: dst modified\n");
    ++g_failures;
  }

  // valid src to dst->data == NULL (copying 1x1x1 from batch 1).
  copySubMat3(&bad, 1, 0, 0, &valid, 1, 0, 0, 1, 1, 1);
  copySubMat3(&bad, 0, 0, 0, &valid, 1, 0, 0, 1, 1, 1);
  if (!float_bit_eq(valid_buf[0], 13.25f) ||
      !float_bit_eq(valid_buf[1], 27.75f)) {
    fprintf(stderr, "FAIL [copySubMat3_null_dst]: src modified\n");
    ++g_failures;
  }
#endif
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
        if (!finite_close(got, exp, tol)) {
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
        if (!finite_close(got, exp, 1e-3f))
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
          if (!finite_close(get3(&C, k, i, j),
                            (get3(&A, k, i, j) + get3(&Bm, k, i, j)), 1e-6f)) {
            check_fail("addMat3", get3(&C, k, i, j),
                       get3(&A, k, i, j) + get3(&Bm, k, i, j), k, i, j);
            goto next_case;
          }

    // Broadcast C = A + B1 (B1.batch == 1)
    addMat3(&C, &A, &B1);
    for (uint32_t k = 0; k < B; ++k)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j)
          if (!finite_close(get3(&C, k, i, j),
                            (get3(&A, k, i, j) + get3(&B1, 0, i, j)), 1e-6f)) {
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
          if (!finite_close(get3(&A, k, i, j), exp, 1e-6f)) {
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
          if (!finite_close(get3(&A, k, i, j), exp, 1e-5f)) {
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
            if (!finite_close(get3(&CP, k, i, j),
                              (get3(&AP, k, i, j) + get3(&BP, k, i, j)),
                              1e-6f)) {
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

static float make_float_bits(uint32_t bits) {
  float f = 0.0f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

// Construct a [B, M, N] Mat3 view with optional padding and sentinel guard:
// mode 0 = row-major (base [B, M, N])
// mode 1 = transposeMat3 (base [B, N, M] -> view [B, M, N])
// mode 2 = permuteMat3(2, 0, 1) (base [M, N, B] -> view [B, M, N])
static void make_mat3_view(uint32_t B, uint32_t M, uint32_t N, uint32_t row_pad,
                           uint32_t batch_pad, int mode, float sentinel,
                           float **out_buf, size_t *out_total, Mat3 *out_base,
                           Mat3 *out_view) {
  uint32_t base_B = B, base_M = M, base_N = N;
  if (mode == 1) {
    base_M = N;
    base_N = M;
  } else if (mode == 2) {
    base_B = M;
    base_M = N;
    base_N = B;
  }
  uint32_t rs = base_N + row_pad;
  uint32_t bs = base_M * rs + batch_pad;
  size_t total = (size_t)(base_B + 1) * bs + 1;
  float *buf = (float *)malloc(total * sizeof(float));
  fill_sentinel_buf(buf, total, sentinel);
  Mat3 base = {base_B, base_M, base_N, bs, rs, 1, buf};
  Mat3 view = base;
  if (mode == 1)
    view = transposeMat3(&base);
  else if (mode == 2)
    view = permuteMat3(&base, 2, 0, 1);
  *out_buf = buf;
  *out_total = total;
  *out_base = base;
  *out_view = view;
}

static void verify_copy3_disjoint_case(const char *name, uint32_t dB,
                                       uint32_t dM, uint32_t dN, uint32_t sB,
                                       uint32_t sM, uint32_t sN,
                                       uint32_t dst_rpad, uint32_t dst_bpad,
                                       uint32_t src_rpad, uint32_t src_bpad,
                                       int dst_mode, int src_mode,
                                       uint64_t seed) {
  const float SENTINEL = 61234.5f;
  float *src_buf = NULL, *dst_buf = NULL;
  size_t src_total = 0, dst_total = 0;
  Mat3 src_base, src, dst_base, dst;
  make_mat3_view(sB, sM, sN, src_rpad, src_bpad, src_mode, SENTINEL, &src_buf,
                 &src_total, &src_base, &src);
  make_mat3_view(dB, dM, dN, dst_rpad, dst_bpad, dst_mode, SENTINEL, &dst_buf,
                 &dst_total, &dst_base, &dst);

  HashInitCtx hs = {seed};
  HashInitCtx hd = {seed ^ 0x55AA55AA12345678ULL};
  initMat3Parallel(&src, init_hash3_cb, &hs);
  int partial = (sB < dB || sM < dM || sN < dN);
  float *dst_before = NULL;
  if (partial) {
    initMat3Parallel(&dst, init_hash3_cb, &hd);
    dst_before = (float *)malloc(dst_total * sizeof(float));
    memcpy(dst_before, dst_buf, dst_total * sizeof(float));
  }
  float *src_before = (float *)malloc(src_total * sizeof(float));
  memcpy(src_before, src_buf, src_total * sizeof(float));

  copyMat3(&dst, &src);

  if (memcmp(src_buf, src_before, src_total * sizeof(float)) != 0)
    check_fail(name, 1.0f, 0.0f, 0, 0, 0);

  int errs = 0;
  if (!partial) {
    for (uint32_t b = 0; b < sB && errs < 3; ++b) {
      for (uint32_t i = 0; i < sM && errs < 3; ++i) {
        for (uint32_t j = 0; j < sN && errs < 3; ++j) {
          float got = get3(&dst, b, i, j);
          float exp = get3(&src, b, i, j);
          if (!float_bit_eq(got, exp)) {
            check_fail(name, got, exp, b, i, j);
            ++errs;
          }
        }
      }
    }
  } else {
    Mat3 dst_old = dst;
    dst_old.data = dst_before;
    for (uint32_t b = 0; b < dB && errs < 3; ++b) {
      for (uint32_t i = 0; i < dM && errs < 3; ++i) {
        for (uint32_t j = 0; j < dN && errs < 3; ++j) {
          float got = get3(&dst, b, i, j);
          float exp = (b < sB && i < sM && j < sN) ? get3(&src, b, i, j)
                                                   : get3(&dst_old, b, i, j);
          if (!float_bit_eq(got, exp)) {
            check_fail(name, got, exp, b, i, j);
            ++errs;
          }
        }
      }
    }
  }

  verify_pad_sentinels3(name, dst_buf, dst_base.batch, dst_base.rows,
                        dst_base.cols, dst_base.row_stride,
                        dst_base.batch_stride, SENTINEL);

  free(src_buf);
  free(dst_buf);
  free(src_before);
  free(dst_before);
}

static void verify_copy3_overlap_shift_case(
    const char *name, uint32_t B, uint32_t M, uint32_t N, uint32_t rpad,
    uint32_t bpad, uint32_t db, uint32_t dr, uint32_t dc, uint32_t sb,
    uint32_t sr, uint32_t sc, uint32_t cb, uint32_t ch, uint32_t cw,
    uint64_t seed) {
  const float SENTINEL = 59876.25f;
  float *buf = NULL;
  size_t total = 0;
  Mat3 base, A;
  make_mat3_view(B, M, N, rpad, bpad, 0, SENTINEL, &buf, &total, &base, &A);

  HashInitCtx hc = {seed};
  initMat3(&A, init_hash3_cb, &hc);
  float *ref_buf = (float *)malloc(total * sizeof(float));
  memcpy(ref_buf, buf, total * sizeof(float));
  Mat3 Ref = A;
  Ref.data = ref_buf;

  copySubMat3(&A, db, dr, dc, &A, sb, sr, sc, cb, ch, cw);

  int errs = 0;
  for (uint32_t b = 0; b < B && errs < 3; ++b) {
    for (uint32_t i = 0; i < M && errs < 3; ++i) {
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        float got = get3(&A, b, i, j);
        int in_dst = (b >= db && b < db + cb && i >= dr && i < dr + ch &&
                      j >= dc && j < dc + cw);
        float exp =
            in_dst ? get3(&Ref, sb + (b - db), sr + (i - dr), sc + (j - dc))
                   : get3(&Ref, b, i, j);
        if (!float_bit_eq(got, exp)) {
          check_fail(name, got, exp, b, i, j);
          ++errs;
        }
      }
    }
  }

  verify_pad_sentinels3(name, buf, base.batch, base.rows, base.cols,
                        base.row_stride, base.batch_stride, SENTINEL);

  free(buf);
  free(ref_buf);
}

static void verify_copy3_overlap_permute_samebuf(const char *name, uint32_t B,
                                                 uint32_t M, uint32_t N,
                                                 uint64_t seed) {
  // Raw has shape [M, N, B] packed in `buf`.
  // Perm = permuteMat3(&Raw, 2, 0, 1) has shape [B, M, N] with strides
  // [1, N*B, B]. Dst has shape [B, M, N] packed in the exact same `buf`.
  // Both directions hit overlapping Path 3 (temp snapshot).
  const float SENTINEL = 43210.75f;
  size_t elems = (size_t)B * M * N;
  float *buf = (float *)malloc((elems + 1) * sizeof(float));
  fill_sentinel_buf(buf, elems + 1, SENTINEL);

  Mat3 Raw = {M, N, B, N * B, B, 1, buf};
  HashInitCtx hc = {seed};
  initMat3(&Raw, init_hash3_cb, &hc);

  Mat3 Perm = permuteMat3(&Raw, 2, 0, 1); // [B, M, N]
  Mat3 Dst = {B, M, N, M * N, N, 1, buf};

  float *ref_buf = (float *)malloc((elems + 1) * sizeof(float));
  memcpy(ref_buf, buf, (elems + 1) * sizeof(float));
  Mat3 RefPerm = Perm;
  RefPerm.data = ref_buf;

  // Direction 1: packed Dst <- strided Perm (in-place over same buffer)
  copyMat3(&Dst, &Perm);
  int errs = 0;
  for (uint32_t b = 0; b < B && errs < 3; ++b)
    for (uint32_t i = 0; i < M && errs < 3; ++i)
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        float got = get3(&Dst, b, i, j);
        float exp = get3(&RefPerm, b, i, j);
        if (!float_bit_eq(got, exp)) {
          check_fail(name, got, exp, b, i, j);
          ++errs;
        }
      }
  if (buf[elems] != SENTINEL)
    check_fail(name, buf[elems], SENTINEL, B, M, N);

  // Direction 2: strided Perm <- packed Dst (restores original Raw layout)
  copyMat3(&Perm, &Dst);
  if (memcmp(buf, ref_buf, (elems + 1) * sizeof(float)) != 0)
    check_fail(name, 2.0f, 0.0f, B, M, N);

  free(buf);
  free(ref_buf);
}

static void verify_copy3_overlap_permute_cube(const char *name, uint32_t S,
                                              uint32_t rpad, uint32_t bpad,
                                              uint64_t seed) {
  const float SENTINEL = 41234.625f;
  float *buf = NULL;
  size_t total = 0;
  Mat3 base, A;
  make_mat3_view(S, S, S, rpad, bpad, 0, SENTINEL, &buf, &total, &base, &A);

  HashInitCtx hc = {seed};
  initMat3(&A, init_hash3_cb, &hc);
  float *ref_buf = (float *)malloc(total * sizeof(float));
  memcpy(ref_buf, buf, total * sizeof(float));
  Mat3 Ref = A;
  Ref.data = ref_buf;
  Mat3 RefPerm = permuteMat3(&Ref, 2, 0, 1);

  Mat3 AP = permuteMat3(&A, 2, 0, 1);
  copyMat3(&A, &AP);

  int errs = 0;
  for (uint32_t b = 0; b < S && errs < 3; ++b)
    for (uint32_t i = 0; i < S && errs < 3; ++i)
      for (uint32_t j = 0; j < S && errs < 3; ++j) {
        float got = get3(&A, b, i, j);
        float exp = get3(&RefPerm, b, i, j);
        if (!float_bit_eq(got, exp)) {
          check_fail(name, got, exp, b, i, j);
          ++errs;
        }
      }
  verify_pad_sentinels3(name, buf, base.batch, base.rows, base.cols,
                        base.row_stride, base.batch_stride, SENTINEL);

  free(buf);
  free(ref_buf);
}

static void test_copy_sub3(Rng *rng) {
  const float SENTINEL = 71234.25f;

  // 1. Zero dimensions & NULL data (including exact boundary offsets):
  // subMat3, copyMat3, and copySubMat3 safely no-op without touching guards or
  // performing NULL + offset UB.
  {
    const uint32_t zdims[3][3] = {{0, 5, 5}, {3, 0, 5}, {3, 5, 0}};
    for (size_t t = 0; t < 3; ++t) {
      uint32_t zb = zdims[t][0], zm = zdims[t][1], zn = zdims[t][2];
      float dst_guard[4] = {11.5f, 22.5f, 33.5f, 44.5f};
      float src_guard[4] = {-1.25f, -2.25f, -3.25f, -4.25f};
      float dst_expect[4];
      memcpy(dst_expect, dst_guard, sizeof(dst_expect));

      Mat3 ZDst = {zb, zm, zn, 25, 5, 1, dst_guard};
      Mat3 ZSrc = {zb, zm, zn, 25, 5, 1, src_guard};
      Mat3 ZNullDst = {zb, zm, zn, 25, 5, 1, NULL};
      Mat3 ZNullSrc = {zb, zm, zn, 25, 5, 1, NULL};
      Mat3 NonEmptyDst = {3, 5, 5, 25, 5, 1, dst_guard};

      // subMat3 at (0,0,0) and at exact boundary (zb, zm, zn)
      Mat3 s0 = subMat3(&ZSrc, 0, 0, 0, zb, zm, zn);
      Mat3 s1 = subMat3(&ZSrc, zb, zm, zn, 0, 0, 0);
      Mat3 sn = subMat3(&ZNullSrc, zb, zm, zn, 0, 0, 0);
      if (s0.batch != zb || s0.rows != zm || s0.cols != zn ||
          s0.data != src_guard || s1.batch != 0 || s1.rows != 0 ||
          s1.cols != 0 || s1.data != src_guard || sn.data != NULL ||
          sn.batch_stride != 25 || sn.row_stride != 5 || sn.col_stride != 1) {
        check_fail("subMat3_zero", (float)s0.batch, (float)zb, zb, zm, zn);
      }

      // copyMat3 with zero dims (equal shape, smaller src, NULL data)
      copyMat3(&ZDst, &ZSrc);
      copyMat3(&NonEmptyDst, &ZSrc);
      copyMat3(&NonEmptyDst, &ZNullSrc);
      copyMat3(&ZNullDst, &ZNullSrc);

      // copySubMat3 with zero dims and exact boundary offsets
      copySubMat3(&ZDst, zb, zm, zn, &ZSrc, zb, zm, zn, 0, 0, 0);
      copySubMat3(&NonEmptyDst, 3, 5, 5, &ZNullSrc, zb, zm, zn, 0, 0, 0);
      copySubMat3(&ZNullDst, zb, zm, zn, &ZNullSrc, zb, zm, zn, 0, 0, 0);
      copySubMat3(&NonEmptyDst, 1, 2, 3, &NonEmptyDst, 2, 3, 4, zb > 0 ? 1 : 0,
                  zm > 0 ? 1 : 0, zn > 0 ? 1 : 0);

      if (memcmp(dst_guard, dst_expect, sizeof(dst_guard)) != 0)
        check_fail("copy3_zero_guard", dst_guard[0], dst_expect[0], zb, zm, zn);
    }

    // Exact boundary subMat3 on non-empty tensor (including NULL data)
    float dummy = 7.5f;
    Mat3 Full = {3, 4, 5, 25, 5, 1, &dummy};
    Mat3 FullNull = {3, 4, 5, 25, 5, 1, NULL};
    Mat3 b_end = subMat3(&Full, 3, 4, 5, 0, 0, 0);
    Mat3 b_b0 = subMat3(&Full, 3, 1, 2, 0, 3, 3);
    Mat3 b_r0 = subMat3(&Full, 1, 4, 2, 2, 0, 3);
    Mat3 b_c0 = subMat3(&Full, 1, 2, 5, 2, 2, 0);
    Mat3 b_null = subMat3(&FullNull, 3, 4, 5, 0, 0, 0);
    if (b_end.data != &dummy || b_b0.data != &dummy || b_r0.data != &dummy ||
        b_c0.data != &dummy || b_null.data != NULL || b_b0.rows != 3 ||
        b_r0.batch != 2 || b_c0.cols != 0 || dummy != 7.5f) {
      check_fail("subMat3_boundary", dummy, 7.5f, 3, 4, 5);
    }
    copySubMat3(&Full, 3, 4, 5, &FullNull, 3, 4, 5, 0, 0, 0);
    if (dummy != 7.5f)
      check_fail("copySubMat3_boundary", dummy, 7.5f, 3, 4, 5);
  }

  // 2. subMat3 view verification across padded, transposeMat3, and
  // permuteMat3(2, 0, 1) views.
  {
    const char *names[3] = {"subMat3_padded", "subMat3_trans", "subMat3_perm"};
    for (int mode = 0; mode < 3; ++mode) {
      const uint32_t B = 5, M = 7, N = 9;
      float *buf = NULL;
      size_t total = 0;
      Mat3 base, V;
      make_mat3_view(B, M, N, 5, 11, mode, SENTINEL, &buf, &total, &base, &V);
      uint32_t seq = 0;
      initMat3(&V, init_seq3_cb, &seq);

      const uint32_t bo = 1, ro = 2, co = 3;
      const uint32_t sb = 3, sm = 4, sn = 5;
      Mat3 S = subMat3(&V, bo, ro, co, sb, sm, sn);
      if (S.batch != sb || S.rows != sm || S.cols != sn ||
          S.batch_stride != V.batch_stride || S.row_stride != V.row_stride ||
          S.col_stride != V.col_stride) {
        check_fail(names[mode], (float)S.batch, (float)sb, (uint32_t)mode, 0,
                   0);
      }
      for (uint32_t b = 0; b < sb; ++b)
        for (uint32_t i = 0; i < sm; ++i)
          for (uint32_t j = 0; j < sn; ++j) {
            float got = get3(&S, b, i, j);
            float exp = get3(&V, bo + b, ro + i, co + j);
            if (!float_bit_eq(got, exp))
              check_fail(names[mode], got, exp, b, i, j);
          }

      // Chained subMat3 of sub-view
      Mat3 S2 = subMat3(&S, 1, 1, 2, 2, 2, 3);
      for (uint32_t b = 0; b < 2; ++b)
        for (uint32_t i = 0; i < 2; ++i)
          for (uint32_t j = 0; j < 3; ++j) {
            float got = get3(&S2, b, i, j);
            float exp = get3(&V, bo + 1 + b, ro + 1 + i, co + 2 + j);
            if (!float_bit_eq(got, exp))
              check_fail("subMat3_chained", got, exp, b, i, j);
          }

      free(buf);
    }
  }

  // 3. Disjoint copyMat3: equal shapes AND src < dst leading sub-region copy,
  // covering all layout combinations (packed, padded, col-major, transposed
  // both directions, and permuteMat3(2, 0, 1)).
  {
    // Equal shapes
    verify_copy3_disjoint_case("copy3_packed", 5, 11, 17, 5, 11, 17, 0, 0, 0, 0,
                               0, 0, rng_u(rng));
    verify_copy3_disjoint_case("copy3_padded", 5, 11, 17, 5, 11, 17, 5, 13, 3,
                               7, 0, 0, rng_u(rng));
    verify_copy3_disjoint_case("copy3_colmajor_packed", 5, 11, 17, 5, 11, 17, 0,
                               0, 0, 0, 1, 1, rng_u(rng));
    verify_copy3_disjoint_case("copy3_colmajor_padded", 5, 11, 17, 5, 11, 17, 5,
                               11, 3, 7, 1, 1, rng_u(rng));
    verify_copy3_disjoint_case("copy3_rm_from_trans", 5, 37, 43, 5, 37, 43, 5,
                               11, 3, 9, 0, 1, rng_u(rng));
    verify_copy3_disjoint_case("copy3_trans_from_rm", 5, 37, 43, 5, 37, 43, 5,
                               11, 3, 9, 1, 0, rng_u(rng));
    verify_copy3_disjoint_case("copy3_perm_to_perm", 5, 11, 13, 5, 11, 13, 3, 7,
                               5, 9, 2, 2, rng_u(rng));
    verify_copy3_disjoint_case("copy3_rm_from_perm", 5, 11, 13, 5, 11, 13, 5,
                               11, 3, 7, 0, 2, rng_u(rng));
    verify_copy3_disjoint_case("copy3_perm_from_rm", 5, 11, 13, 5, 11, 13, 3, 7,
                               5, 11, 2, 0, rng_u(rng));

    // src < dst leading sub-region copy (verify tail slices/rows/cols + pad
    // sentinels remain bit-exact untouched)
    verify_copy3_disjoint_case("copy3_lead_packed_batch", 7, 11, 17, 4, 11, 17,
                               0, 0, 0, 0, 0, 0, rng_u(rng));
    verify_copy3_disjoint_case("copy3_lead_packed_all", 7, 15, 19, 4, 9, 11, 0,
                               0, 0, 0, 0, 0, rng_u(rng));
    verify_copy3_disjoint_case("copy3_lead_padded", 7, 15, 19, 4, 9, 11, 5, 13,
                               3, 7, 0, 0, rng_u(rng));
    verify_copy3_disjoint_case("copy3_lead_colmajor", 7, 15, 19, 4, 9, 11, 5,
                               11, 3, 7, 1, 1, rng_u(rng));
    verify_copy3_disjoint_case("copy3_lead_rm_from_trans", 7, 39, 45, 4, 35, 37,
                               5, 11, 3, 9, 0, 1, rng_u(rng));
    verify_copy3_disjoint_case("copy3_lead_trans_from_rm", 7, 39, 45, 4, 35, 37,
                               5, 11, 3, 9, 1, 0, rng_u(rng));
    verify_copy3_disjoint_case("copy3_lead_perm", 7, 15, 19, 4, 9, 11, 3, 7, 5,
                               9, 2, 2, rng_u(rng));
  }

  // 4. Special IEEE-754 bit preservation: -0.0f (signbit), NAN, infinities,
  // and subnormals across all disjoint layout paths.
  {
    const float special[] = {
        -0.0f,
        0.0f,
        NAN,
        make_float_bits(0x7FC12345u), // quiet NaN payload
        make_float_bits(0xFFC54321u), // negative quiet NaN payload
        INFINITY,
        -INFINITY,
        make_float_bits(0x00000001u), // min positive subnormal
        make_float_bits(0x80000001u), // min negative subnormal
        make_float_bits(0x003FFFFFu), // mid positive subnormal
        make_float_bits(0x807FFFFFu), // max negative subnormal
        FLT_MIN,
        -FLT_MIN,
        FLT_MAX,
        -1.5f,
    };
    const size_t n_spec = sizeof(special) / sizeof(special[0]);
    const struct {
      const char *name;
      int dst_mode;
      int src_mode;
      uint32_t rpad;
      uint32_t bpad;
    } cases[] = {
        {"copy3_bits_packed", 0, 0, 0, 0},
        {"copy3_bits_padded", 0, 0, 3, 7},
        {"copy3_bits_colmajor", 1, 1, 3, 7},
        {"copy3_bits_rm_from_trans", 0, 1, 3, 7},
        {"copy3_bits_trans_from_rm", 1, 0, 3, 7},
        {"copy3_bits_perm", 2, 2, 3, 7},
    };
    const uint32_t B = 3, M = 7, N = 11;
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
      float *src_buf = NULL, *dst_buf = NULL;
      size_t src_total = 0, dst_total = 0;
      Mat3 src_base, src, dst_base, dst;
      make_mat3_view(B, M, N, cases[c].rpad, cases[c].bpad, cases[c].src_mode,
                     SENTINEL, &src_buf, &src_total, &src_base, &src);
      make_mat3_view(B, M, N, cases[c].rpad, cases[c].bpad, cases[c].dst_mode,
                     SENTINEL, &dst_buf, &dst_total, &dst_base, &dst);

      size_t idx = 0;
      for (uint32_t b = 0; b < B; ++b)
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j)
            src.data[(size_t)b * src.batch_stride + (size_t)i * src.row_stride +
                     (size_t)j * src.col_stride] = special[(idx++) % n_spec];

      copyMat3(&dst, &src);

      int errs = 0;
      for (uint32_t b = 0; b < B && errs < 3; ++b) {
        for (uint32_t i = 0; i < M && errs < 3; ++i) {
          for (uint32_t j = 0; j < N && errs < 3; ++j) {
            float exp = get3(&src, b, i, j);
            float got = get3(&dst, b, i, j);
            if (isnan(exp)) {
              if (!isnan(got) || !float_bit_eq(got, exp)) {
                check_fail(cases[c].name, got, exp, b, i, j);
                ++errs;
              }
            } else if (exp == 0.0f && signbit(exp) != 0) {
              if (!(got == 0.0f && signbit(got) != 0)) {
                check_fail(cases[c].name, got, exp, b, i, j);
                ++errs;
              }
            } else if (!float_bit_eq(got, exp)) {
              check_fail(cases[c].name, got, exp, b, i, j);
              ++errs;
            }
          }
        }
      }
      verify_pad_sentinels3(cases[c].name, dst_buf, dst_base.batch,
                            dst_base.rows, dst_base.cols, dst_base.row_stride,
                            dst_base.batch_stride, SENTINEL);
      free(src_buf);
      free(dst_buf);
    }
  }

  // 5. Large multi-threaded disjoint copies (> 512K elements).
  {
    verify_copy3_disjoint_case("copy3_mt_packed", 16, 200, 200, 16, 200, 200, 0,
                               0, 0, 0, 0, 0, rng_u(rng));
    verify_copy3_disjoint_case("copy3_mt_padded", 16, 200, 200, 16, 200, 200, 5,
                               11, 3, 7, 0, 0, rng_u(rng));
    verify_copy3_disjoint_case("copy3_mt_wide_short", 2, 4, 80000, 2, 4, 80000,
                               3, 5, 5, 7, 0, 0, rng_u(rng));
    verify_copy3_disjoint_case("copy3_mt_rm_from_trans", 16, 200, 200, 16, 200,
                               200, 5, 11, 3, 7, 0, 1, rng_u(rng));
    verify_copy3_disjoint_case("copy3_mt_trans_from_rm", 16, 200, 200, 16, 200,
                               200, 5, 11, 3, 7, 1, 0, rng_u(rng));
    // Non-multiple-of-32/8/4 multi-threaded transposes (padded + tight pad=0).
    verify_copy3_disjoint_case("copy3_mt_rm_from_trans_odd_pad", 16, 203, 197,
                               16, 203, 197, 5, 11, 3, 7, 0, 1, rng_u(rng));
    verify_copy3_disjoint_case("copy3_mt_trans_from_rm_odd_pad", 16, 203, 197,
                               16, 203, 197, 5, 11, 3, 7, 1, 0, rng_u(rng));
    verify_copy3_disjoint_case("copy3_mt_rm_from_trans_odd_tight", 16, 203, 197,
                               16, 203, 197, 0, 0, 0, 0, 0, 1, rng_u(rng));
    verify_copy3_disjoint_case("copy3_mt_trans_from_rm_odd_tight", 16, 203, 197,
                               16, 203, 197, 0, 0, 0, 0, 1, 0, rng_u(rng));
    verify_copy3_disjoint_case("copy3_mt_colmajor", 16, 200, 200, 16, 200, 200,
                               5, 11, 3, 7, 1, 1, rng_u(rng));
    verify_copy3_disjoint_case("copy3_mt_perm", 16, 200, 200, 16, 200, 200, 3,
                               7, 5, 9, 2, 2, rng_u(rng));
  }

  // 6. Disjoint copySubMat3 with padding sentinels & untouched surroundings.
  {
    const struct {
      const char *name;
      int dst_mode;
      int src_mode;
    } sub_cases[] = {
        {"copySubMat3_padded", 0, 0},
        {"copySubMat3_rm_from_trans", 0, 1},
        {"copySubMat3_perm_to_perm", 2, 2},
    };
    const uint32_t dB = 7, dM = 13, dN = 15;
    const uint32_t sB = 6, sM = 12, sN = 14;
    const uint32_t db = 2, dr = 3, dc = 4;
    const uint32_t sb = 1, sr = 2, sc = 3;
    const uint32_t cb = 4, ch = 7, cw = 8;

    for (size_t c = 0; c < sizeof(sub_cases) / sizeof(sub_cases[0]); ++c) {
      float *src_buf = NULL, *dst_buf = NULL;
      size_t src_total = 0, dst_total = 0;
      Mat3 src_base, src, dst_base, dst;
      make_mat3_view(sB, sM, sN, 3, 7, sub_cases[c].src_mode, SENTINEL,
                     &src_buf, &src_total, &src_base, &src);
      make_mat3_view(dB, dM, dN, 5, 11, sub_cases[c].dst_mode, SENTINEL,
                     &dst_buf, &dst_total, &dst_base, &dst);

      HashInitCtx hs = {rng_u(rng)};
      HashInitCtx hd = {rng_u(rng)};
      initMat3(&src, init_hash3_cb, &hs);
      initMat3(&dst, init_hash3_cb, &hd);

      float *dst_before = (float *)malloc(dst_total * sizeof(float));
      float *src_before = (float *)malloc(src_total * sizeof(float));
      memcpy(dst_before, dst_buf, dst_total * sizeof(float));
      memcpy(src_before, src_buf, src_total * sizeof(float));
      Mat3 dst_old = dst;
      dst_old.data = dst_before;

      copySubMat3(&dst, db, dr, dc, &src, sb, sr, sc, cb, ch, cw);

      if (memcmp(src_buf, src_before, src_total * sizeof(float)) != 0)
        check_fail(sub_cases[c].name, 1.0f, 0.0f, 0, 0, 0);

      int errs = 0;
      for (uint32_t b = 0; b < dB && errs < 3; ++b) {
        for (uint32_t i = 0; i < dM && errs < 3; ++i) {
          for (uint32_t j = 0; j < dN && errs < 3; ++j) {
            float got = get3(&dst, b, i, j);
            int in_dst = (b >= db && b < db + cb && i >= dr && i < dr + ch &&
                          j >= dc && j < dc + cw);
            float exp =
                in_dst ? get3(&src, sb + (b - db), sr + (i - dr), sc + (j - dc))
                       : get3(&dst_old, b, i, j);
            if (!float_bit_eq(got, exp)) {
              check_fail(sub_cases[c].name, got, exp, b, i, j);
              ++errs;
            }
          }
        }
      }
      verify_pad_sentinels3(sub_cases[c].name, dst_buf, dst_base.batch,
                            dst_base.rows, dst_base.cols, dst_base.row_stride,
                            dst_base.batch_stride, SENTINEL);

      free(src_buf);
      free(dst_buf);
      free(dst_before);
      free(src_before);
    }
  }

  // 7. Overlapping 3-D copies:
  // 7a. Exact self-copy (copyMat3(&A, &A) and copySubMat3 same region)
  {
    for (int mode = 0; mode < 3; ++mode) {
      float *buf = NULL;
      size_t total = 0;
      Mat3 base, A;
      make_mat3_view(5, 9, 11, 5, 11, mode, SENTINEL, &buf, &total, &base, &A);
      HashInitCtx hc = {rng_u(rng)};
      initMat3(&A, init_hash3_cb, &hc);
      float *ref = (float *)malloc(total * sizeof(float));
      memcpy(ref, buf, total * sizeof(float));

      copyMat3(&A, &A);
      if (memcmp(buf, ref, total * sizeof(float)) != 0)
        check_fail("copy3_self", 1.0f, 0.0f, (uint32_t)mode, 0, 0);

      copySubMat3(&A, 1, 2, 3, &A, 1, 2, 3, 3, 5, 6);
      if (memcmp(buf, ref, total * sizeof(float)) != 0)
        check_fail("copySub3_self", 1.0f, 0.0f, (uint32_t)mode, 0, 0);

      verify_pad_sentinels3("copy3_self_pad", buf, base.batch, base.rows,
                            base.cols, base.row_stride, base.batch_stride,
                            SENTINEL);
      free(buf);
      free(ref);
    }
  }

  // 7b. Same-tensor overlapping copySubMat3 shifts (Path 1: directional
  // memmove in forward, backward, and mixed directions + packed single-memmove
  // batch shift + M==1 shift).
  {
    verify_copy3_overlap_shift_case("copy3_ov_fwd", 7, 11, 13, 5, 11, 0, 0, 0,
                                    1, 2, 3, 4, 7, 8, rng_u(rng));
    verify_copy3_overlap_shift_case("copy3_ov_bwd", 7, 11, 13, 5, 11, 1, 2, 3,
                                    0, 0, 0, 4, 7, 8, rng_u(rng));
    verify_copy3_overlap_shift_case("copy3_ov_mix_bwd", 7, 11, 13, 5, 11, 2, 0,
                                    1, 0, 1, 0, 4, 7, 8, rng_u(rng));
    verify_copy3_overlap_shift_case("copy3_ov_mix_fwd", 7, 11, 13, 5, 11, 0, 1,
                                    0, 2, 0, 1, 4, 7, 8, rng_u(rng));
    verify_copy3_overlap_shift_case("copy3_ov_sameb_fwd", 6, 11, 13, 5, 11, 1,
                                    0, 3, 1, 2, 0, 3, 7, 8, rng_u(rng));
    verify_copy3_overlap_shift_case("copy3_ov_sameb_bwd", 6, 11, 13, 5, 11, 1,
                                    2, 0, 1, 0, 3, 3, 7, 8, rng_u(rng));
    verify_copy3_overlap_shift_case("copy3_ov_m1_fwd", 6, 1, 13, 5, 11, 0, 0, 0,
                                    1, 0, 3, 4, 1, 8, rng_u(rng));
    verify_copy3_overlap_shift_case("copy3_ov_m1_bwd", 6, 1, 13, 5, 11, 1, 0, 3,
                                    0, 0, 0, 4, 1, 8, rng_u(rng));
    // Packed single-memmove batch shifts (forward & backward)
    verify_copy3_overlap_shift_case("copy3_ov_packed_fwd", 8, 7, 9, 0, 0, 0, 0,
                                    0, 2, 0, 0, 5, 7, 9, rng_u(rng));
    verify_copy3_overlap_shift_case("copy3_ov_packed_bwd", 8, 7, 9, 0, 0, 2, 0,
                                    0, 0, 0, 0, 5, 7, 9, rng_u(rng));
  }

  // 7c. Batched square in-place transpose (Path 2: disjoint-slice per-slice
  // delegation to copyMat2) on [5, 37, 37] padded.
  {
    const uint32_t B = 5, S = 37;
    float *buf = NULL;
    size_t total = 0;
    Mat3 base, A;
    make_mat3_view(B, S, S, 5, 13, 0, SENTINEL, &buf, &total, &base, &A);
    HashInitCtx hc = {rng_u(rng)};
    initMat3(&A, init_hash3_cb, &hc);
    float *ref_buf = (float *)malloc(total * sizeof(float));
    memcpy(ref_buf, buf, total * sizeof(float));
    Mat3 Ref = A;
    Ref.data = ref_buf;

    Mat3 AT = transposeMat3(&A);
    copyMat3(&AT, &A);
    int errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < S && errs < 3; ++i)
        for (uint32_t j = 0; j < S && errs < 3; ++j) {
          float got = get3(&A, b, i, j);
          float exp = get3(&Ref, b, j, i);
          if (!float_bit_eq(got, exp)) {
            check_fail("copy3_inplace_trans_AT_A", got, exp, b, i, j);
            ++errs;
          }
        }
    verify_pad_sentinels3("copy3_inplace_trans_AT_A_pad", buf, base.batch,
                          base.rows, base.cols, base.row_stride,
                          base.batch_stride, SENTINEL);

    // Transpose back via copyMat3(&A, &AT) -> must restore bit-exact original.
    copyMat3(&A, &AT);
    if (memcmp(buf, ref_buf, total * sizeof(float)) != 0)
      check_fail("copy3_inplace_trans_A_AT", 1.0f, 0.0f, B, S, S);

    free(buf);
    free(ref_buf);
  }

  // 7c-mt. Large multi-threaded batched in-place square transpose across all
  // three dispatch regimes: many batches (B >= threads), few medium batches
  // (M*N < 512K, B*M*N >= 512K), and few large batches (M*N >= 512K), using
  // tight pad=0 allocations + exact IEEE-754 bit patterns.
  {
    const struct {
      const char *name;
      uint32_t B;
      uint32_t S;
      int use_special;
    } sq3_cases[] = {
        {"copy3_mt_inplace_sq_many_16x197", 16, 197, 1},
        {"copy3_mt_inplace_sq_med_3x433", 3, 433, 0},
        {"copy3_mt_inplace_sq_large_2x769", 2, 769, 0},
    };
    for (size_t c = 0; c < sizeof(sq3_cases) / sizeof(sq3_cases[0]); ++c) {
      const uint32_t B = sq3_cases[c].B;
      const uint32_t S = sq3_cases[c].S;
      const size_t total = (size_t)B * (size_t)S * (size_t)S;
      float *buf = (float *)malloc(total * sizeof(float));
      float *ref_buf = (float *)malloc(total * sizeof(float));
      Mat3 A = {B, S, S, S * S, S, 1u, buf};
      if (sq3_cases[c].use_special) {
        const uint32_t pats[6] = {
            0x80000000u, // -0.0f
            0x7FC12345u, // +qNaN payload
            0xFFC54321u, // -qNaN payload
            0x00000001u, // min positive subnormal
            0x80400001u, // negative subnormal
            0x7F800000u, // +inf
        };
        for (uint32_t b = 0; b < B; ++b) {
          for (uint32_t i = 0; i < S; ++i) {
            for (uint32_t j = 0; j < S; ++j) {
              uint32_t sel = (b * 13u + i * 7u + j) % 9u;
              float v;
              if (sel < 6u) {
                memcpy(&v, &pats[sel], sizeof(v));
              } else {
                v = (float)b * 11.0f + (float)i * 0.25f - (float)j * 0.125f;
              }
              buf[((size_t)b * S + i) * S + j] = v;
            }
          }
        }
      } else {
        HashInitCtx hc = {rng_u(rng)};
        initMat3Parallel(&A, init_hash3_cb, &hc);
      }
      memcpy(ref_buf, buf, total * sizeof(float));
      Mat3 Ref = {B, S, S, S * S, S, 1u, ref_buf};
      Mat3 AT = transposeMat3(&A);

      copyMat3(&AT, &A);
      int errs = 0;
      for (uint32_t b = 0; b < B && errs < 3; ++b) {
        for (uint32_t i = 0; i < S && errs < 3; ++i) {
          for (uint32_t j = 0; j < S && errs < 3; ++j) {
            float got = get3(&A, b, i, j);
            float exp = get3(&Ref, b, j, i);
            if (!float_bit_eq(got, exp)) {
              check_fail(sq3_cases[c].name, got, exp, b, i, j);
              ++errs;
            }
          }
        }
      }

      copyMat3(&A, &AT);
      if (memcmp(buf, ref_buf, total * sizeof(float)) != 0)
        check_fail(sq3_cases[c].name, 1.0f, 0.0f, B, S, S);

      free(buf);
      free(ref_buf);
    }
  }

  // 7d. Complex 3-D overlap (Path 3 temp snapshot: stack_tmp <= 1024 AND
  // malloc > 1024).
  {
    // Same-buffer permuteMat3(2, 0, 1) -> packed (252 <= 1024 -> stack_tmp;
    // 1938 > 1024 -> malloc)
    verify_copy3_overlap_permute_samebuf("copy3_ov_perm_stack", 4, 7, 9,
                                         rng_u(rng));
    verify_copy3_overlap_permute_samebuf("copy3_ov_perm_malloc", 6, 17, 19,
                                         rng_u(rng));

    // Padded cube permuteMat3(2, 0, 1) into original padded buffer (216 <=
    // 1024 -> stack_tmp; 1331 > 1024 -> malloc)
    verify_copy3_overlap_permute_cube("copy3_ov_cube_stack", 6, 3, 7,
                                      rng_u(rng));
    verify_copy3_overlap_permute_cube("copy3_ov_cube_malloc", 11, 5, 9,
                                      rng_u(rng));

    // Overlapping copySubMat3 on transposed view (col_stride != 1, shifted
    // base -> Path 3)
    const uint32_t B = 5, M = 11, N = 13;
    float *buf = NULL;
    size_t total = 0;
    Mat3 base, T;
    make_mat3_view(B, M, N, 5, 11, 1, SENTINEL, &buf, &total, &base, &T);
    HashInitCtx hc = {rng_u(rng)};
    initMat3(&T, init_hash3_cb, &hc);
    float *ref_buf = (float *)malloc(total * sizeof(float));
    memcpy(ref_buf, buf, total * sizeof(float));
    Mat3 Ref = T;
    Ref.data = ref_buf;

    const uint32_t db = 1, dr = 2, dc = 3;
    const uint32_t sb = 0, sr = 0, sc = 0;
    const uint32_t cb = 3, ch = 7, cw = 8;
    copySubMat3(&T, db, dr, dc, &T, sb, sr, sc, cb, ch, cw);

    int errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < M && errs < 3; ++i)
        for (uint32_t j = 0; j < N && errs < 3; ++j) {
          float got = get3(&T, b, i, j);
          int in_dst = (b >= db && b < db + cb && i >= dr && i < dr + ch &&
                        j >= dc && j < dc + cw);
          float exp =
              in_dst ? get3(&Ref, sb + (b - db), sr + (i - dr), sc + (j - dc))
                     : get3(&Ref, b, i, j);
          if (!float_bit_eq(got, exp)) {
            check_fail("copy3_ov_trans_shift", got, exp, b, i, j);
            ++errs;
          }
        }
    verify_pad_sentinels3("copy3_ov_trans_shift_pad", buf, base.batch,
                          base.rows, base.cols, base.row_stride,
                          base.batch_stride, SENTINEL);
    free(buf);
    free(ref_buf);
  }

  // 7e. Single-batch (B == 1) overlapping shift and in-place transpose
  // (delegates directly to copyMat2).
  {
    verify_copy3_overlap_shift_case("copy3_b1_shift_fwd", 1, 13, 17, 5, 11, 0,
                                    0, 0, 0, 2, 3, 1, 9, 11, rng_u(rng));
    verify_copy3_overlap_shift_case("copy3_b1_shift_bwd", 1, 13, 17, 5, 11, 0,
                                    2, 3, 0, 0, 0, 1, 9, 11, rng_u(rng));

    // Square B == 1 in-place transpose
    const uint32_t S = 37;
    float *buf = NULL;
    size_t total = 0;
    Mat3 base, A;
    make_mat3_view(1, S, S, 5, 11, 0, SENTINEL, &buf, &total, &base, &A);
    HashInitCtx hc = {rng_u(rng)};
    initMat3(&A, init_hash3_cb, &hc);
    float *ref_buf = (float *)malloc(total * sizeof(float));
    memcpy(ref_buf, buf, total * sizeof(float));
    Mat3 Ref = A;
    Ref.data = ref_buf;

    Mat3 AT = transposeMat3(&A);
    copyMat3(&A, &AT);
    int errs = 0;
    for (uint32_t i = 0; i < S && errs < 3; ++i)
      for (uint32_t j = 0; j < S && errs < 3; ++j) {
        float got = get3(&A, 0, i, j);
        float exp = get3(&Ref, 0, j, i);
        if (!float_bit_eq(got, exp)) {
          check_fail("copy3_b1_trans_sq", got, exp, 0, i, j);
          ++errs;
        }
      }
    verify_pad_sentinels3("copy3_b1_trans_sq_pad", buf, base.batch, base.rows,
                          base.cols, base.row_stride, base.batch_stride,
                          SENTINEL);
    free(buf);
    free(ref_buf);

    // Non-square B == 1 overlapping transpose into same buffer
    const uint32_t M = 13, N = 19;
    size_t elems = (size_t)M * N;
    float *nbuf = (float *)malloc((elems + 1) * sizeof(float));
    fill_sentinel_buf(nbuf, elems + 1, SENTINEL);
    Mat3 Raw = {1, M, N, M * N, N, 1, nbuf};
    HashInitCtx hns = {rng_u(rng)};
    initMat3(&Raw, init_hash3_cb, &hns);
    float *nref = (float *)malloc((elems + 1) * sizeof(float));
    memcpy(nref, nbuf, (elems + 1) * sizeof(float));
    Mat3 RawRef = Raw;
    RawRef.data = nref;

    Mat3 RT = transposeMat3(&Raw); // [1, N, M]
    Mat3 Dst = {1, N, M, N * M, M, 1, nbuf};
    copyMat3(&Dst, &RT);
    errs = 0;
    for (uint32_t i = 0; i < N && errs < 3; ++i)
      for (uint32_t j = 0; j < M && errs < 3; ++j) {
        float got = get3(&Dst, 0, i, j);
        float exp = get3(&RawRef, 0, j, i);
        if (!float_bit_eq(got, exp)) {
          check_fail("copy3_b1_trans_rect", got, exp, 0, i, j);
          ++errs;
        }
      }
    if (nbuf[elems] != SENTINEL)
      check_fail("copy3_b1_trans_rect_pad", nbuf[elems], SENTINEL, 1, N, M);
    free(nbuf);
    free(nref);
  }
}

static float map_sigmoid_cb(float x, void *ctx) {
  (void)ctx;
  return 1.0f / (1.0f + expf(-x));
}

typedef struct {
  float alpha;
} LeakyReluCtx;

static float map_leaky_relu_cb(float x, void *ctx) {
  const LeakyReluCtx *c = (const LeakyReluCtx *)ctx;
  return x > 0.0f ? x : c->alpha * x;
}

typedef struct {
  float lo;
  float hi;
} ClampCtx;

static float map_clamp_cb(float x, void *ctx) {
  const ClampCtx *c = (const ClampCtx *)ctx;
  if (x < c->lo)
    return c->lo;
  if (x > c->hi)
    return c->hi;
  return x;
}

static float map_count_cb(float x, void *ctx) {
  uint32_t *calls = (uint32_t *)ctx;
  ++(*calls);
  return x + 1.0f;
}

typedef struct {
  uint32_t expected;
  int bad;
} MapOrderCtx;

static float map_order_cb(float x, void *ctx) {
  MapOrderCtx *oc = (MapOrderCtx *)ctx;
  if (x != (float)oc->expected)
    ++oc->bad;
  ++oc->expected;
  return x * 2.0f + 1.0f;
}

static void verify_map3_parallel_case(const char *name, uint32_t dB,
                                      uint32_t sB, uint32_t M, uint32_t N,
                                      uint32_t rpad, uint32_t bpad,
                                      int dst_mode, int src_mode, MatMapFn fn,
                                      void *ctx, uint64_t seed) {
  const float SENTINEL = 84321.125f;
  float *src_buf = NULL, *seq_buf = NULL, *par_buf = NULL;
  size_t src_total = 0, seq_total = 0, par_total = 0;
  Mat3 src_base, src, seq_base, seq, par_base, par;

  make_mat3_view(sB, M, N, rpad, bpad, src_mode, SENTINEL, &src_buf, &src_total,
                 &src_base, &src);
  make_mat3_view(dB, M, N, rpad, bpad, dst_mode, SENTINEL, &seq_buf, &seq_total,
                 &seq_base, &seq);
  make_mat3_view(dB, M, N, rpad, bpad, dst_mode, SENTINEL, &par_buf, &par_total,
                 &par_base, &par);

  HashInitCtx hs = {seed};
  initMat3Parallel(&src, init_hash3_cb, &hs);
  float *src_backup = (float *)malloc(src_total * sizeof(float));
  memcpy(src_backup, src_buf, src_total * sizeof(float));

  mapMat3(&seq, &src, fn, ctx);
  if (memcmp(src_buf, src_backup, src_total * sizeof(float)) != 0)
    check_fail(name, 1.0f, 0.0f, 0, 0, 0);

  mapMat3Parallel(&par, &src, fn, ctx);
  if (memcmp(src_buf, src_backup, src_total * sizeof(float)) != 0)
    check_fail(name, 2.0f, 0.0f, 0, 0, 0);

  int errs = 0;
  for (uint32_t b = 0; b < dB && errs < 3; ++b) {
    uint32_t sb = (sB == 1u) ? 0u : b;
    for (uint32_t i = 0; i < M && errs < 3; ++i) {
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        float sgot = get3(&seq, b, i, j);
        float pgot = get3(&par, b, i, j);
        float exp = fn(get3(&src, sb, i, j), ctx);
        if (!float_bit_eq(sgot, exp)) {
          check_fail(name, sgot, exp, b, i, j);
          ++errs;
        } else if (!float_bit_eq(pgot, sgot)) {
          check_fail(name, pgot, sgot, b, i, j);
          ++errs;
        }
      }
    }
  }

  verify_pad_sentinels3(name, seq_buf, seq_base.batch, seq_base.rows,
                        seq_base.cols, seq_base.row_stride,
                        seq_base.batch_stride, SENTINEL);
  verify_pad_sentinels3(name, par_buf, par_base.batch, par_base.rows,
                        par_base.cols, par_base.row_stride,
                        par_base.batch_stride, SENTINEL);

  free(src_buf);
  free(src_backup);
  free(seq_buf);
  free(par_buf);
}

static void test_map3(Rng *rng) {
  const float SENTINEL = 81234.375f;

  // 1. Zero dimensions & NULL data: callback invoked 0 times and guard
  // untouched.
  {
    const uint32_t zdims[3][3] = {{0, 5, 5}, {3, 0, 5}, {3, 5, 0}};
    for (size_t t = 0; t < 3; ++t) {
      uint32_t zb = zdims[t][0], zm = zdims[t][1], zn = zdims[t][2];
      float dguard = 321.25f;
      float sguard = -654.75f;
      Mat3 ZDst = {zb, zm, zn, 25, 5, 1, &dguard};
      Mat3 ZSrc = {zb, zm, zn, 25, 5, 1, &sguard};
      Mat3 ZNullDst = {zb, zm, zn, 25, 5, 1, NULL};
      Mat3 ZNullSrc = {zb, zm, zn, 25, 5, 1, NULL};
      Mat3 ZBcastSrc = {1, zm, zn, 25, 5, 1, NULL};

      uint32_t calls = 0;
      mapMat3(&ZDst, &ZSrc, map_count_cb, &calls);
      mapMat3(&ZNullDst, &ZNullSrc, map_count_cb, &calls);
      mapMat3(&ZNullDst, &ZBcastSrc, map_count_cb, &calls);
      if (calls != 0 || dguard != 321.25f || sguard != -654.75f)
        check_fail("mapMat3_zero", (float)calls, 0.0f, zb, zm, zn);

      calls = 0;
      mapMat3Parallel(&ZDst, &ZSrc, map_count_cb, &calls);
      mapMat3Parallel(&ZNullDst, &ZNullSrc, map_count_cb, &calls);
      mapMat3Parallel(&ZNullDst, &ZBcastSrc, map_count_cb, &calls);
      if (calls != 0 || dguard != 321.25f || sguard != -654.75f)
        check_fail("mapMat3Parallel_zero", (float)calls, 0.0f, zb, zm, zn);
    }
  }

  // 2. Core use case z0 = sigmoid(a0): verify exact sigmoid formula and
  // bit-for-bit untouched a0 on both mapMat3 and mapMat3Parallel.
  {
    const uint32_t shapes[2][3] = {{4, 13, 19}, {8, 128, 128}};
    for (size_t s = 0; s < 2; ++s) {
      uint32_t B = shapes[s][0], M = shapes[s][1], N = shapes[s][2];
      float *a_buf = NULL, *z_seq_buf = NULL, *z_par_buf = NULL;
      size_t a_total = 0, z_seq_total = 0, z_par_total = 0;
      Mat3 a_base, a0, z_seq_base, z0_seq, z_par_base, z0_par;

      make_mat3_view(B, M, N, 5, 11, 0, SENTINEL, &a_buf, &a_total, &a_base,
                     &a0);
      make_mat3_view(B, M, N, 5, 11, 0, SENTINEL, &z_seq_buf, &z_seq_total,
                     &z_seq_base, &z0_seq);
      make_mat3_view(B, M, N, 5, 11, 0, SENTINEL, &z_par_buf, &z_par_total,
                     &z_par_base, &z0_par);

      HashInitCtx ha = {rng_u(rng)};
      initMat3Parallel(&a0, init_hash3_cb, &ha);
      float *a_backup = (float *)malloc(a_total * sizeof(float));
      memcpy(a_backup, a_buf, a_total * sizeof(float));

      mapMat3(&z0_seq, &a0, map_sigmoid_cb, NULL);
      if (memcmp(a_buf, a_backup, a_total * sizeof(float)) != 0)
        check_fail("map3_sigmoid_src_seq", 1.0f, 0.0f, B, M, N);

      mapMat3Parallel(&z0_par, &a0, map_sigmoid_cb, NULL);
      if (memcmp(a_buf, a_backup, a_total * sizeof(float)) != 0)
        check_fail("map3_sigmoid_src_par", 1.0f, 0.0f, B, M, N);

      int errs = 0;
      for (uint32_t b = 0; b < B && errs < 3; ++b) {
        for (uint32_t i = 0; i < M && errs < 3; ++i) {
          for (uint32_t j = 0; j < N && errs < 3; ++j) {
            float x = get3(&a0, b, i, j);
            float ref = 1.0f / (1.0f + expf(-x));
            float gs = get3(&z0_seq, b, i, j);
            float gp = get3(&z0_par, b, i, j);
            if (!float_bit_eq(gs, ref)) {
              check_fail("map3_sigmoid_seq", gs, ref, b, i, j);
              ++errs;
            } else if (!float_bit_eq(gp, gs)) {
              check_fail("map3_sigmoid_par", gp, gs, b, i, j);
              ++errs;
            }
          }
        }
      }

      verify_pad_sentinels3("map3_sigmoid_seq_pad", z_seq_buf, z_seq_base.batch,
                            z_seq_base.rows, z_seq_base.cols,
                            z_seq_base.row_stride, z_seq_base.batch_stride,
                            SENTINEL);
      verify_pad_sentinels3("map3_sigmoid_par_pad", z_par_buf, z_par_base.batch,
                            z_par_base.rows, z_par_base.cols,
                            z_par_base.row_stride, z_par_base.batch_stride,
                            SENTINEL);

      free(a_buf);
      free(a_backup);
      free(z_seq_buf);
      free(z_par_buf);
    }
  }

  // 3. src->batch == 1 broadcast (inline, large MT [16, 128, 128], and
  // transposed).
  {
    LeakyReluCtx lrelu = {0.125f};
    verify_map3_parallel_case("map3_bcast_inline", 5, 1, 7, 13, 5, 11, 0, 0,
                              map_sigmoid_cb, NULL, rng_u(rng));
    verify_map3_parallel_case("map3_bcast_mt", 16, 1, 128, 128, 5, 11, 0, 0,
                              map_sigmoid_cb, NULL, rng_u(rng));
    verify_map3_parallel_case("map3_bcast_trans_mt", 16, 1, 100, 100, 3, 7, 1,
                              1, map_leaky_relu_cb, &lrelu, rng_u(rng));
  }

  // 4. Parameterized callbacks via ctx (leaky_relu, clamp) and ctx == NULL.
  {
    LeakyReluCtx lrelu = {0.0625f};
    ClampCtx clamp = {-0.5f, 0.375f};
    verify_map3_parallel_case("map3_leaky_relu_small", 4, 4, 11, 17, 5, 11, 0,
                              0, map_leaky_relu_cb, &lrelu, rng_u(rng));
    verify_map3_parallel_case("map3_clamp_mt", 8, 8, 128, 128, 3, 7, 0, 0,
                              map_clamp_cb, &clamp, rng_u(rng));
    verify_map3_parallel_case("map3_null_ctx_mixed_layout", 5, 5, 17, 19, 5, 11,
                              0, 1, map_sigmoid_cb, NULL, rng_u(rng));
  }

  // 5. Deterministic (batch, row, col) sequential order on mapMat3 across
  // padded, transposed, and permuteMat3(2, 0, 1) views.
  {
    const char *names[3] = {"map3_order_padded", "map3_order_trans",
                            "map3_order_perm"};
    const uint32_t B = 4, M = 6, N = 9;
    for (int mode = 0; mode < 3; ++mode) {
      float *src_buf = NULL, *dst_buf = NULL;
      size_t src_total = 0, dst_total = 0;
      Mat3 src_base, src, dst_base, dst;
      make_mat3_view(B, M, N, 5, 11, mode, SENTINEL, &src_buf, &src_total,
                     &src_base, &src);
      make_mat3_view(B, M, N, 3, 7, mode, SENTINEL, &dst_buf, &dst_total,
                     &dst_base, &dst);

      uint32_t seq = 0;
      initMat3(&src, init_seq3_cb, &seq);
      MapOrderCtx oc = {0, 0};
      mapMat3(&dst, &src, map_order_cb, &oc);

      if (oc.expected != B * M * N || oc.bad != 0)
        check_fail(names[mode], (float)oc.expected, (float)(B * M * N),
                   (uint32_t)oc.bad, M, N);
      for (uint32_t b = 0; b < B; ++b)
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j) {
            float exp = (float)((b * M + i) * N + j) * 2.0f + 1.0f;
            float got = get3(&dst, b, i, j);
            if (!float_bit_eq(got, exp))
              check_fail(names[mode], got, exp, b, i, j);
          }
      verify_pad_sentinels3(names[mode], dst_buf, dst_base.batch, dst_base.rows,
                            dst_base.cols, dst_base.row_stride,
                            dst_base.batch_stride, SENTINEL);

      free(src_buf);
      free(dst_buf);
    }
  }

  // 6. In-place transform (dst == src, src->batch == dst->batch) for both
  // mapMat3 and mapMat3Parallel on small (padded/transposed/permuted) and large
  // [8, 128, 128] views.
  {
    const struct {
      const char *name;
      uint32_t B;
      uint32_t M;
      uint32_t N;
      int mode;
    } ip_cases[] = {
        {"map3_inplace_small_padded", 4, 9, 13, 0},
        {"map3_inplace_small_trans", 4, 9, 13, 1},
        {"map3_inplace_small_perm", 4, 7, 9, 2},
        {"map3_inplace_large_mt", 8, 128, 128, 0},
    };
    LeakyReluCtx lrelu = {0.25f};
    for (size_t c = 0; c < sizeof(ip_cases) / sizeof(ip_cases[0]); ++c) {
      float *seq_buf = NULL, *par_buf = NULL;
      size_t seq_total = 0, par_total = 0;
      Mat3 seq_base, A_seq, par_base, A_par;
      make_mat3_view(ip_cases[c].B, ip_cases[c].M, ip_cases[c].N, 5, 11,
                     ip_cases[c].mode, SENTINEL, &seq_buf, &seq_total,
                     &seq_base, &A_seq);
      make_mat3_view(ip_cases[c].B, ip_cases[c].M, ip_cases[c].N, 5, 11,
                     ip_cases[c].mode, SENTINEL, &par_buf, &par_total,
                     &par_base, &A_par);

      HashInitCtx hc = {rng_u(rng)};
      initMat3Parallel(&A_seq, init_hash3_cb, &hc);
      memcpy(par_buf, seq_buf, seq_total * sizeof(float));

      float *orig_buf = (float *)malloc(seq_total * sizeof(float));
      memcpy(orig_buf, seq_buf, seq_total * sizeof(float));
      Mat3 Orig = A_seq;
      Orig.data = orig_buf;

      mapMat3(&A_seq, &A_seq, map_leaky_relu_cb, &lrelu);
      mapMat3Parallel(&A_par, &A_par, map_leaky_relu_cb, &lrelu);

      int errs = 0;
      for (uint32_t b = 0; b < ip_cases[c].B && errs < 3; ++b)
        for (uint32_t i = 0; i < ip_cases[c].M && errs < 3; ++i)
          for (uint32_t j = 0; j < ip_cases[c].N && errs < 3; ++j) {
            float exp = map_leaky_relu_cb(get3(&Orig, b, i, j), &lrelu);
            float gs = get3(&A_seq, b, i, j);
            float gp = get3(&A_par, b, i, j);
            if (!float_bit_eq(gs, exp)) {
              check_fail(ip_cases[c].name, gs, exp, b, i, j);
              ++errs;
            } else if (!float_bit_eq(gp, gs)) {
              check_fail(ip_cases[c].name, gp, gs, b, i, j);
              ++errs;
            }
          }
      verify_pad_sentinels3(ip_cases[c].name, seq_buf, seq_base.batch,
                            seq_base.rows, seq_base.cols, seq_base.row_stride,
                            seq_base.batch_stride, SENTINEL);
      verify_pad_sentinels3(ip_cases[c].name, par_buf, par_base.batch,
                            par_base.rows, par_base.cols, par_base.row_stride,
                            par_base.batch_stride, SENTINEL);

      free(seq_buf);
      free(par_buf);
      free(orig_buf);
    }
  }

  // 7. Bit-exact equality between mapMat3 and mapMat3Parallel across small
  // inline, [8, 128, 128] (>64K), [16, 200, 200] (>512K), wide-short
  // [2, 4, 20000], padded, transposed, and permuteMat3(2, 0, 1) [8, 100, 100]
  // views with sentinel checks.
  {
    ClampCtx clamp = {-0.75f, 0.75f};
    verify_map3_parallel_case("mapPar_small_inline", 3, 3, 7, 11, 0, 0, 0, 0,
                              map_sigmoid_cb, NULL, rng_u(rng));
    verify_map3_parallel_case("mapPar_mt_64k", 8, 8, 128, 128, 0, 0, 0, 0,
                              map_sigmoid_cb, NULL, rng_u(rng));
    verify_map3_parallel_case("mapPar_mt_512k", 16, 16, 200, 200, 0, 0, 0, 0,
                              map_sigmoid_cb, NULL, rng_u(rng));
    verify_map3_parallel_case("mapPar_wide_short", 2, 2, 4, 20000, 3, 5, 0, 0,
                              map_clamp_cb, &clamp, rng_u(rng));
    verify_map3_parallel_case("mapPar_padded_mt", 8, 8, 100, 100, 5, 11, 0, 0,
                              map_sigmoid_cb, NULL, rng_u(rng));
    verify_map3_parallel_case("mapPar_trans_mt", 8, 8, 100, 100, 5, 11, 1, 1,
                              map_sigmoid_cb, NULL, rng_u(rng));
    verify_map3_parallel_case("mapPar_perm_mt", 8, 8, 100, 100, 3, 7, 2, 2,
                              map_sigmoid_cb, NULL, rng_u(rng));
  }
}

static void check_submat3_sentinels(const char *name, const float *buf,
                                    uint32_t p_B, uint32_t p_M, uint32_t p_rs,
                                    uint32_t p_bs, size_t total, uint32_t b0,
                                    uint32_t r0, uint32_t c0, uint32_t bb,
                                    uint32_t hh, uint32_t ww, float sentinel) {
  int errs = 0;
  for (size_t idx = 0; idx < total && errs < 3; ++idx) {
    int inside = 0;
    if (idx < (size_t)p_B * p_bs) {
      uint32_t b = (uint32_t)(idx / p_bs);
      uint32_t rem = (uint32_t)(idx % p_bs);
      if (rem < p_M * p_rs) {
        uint32_t r = rem / p_rs;
        uint32_t c = rem % p_rs;
        if (b >= b0 && b < b0 + bb && r >= r0 && r < r0 + hh && c >= c0 &&
            c < c0 + ww)
          inside = 1;
      }
    }
    if (!inside && !float_bit_eq(buf[idx], sentinel)) {
      check_fail(name, buf[idx], sentinel, (uint32_t)(idx / p_bs),
                 (uint32_t)((idx % p_bs) / p_rs),
                 (uint32_t)((idx % p_bs) % p_rs));
      ++errs;
    }
  }
}

static void test_submat3_composition(Rng *rng) {
  const float SENT_A = 11111.125f;
  const float SENT_B = 22222.25f;
  const float SENT_C = 33333.375f;
  const float SENT_D = 44444.5f;
  const float SENT_E = 55555.625f;

  // 1) Row-major padded parent Mat3 tensors [8, 28, 32] with non-zero-offset
  //    3-D sub-views (including batch == 1 broadcast subD).
  {
    const uint32_t P_B = 8u, P_M = 28u, P_N = 32u;
    const uint32_t P_RS = P_N + 5u;
    const uint32_t P_BS = P_M * P_RS + 11u;
    const size_t P_TOTAL = (size_t)(P_B + 1u) * P_BS + 1u;

    const uint32_t B = 4u, M = 13u, N = 11u, K = 15u;
    const float tol_mul = 1e-4f * (1.0f + sqrtf((float)K) * 2.0f);
    const float tol_gemm = 1e-4f * (1.0f + sqrtf((float)K) * 2.5f);

    float *a_buf = (float *)malloc(P_TOTAL * sizeof(float));
    float *b_buf = (float *)malloc(P_TOTAL * sizeof(float));
    float *c_buf = (float *)malloc(P_TOTAL * sizeof(float));
    float *d_buf = (float *)malloc(P_TOTAL * sizeof(float));
    float *d_bak = (float *)malloc(P_TOTAL * sizeof(float));
    float *e_buf = (float *)malloc(P_TOTAL * sizeof(float));
    float *e_bak = (float *)malloc(P_TOTAL * sizeof(float));
    double *ref = (double *)calloc((size_t)B * M * N, sizeof(double));

    fill_sentinel_buf(a_buf, P_TOTAL, SENT_A);
    fill_sentinel_buf(b_buf, P_TOTAL, SENT_B);
    fill_sentinel_buf(c_buf, P_TOTAL, SENT_C);
    fill_sentinel_buf(d_buf, P_TOTAL, SENT_D);
    fill_sentinel_buf(e_buf, P_TOTAL, SENT_E);

    Mat3 A_p = {P_B, P_M, P_N, P_BS, P_RS, 1u, a_buf};
    Mat3 B_p = {P_B, P_M, P_N, P_BS, P_RS, 1u, b_buf};
    Mat3 C_p = {P_B, P_M, P_N, P_BS, P_RS, 1u, c_buf};
    Mat3 D_p = {P_B, P_M, P_N, P_BS, P_RS, 1u, d_buf};
    Mat3 E_p = {P_B, P_M, P_N, P_BS, P_RS, 1u, e_buf};

    Mat3 subA = subMat3(&A_p, 2u, 3u, 5u, B, M, K);
    Mat3 subB = subMat3(&B_p, 1u, 4u, 2u, B, K, N);
    Mat3 subC = subMat3(&C_p, 3u, 5u, 6u, B, M, N);
    Mat3 subD = subMat3(&D_p, 0u, 2u, 4u, 1u, M, N);
    Mat3 subE = subMat3(&E_p, 1u, 6u, 7u, B, M, N);

    // 1a) fillMat3 on subC
    fillMat3(&subC, 2.5f);
    for (uint32_t b = 0; b < B; ++b) {
      for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
          float got = get3(&subC, b, i, j);
          if (!float_bit_eq(got, 2.5f) ||
              !float_bit_eq(get3(&C_p, 3u + b, 5u + i, 6u + j), 2.5f)) {
            check_fail("sub3_fill", got, 2.5f, b, i, j);
            break;
          }
        }
      }
    }
    check_submat3_sentinels("sub3_fill_sent", c_buf, P_B, P_M, P_RS, P_BS,
                            P_TOTAL, 3u, 5u, 6u, B, M, N, SENT_C);

    // 1b) initMat3 on subA & subD, initMat3Parallel on subB & subE
    HashInitCtx hcA = {rng_u(rng)};
    HashInitCtx hcB = {rng_u(rng)};
    HashInitCtx hcD = {rng_u(rng)};
    HashInitCtx hcE = {rng_u(rng)};
    initMat3(&subA, init_hash3_cb, &hcA);
    initMat3Parallel(&subB, init_hash3_cb, &hcB);
    initMat3(&subD, init_hash3_cb, &hcD);
    initMat3Parallel(&subE, init_hash3_cb, &hcE);

    for (uint32_t b = 0; b < B; ++b)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t k = 0; k < K; ++k) {
          float exp = init_hash3_cb(b, i, k, &hcA);
          if (!float_bit_eq(get3(&subA, b, i, k), exp)) {
            check_fail("sub3_initA", get3(&subA, b, i, k), exp, b, i, k);
            break;
          }
        }
    for (uint32_t b = 0; b < B; ++b)
      for (uint32_t k = 0; k < K; ++k)
        for (uint32_t j = 0; j < N; ++j) {
          float exp = init_hash3_cb(b, k, j, &hcB);
          if (!float_bit_eq(get3(&subB, b, k, j), exp)) {
            check_fail("sub3_initB_par", get3(&subB, b, k, j), exp, b, k, j);
            break;
          }
        }
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t j = 0; j < N; ++j) {
        float exp = init_hash3_cb(0u, i, j, &hcD);
        if (!float_bit_eq(get3(&subD, 0u, i, j), exp)) {
          check_fail("sub3_initD", get3(&subD, 0u, i, j), exp, 0u, i, j);
          break;
        }
      }
    check_submat3_sentinels("sub3_initA_sent", a_buf, P_B, P_M, P_RS, P_BS,
                            P_TOTAL, 2u, 3u, 5u, B, M, K, SENT_A);
    check_submat3_sentinels("sub3_initB_sent", b_buf, P_B, P_M, P_RS, P_BS,
                            P_TOTAL, 1u, 4u, 2u, B, K, N, SENT_B);
    check_submat3_sentinels("sub3_initD_sent", d_buf, P_B, P_M, P_RS, P_BS,
                            P_TOTAL, 0u, 2u, 4u, 1u, M, N, SENT_D);
    check_submat3_sentinels("sub3_initE_sent", e_buf, P_B, P_M, P_RS, P_BS,
                            P_TOTAL, 1u, 6u, 7u, B, M, N, SENT_E);
    memcpy(d_bak, d_buf, P_TOTAL * sizeof(float));
    memcpy(e_bak, e_buf, P_TOTAL * sizeof(float));

    // 1c) mulMat3 & gemmMat3 (broadcast subD, full-batch subE, in-place D == C)
    fillMat3(&subC, NAN);
    ref_gemm3(ref, &subA, &subB, 1.0f, NULL, 0.0f, B, M, N, K);
    mulMat3(&subC, &subA, &subB);
    int errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < M && errs < 3; ++i)
        for (uint32_t j = 0; j < N && errs < 3; ++j) {
          float got = get3(&subC, b, i, j);
          float exp = (float)ref[((size_t)b * M + i) * N + j];
          if (!finite_close(got, exp, tol_mul)) {
            check_fail("sub3_mul", got, exp, b, i, j);
            ++errs;
          }
        }
    check_submat3_sentinels("sub3_mul_sent", c_buf, P_B, P_M, P_RS, P_BS,
                            P_TOTAL, 3u, 5u, 6u, B, M, N, SENT_C);

    ref_gemm3(ref, &subA, &subB, 1.5f, &subD, -0.5f, B, M, N, K);
    gemmMat3(&subC, &subA, &subB, 1.5f, &subD, -0.5f);
    errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < M && errs < 3; ++i)
        for (uint32_t j = 0; j < N && errs < 3; ++j) {
          float got = get3(&subC, b, i, j);
          float exp = (float)ref[((size_t)b * M + i) * N + j];
          if (!finite_close(got, exp, tol_gemm)) {
            check_fail("sub3_gemm_bcastD", got, exp, b, i, j);
            ++errs;
          }
        }
    check_submat3_sentinels("sub3_gemm_bcastD_sent", c_buf, P_B, P_M, P_RS,
                            P_BS, P_TOTAL, 3u, 5u, 6u, B, M, N, SENT_C);
    if (memcmp(d_buf, d_bak, P_TOTAL * sizeof(float)) != 0)
      check_fail("sub3_gemm_bcastD_src", 1.0f, 0.0f, 0, 0, 0);

    ref_gemm3(ref, &subA, &subB, -0.75f, &subE, 0.5f, B, M, N, K);
    gemmMat3(&subC, &subA, &subB, -0.75f, &subE, 0.5f);
    errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < M && errs < 3; ++i)
        for (uint32_t j = 0; j < N && errs < 3; ++j) {
          float got = get3(&subC, b, i, j);
          float exp = (float)ref[((size_t)b * M + i) * N + j];
          if (!finite_close(got, exp, tol_gemm)) {
            check_fail("sub3_gemm_fullE", got, exp, b, i, j);
            ++errs;
          }
        }
    check_submat3_sentinels("sub3_gemm_fullE_sent", c_buf, P_B, P_M, P_RS, P_BS,
                            P_TOTAL, 3u, 5u, 6u, B, M, N, SENT_C);

    ref_gemm3(ref, &subA, &subB, 0.5f, &subC, 0.25f, B, M, N, K);
    gemmMat3(&subC, &subA, &subB, 0.5f, &subC, 0.25f);
    errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < M && errs < 3; ++i)
        for (uint32_t j = 0; j < N && errs < 3; ++j) {
          float got = get3(&subC, b, i, j);
          float exp = (float)ref[((size_t)b * M + i) * N + j];
          if (!finite_close(got, exp, tol_gemm)) {
            check_fail("sub3_gemm_inplace", got, exp, b, i, j);
            ++errs;
          }
        }
    check_submat3_sentinels("sub3_gemm_inplace_sent", c_buf, P_B, P_M, P_RS,
                            P_BS, P_TOTAL, 3u, 5u, 6u, B, M, N, SENT_C);

    // 1d) addMat3, addMat3InPlace, axpyMat3 (with broadcast subD and full subE)
    addMat3(&subC, &subE, &subD);
    errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < M && errs < 3; ++i)
        for (uint32_t j = 0; j < N && errs < 3; ++j) {
          float exp = get3(&subE, b, i, j) + get3(&subD, 0u, i, j);
          float got = get3(&subC, b, i, j);
          if (!finite_close(got, exp, 1e-6f)) {
            check_fail("sub3_add_bcast", got, exp, b, i, j);
            ++errs;
          }
        }
    check_submat3_sentinels("sub3_add_bcast_sent", c_buf, P_B, P_M, P_RS, P_BS,
                            P_TOTAL, 3u, 5u, 6u, B, M, N, SENT_C);

    addMat3InPlace(&subC, &subD);
    errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < M && errs < 3; ++i)
        for (uint32_t j = 0; j < N && errs < 3; ++j) {
          float exp = get3(&subE, b, i, j) + 2.0f * get3(&subD, 0u, i, j);
          float got = get3(&subC, b, i, j);
          if (!finite_close(got, exp, 1e-5f)) {
            check_fail("sub3_add_inplace_bcast", got, exp, b, i, j);
            ++errs;
          }
        }
    check_submat3_sentinels("sub3_add_inplace_sent", c_buf, P_B, P_M, P_RS,
                            P_BS, P_TOTAL, 3u, 5u, 6u, B, M, N, SENT_C);

    axpyMat3(&subC, -0.25f, &subD);
    errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < M && errs < 3; ++i)
        for (uint32_t j = 0; j < N && errs < 3; ++j) {
          float exp = get3(&subE, b, i, j) + 1.75f * get3(&subD, 0u, i, j);
          float got = get3(&subC, b, i, j);
          if (!finite_close(got, exp, 1e-5f)) {
            check_fail("sub3_axpy_bcast", got, exp, b, i, j);
            ++errs;
          }
        }
    check_submat3_sentinels("sub3_axpy_sent", c_buf, P_B, P_M, P_RS, P_BS,
                            P_TOTAL, 3u, 5u, 6u, B, M, N, SENT_C);

    addMat3(&subC, &subD, &subD);
    errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < M && errs < 3; ++i)
        for (uint32_t j = 0; j < N && errs < 3; ++j) {
          float exp = 2.0f * get3(&subD, 0u, i, j);
          float got = get3(&subC, b, i, j);
          if (!finite_close(got, exp, 1e-6f)) {
            check_fail("sub3_add_dd_bcast", got, exp, b, i, j);
            ++errs;
          }
        }
    check_submat3_sentinels("sub3_add_dd_sent", c_buf, P_B, P_M, P_RS, P_BS,
                            P_TOTAL, 3u, 5u, 6u, B, M, N, SENT_C);

    // 1e) mapMat3 & mapMat3Parallel (broadcast subD and full-batch subE)
    mapMat3(&subC, &subD, map_sigmoid_cb, NULL);
    errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < M && errs < 3; ++i)
        for (uint32_t j = 0; j < N && errs < 3; ++j) {
          float exp = map_sigmoid_cb(get3(&subD, 0u, i, j), NULL);
          float got = get3(&subC, b, i, j);
          if (!float_bit_eq(got, exp)) {
            check_fail("sub3_map_bcast", got, exp, b, i, j);
            ++errs;
          }
        }
    check_submat3_sentinels("sub3_map_bcast_sent", c_buf, P_B, P_M, P_RS, P_BS,
                            P_TOTAL, 3u, 5u, 6u, B, M, N, SENT_C);

    fillMat3(&subC, -99.0f);
    mapMat3Parallel(&subC, &subD, map_sigmoid_cb, NULL);
    errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < M && errs < 3; ++i)
        for (uint32_t j = 0; j < N && errs < 3; ++j) {
          float exp = map_sigmoid_cb(get3(&subD, 0u, i, j), NULL);
          float got = get3(&subC, b, i, j);
          if (!float_bit_eq(got, exp)) {
            check_fail("sub3_map_par_bcast", got, exp, b, i, j);
            ++errs;
          }
        }
    check_submat3_sentinels("sub3_map_par_bcast_sent", c_buf, P_B, P_M, P_RS,
                            P_BS, P_TOTAL, 3u, 5u, 6u, B, M, N, SENT_C);

    mapMat3(&subC, &subE, map_sigmoid_cb, NULL);
    errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < M && errs < 3; ++i)
        for (uint32_t j = 0; j < N && errs < 3; ++j) {
          float exp = map_sigmoid_cb(get3(&subE, b, i, j), NULL);
          float got = get3(&subC, b, i, j);
          if (!float_bit_eq(got, exp)) {
            check_fail("sub3_map_full", got, exp, b, i, j);
            ++errs;
          }
        }
    check_submat3_sentinels("sub3_map_full_sent", c_buf, P_B, P_M, P_RS, P_BS,
                            P_TOTAL, 3u, 5u, 6u, B, M, N, SENT_C);

    fillMat3(&subC, -99.0f);
    mapMat3Parallel(&subC, &subE, map_sigmoid_cb, NULL);
    errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < M && errs < 3; ++i)
        for (uint32_t j = 0; j < N && errs < 3; ++j) {
          float exp = map_sigmoid_cb(get3(&subE, b, i, j), NULL);
          float got = get3(&subC, b, i, j);
          if (!float_bit_eq(got, exp)) {
            check_fail("sub3_map_par_full", got, exp, b, i, j);
            ++errs;
          }
        }
    check_submat3_sentinels("sub3_map_par_full_sent", c_buf, P_B, P_M, P_RS,
                            P_BS, P_TOTAL, 3u, 5u, 6u, B, M, N, SENT_C);

    if (memcmp(d_buf, d_bak, P_TOTAL * sizeof(float)) != 0)
      check_fail("sub3_d_untouched", 1.0f, 0.0f, 0, 0, 0);
    if (memcmp(e_buf, e_bak, P_TOTAL * sizeof(float)) != 0)
      check_fail("sub3_e_untouched", 1.0f, 0.0f, 0, 0, 0);

    free(a_buf);
    free(b_buf);
    free(c_buf);
    free(d_buf);
    free(d_bak);
    free(e_buf);
    free(e_bak);
    free(ref);
  }

  // 2) Chained subMat3(permuteMat3(...)) composition:
  //    raw parents [28, 32, 8] -> permuteMat3(2, 0, 1) -> logical [8, 28, 32]
  //    with double non-1 strides (row_stride != 1 && col_stride != 1).
  {
    const uint32_t RAW_B = 28u, RAW_M = 32u, RAW_N = 8u;
    const uint32_t RAW_RS = RAW_N + 3u;
    const uint32_t RAW_BS = RAW_M * RAW_RS + 7u;
    const size_t RAW_TOTAL = (size_t)(RAW_B + 1u) * RAW_BS + 1u;

    const uint32_t B = 4u, M = 13u, N = 11u, K = 15u;
    const float tol_mul = 1e-4f * (1.0f + sqrtf((float)K) * 2.0f);
    const float tol_gemm = 1e-4f * (1.0f + sqrtf((float)K) * 2.5f);

    float *a_raw = (float *)malloc(RAW_TOTAL * sizeof(float));
    float *b_raw = (float *)malloc(RAW_TOTAL * sizeof(float));
    float *c_raw = (float *)malloc(RAW_TOTAL * sizeof(float));
    float *d_raw = (float *)malloc(RAW_TOTAL * sizeof(float));
    float *d_bak = (float *)malloc(RAW_TOTAL * sizeof(float));
    double *ref = (double *)calloc((size_t)B * M * N, sizeof(double));

    fill_sentinel_buf(a_raw, RAW_TOTAL, SENT_A);
    fill_sentinel_buf(b_raw, RAW_TOTAL, SENT_B);
    fill_sentinel_buf(c_raw, RAW_TOTAL, SENT_C);
    fill_sentinel_buf(d_raw, RAW_TOTAL, SENT_D);

    Mat3 A_r = {RAW_B, RAW_M, RAW_N, RAW_BS, RAW_RS, 1u, a_raw};
    Mat3 B_r = {RAW_B, RAW_M, RAW_N, RAW_BS, RAW_RS, 1u, b_raw};
    Mat3 C_r = {RAW_B, RAW_M, RAW_N, RAW_BS, RAW_RS, 1u, c_raw};
    Mat3 D_r = {RAW_B, RAW_M, RAW_N, RAW_BS, RAW_RS, 1u, d_raw};

    Mat3 PA = permuteMat3(&A_r, 2u, 0u, 1u);
    Mat3 PB = permuteMat3(&B_r, 2u, 0u, 1u);
    Mat3 PC = permuteMat3(&C_r, 2u, 0u, 1u);
    Mat3 PD = permuteMat3(&D_r, 2u, 0u, 1u);

    Mat3 pSubA = subMat3(&PA, 2u, 3u, 5u, B, M, K);
    Mat3 pSubB = subMat3(&PB, 1u, 4u, 2u, B, K, N);
    Mat3 pSubC = subMat3(&PC, 3u, 5u, 6u, B, M, N);
    Mat3 pSubD = subMat3(&PD, 0u, 2u, 4u, 1u, M, N);

    // Under permuteMat3(2, 0, 1), logical (b0..b0+bb, r0..r0+hh, c0..c0+ww)
    // maps to raw (r0..r0+hh, c0..c0+ww, b0..b0+bb).
    fillMat3(&pSubC, 2.5f);
    for (uint32_t b = 0; b < B; ++b)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j)
          if (!float_bit_eq(get3(&pSubC, b, i, j), 2.5f) ||
              !float_bit_eq(get3(&C_r, 5u + i, 6u + j, 3u + b), 2.5f)) {
            check_fail("sub3_perm_fill", get3(&pSubC, b, i, j), 2.5f, b, i, j);
            break;
          }
    check_submat3_sentinels("sub3_perm_fill_sent", c_raw, RAW_B, RAW_M, RAW_RS,
                            RAW_BS, RAW_TOTAL, 5u, 6u, 3u, M, N, B, SENT_C);

    HashInitCtx hcA = {rng_u(rng)};
    HashInitCtx hcB = {rng_u(rng)};
    HashInitCtx hcD = {rng_u(rng)};
    initMat3(&pSubA, init_hash3_cb, &hcA);
    initMat3Parallel(&pSubB, init_hash3_cb, &hcB);
    initMat3(&pSubD, init_hash3_cb, &hcD);
    check_submat3_sentinels("sub3_perm_initA_sent", a_raw, RAW_B, RAW_M, RAW_RS,
                            RAW_BS, RAW_TOTAL, 3u, 5u, 2u, M, K, B, SENT_A);
    check_submat3_sentinels("sub3_perm_initB_sent", b_raw, RAW_B, RAW_M, RAW_RS,
                            RAW_BS, RAW_TOTAL, 4u, 2u, 1u, K, N, B, SENT_B);
    check_submat3_sentinels("sub3_perm_initD_sent", d_raw, RAW_B, RAW_M, RAW_RS,
                            RAW_BS, RAW_TOTAL, 2u, 4u, 0u, M, N, 1u, SENT_D);
    memcpy(d_bak, d_raw, RAW_TOTAL * sizeof(float));

    fillMat3(&pSubC, NAN);
    ref_gemm3(ref, &pSubA, &pSubB, 1.0f, NULL, 0.0f, B, M, N, K);
    mulMat3(&pSubC, &pSubA, &pSubB);
    int errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < M && errs < 3; ++i)
        for (uint32_t j = 0; j < N && errs < 3; ++j) {
          float got = get3(&pSubC, b, i, j);
          float exp = (float)ref[((size_t)b * M + i) * N + j];
          if (!finite_close(got, exp, tol_mul)) {
            check_fail("sub3_perm_mul", got, exp, b, i, j);
            ++errs;
          }
        }
    check_submat3_sentinels("sub3_perm_mul_sent", c_raw, RAW_B, RAW_M, RAW_RS,
                            RAW_BS, RAW_TOTAL, 5u, 6u, 3u, M, N, B, SENT_C);

    ref_gemm3(ref, &pSubA, &pSubB, 1.5f, &pSubD, -0.5f, B, M, N, K);
    gemmMat3(&pSubC, &pSubA, &pSubB, 1.5f, &pSubD, -0.5f);
    errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < M && errs < 3; ++i)
        for (uint32_t j = 0; j < N && errs < 3; ++j) {
          float got = get3(&pSubC, b, i, j);
          float exp = (float)ref[((size_t)b * M + i) * N + j];
          if (!finite_close(got, exp, tol_gemm)) {
            check_fail("sub3_perm_gemm", got, exp, b, i, j);
            ++errs;
          }
        }
    check_submat3_sentinels("sub3_perm_gemm_sent", c_raw, RAW_B, RAW_M, RAW_RS,
                            RAW_BS, RAW_TOTAL, 5u, 6u, 3u, M, N, B, SENT_C);

    addMat3(&pSubC, &pSubD, &pSubD);
    addMat3InPlace(&pSubC, &pSubD);
    axpyMat3(&pSubC, -0.25f, &pSubD);
    errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < M && errs < 3; ++i)
        for (uint32_t j = 0; j < N && errs < 3; ++j) {
          float exp = 2.75f * get3(&pSubD, 0u, i, j);
          float got = get3(&pSubC, b, i, j);
          if (!finite_close(got, exp, 1e-5f)) {
            check_fail("sub3_perm_ew", got, exp, b, i, j);
            ++errs;
          }
        }
    check_submat3_sentinels("sub3_perm_ew_sent", c_raw, RAW_B, RAW_M, RAW_RS,
                            RAW_BS, RAW_TOTAL, 5u, 6u, 3u, M, N, B, SENT_C);

    mapMat3(&pSubC, &pSubD, map_sigmoid_cb, NULL);
    errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < M && errs < 3; ++i)
        for (uint32_t j = 0; j < N && errs < 3; ++j) {
          float exp = map_sigmoid_cb(get3(&pSubD, 0u, i, j), NULL);
          float got = get3(&pSubC, b, i, j);
          if (!float_bit_eq(got, exp)) {
            check_fail("sub3_perm_map", got, exp, b, i, j);
            ++errs;
          }
        }
    check_submat3_sentinels("sub3_perm_map_sent", c_raw, RAW_B, RAW_M, RAW_RS,
                            RAW_BS, RAW_TOTAL, 5u, 6u, 3u, M, N, B, SENT_C);

    fillMat3(&pSubC, -99.0f);
    mapMat3Parallel(&pSubC, &pSubD, map_sigmoid_cb, NULL);
    errs = 0;
    for (uint32_t b = 0; b < B && errs < 3; ++b)
      for (uint32_t i = 0; i < M && errs < 3; ++i)
        for (uint32_t j = 0; j < N && errs < 3; ++j) {
          float exp = map_sigmoid_cb(get3(&pSubD, 0u, i, j), NULL);
          float got = get3(&pSubC, b, i, j);
          if (!float_bit_eq(got, exp)) {
            check_fail("sub3_perm_map_par", got, exp, b, i, j);
            ++errs;
          }
        }
    check_submat3_sentinels("sub3_perm_map_par_sent", c_raw, RAW_B, RAW_M,
                            RAW_RS, RAW_BS, RAW_TOTAL, 5u, 6u, 3u, M, N, B,
                            SENT_C);
    if (memcmp(d_raw, d_bak, RAW_TOTAL * sizeof(float)) != 0)
      check_fail("sub3_perm_d_untouched", 1.0f, 0.0f, 0, 0, 0);

    free(a_raw);
    free(b_raw);
    free(c_raw);
    free(d_raw);
    free(d_bak);
    free(ref);
  }

  // 3) Multi-threaded threshold subMat3 (> 64K elements) for initMat3Parallel
  //    and mapMat3Parallel with surrounding parent sentinel checks.
  {
    const uint32_t MP_B = 10u, MP_M = 108u, MP_N = 112u;
    const uint32_t MP_RS = MP_N + 5u;
    const uint32_t MP_BS = MP_M * MP_RS + 11u;
    const size_t MP_TOT = (size_t)(MP_B + 1u) * MP_BS + 1u;
    const uint32_t SB = 8u, SM = 100u, SN = 100u;

    float *ms_buf = (float *)malloc(MP_TOT * sizeof(float));
    float *ms_bak = (float *)malloc(MP_TOT * sizeof(float));
    float *md_buf = (float *)malloc(MP_TOT * sizeof(float));
    fill_sentinel_buf(ms_buf, MP_TOT, SENT_A);
    fill_sentinel_buf(md_buf, MP_TOT, SENT_C);

    Mat3 ms_parent = {MP_B, MP_M, MP_N, MP_BS, MP_RS, 1u, ms_buf};
    Mat3 md_parent = {MP_B, MP_M, MP_N, MP_BS, MP_RS, 1u, md_buf};
    Mat3 mt_src = subMat3(&ms_parent, 1u, 4u, 6u, SB, SM, SN);
    Mat3 mt_dst = subMat3(&md_parent, 1u, 5u, 7u, SB, SM, SN);

    HashInitCtx hcMt = {rng_u(rng)};
    initMat3Parallel(&mt_src, init_hash3_cb, &hcMt);
    check_submat3_sentinels("sub3_mt_init_sent", ms_buf, MP_B, MP_M, MP_RS,
                            MP_BS, MP_TOT, 1u, 4u, 6u, SB, SM, SN, SENT_A);
    memcpy(ms_bak, ms_buf, MP_TOT * sizeof(float));

    fillMat3(&mt_dst, -3.25f);
    check_submat3_sentinels("sub3_mt_fill_sent", md_buf, MP_B, MP_M, MP_RS,
                            MP_BS, MP_TOT, 1u, 5u, 7u, SB, SM, SN, SENT_C);

    mapMat3Parallel(&mt_dst, &mt_src, map_sigmoid_cb, NULL);
    int errs = 0;
    for (uint32_t b = 0; b < SB && errs < 3; ++b)
      for (uint32_t i = 0; i < SM && errs < 3; ++i)
        for (uint32_t j = 0; j < SN && errs < 3; ++j) {
          float exp = map_sigmoid_cb(init_hash3_cb(b, i, j, &hcMt), NULL);
          float got = get3(&mt_dst, b, i, j);
          if (!float_bit_eq(got, exp)) {
            check_fail("sub3_mt_map_par", got, exp, b, i, j);
            ++errs;
          }
        }
    if (memcmp(ms_buf, ms_bak, MP_TOT * sizeof(float)) != 0)
      check_fail("sub3_mt_map_par_src", 1.0f, 0.0f, 0, 0, 0);
    check_submat3_sentinels("sub3_mt_map_par_sent", md_buf, MP_B, MP_M, MP_RS,
                            MP_BS, MP_TOT, 1u, 5u, 7u, SB, SM, SN, SENT_C);

    free(ms_buf);
    free(ms_bak);
    free(md_buf);
  }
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
  if (!finite_close((double)got, ref, tol)) {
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

static void verify_gemm3_tight_case(const char *name, uint32_t batch,
                                    uint32_t M, uint32_t N, uint32_t K,
                                    uint32_t ba, uint32_t bb, uint32_t bd,
                                    int transA, int transB, int transC,
                                    int transD, int d_mode, float alpha,
                                    float beta, Rng *rng) {
  uint32_t a_rows = transA ? K : M;
  uint32_t a_cols = transA ? M : K;
  size_t a_n = (size_t)ba * a_rows * a_cols;
  float *a_buf = (float *)malloc(a_n * sizeof(float));

  uint32_t b_rows = transB ? N : K;
  uint32_t b_cols = transB ? K : N;
  size_t b_n = (size_t)bb * b_rows * b_cols;
  float *b_buf = (float *)malloc(b_n * sizeof(float));

  uint32_t c_rows = transC ? N : M;
  uint32_t c_cols = transC ? M : N;
  size_t c_n = (size_t)batch * c_rows * c_cols;
  float *c_buf = (float *)malloc(c_n * sizeof(float));

  uint32_t d_rows = transD ? N : M;
  uint32_t d_cols = transD ? M : N;
  size_t d_n = (d_mode == 1) ? (size_t)bd * d_rows * d_cols : 0u;
  float *d_buf = (d_mode == 1) ? (float *)malloc(d_n * sizeof(float)) : NULL;
  float *c_init = (d_mode == 2) ? (float *)malloc(c_n * sizeof(float)) : NULL;

  Mat3 A_base = {ba, a_rows, a_cols, a_rows * a_cols, a_cols, 1u, a_buf};
  Mat3 B_base = {bb, b_rows, b_cols, b_rows * b_cols, b_cols, 1u, b_buf};
  Mat3 C_base = {batch, c_rows, c_cols, c_rows * c_cols, c_cols, 1u, c_buf};
  Mat3 D_base = {bd, d_rows, d_cols, d_rows * d_cols, d_cols, 1u, d_buf};

  fill_rand3(&A_base, rng);
  fill_rand3(&B_base, rng);
  if (d_mode == 1)
    fill_rand3(&D_base, rng);

  Mat3 A = transA ? transposeMat3(&A_base) : A_base;
  Mat3 B = transB ? transposeMat3(&B_base) : B_base;
  Mat3 C = transC ? transposeMat3(&C_base) : C_base;
  Mat3 D = transD ? transposeMat3(&D_base) : D_base;
  Mat3 C_init_base = {batch,  c_rows, c_cols, c_rows * c_cols,
                      c_cols, 1u,     c_init};
  Mat3 C_init = transC ? transposeMat3(&C_init_base) : C_init_base;

  if (d_mode == 2) {
    fill_rand3(&C, rng);
    memcpy(c_init, c_buf, c_n * sizeof(float));
  } else if (beta == 0.0f) {
    fillMat3(&C, NAN);
  }

  const Mat3 *D_ptr = (d_mode == 0) ? NULL : (d_mode == 2 ? &C : &D);
  const Mat3 *D_ref = (d_mode == 0) ? NULL : (d_mode == 2 ? &C_init : &D);

  if (alpha == 1.0f && d_mode == 0 && beta == 0.0f)
    mulMat3(&C, &A, &B);
  else
    gemmMat3(&C, &A, &B, alpha, D_ptr, beta);

  verify_gemm3_all_higham(name, &C, &A, &B, alpha, D_ref, beta, batch, M, N, K);

  free(a_buf);
  free(b_buf);
  free(c_buf);
  free(d_buf);
  free(c_init);
}

static void test_gemm3_tight_boundaries(Rng *rng) {
  const int trans_combos[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
  const char *trans_names[4] = {"NN", "NT", "TN", "TT"};

  // 1. Mode 1 (broadcast B[1]): pad=0 tight allocations hugging AVX2 6x16 and
  //    K 4/8-step unroll boundaries across NN/NT/TN/TT, C^T, and alpha != 1.
  const uint32_t m1_shapes[][4] = {
      {6u, 5u, 15u, 3u},  {8u, 6u, 16u, 4u},   {8u, 7u, 17u, 5u},
      {8u, 12u, 32u, 8u}, {10u, 13u, 33u, 9u}, {6u, 18u, 33u, 17u},
  };
  for (size_t s = 0; s < sizeof(m1_shapes) / sizeof(m1_shapes[0]); ++s) {
    uint32_t B = m1_shapes[s][0], M = m1_shapes[s][1], N = m1_shapes[s][2],
             K = m1_shapes[s][3];
    for (int t = 0; t < 4; ++t) {
      int tA = trans_combos[t][0];
      int tB = trans_combos[t][1];
      char tag[96];

      snprintf(tag, sizeof(tag), "tight_m1_%ux%ux%ux%u_%s_mul", B, M, N, K,
               trans_names[t]);
      verify_gemm3_tight_case(tag, B, M, N, K, B, 1u, 1u, tA, tB, 0, 0, 0, 1.0f,
                              0.0f, rng);

      snprintf(tag, sizeof(tag), "tight_m1_%ux%ux%ux%u_%s_transC_bcastD", B, M,
               N, K, trans_names[t]);
      verify_gemm3_tight_case(tag, B, M, N, K, B, 1u, 1u, tA, tB, 1, tA ^ tB, 1,
                              -1.75f, 0.5f, rng);

      snprintf(tag, sizeof(tag), "tight_m1_%ux%ux%ux%u_%s_inplace_DC", B, M, N,
               K, trans_names[t]);
      verify_gemm3_tight_case(tag, B, M, N, K, B, 1u, B, tA, tB, tA ^ tB,
                              tA ^ tB, 2, -1.75f, 0.5f, rng);
    }
  }
  // Mode 1 multi-pc (K = 389 > MATMUL_KC = 384) tight pad=0 edge tiles.
  verify_gemm3_tight_case("tight_m1_6x7x17x389_NT_bcastD", 6u, 7u, 17u, 389u,
                          6u, 1u, 1u, 0, 1, 0, 0, 1, -1.75f, 0.5f, rng);
  verify_gemm3_tight_case("tight_m1_6x7x17x389_TT_transC_inplace", 6u, 7u, 17u,
                          389u, 6u, 1u, 6u, 1, 1, 1, 1, 2, 1.25f, -0.5f, rng);

  // 2. Mode 2 (BMM multi-batch): [12, 13, 33, 17] and [10, 7, 17, 9] full
  //    NN/NT/TN/TT + C^T + alpha != 1 + broadcast D + in-place D==C matrix.
  const uint32_t m2_full[][4] = {
      {12u, 13u, 33u, 17u},
      {10u, 7u, 17u, 9u},
  };
  for (size_t s = 0; s < sizeof(m2_full) / sizeof(m2_full[0]); ++s) {
    uint32_t B = m2_full[s][0], M = m2_full[s][1], N = m2_full[s][2],
             K = m2_full[s][3];
    for (int t = 0; t < 4; ++t) {
      int tA = trans_combos[t][0];
      int tB = trans_combos[t][1];
      char tag[96];

      snprintf(tag, sizeof(tag), "tight_m2_%ux%ux%ux%u_%s_mul", B, M, N, K,
               trans_names[t]);
      verify_gemm3_tight_case(tag, B, M, N, K, B, B, B, tA, tB, 0, 0, 0, 1.0f,
                              0.0f, rng);

      snprintf(tag, sizeof(tag), "tight_m2_%ux%ux%ux%u_%s_transC_alpha", B, M,
               N, K, trans_names[t]);
      verify_gemm3_tight_case(tag, B, M, N, K, B, B, B, tA, tB, 1, 0, 0, -1.75f,
                              0.0f, rng);

      snprintf(tag, sizeof(tag), "tight_m2_%ux%ux%ux%u_%s_bcastDT", B, M, N, K,
               trans_names[t]);
      verify_gemm3_tight_case(tag, B, M, N, K, B, B, 1u, tA, tB, 0, 1, 1,
                              -1.75f, 0.5f, rng);

      snprintf(tag, sizeof(tag), "tight_m2_%ux%ux%ux%u_%s_transC_inplace", B, M,
               N, K, trans_names[t]);
      verify_gemm3_tight_case(tag, B, M, N, K, B, B, B, tA, tB, 1, 1, 2, -1.75f,
                              0.5f, rng);
    }
  }

  // Additional Mode 2 AVX2 6x16 & K-unroll boundary shapes (pad=0 tight).
  const uint32_t m2_edge[][4] = {
      {10u, 5u, 15u, 3u}, {10u, 6u, 16u, 1u},  {10u, 6u, 16u, 2u},
      {10u, 6u, 16u, 6u}, {10u, 11u, 31u, 7u}, {10u, 12u, 32u, 8u},
  };
  for (size_t s = 0; s < sizeof(m2_edge) / sizeof(m2_edge[0]); ++s) {
    uint32_t B = m2_edge[s][0], M = m2_edge[s][1], N = m2_edge[s][2],
             K = m2_edge[s][3];
    char tag[96];

    snprintf(tag, sizeof(tag), "tight_m2e_%ux%ux%ux%u_NN_mul", B, M, N, K);
    verify_gemm3_tight_case(tag, B, M, N, K, B, B, B, 0, 0, 0, 0, 0, 1.0f, 0.0f,
                            rng);

    snprintf(tag, sizeof(tag), "tight_m2e_%ux%ux%ux%u_NT_transC_inplace", B, M,
             N, K);
    verify_gemm3_tight_case(tag, B, M, N, K, B, B, B, 0, 1, 1, 1, 2, -1.75f,
                            0.5f, rng);

    snprintf(tag, sizeof(tag), "tight_m2e_%ux%ux%ux%u_TN_fusedD", B, M, N, K);
    verify_gemm3_tight_case(tag, B, M, N, K, B, B, B, 1, 0, 0, 0, 1, -1.75f,
                            0.5f, rng);

    snprintf(tag, sizeof(tag), "tight_m2e_%ux%ux%ux%u_TT_transC_mul", B, M, N,
             K);
    verify_gemm3_tight_case(tag, B, M, N, K, B, B, B, 1, 1, 1, 0, 0, 1.0f, 0.0f,
                            rng);
  }

  // Multi-threaded Mode 2 (total_work = 1.34M > 512K) + multi-pc (K = 261 >
  // MAT3_BATCH_KC = 256) with pad=0 tight allocations across NN/NT/TN/TT.
  verify_gemm3_tight_case("tight_m2_mt_12x13x33x261_NN_mul", 12u, 13u, 33u,
                          261u, 12u, 12u, 12u, 0, 0, 0, 0, 0, 1.0f, 0.0f, rng);
  verify_gemm3_tight_case("tight_m2_mt_12x13x33x261_NT_transC_bcastD", 12u, 13u,
                          33u, 261u, 12u, 12u, 1u, 0, 1, 1, 0, 1, -1.75f, 0.5f,
                          rng);
  verify_gemm3_tight_case("tight_m2_mt_12x13x33x261_TN_inplace", 12u, 13u, 33u,
                          261u, 12u, 12u, 12u, 1, 0, 0, 0, 2, -1.75f, 0.5f,
                          rng);
  verify_gemm3_tight_case("tight_m2_mt_12x13x33x261_TT_transC_inplace", 12u,
                          13u, 33u, 261u, 12u, 12u, 12u, 1, 1, 1, 1, 2, 1.25f,
                          -0.5f, rng);
}

// ============================================================================
// mat3SameView degenerate-dimension aliasing regression
// ============================================================================

static void verify_same_view3_case(const char *name, uint32_t B, uint32_t M,
                                   uint32_t N, uint32_t c_bs, uint32_t c_rs,
                                   uint32_t c_cs, uint32_t d_bs, uint32_t d_rs,
                                   uint32_t d_cs) {
  const size_t GUARD = 64u;
  const float SENTINEL = 12345.625f;
  const size_t span = (size_t)(B - 1u) * c_bs + (size_t)(M - 1u) * c_rs +
                      (size_t)(N - 1u) * c_cs + 1u;
  const size_t total = GUARD + span + GUARD;

  float *buf = (float *)malloc(total * sizeof(float));
  unsigned char *in_view = (unsigned char *)calloc(total, 1u);
  float *orig = (float *)malloc((size_t)B * M * N * sizeof(float));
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
  for (uint32_t b = 0; b < B; ++b)
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t j = 0; j < N; ++j)
        in_view[GUARD + (size_t)b * c_bs + (size_t)i * c_rs +
                (size_t)j * c_cs] = 1u;

  Mat3 A = {1u, M, 1u, M, 1u, 1u, a_buf};
  Mat3 Bm = {1u, 1u, N, N, N, 1u, b_buf};
  Mat3 C = {B, M, N, c_bs, c_rs, c_cs, buf + GUARD};
  Mat3 D = {B, M, N, d_bs, d_rs, d_cs, buf + GUARD};

  // 1) beta = 2.5f: in-place scaling with differing degenerate stride.
  for (size_t idx = 0; idx < total; ++idx)
    buf[idx] = SENTINEL;
  for (uint32_t b = 0; b < B; ++b) {
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        float v =
            (float)((int)((b * 37u + i * 13u + j * 5u) % 41u) - 20) * 0.25f;
        orig[((size_t)b * M + i) * N + j] = v;
        C.data[(size_t)b * c_bs + (size_t)i * c_rs + (size_t)j * c_cs] = v;
      }
    }
  }
  gemmMat3(&C, &A, &Bm, 0.0f, &D, 2.5f);
  for (uint32_t b = 0; b < B; ++b) {
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        float got = get3(&C, b, i, j);
        float exp = orig[((size_t)b * M + i) * N + j] * 2.5f;
        if (!float_bit_eq(got, exp))
          check_fail(name, got, exp, b, i, j);
      }
    }
  }
  for (size_t idx = 0; idx < total; ++idx) {
    if (!in_view[idx] && !float_bit_eq(buf[idx], SENTINEL)) {
      check_fail(name, buf[idx], SENTINEL, (uint32_t)idx, 0u, 0u);
      break;
    }
  }

  // 2) beta = 1.0f: in-place no-op must preserve exact bits (-0.0f & qNaN).
  for (size_t idx = 0; idx < total; ++idx)
    buf[idx] = SENTINEL;
  for (uint32_t b = 0; b < B; ++b) {
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        float v;
        if (b == 0u && i == 0u && j == 0u)
          v = -0.0f;
        else if (b == B - 1u && i == M - 1u && j == N - 1u)
          v = make_float_bits(0x7FC12345u);
        else
          v = (float)((int)((b * 29u + i * 11u + j * 3u) % 37u) - 18) * 0.25f;
        orig[((size_t)b * M + i) * N + j] = v;
        C.data[(size_t)b * c_bs + (size_t)i * c_rs + (size_t)j * c_cs] = v;
      }
    }
  }
  gemmMat3(&C, &A, &Bm, 0.0f, &D, 1.0f);
  for (uint32_t b = 0; b < B; ++b) {
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        float got = get3(&C, b, i, j);
        float exp = orig[((size_t)b * M + i) * N + j];
        if (!float_bit_eq(got, exp))
          check_fail(name, got, exp, b, i, j);
      }
    }
  }
  for (size_t idx = 0; idx < total; ++idx) {
    if (!in_view[idx] && !float_bit_eq(buf[idx], SENTINEL)) {
      check_fail(name, buf[idx], SENTINEL, (uint32_t)idx, 1u, 0u);
      break;
    }
  }

  free(buf);
  free(in_view);
  free(orig);
  free(a_buf);
  free(b_buf);
}

static void test_gemm3_same_view_degenerate(void) {
  // batch == 1: D.batch_stride != C.batch_stride
  verify_same_view3_case("sameview3_1x17x23_contig", 1u, 17u, 23u, 17u * 23u,
                         23u, 1u, 9999u, 23u, 1u);
  verify_same_view3_case("sameview3_1x17x23_padded", 1u, 17u, 23u, 17u * 29u,
                         29u, 1u, 7777u, 29u, 1u);
  verify_same_view3_case("sameview3_1x17x23_trans", 1u, 17u, 23u, 17u * 23u, 1u,
                         17u, 8888u, 1u, 17u);

  // rows == 1: D.row_stride != C.row_stride
  verify_same_view3_case("sameview3_5x1x23_contig", 5u, 1u, 23u, 23u, 23u, 1u,
                         23u, 777u, 1u);
  verify_same_view3_case("sameview3_5x1x23_padded", 5u, 1u, 23u, 31u, 31u, 1u,
                         31u, 999u, 1u);
  verify_same_view3_case("sameview3_5x1x23_strided", 5u, 1u, 23u, 100u, 100u,
                         3u, 100u, 555u, 3u);

  // cols == 1: D.col_stride != C.col_stride
  verify_same_view3_case("sameview3_5x17x1_contig_dcol", 5u, 17u, 1u, 17u, 1u,
                         1u, 17u, 1u, 97u);
  verify_same_view3_case("sameview3_5x17x1_padded_dcol", 5u, 17u, 1u,
                         17u * 5u + 7u, 5u, 1u, 17u * 5u + 7u, 5u, 83u);
  verify_same_view3_case("sameview3_5x17x1_rev_ccol", 5u, 17u, 1u,
                         17u * 3u + 4u, 3u, 11u, 17u * 3u + 4u, 3u, 1u);
  verify_same_view3_case("sameview3_5x17x1_both_strided", 5u, 17u, 1u,
                         17u * 3u + 4u, 3u, 7u, 17u * 3u + 4u, 3u, 19u);

  // 1 x 1 x 1: all three strides degenerate
  verify_same_view3_case("sameview3_1x1x1_all_degen", 1u, 1u, 1u, 1u, 1u, 1u,
                         77u, 53u, 31u);
}

// ============================================================================
// Large 3D non-temporal streaming write coverage (>= 8M elements)
// ============================================================================

#define NT3_PAT_LEN                                                            \
  65521u // prime (~256 KB), coprime with strides & cache lines

static uint64_t nt3_splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

static float *nt3_align64_guard_base(float *raw, size_t guard) {
  uintptr_t addr = (uintptr_t)(raw + guard);
  size_t mis = (size_t)(addr & 63u);
  size_t pad = (mis == 0u) ? 0u : (64u - mis) / sizeof(float);
  return raw + guard + pad;
}

static void nt3_fill_repeat(float *dst, size_t count, const float *pat,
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

static void nt3_set_guards(float *ptr, size_t span, size_t guard,
                           float sentinel) {
  float *front = ptr - guard;
  for (size_t i = 0; i < guard; ++i) {
    front[i] = sentinel;
    ptr[span + i] = sentinel;
  }
}

static void nt3_check_guards(const char *tag, const float *ptr, size_t span,
                             size_t guard, float sentinel) {
  const float *front = ptr - guard;
  for (size_t i = 0; i < guard; ++i) {
    float fg = front[i];
    if (!float_bit_eq(fg, sentinel)) {
      check_fail(tag, fg, sentinel, 0u, 0u, (uint32_t)i);
      return;
    }
    float bg = ptr[span + i];
    if (!float_bit_eq(bg, sentinel)) {
      check_fail(tag, bg, sentinel, 1u, 0u, (uint32_t)i);
      return;
    }
  }
}

static void nt3_set_padding(float *ptr, uint32_t B, uint32_t M, uint32_t N,
                            uint32_t bs, uint32_t rs, float sentinel) {
  for (uint32_t b = 0; b < B; ++b) {
    float *bp = ptr + (size_t)b * bs;
    for (uint32_t i = 0; i < M; ++i) {
      float *rp = bp + (size_t)i * rs;
      for (uint32_t j = N; j < rs; ++j)
        rp[j] = sentinel;
    }
    for (size_t tail = (size_t)M * rs; tail < (size_t)bs; ++tail)
      bp[tail] = sentinel;
  }
}

static void nt3_check_padding(const char *tag, const float *ptr, uint32_t B,
                              uint32_t M, uint32_t N, uint32_t bs, uint32_t rs,
                              float sentinel) {
  int errs = 0;
  for (uint32_t b = 0; b < B; ++b) {
    const float *bp = ptr + (size_t)b * bs;
    for (uint32_t i = 0; i < M; ++i) {
      const float *rp = bp + (size_t)i * rs;
      for (uint32_t j = N; j < rs; ++j) {
        if (!float_bit_eq(rp[j], sentinel)) {
          if (errs < 6)
            check_fail(tag, rp[j], sentinel, b, i, j);
          else
            ++g_failures;
          ++errs;
        }
      }
    }
    for (size_t tail = (size_t)M * rs; tail < (size_t)bs; ++tail) {
      if (!float_bit_eq(bp[tail], sentinel)) {
        if (errs < 6)
          check_fail(tag, bp[tail], sentinel, b, M, (uint32_t)tail);
        else
          ++g_failures;
        ++errs;
      }
    }
  }
}

// op: 0=fill(scalar), 1=clear(+0.0f), 2=add(A+B), 3=copy(copy_src),
//     4=scale(scalar*B)
static void nt3_verify_elem(const char *tag, const Mat3 *C, uint32_t b,
                            uint32_t i, uint32_t j, int op, float scalar,
                            const float *pat_a, size_t off_a, uint32_t bs_a,
                            uint32_t rs_a, const float *pat_b, size_t off_b,
                            uint32_t bs_b, uint32_t rs_b, int b_bcast,
                            const Mat3 *copy_src, int *errs) {
  float got = get3(C, b, i, j);
  float exp;
  if (op == 0) {
    exp = scalar;
  } else if (op == 1) {
    exp = 0.0f;
  } else if (op == 2) {
    size_t ia = off_a + (size_t)b * bs_a + (size_t)i * rs_a + j;
    size_t ib =
        off_b + (b_bcast ? 0u : (size_t)b * bs_b) + (size_t)i * rs_b + j;
    exp = pat_a[ia % NT3_PAT_LEN] + pat_b[ib % NT3_PAT_LEN];
  } else if (op == 3) {
    exp = get3(copy_src, b, i, j);
  } else {
    size_t ib =
        off_b + (b_bcast ? 0u : (size_t)b * bs_b) + (size_t)i * rs_b + j;
    exp = scalar * pat_b[ib % NT3_PAT_LEN];
  }
  if (!float_bit_eq(got, exp)) {
    if (*errs < 6)
      check_fail(tag, got, exp, b, i, j);
    else
      ++g_failures;
    ++(*errs);
  }
}

static void nt3_verify_grid(const char *tag, const Mat3 *C, int op,
                            float scalar, const float *pat_a, size_t off_a,
                            uint32_t bs_a, uint32_t rs_a, const float *pat_b,
                            size_t off_b, uint32_t bs_b, uint32_t rs_b,
                            int b_bcast, const Mat3 *copy_src) {
  const uint32_t B = C->batch;
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const uint32_t head_end = N < 33u ? N : 33u;
  const uint32_t tail_beg = N > 33u ? N - 33u : 0u;
  int errs = 0;

  // Check every flat row's start & end across all batches (catches any skipped
  // row or batch in thread partitioning), plus full head/tail/mid seam checks
  // on first, mid, and last rows of every batch.
  const uint32_t b_rows[3] = {0u, M / 2u, M - 1u};
  for (uint32_t b = 0; b < B; ++b) {
    for (uint32_t i = 0; i < M; ++i) {
      nt3_verify_elem(tag, C, b, i, 0u, op, scalar, pat_a, off_a, bs_a, rs_a,
                      pat_b, off_b, bs_b, rs_b, b_bcast, copy_src, &errs);
      nt3_verify_elem(tag, C, b, i, N - 1u, op, scalar, pat_a, off_a, bs_a,
                      rs_a, pat_b, off_b, bs_b, rs_b, b_bcast, copy_src, &errs);
    }
    for (size_t ri = 0; ri < 3u; ++ri) {
      uint32_t i = b_rows[ri];
      for (uint32_t j = 0u; j < head_end; ++j)
        nt3_verify_elem(tag, C, b, i, j, op, scalar, pat_a, off_a, bs_a, rs_a,
                        pat_b, off_b, bs_b, rs_b, b_bcast, copy_src, &errs);
      for (uint32_t j = tail_beg; j < N; ++j)
        nt3_verify_elem(tag, C, b, i, j, op, scalar, pat_a, off_a, bs_a, rs_a,
                        pat_b, off_b, bs_b, rs_b, b_bcast, copy_src, &errs);
      for (uint32_t j = head_end; j < tail_beg; j += 61u)
        nt3_verify_elem(tag, C, b, i, j, op, scalar, pat_a, off_a, bs_a, rs_a,
                        pat_b, off_b, bs_b, rs_b, b_bcast, copy_src, &errs);
    }
  }

  // Dense extra row/col seam grid on key batches (first, last, middle, chunk
  // boundaries).
  const uint32_t key_batches[] = {0u, 1u, 7u, 15u, 16u, 23u, 30u, 31u};
  const uint32_t seam_rows[] = {1u,  15u,     16u,     17u,     31u,   32u,
                                33u, M - 17u, M - 16u, M - 15u, M - 2u};
  for (size_t bi = 0; bi < sizeof(key_batches) / sizeof(key_batches[0]); ++bi) {
    uint32_t b = key_batches[bi];
    if (b >= B)
      continue;
    for (size_t ri = 0; ri < sizeof(seam_rows) / sizeof(seam_rows[0]); ++ri) {
      uint32_t i = seam_rows[ri];
      if (i >= M)
        continue;
      for (uint32_t j = 0u; j < 17u && j < N; ++j)
        nt3_verify_elem(tag, C, b, i, j, op, scalar, pat_a, off_a, bs_a, rs_a,
                        pat_b, off_b, bs_b, rs_b, b_bcast, copy_src, &errs);
      for (uint32_t j = (N > 17u ? N - 17u : 0u); j < N; ++j)
        nt3_verify_elem(tag, C, b, i, j, op, scalar, pat_a, off_a, bs_a, rs_a,
                        pat_b, off_b, bs_b, rs_b, b_bcast, copy_src, &errs);
      for (uint32_t j = 17u; j < (N > 17u ? N - 17u : 0u); j += 73u)
        nt3_verify_elem(tag, C, b, i, j, op, scalar, pat_a, off_a, bs_a, rs_a,
                        pat_b, off_b, bs_b, rs_b, b_bcast, copy_src, &errs);
    }
    for (uint32_t i = 23u; i < M; i += 47u) {
      for (uint32_t j = 0u; j < N; j += 73u)
        nt3_verify_elem(tag, C, b, i, j, op, scalar, pat_a, off_a, bs_a, rs_a,
                        pat_b, off_b, bs_b, rs_b, b_bcast, copy_src, &errs);
    }
  }
}

static void test_large_nt_streaming3(void) {
  const uint32_t B = 32u;
  const uint32_t M = 513u;
  const uint32_t N = 515u;
  const uint32_t RPAD = 5u;
  const uint32_t BPAD = 7u;

  const uint32_t COMPACT_RS = N;
  const uint32_t COMPACT_BS = M * N;
  const size_t COMPACT_SPAN = (size_t)B * COMPACT_BS; // 8,454,240 > 8M

  const uint32_t PAD_RS = N + RPAD;
  const uint32_t PAD_BS = M * PAD_RS + BPAD;
  const size_t PAD_SPAN = (size_t)B * PAD_BS; // 8,536,544

  const size_t MAX_ELEMS = PAD_SPAN;
  const size_t GUARD = 64u;
  const size_t MAX_OFF = 4u;
  const size_t RAW_CAP = GUARD + 16u + MAX_OFF + MAX_ELEMS + GUARD;

  const float SENTINEL = 12345.625f;
  const float QNAN = make_float_bits(0x7FC12345u);
  const float NQNAN = make_float_bits(0xFFC54321u);

  float *raw_a = (float *)malloc(RAW_CAP * sizeof(float));
  float *raw_b = (float *)malloc(RAW_CAP * sizeof(float));
  float *raw_c = (float *)calloc(RAW_CAP, sizeof(float));
  float *pat_a = (float *)malloc((size_t)NT3_PAT_LEN * sizeof(float));
  float *pat_b = (float *)malloc((size_t)NT3_PAT_LEN * sizeof(float));
  float *ga_buf = (float *)malloc((size_t)M * sizeof(float));
  float *gb_buf = (float *)malloc((size_t)N * sizeof(float));
  if (!raw_a || !raw_b || !raw_c || !pat_a || !pat_b || !ga_buf || !gb_buf) {
    fprintf(stderr, "FAIL [test_large_nt_streaming3]: allocation failed\n");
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
  //   pat_a: odd/16 (never 0)
  //   pat_b: non-zero halves in [-16.0, 16.0] \ {0}
  // Guarantees A, A+B (odd/16, != A), 2.25*B (even/16, != 0), +0.0f, -0.0f,
  // QNAN, and SENTINEL are pairwise distinct at every element.
  for (uint32_t k = 0; k < NT3_PAT_LEN; ++k) {
    uint64_t ha = nt3_splitmix64((uint64_t)k ^ 0xA1B2C3D4E5F60718ULL);
    int32_t qa = (int32_t)(ha % 1024u) - 512;
    pat_a[k] = (float)(2 * qa + 1) * 0.0625f;

    uint64_t hb = nt3_splitmix64((uint64_t)k ^ 0x1807F6E5D4C3B2A1ULL);
    int32_t qb = (int32_t)(hb % 64u) - 32;
    if (qb >= 0)
      ++qb;
    pat_b[k] = (float)qb * 0.5f;
  }
  for (uint32_t i = 0; i < M; ++i)
    ga_buf[i] = NAN;
  for (uint32_t j = 0; j < N; ++j)
    gb_buf[j] = NAN;

  float *base_a = nt3_align64_guard_base(raw_a, GUARD);
  float *base_b = nt3_align64_guard_base(raw_b, GUARD);
  float *base_c = nt3_align64_guard_base(raw_c, GUARD);

  nt3_fill_repeat(base_a, MAX_OFF + MAX_ELEMS, pat_a, NT3_PAT_LEN);
  nt3_fill_repeat(base_b, MAX_OFF + MAX_ELEMS, pat_b, NT3_PAT_LEN);
  base_c[0] = SENTINEL;
  base_c[1] = SENTINEL;
  base_c[COMPACT_SPAN] = SENTINEL;

  Mat3 Ga = {1u, M, 1u, M, 1u, 1u, ga_buf};
  Mat3 Gb = {1u, 1u, N, N, N, 1u, gb_buf};

  // 1) Compact packed layout at +1 float (+4B) and +4 float (+16B) offsets.
  const size_t offs[2] = {1u, 4u};
  for (size_t oi = 0; oi < 2u; ++oi) {
    const size_t off = offs[oi];
    float *ap = base_a + off;
    float *bp = base_b + off;
    float *cp = base_c + off;
    const size_t b1_off = off + (size_t)7u * COMPACT_BS;
    const size_t d1_off = off + (size_t)13u * COMPACT_BS;

    Mat3 A = {B, M, N, COMPACT_BS, COMPACT_RS, 1u, ap};
    Mat3 Bm = {B, M, N, COMPACT_BS, COMPACT_RS, 1u, bp};
    Mat3 B1 = {1u, M, N, COMPACT_BS, COMPACT_RS, 1u, base_b + b1_off};
    Mat3 D1 = {1u, M, N, COMPACT_BS, COMPACT_RS, 1u, base_b + d1_off};
    Mat3 C = {B, M, N, COMPACT_BS, COMPACT_RS, 1u, cp};

    nt3_set_guards(cp, COMPACT_SPAN, GUARD, SENTINEL);

    // 1a) fillMat3(qNaN payload 0x7FC12345u)
    fillMat3(&C, QNAN);
    nt3_check_guards("nt3_compact_fill_qnan_guard", cp, COMPACT_SPAN, GUARD,
                     SENTINEL);
    nt3_verify_grid("nt3_compact_fill_qnan", &C, 0, QNAN, pat_a, off,
                    COMPACT_BS, COMPACT_RS, pat_b, off, COMPACT_BS, COMPACT_RS,
                    0, NULL);

    // 1b) gemmMat3(alpha=0, beta=0.0f) -> clearMat3 NT clobbers qNaN with +0.0f
    gemmMat3(&C, &Ga, &Gb, 0.0f, (oi == 0u ? &Bm : NULL), 0.0f);
    nt3_check_guards("nt3_compact_clear_guard", cp, COMPACT_SPAN, GUARD,
                     SENTINEL);
    nt3_verify_grid("nt3_compact_clear", &C, 1, 0.0f, pat_a, off, COMPACT_BS,
                    COMPACT_RS, pat_b, off, COMPACT_BS, COMPACT_RS, 0, NULL);

    // 1c) fillMat3(-0.0f) overwrites +0.0f preserving negative-zero sign bit
    fillMat3(&C, -0.0f);
    nt3_check_guards("nt3_compact_fill_negzero_guard", cp, COMPACT_SPAN, GUARD,
                     SENTINEL);
    nt3_verify_grid("nt3_compact_fill_negzero", &C, 0, -0.0f, pat_a, off,
                    COMPACT_BS, COMPACT_RS, pat_b, off, COMPACT_BS, COMPACT_RS,
                    0, NULL);

    // 1d) addMat3 (regular full batch)
    addMat3(&C, &A, &Bm);
    nt3_check_guards("nt3_compact_add_guard", cp, COMPACT_SPAN, GUARD,
                     SENTINEL);
    nt3_verify_grid("nt3_compact_add", &C, 2, 0.0f, pat_a, off, COMPACT_BS,
                    COMPACT_RS, pat_b, off, COMPACT_BS, COMPACT_RS, 0, NULL);

    // 1e) gemmMat3(alpha=0, beta=2.25f) -> scaleMat3 NT (regular)
    gemmMat3(&C, &Ga, &Gb, 0.0f, &Bm, 2.25f);
    nt3_check_guards("nt3_compact_scale_guard", cp, COMPACT_SPAN, GUARD,
                     SENTINEL);
    nt3_verify_grid("nt3_compact_scale", &C, 4, 2.25f, pat_a, off, COMPACT_BS,
                    COMPACT_RS, pat_b, off, COMPACT_BS, COMPACT_RS, 0, NULL);

    // 1f) addMat3 with B.batch == 1 broadcast
    addMat3(&C, &A, &B1);
    nt3_check_guards("nt3_compact_add_bcast_guard", cp, COMPACT_SPAN, GUARD,
                     SENTINEL);
    nt3_verify_grid("nt3_compact_add_bcast", &C, 2, 0.0f, pat_a, off,
                    COMPACT_BS, COMPACT_RS, pat_b, b1_off, COMPACT_BS,
                    COMPACT_RS, 1, NULL);

    // 1g) gemmMat3(alpha=0, beta=2.25f) with D.batch == 1 broadcast
    gemmMat3(&C, &Ga, &Gb, 0.0f, &D1, 2.25f);
    nt3_check_guards("nt3_compact_scale_bcast_guard", cp, COMPACT_SPAN, GUARD,
                     SENTINEL);
    nt3_verify_grid("nt3_compact_scale_bcast", &C, 4, 2.25f, pat_a, off,
                    COMPACT_BS, COMPACT_RS, pat_b, d1_off, COMPACT_BS,
                    COMPACT_RS, 1, NULL);

    // 1h) copyMat3 compact packed path (with planted special bit patterns)
    const size_t sp_idx[3] = {
        1u, (size_t)15u * COMPACT_BS + (size_t)256u * COMPACT_RS + 64u,
        (size_t)(B - 1u) * COMPACT_BS + (size_t)(M - 1u) * COMPACT_RS +
            (N - 2u)};
    const float sp_val[3] = {QNAN, NQNAN, -0.0f};
    float saved[3];
    for (int s = 0; s < 3; ++s) {
      saved[s] = ap[sp_idx[s]];
      ap[sp_idx[s]] = sp_val[s];
    }
    copyMat3(&C, &A);
    nt3_check_guards("nt3_compact_copy_guard", cp, COMPACT_SPAN, GUARD,
                     SENTINEL);
    nt3_verify_grid("nt3_compact_copy", &C, 3, 0.0f, pat_a, off, COMPACT_BS,
                    COMPACT_RS, pat_b, off, COMPACT_BS, COMPACT_RS, 0, &A);
    for (int s = 0; s < 3; ++s) {
      if (!float_bit_eq(cp[sp_idx[s]], sp_val[s]))
        check_fail("nt3_compact_copy_special", cp[sp_idx[s]], sp_val[s],
                   (uint32_t)oi, (uint32_t)s, 0u);
      ap[sp_idx[s]] = saved[s];
      cp[sp_idx[s]] = SENTINEL;
    }
  }

  // 2) Padded path (row pad = 5, batch pad = 7; mismatched A at +4, B/C at +1).
  {
    const size_t off_a = 4u;
    const size_t off_bc = 1u;
    float *ap = base_a + off_a;
    float *bp = base_b + off_bc;
    float *cp = base_c + off_bc;
    Mat3 Ap = {B, M, N, PAD_BS, PAD_RS, 1u, ap};
    Mat3 Bp = {B, M, N, PAD_BS, PAD_RS, 1u, bp};
    Mat3 Cp = {B, M, N, PAD_BS, PAD_RS, 1u, cp};

    nt3_set_guards(cp, PAD_SPAN, GUARD, SENTINEL);
    nt3_set_padding(cp, B, M, N, PAD_BS, PAD_RS, SENTINEL);

    // 2a) fillMat3(qNaN) & fillMat3(-0.0f) padded
    fillMat3(&Cp, QNAN);
    nt3_check_guards("nt3_pad_fill_qnan_guard", cp, PAD_SPAN, GUARD, SENTINEL);
    nt3_check_padding("nt3_pad_fill_qnan_pad", cp, B, M, N, PAD_BS, PAD_RS,
                      SENTINEL);
    nt3_verify_grid("nt3_pad_fill_qnan", &Cp, 0, QNAN, pat_a, off_a, PAD_BS,
                    PAD_RS, pat_b, off_bc, PAD_BS, PAD_RS, 0, NULL);

    fillMat3(&Cp, -0.0f);
    nt3_check_guards("nt3_pad_fill_negzero_guard", cp, PAD_SPAN, GUARD,
                     SENTINEL);
    nt3_check_padding("nt3_pad_fill_negzero_pad", cp, B, M, N, PAD_BS, PAD_RS,
                      SENTINEL);
    nt3_verify_grid("nt3_pad_fill_negzero", &Cp, 0, -0.0f, pat_a, off_a, PAD_BS,
                    PAD_RS, pat_b, off_bc, PAD_BS, PAD_RS, 0, NULL);

    // 2b) copyMat3 padded (non-packed contiguous path, planted special bits)
    const size_t sp_idx[3] = {
        1u, (size_t)15u * PAD_BS + (size_t)256u * PAD_RS + 64u,
        (size_t)(B - 1u) * PAD_BS + (size_t)(M - 1u) * PAD_RS + (N - 2u)};
    const float sp_val[3] = {QNAN, NQNAN, 0.0f};
    float saved[3];
    for (int s = 0; s < 3; ++s) {
      saved[s] = ap[sp_idx[s]];
      ap[sp_idx[s]] = sp_val[s];
    }
    copyMat3(&Cp, &Ap);
    nt3_check_guards("nt3_pad_copy_guard", cp, PAD_SPAN, GUARD, SENTINEL);
    nt3_check_padding("nt3_pad_copy_pad", cp, B, M, N, PAD_BS, PAD_RS,
                      SENTINEL);
    nt3_verify_grid("nt3_pad_copy", &Cp, 3, 0.0f, pat_a, off_a, PAD_BS, PAD_RS,
                    pat_b, off_bc, PAD_BS, PAD_RS, 0, &Ap);
    for (int s = 0; s < 3; ++s) {
      if (!float_bit_eq(cp[sp_idx[s]], sp_val[s]))
        check_fail("nt3_pad_copy_special", cp[sp_idx[s]], sp_val[s], 0u,
                   (uint32_t)s, 0u);
      ap[sp_idx[s]] = saved[s];
    }

    // 2c) gemmMat3(alpha=0, beta=2.25f) padded -> scaleMat3 NT
    gemmMat3(&Cp, &Ga, &Gb, 0.0f, &Bp, 2.25f);
    nt3_check_guards("nt3_pad_scale_guard", cp, PAD_SPAN, GUARD, SENTINEL);
    nt3_check_padding("nt3_pad_scale_pad", cp, B, M, N, PAD_BS, PAD_RS,
                      SENTINEL);
    nt3_verify_grid("nt3_pad_scale", &Cp, 4, 2.25f, pat_a, off_a, PAD_BS,
                    PAD_RS, pat_b, off_bc, PAD_BS, PAD_RS, 0, NULL);

    // 2d) addMat3 padded
    addMat3(&Cp, &Ap, &Bp);
    nt3_check_guards("nt3_pad_add_guard", cp, PAD_SPAN, GUARD, SENTINEL);
    nt3_check_padding("nt3_pad_add_pad", cp, B, M, N, PAD_BS, PAD_RS, SENTINEL);
    nt3_verify_grid("nt3_pad_add", &Cp, 2, 0.0f, pat_a, off_a, PAD_BS, PAD_RS,
                    pat_b, off_bc, PAD_BS, PAD_RS, 0, NULL);

    // 2e) gemmMat3(alpha=0, beta=0.0f) padded -> clearMat3 NT
    gemmMat3(&Cp, &Ga, &Gb, 0.0f, &Bp, 0.0f);
    nt3_check_guards("nt3_pad_clear_guard", cp, PAD_SPAN, GUARD, SENTINEL);
    nt3_check_padding("nt3_pad_clear_pad", cp, B, M, N, PAD_BS, PAD_RS,
                      SENTINEL);
    nt3_verify_grid("nt3_pad_clear", &Cp, 1, 0.0f, pat_a, off_a, PAD_BS, PAD_RS,
                    pat_b, off_bc, PAD_BS, PAD_RS, 0, NULL);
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
// P2.5 Mat3 packed 1D flatten + NT, small-slice non-packed/broadcast &
// wide-short
// ============================================================================

static void ew3_init_dyadic_patterns(float *pat_a, float *pat_b) {
  // Exact dyadic values:
  //   pat_a: odd/16 in [-31.9375, 31.9375] (never 0)
  //   pat_b: non-zero halves in [-16.0, 16.0] \ {0}
  // Guarantees every intermediate/final value in fill, clear, copy, add,
  // addInPlace, axpy(-1.25f / -1.5f), scale(+/-1.5f), scaleInPlace(-0.75f)
  // is bit-exact under FMA and non-FMA and distinct from SENTINEL.
  for (uint32_t k = 0; k < NT3_PAT_LEN; ++k) {
    uint64_t ha = nt3_splitmix64((uint64_t)k ^ 0xA1B2C3D4E5F60718ULL);
    int32_t qa = (int32_t)(ha % 512u) - 256;
    pat_a[k] = (float)(2 * qa + 1) * 0.0625f;

    uint64_t hb = nt3_splitmix64((uint64_t)k ^ 0x1807F6E5D4C3B2A1ULL);
    int32_t qb = (int32_t)(hb % 64u) - 32;
    if (qb >= 0)
      ++qb;
    pat_b[k] = (float)qb * 0.5f;
  }
}

// mode:
//   0 = fill(scalar)
//   1 = clear(+0.0f)
//   2 = copy(a_src)
//   3 = scale(scalar * b)
//   4 = add(a + b)
//   5 = addInPlace after add: (a + b) + b
//   6 = axpy(-1.25f) after addInPlace: ((a + b) + b) + (-1.25f) * b
//   7 = scaleInPlace(scalar) after axpy: (((a + b) + b) + (-1.25f) * b) *
//   scalar
//   8 = sub(a - b)
//   9 = subInPlace after sub: (a - b) - b
//  10 = mul(a * b)
//  11 = mulInPlace after mul: (a * b) * b
static void ew3_verify_all(const char *tag, const Mat3 *C, int mode,
                           float scalar, const float *a_src, const float *pat_a,
                           const float *pat_b, size_t b1_pat_base, uint32_t bs,
                           uint32_t rs, int b_bcast) {
  const uint32_t B = C->batch;
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const uint32_t rpad = rs - N;
  const uint32_t bpad = bs - M * rs;
  size_t ia = 0u;
  int errs = 0;

  for (uint32_t b = 0; b < B; ++b) {
    const float *cb = C->data + (size_t)b * bs;
    const float *ab = (mode == 2) ? (a_src + (size_t)b * bs) : NULL;
    size_t ib = b_bcast ? b1_pat_base : ia;
    for (uint32_t i = 0; i < M; ++i) {
      const float *cr = cb + (size_t)i * rs;
      const float *ar = (mode == 2) ? (ab + (size_t)i * rs) : NULL;
      for (uint32_t j = 0; j < N; ++j) {
        float got = cr[j];
        float exp;
        if (mode == 0) {
          exp = scalar;
        } else if (mode == 1) {
          exp = 0.0f;
        } else if (mode == 2) {
          exp = ar[j];
        } else if (mode == 3) {
          exp = scalar * pat_b[ib];
        } else if (mode == 4) {
          exp = pat_a[ia] + pat_b[ib];
        } else if (mode == 5) {
          exp = (pat_a[ia] + pat_b[ib]) + pat_b[ib];
        } else if (mode == 6) {
          exp = ((pat_a[ia] + pat_b[ib]) + pat_b[ib]) + (-1.25f) * pat_b[ib];
        } else if (mode == 7) {
          exp = (((pat_a[ia] + pat_b[ib]) + pat_b[ib]) + (-1.25f) * pat_b[ib]) *
                scalar;
        } else if (mode == 8) {
          exp = pat_a[ia] - pat_b[ib];
        } else if (mode == 9) {
          exp = (pat_a[ia] - pat_b[ib]) - pat_b[ib];
        } else if (mode == 10) {
          exp = pat_a[ia] * pat_b[ib];
        } else {
          exp = (pat_a[ia] * pat_b[ib]) * pat_b[ib];
        }
        if (!float_bit_eq(got, exp)) {
          if (errs < 6)
            check_fail(tag, got, exp, b, i, j);
          else
            ++g_failures;
          ++errs;
        }
        if (++ia == NT3_PAT_LEN)
          ia = 0u;
        if (++ib == NT3_PAT_LEN)
          ib = 0u;
      }
      ia += rpad;
      if (ia >= NT3_PAT_LEN)
        ia -= NT3_PAT_LEN;
      ib += rpad;
      if (ib >= NT3_PAT_LEN)
        ib -= NT3_PAT_LEN;
    }
    ia += bpad;
    if (ia >= NT3_PAT_LEN)
      ia -= NT3_PAT_LEN;
  }
}

static void test_large_batch_packed_nt3(void) {
  // Large-batch, small-slice packed 3D tensor: [65536, 16, 9] = 9,437,184
  // floats (>= 8M NT threshold, odd N = 9) exercising cross-batch 1D
  // flattening, single alignment peel/sfence, and scalar tail cleanup.
  const uint32_t B = 65536u;
  const uint32_t M = 16u;
  const uint32_t N = 9u;
  const uint32_t RS = N;
  const uint32_t BS = M * N;
  const size_t SPAN = (size_t)B * BS;
  const size_t GUARD = 64u;
  const size_t MAX_OFF = 4u;
  const size_t RAW_CAP = GUARD + 16u + MAX_OFF + SPAN + GUARD;

  const float SENTINEL = 12345.625f;
  const float QNAN = make_float_bits(0x7FC12345u);

  float *raw_a = (float *)malloc(RAW_CAP * sizeof(float));
  float *raw_b = (float *)malloc(RAW_CAP * sizeof(float));
  float *raw_c = (float *)malloc(RAW_CAP * sizeof(float));
  float *pat_a = (float *)malloc((size_t)NT3_PAT_LEN * sizeof(float));
  float *pat_b = (float *)malloc((size_t)NT3_PAT_LEN * sizeof(float));
  if (!raw_a || !raw_b || !raw_c || !pat_a || !pat_b) {
    fprintf(stderr, "FAIL [test_large_batch_packed_nt3]: allocation failed\n");
    ++g_failures;
    free(raw_a);
    free(raw_b);
    free(raw_c);
    free(pat_a);
    free(pat_b);
    return;
  }

  ew3_init_dyadic_patterns(pat_a, pat_b);

  float ga_buf[16];
  float gb_buf[9];
  for (uint32_t i = 0; i < M; ++i)
    ga_buf[i] = NAN;
  for (uint32_t j = 0; j < N; ++j)
    gb_buf[j] = NAN;
  Mat3 Ga = {1u, M, 1u, M, 1u, 1u, ga_buf};
  Mat3 Gb = {1u, 1u, N, N, N, 1u, gb_buf};

  float *base_a = nt3_align64_guard_base(raw_a, GUARD);
  float *base_b = nt3_align64_guard_base(raw_b, GUARD);
  float *base_c = nt3_align64_guard_base(raw_c, GUARD);

  const size_t offs[2] = {1u, 4u}; // +4B (non-16B) and +16B (peel path)
  for (size_t oi = 0; oi < 2u; ++oi) {
    const size_t off = offs[oi];
    float *ap = base_a + off;
    float *bp = base_b + off;
    float *cp = base_c + off;

    nt3_fill_repeat(ap, SPAN, pat_a, NT3_PAT_LEN);
    nt3_fill_repeat(bp, SPAN, pat_b, NT3_PAT_LEN);
    nt3_set_guards(ap, SPAN, GUARD, SENTINEL);
    nt3_set_guards(bp, SPAN, GUARD, SENTINEL);
    nt3_set_guards(cp, SPAN, GUARD, SENTINEL);
    cp[0] = SENTINEL;
    cp[SPAN - 1u] = SENTINEL;

    Mat3 A = {B, M, N, BS, RS, 1u, ap};
    Mat3 Bm = {B, M, N, BS, RS, 1u, bp};
    Mat3 C = {B, M, N, BS, RS, 1u, cp};

    // 1) fillMat3(qNaN)
    fillMat3(&C, QNAN);
    nt3_check_guards("lb_packed_fill_qnan_guard", cp, SPAN, GUARD, SENTINEL);
    ew3_verify_all("lb_packed_fill_qnan", &C, 0, QNAN, NULL, pat_a, pat_b, 0u,
                   BS, RS, 0);

    // 2) gemmMat3(alpha=0, D=NULL) -> clearMat3 (+0.0f clobbers qNaN)
    gemmMat3(&C, &Ga, &Gb, 0.0f, NULL, 0.0f);
    nt3_check_guards("lb_packed_clear_guard", cp, SPAN, GUARD, SENTINEL);
    ew3_verify_all("lb_packed_clear", &C, 1, 0.0f, NULL, pat_a, pat_b, 0u, BS,
                   RS, 0);

    // 3) fillMat3(-0.0f) preserves sign bit over +0.0f
    fillMat3(&C, -0.0f);
    nt3_check_guards("lb_packed_fill_negzero_guard", cp, SPAN, GUARD, SENTINEL);
    ew3_verify_all("lb_packed_fill_negzero", &C, 0, -0.0f, NULL, pat_a, pat_b,
                   0u, BS, RS, 0);

    // 4) gemmMat3(alpha=0, D!=C, beta=1.5f) -> scaleMat3 out-of-place
    gemmMat3(&C, &Ga, &Gb, 0.0f, &Bm, 1.5f);
    nt3_check_guards("lb_packed_scale_guard", cp, SPAN, GUARD, SENTINEL);
    ew3_verify_all("lb_packed_scale", &C, 3, 1.5f, NULL, pat_a, pat_b, 0u, BS,
                   RS, 0);

    // 5) addMat3 (non-broadcast)
    addMat3(&C, &A, &Bm);
    nt3_check_guards("lb_packed_add_guard", cp, SPAN, GUARD, SENTINEL);
    ew3_verify_all("lb_packed_add", &C, 4, 0.0f, NULL, pat_a, pat_b, 0u, BS, RS,
                   0);

    // 6) addMat3InPlace (non-broadcast)
    addMat3InPlace(&C, &Bm);
    nt3_check_guards("lb_packed_add_ip_guard", cp, SPAN, GUARD, SENTINEL);
    ew3_verify_all("lb_packed_add_ip", &C, 5, 0.0f, NULL, pat_a, pat_b, 0u, BS,
                   RS, 0);

    // 7) axpyMat3 (non-broadcast)
    axpyMat3(&C, -1.25f, &Bm);
    nt3_check_guards("lb_packed_axpy_guard", cp, SPAN, GUARD, SENTINEL);
    ew3_verify_all("lb_packed_axpy", &C, 6, 0.0f, NULL, pat_a, pat_b, 0u, BS,
                   RS, 0);

    // 8) gemmMat3(alpha=0, D==C, beta=-0.75f) -> scaleMat3 in-place
    gemmMat3(&C, &Ga, &Gb, 0.0f, &C, -0.75f);
    nt3_check_guards("lb_packed_scale_ip_guard", cp, SPAN, GUARD, SENTINEL);
    nt3_check_guards("lb_packed_src_a_guard", ap, SPAN, GUARD, SENTINEL);
    nt3_check_guards("lb_packed_src_b_guard", bp, SPAN, GUARD, SENTINEL);
    ew3_verify_all("lb_packed_scale_ip", &C, 7, -0.75f, NULL, pat_a, pat_b, 0u,
                   BS, RS, 0);

    // 9) subtractMat3 (packed NT >= 8M)
    subtractMat3(&C, &A, &Bm);
    nt3_check_guards("lb_packed_sub_guard", cp, SPAN, GUARD, SENTINEL);
    ew3_verify_all("lb_packed_sub", &C, 8, 0.0f, NULL, pat_a, pat_b, 0u, BS, RS,
                   0);

    // 10) subtractMat3InPlace (packed 1D flatten >= 8M)
    subtractMat3InPlace(&C, &Bm);
    nt3_check_guards("lb_packed_sub_ip_guard", cp, SPAN, GUARD, SENTINEL);
    ew3_verify_all("lb_packed_sub_ip", &C, 9, 0.0f, NULL, pat_a, pat_b, 0u, BS,
                   RS, 0);

    // 11) mulElemMat3 (packed NT >= 8M)
    mulElemMat3(&C, &A, &Bm);
    nt3_check_guards("lb_packed_mul_guard", cp, SPAN, GUARD, SENTINEL);
    ew3_verify_all("lb_packed_mul", &C, 10, 0.0f, NULL, pat_a, pat_b, 0u, BS,
                   RS, 0);

    // 12) mulElemMat3InPlace (packed 1D flatten >= 8M)
    mulElemMat3InPlace(&C, &Bm);
    nt3_check_guards("lb_packed_mul_ip_guard", cp, SPAN, GUARD, SENTINEL);
    ew3_verify_all("lb_packed_mul_ip", &C, 11, 0.0f, NULL, pat_a, pat_b, 0u, BS,
                   RS, 0);
  }

  free(raw_a);
  free(raw_b);
  free(raw_c);
  free(pat_a);
  free(pat_b);
}

static void verify_small_slice3_case(const char *prefix, uint32_t B, uint32_t M,
                                     uint32_t N, uint32_t rpad, uint32_t bpad,
                                     size_t off_a, size_t off_bc, float *base_a,
                                     float *base_b, float *base_c,
                                     const float *pat_a, const float *pat_b,
                                     size_t guard) {
  if (M > 32u || N > 32u)
    return;

  const float SENTINEL = 12345.625f;
  const float QNAN = make_float_bits(0x7FC12345u);
  const float NQNAN = make_float_bits(0xFFC54321u);
  const uint32_t rs = N + rpad;
  const uint32_t bs = M * rs + bpad;
  const size_t span = (size_t)B * bs;
  const int padded = (rpad > 0u || bpad > 0u);
  const size_t b1_slice = 7u;
  const size_t b1_pat_base = (b1_slice * (size_t)bs) % NT3_PAT_LEN;
  char tag[96];

  float *ap = base_a + off_a;
  float *bp = base_b + off_bc;
  float *cp = base_c + off_bc;

  nt3_fill_repeat(ap, span, pat_a, NT3_PAT_LEN);
  nt3_fill_repeat(bp, span, pat_b, NT3_PAT_LEN);
  nt3_set_guards(ap, span, guard, SENTINEL);
  nt3_set_guards(bp, span, guard, SENTINEL);
  nt3_set_guards(cp, span, guard, SENTINEL);
  if (padded) {
    nt3_set_padding(ap, B, M, N, bs, rs, SENTINEL);
    nt3_set_padding(bp, B, M, N, bs, rs, SENTINEL);
    nt3_set_padding(cp, B, M, N, bs, rs, SENTINEL);
  }

  float ga_buf[32];
  float gb_buf[32];
  for (uint32_t i = 0; i < M; ++i)
    ga_buf[i] = NAN;
  for (uint32_t j = 0; j < N; ++j)
    gb_buf[j] = NAN;

  Mat3 Ga = {1u, M, 1u, M, 1u, 1u, ga_buf};
  Mat3 Gb = {1u, 1u, N, N, N, 1u, gb_buf};
  Mat3 A = {B, M, N, bs, rs, 1u, ap};
  Mat3 Bm = {B, M, N, bs, rs, 1u, bp};
  Mat3 B1 = {1u, M, N, bs + 19u, rs, 1u, bp + b1_slice * (size_t)bs};
  Mat3 C = {B, M, N, bs, rs, 1u, cp};

  if (!padded) {
    // Compact C/A with B[1]/D[1] broadcast: broadcast must disable cross-batch
    // 1D flattening even though strides are packed.
    gemmMat3(&C, &Ga, &Gb, 0.0f, &B1, 1.5f);
    snprintf(tag, sizeof(tag), "%s_scale_d1_guard", prefix);
    nt3_check_guards(tag, cp, span, guard, SENTINEL);
    snprintf(tag, sizeof(tag), "%s_scale_d1", prefix);
    ew3_verify_all(tag, &C, 3, 1.5f, NULL, pat_a, pat_b, b1_pat_base, bs, rs,
                   1);

    addMat3(&C, &A, &B1);
    snprintf(tag, sizeof(tag), "%s_add_b1_guard", prefix);
    nt3_check_guards(tag, cp, span, guard, SENTINEL);
    snprintf(tag, sizeof(tag), "%s_add_b1", prefix);
    ew3_verify_all(tag, &C, 4, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs,
                   1);

    addMat3InPlace(&C, &B1);
    snprintf(tag, sizeof(tag), "%s_add_ip_b1_guard", prefix);
    nt3_check_guards(tag, cp, span, guard, SENTINEL);
    snprintf(tag, sizeof(tag), "%s_add_ip_b1", prefix);
    ew3_verify_all(tag, &C, 5, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs,
                   1);

    axpyMat3(&C, -1.25f, &B1);
    snprintf(tag, sizeof(tag), "%s_axpy_b1_guard", prefix);
    nt3_check_guards(tag, cp, span, guard, SENTINEL);
    snprintf(tag, sizeof(tag), "%s_axpy_b1", prefix);
    ew3_verify_all(tag, &C, 6, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs,
                   1);

    subtractMat3(&C, &A, &B1);
    snprintf(tag, sizeof(tag), "%s_sub_b1_guard", prefix);
    nt3_check_guards(tag, cp, span, guard, SENTINEL);
    snprintf(tag, sizeof(tag), "%s_sub_b1", prefix);
    ew3_verify_all(tag, &C, 8, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs,
                   1);

    subtractMat3InPlace(&C, &B1);
    snprintf(tag, sizeof(tag), "%s_sub_ip_b1_guard", prefix);
    nt3_check_guards(tag, cp, span, guard, SENTINEL);
    snprintf(tag, sizeof(tag), "%s_sub_ip_b1", prefix);
    ew3_verify_all(tag, &C, 9, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs,
                   1);

    mulElemMat3(&C, &A, &B1);
    snprintf(tag, sizeof(tag), "%s_mul_b1_guard", prefix);
    nt3_check_guards(tag, cp, span, guard, SENTINEL);
    snprintf(tag, sizeof(tag), "%s_mul_b1", prefix);
    ew3_verify_all(tag, &C, 10, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs,
                   1);

    mulElemMat3InPlace(&C, &B1);
    snprintf(tag, sizeof(tag), "%s_mul_ip_b1_guard", prefix);
    nt3_check_guards(tag, cp, span, guard, SENTINEL);
    snprintf(tag, sizeof(tag), "%s_mul_ip_b1", prefix);
    ew3_verify_all(tag, &C, 11, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs,
                   1);
    return;
  }

  // Padded non-packed path (packed == 0): verify all ops preserve row/batch
  // padding sentinels and produce exact results.
  fillMat3(&C, QNAN);
  snprintf(tag, sizeof(tag), "%s_fill_qnan_guard", prefix);
  nt3_check_guards(tag, cp, span, guard, SENTINEL);
  snprintf(tag, sizeof(tag), "%s_fill_qnan_pad", prefix);
  nt3_check_padding(tag, cp, B, M, N, bs, rs, SENTINEL);
  snprintf(tag, sizeof(tag), "%s_fill_qnan", prefix);
  ew3_verify_all(tag, &C, 0, QNAN, NULL, pat_a, pat_b, b1_pat_base, bs, rs, 0);

  gemmMat3(&C, &Ga, &Gb, 0.0f, NULL, 0.0f);
  snprintf(tag, sizeof(tag), "%s_clear_guard", prefix);
  nt3_check_guards(tag, cp, span, guard, SENTINEL);
  snprintf(tag, sizeof(tag), "%s_clear_pad", prefix);
  nt3_check_padding(tag, cp, B, M, N, bs, rs, SENTINEL);
  snprintf(tag, sizeof(tag), "%s_clear", prefix);
  ew3_verify_all(tag, &C, 1, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs, 0);

  fillMat3(&C, -0.0f);
  snprintf(tag, sizeof(tag), "%s_fill_negzero_guard", prefix);
  nt3_check_guards(tag, cp, span, guard, SENTINEL);
  snprintf(tag, sizeof(tag), "%s_fill_negzero_pad", prefix);
  nt3_check_padding(tag, cp, B, M, N, bs, rs, SENTINEL);
  snprintf(tag, sizeof(tag), "%s_fill_negzero", prefix);
  ew3_verify_all(tag, &C, 0, -0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs, 0);

  // copyMat3 padded with planted special IEEE-754 bit patterns
  {
    const size_t sp_idx[3] = {
        1u,
        (size_t)(B / 2u) * bs + (size_t)(M / 2u) * rs + (N / 2u),
        (size_t)(B - 1u) * bs + (size_t)(M - 1u) * rs + (N - 2u),
    };
    const float sp_val[3] = {QNAN, NQNAN, -0.0f};
    float saved[3];
    for (int s = 0; s < 3; ++s) {
      saved[s] = ap[sp_idx[s]];
      ap[sp_idx[s]] = sp_val[s];
    }
    copyMat3(&C, &A);
    snprintf(tag, sizeof(tag), "%s_copy_guard", prefix);
    nt3_check_guards(tag, cp, span, guard, SENTINEL);
    snprintf(tag, sizeof(tag), "%s_copy_pad", prefix);
    nt3_check_padding(tag, cp, B, M, N, bs, rs, SENTINEL);
    snprintf(tag, sizeof(tag), "%s_copy", prefix);
    ew3_verify_all(tag, &C, 2, 0.0f, ap, pat_a, pat_b, b1_pat_base, bs, rs, 0);
    for (int s = 0; s < 3; ++s) {
      if (!float_bit_eq(cp[sp_idx[s]], sp_val[s])) {
        snprintf(tag, sizeof(tag), "%s_copy_special", prefix);
        check_fail(tag, cp[sp_idx[s]], sp_val[s], (uint32_t)s, 0u, 0u);
      }
      ap[sp_idx[s]] = saved[s];
    }
  }

  // scaleMat3 padded: regular (-1.5f) and D[1] broadcast (+1.5f)
  gemmMat3(&C, &Ga, &Gb, 0.0f, &Bm, -1.5f);
  snprintf(tag, sizeof(tag), "%s_scale_pad", prefix);
  nt3_check_guards(tag, cp, span, guard, SENTINEL);
  nt3_check_padding(tag, cp, B, M, N, bs, rs, SENTINEL);
  snprintf(tag, sizeof(tag), "%s_scale", prefix);
  ew3_verify_all(tag, &C, 3, -1.5f, NULL, pat_a, pat_b, b1_pat_base, bs, rs, 0);

  gemmMat3(&C, &Ga, &Gb, 0.0f, &B1, 1.5f);
  snprintf(tag, sizeof(tag), "%s_scale_d1_pad", prefix);
  nt3_check_guards(tag, cp, span, guard, SENTINEL);
  nt3_check_padding(tag, cp, B, M, N, bs, rs, SENTINEL);
  snprintf(tag, sizeof(tag), "%s_scale_d1", prefix);
  ew3_verify_all(tag, &C, 3, 1.5f, NULL, pat_a, pat_b, b1_pat_base, bs, rs, 1);

  // addMat3 padded non-broadcast (+ in-place non-broadcast on smaller batch)
  addMat3(&C, &A, &Bm);
  snprintf(tag, sizeof(tag), "%s_add_pad", prefix);
  nt3_check_guards(tag, cp, span, guard, SENTINEL);
  nt3_check_padding(tag, cp, B, M, N, bs, rs, SENTINEL);
  snprintf(tag, sizeof(tag), "%s_add", prefix);
  ew3_verify_all(tag, &C, 4, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs, 0);

  if (B <= 4096u) {
    addMat3InPlace(&C, &Bm);
    snprintf(tag, sizeof(tag), "%s_add_ip_pad", prefix);
    nt3_check_guards(tag, cp, span, guard, SENTINEL);
    nt3_check_padding(tag, cp, B, M, N, bs, rs, SENTINEL);
    snprintf(tag, sizeof(tag), "%s_add_ip", prefix);
    ew3_verify_all(tag, &C, 5, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs,
                   0);

    axpyMat3(&C, -1.25f, &Bm);
    snprintf(tag, sizeof(tag), "%s_axpy_pad", prefix);
    nt3_check_guards(tag, cp, span, guard, SENTINEL);
    nt3_check_padding(tag, cp, B, M, N, bs, rs, SENTINEL);
    snprintf(tag, sizeof(tag), "%s_axpy", prefix);
    ew3_verify_all(tag, &C, 6, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs,
                   0);
  }

  // B[1] broadcast chain: addMat3 -> addMat3InPlace -> axpyMat3 -> scaleInPlace
  addMat3(&C, &A, &B1);
  snprintf(tag, sizeof(tag), "%s_add_b1_pad", prefix);
  nt3_check_guards(tag, cp, span, guard, SENTINEL);
  nt3_check_padding(tag, cp, B, M, N, bs, rs, SENTINEL);
  snprintf(tag, sizeof(tag), "%s_add_b1", prefix);
  ew3_verify_all(tag, &C, 4, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs, 1);

  addMat3InPlace(&C, &B1);
  snprintf(tag, sizeof(tag), "%s_add_ip_b1_pad", prefix);
  nt3_check_guards(tag, cp, span, guard, SENTINEL);
  nt3_check_padding(tag, cp, B, M, N, bs, rs, SENTINEL);
  snprintf(tag, sizeof(tag), "%s_add_ip_b1", prefix);
  ew3_verify_all(tag, &C, 5, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs, 1);

  axpyMat3(&C, -1.25f, &B1);
  snprintf(tag, sizeof(tag), "%s_axpy_b1_pad", prefix);
  nt3_check_guards(tag, cp, span, guard, SENTINEL);
  nt3_check_padding(tag, cp, B, M, N, bs, rs, SENTINEL);
  snprintf(tag, sizeof(tag), "%s_axpy_b1", prefix);
  ew3_verify_all(tag, &C, 6, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs, 1);

  gemmMat3(&C, &Ga, &Gb, 0.0f, &C, -0.75f);
  snprintf(tag, sizeof(tag), "%s_scale_ip_pad", prefix);
  nt3_check_guards(tag, cp, span, guard, SENTINEL);
  nt3_check_padding(tag, cp, B, M, N, bs, rs, SENTINEL);
  snprintf(tag, sizeof(tag), "%s_scale_ip", prefix);
  ew3_verify_all(tag, &C, 7, -0.75f, NULL, pat_a, pat_b, b1_pat_base, bs, rs,
                 1);

  // Padded non-packed subtractMat3 & mulElemMat3 (regular + B[1] broadcast)
  subtractMat3(&C, &A, &Bm);
  snprintf(tag, sizeof(tag), "%s_sub_pad", prefix);
  nt3_check_guards(tag, cp, span, guard, SENTINEL);
  nt3_check_padding(tag, cp, B, M, N, bs, rs, SENTINEL);
  snprintf(tag, sizeof(tag), "%s_sub", prefix);
  ew3_verify_all(tag, &C, 8, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs, 0);

  mulElemMat3(&C, &A, &Bm);
  snprintf(tag, sizeof(tag), "%s_mul_pad", prefix);
  nt3_check_guards(tag, cp, span, guard, SENTINEL);
  nt3_check_padding(tag, cp, B, M, N, bs, rs, SENTINEL);
  snprintf(tag, sizeof(tag), "%s_mul", prefix);
  ew3_verify_all(tag, &C, 10, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs, 0);

  subtractMat3(&C, &A, &B1);
  snprintf(tag, sizeof(tag), "%s_sub_b1_pad", prefix);
  nt3_check_guards(tag, cp, span, guard, SENTINEL);
  nt3_check_padding(tag, cp, B, M, N, bs, rs, SENTINEL);
  snprintf(tag, sizeof(tag), "%s_sub_b1", prefix);
  ew3_verify_all(tag, &C, 8, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs, 1);

  subtractMat3InPlace(&C, &B1);
  snprintf(tag, sizeof(tag), "%s_sub_ip_b1_pad", prefix);
  nt3_check_guards(tag, cp, span, guard, SENTINEL);
  nt3_check_padding(tag, cp, B, M, N, bs, rs, SENTINEL);
  snprintf(tag, sizeof(tag), "%s_sub_ip_b1", prefix);
  ew3_verify_all(tag, &C, 9, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs, 1);

  mulElemMat3(&C, &A, &B1);
  snprintf(tag, sizeof(tag), "%s_mul_b1_pad", prefix);
  nt3_check_guards(tag, cp, span, guard, SENTINEL);
  nt3_check_padding(tag, cp, B, M, N, bs, rs, SENTINEL);
  snprintf(tag, sizeof(tag), "%s_mul_b1", prefix);
  ew3_verify_all(tag, &C, 10, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs, 1);

  mulElemMat3InPlace(&C, &B1);
  snprintf(tag, sizeof(tag), "%s_mul_ip_b1_pad", prefix);
  nt3_check_guards(tag, cp, span, guard, SENTINEL);
  nt3_check_padding(tag, cp, B, M, N, bs, rs, SENTINEL);
  snprintf(tag, sizeof(tag), "%s_mul_ip_b1", prefix);
  ew3_verify_all(tag, &C, 11, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs, 1);
}

static void test_small_slice_nonpacked_bcast3(void) {
  // Small-slice (M*N < 4096) non-packed & broadcast tests:
  //   1) [4096, 8, 9] (M*N = 72) compact B[1]/D[1] broadcast + padded
  //   2) [32768, 16, 17] (8,912,896 >= 8M, M*N = 272 < 4096) compact B[1]/D[1]
  //      broadcast + padded (rpad=3, bpad=5 -> span = 10,649,600)
  const uint32_t BIG_B = 32768u;
  const uint32_t BIG_M = 16u;
  const uint32_t BIG_N = 17u;
  const uint32_t BIG_RPAD = 3u;
  const uint32_t BIG_BPAD = 5u;
  const uint32_t BIG_RS = BIG_N + BIG_RPAD;
  const uint32_t BIG_BS = BIG_M * BIG_RS + BIG_BPAD;
  const size_t MAX_SPAN = (size_t)BIG_B * BIG_BS; // 10,649,600
  const size_t GUARD = 64u;
  const size_t MAX_OFF = 4u;
  const size_t RAW_CAP = GUARD + 16u + MAX_OFF + MAX_SPAN + GUARD;

  float *raw_a = (float *)malloc(RAW_CAP * sizeof(float));
  float *raw_b = (float *)malloc(RAW_CAP * sizeof(float));
  float *raw_c = (float *)malloc(RAW_CAP * sizeof(float));
  float *pat_a = (float *)malloc((size_t)NT3_PAT_LEN * sizeof(float));
  float *pat_b = (float *)malloc((size_t)NT3_PAT_LEN * sizeof(float));
  if (!raw_a || !raw_b || !raw_c || !pat_a || !pat_b) {
    fprintf(stderr,
            "FAIL [test_small_slice_nonpacked_bcast3]: allocation failed\n");
    ++g_failures;
    free(raw_a);
    free(raw_b);
    free(raw_c);
    free(pat_a);
    free(pat_b);
    return;
  }

  ew3_init_dyadic_patterns(pat_a, pat_b);

  float *base_a = nt3_align64_guard_base(raw_a, GUARD);
  float *base_b = nt3_align64_guard_base(raw_b, GUARD);
  float *base_c = nt3_align64_guard_base(raw_c, GUARD);

  // 1) [4096, 8, 9] (M*N = 72 < 4096)
  verify_small_slice3_case("ss4k_compact_bcast", 4096u, 8u, 9u, 0u, 0u, 1u, 4u,
                           base_a, base_b, base_c, pat_a, pat_b, GUARD);
  verify_small_slice3_case("ss4k_padded", 4096u, 8u, 9u, 5u, 7u, 4u, 1u, base_a,
                           base_b, base_c, pat_a, pat_b, GUARD);

  // 2) [32768, 16, 17] (8.9M >= 8M, M*N = 272 < 4096)
  verify_small_slice3_case("ss32k_compact_bcast", BIG_B, BIG_M, BIG_N, 0u, 0u,
                           1u, 4u, base_a, base_b, base_c, pat_a, pat_b, GUARD);
  verify_small_slice3_case("ss32k_padded", BIG_B, BIG_M, BIG_N, BIG_RPAD,
                           BIG_BPAD, 4u, 1u, base_a, base_b, base_c, pat_a,
                           pat_b, GUARD);

  free(raw_a);
  free(raw_b);
  free(raw_c);
  free(pat_a);
  free(pat_b);
}

static void verify_wide_short_inplace3_case(const char *tag, uint32_t rpad,
                                            uint32_t bpad, size_t off_a,
                                            size_t off_b, int b_bcast,
                                            float *base_a, float *base_b,
                                            float *base_c, const float *pat_a,
                                            const float *pat_b, size_t guard) {
  const uint32_t B = 2u;
  const uint32_t M = 4u;
  const uint32_t N = 131072u;
  const float SENTINEL = 12345.625f;
  const float AXPY_ALPHA = -1.5f;
  const uint32_t rs = N + rpad;
  const uint32_t bs = M * rs + bpad;
  const size_t span = (size_t)B * bs;
  const int padded = (rpad > 0u || bpad > 0u);
  const size_t b1_pat_base = (size_t)bs % NT3_PAT_LEN;
  char step_tag[96];

  float *ap = base_a + off_a;
  float *bp = base_b + off_b;
  float *cp = base_c + off_a;
  nt3_fill_repeat(ap, span, pat_a, NT3_PAT_LEN);
  nt3_fill_repeat(bp, span, pat_b, NT3_PAT_LEN);
  nt3_set_guards(ap, span, guard, SENTINEL);
  nt3_set_guards(bp, span, guard, SENTINEL);
  nt3_set_guards(cp, span, guard, SENTINEL);
  if (padded) {
    nt3_set_padding(ap, B, M, N, bs, rs, SENTINEL);
    nt3_set_padding(bp, B, M, N, bs, rs, SENTINEL);
    nt3_set_padding(cp, B, M, N, bs, rs, SENTINEL);
  }

  Mat3 A = {B, M, N, bs, rs, 1u, ap};
  Mat3 A1 = {1u, M, N, bs + 11u, rs, 1u, ap + (size_t)bs};
  Mat3 Bm = {B, M, N, bs, rs, 1u, bp};
  Mat3 B1 = {1u, M, N, bs + 13u, rs, 1u, bp + (size_t)bs};
  Mat3 C = {B, M, N, bs, rs, 1u, cp};
  const Mat3 *B_op = b_bcast ? &B1 : &Bm;

  // 0a) subtractMat3 & mulElemMat3 out-of-place (regular & B[1] broadcast)
  subtractMat3(&C, &A, B_op);
  snprintf(step_tag, sizeof(step_tag), "%s_sub_guard", tag);
  nt3_check_guards(step_tag, cp, span, guard, SENTINEL);
  if (padded) {
    snprintf(step_tag, sizeof(step_tag), "%s_sub_pad", tag);
    nt3_check_padding(step_tag, cp, B, M, N, bs, rs, SENTINEL);
  }
  snprintf(step_tag, sizeof(step_tag), "%s_sub", tag);
  ew3_verify_all(step_tag, &C, 8, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs,
                 b_bcast);

  mulElemMat3(&C, &A, B_op);
  snprintf(step_tag, sizeof(step_tag), "%s_mul_guard", tag);
  nt3_check_guards(step_tag, cp, span, guard, SENTINEL);
  if (padded) {
    snprintf(step_tag, sizeof(step_tag), "%s_mul_pad", tag);
    nt3_check_padding(step_tag, cp, B, M, N, bs, rs, SENTINEL);
  }
  snprintf(step_tag, sizeof(step_tag), "%s_mul", tag);
  ew3_verify_all(step_tag, &C, 10, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs,
                 rs, b_bcast);

  // 0b) A[1] broadcast for subtractMat3 & mulElemMat3
  if (b_bcast) {
    subtractMat3(&C, &A1, &Bm);
    snprintf(step_tag, sizeof(step_tag), "%s_sub_a1_guard", tag);
    nt3_check_guards(step_tag, cp, span, guard, SENTINEL);
    if (padded) {
      snprintf(step_tag, sizeof(step_tag), "%s_sub_a1_pad", tag);
      nt3_check_padding(step_tag, cp, B, M, N, bs, rs, SENTINEL);
    }
    snprintf(step_tag, sizeof(step_tag), "%s_sub_a1", tag);
    {
      size_t ib = 0u;
      int errs = 0;
      for (uint32_t b = 0; b < B; ++b) {
        size_t ia = b1_pat_base;
        for (uint32_t i = 0; i < M; ++i) {
          const float *cr = cp + (size_t)b * bs + (size_t)i * rs;
          for (uint32_t j = 0; j < N; ++j) {
            float exp = pat_a[ia] - pat_b[ib];
            if (!float_bit_eq(cr[j], exp)) {
              if (errs < 6)
                check_fail(step_tag, cr[j], exp, b, i, j);
              else
                ++g_failures;
              ++errs;
            }
            if (++ia == NT3_PAT_LEN)
              ia = 0u;
            if (++ib == NT3_PAT_LEN)
              ib = 0u;
          }
          ia += rpad;
          if (ia >= NT3_PAT_LEN)
            ia -= NT3_PAT_LEN;
          ib += rpad;
          if (ib >= NT3_PAT_LEN)
            ib -= NT3_PAT_LEN;
        }
        ib += bpad;
        if (ib >= NT3_PAT_LEN)
          ib -= NT3_PAT_LEN;
      }
    }

    mulElemMat3(&C, &A1, &Bm);
    snprintf(step_tag, sizeof(step_tag), "%s_mul_a1_guard", tag);
    nt3_check_guards(step_tag, cp, span, guard, SENTINEL);
    if (padded) {
      snprintf(step_tag, sizeof(step_tag), "%s_mul_a1_pad", tag);
      nt3_check_padding(step_tag, cp, B, M, N, bs, rs, SENTINEL);
    }
    snprintf(step_tag, sizeof(step_tag), "%s_mul_a1", tag);
    {
      size_t ib = 0u;
      int errs = 0;
      for (uint32_t b = 0; b < B; ++b) {
        size_t ia = b1_pat_base;
        for (uint32_t i = 0; i < M; ++i) {
          const float *cr = cp + (size_t)b * bs + (size_t)i * rs;
          for (uint32_t j = 0; j < N; ++j) {
            float exp = pat_a[ia] * pat_b[ib];
            if (!float_bit_eq(cr[j], exp)) {
              if (errs < 6)
                check_fail(step_tag, cr[j], exp, b, i, j);
              else
                ++g_failures;
              ++errs;
            }
            if (++ia == NT3_PAT_LEN)
              ia = 0u;
            if (++ib == NT3_PAT_LEN)
              ib = 0u;
          }
          ia += rpad;
          if (ia >= NT3_PAT_LEN)
            ia -= NT3_PAT_LEN;
          ib += rpad;
          if (ib >= NT3_PAT_LEN)
            ib -= NT3_PAT_LEN;
        }
        ib += bpad;
        if (ib >= NT3_PAT_LEN)
          ib -= NT3_PAT_LEN;
      }
    }
  }

  // 1) addMat3InPlace: A = a0 + b0
  addMat3InPlace(&A, B_op);
  snprintf(step_tag, sizeof(step_tag), "%s_add_ip_guard", tag);
  nt3_check_guards(step_tag, ap, span, guard, SENTINEL);
  nt3_check_guards(step_tag, bp, span, guard, SENTINEL);
  if (padded) {
    snprintf(step_tag, sizeof(step_tag), "%s_add_ip_pad", tag);
    nt3_check_padding(step_tag, ap, B, M, N, bs, rs, SENTINEL);
  }
  snprintf(step_tag, sizeof(step_tag), "%s_add_ip", tag);
  ew3_verify_all(step_tag, &A, 4, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs,
                 b_bcast);

  // 2) axpyMat3: A = (a0 + b0) + (-1.5f) * b0
  axpyMat3(&A, AXPY_ALPHA, B_op);
  snprintf(step_tag, sizeof(step_tag), "%s_axpy_guard", tag);
  nt3_check_guards(step_tag, ap, span, guard, SENTINEL);
  if (padded) {
    snprintf(step_tag, sizeof(step_tag), "%s_axpy_pad", tag);
    nt3_check_padding(step_tag, ap, B, M, N, bs, rs, SENTINEL);
  }
  snprintf(step_tag, sizeof(step_tag), "%s_axpy", tag);
  {
    size_t ia = 0u;
    int errs = 0;
    for (uint32_t b = 0; b < B; ++b) {
      const float *ab = ap + (size_t)b * bs;
      size_t ib = b_bcast ? b1_pat_base : ia;
      for (uint32_t i = 0; i < M; ++i) {
        const float *ar = ab + (size_t)i * rs;
        for (uint32_t j = 0; j < N; ++j) {
          float exp = (pat_a[ia] + pat_b[ib]) + AXPY_ALPHA * pat_b[ib];
          if (!float_bit_eq(ar[j], exp)) {
            if (errs < 6)
              check_fail(step_tag, ar[j], exp, b, i, j);
            else
              ++g_failures;
            ++errs;
          }
          if (++ia == NT3_PAT_LEN)
            ia = 0u;
          if (++ib == NT3_PAT_LEN)
            ib = 0u;
        }
        ia += rpad;
        if (ia >= NT3_PAT_LEN)
          ia -= NT3_PAT_LEN;
        ib += rpad;
        if (ib >= NT3_PAT_LEN)
          ib -= NT3_PAT_LEN;
      }
      ia += bpad;
      if (ia >= NT3_PAT_LEN)
        ia -= NT3_PAT_LEN;
    }
  }

  // 3) Reset A = a0, then subtractMat3InPlace & mulElemMat3InPlace
  nt3_fill_repeat(ap, span, pat_a, NT3_PAT_LEN);
  if (padded)
    nt3_set_padding(ap, B, M, N, bs, rs, SENTINEL);
  subtractMat3InPlace(&A, B_op);
  snprintf(step_tag, sizeof(step_tag), "%s_sub_ip_guard", tag);
  nt3_check_guards(step_tag, ap, span, guard, SENTINEL);
  if (padded) {
    snprintf(step_tag, sizeof(step_tag), "%s_sub_ip_pad", tag);
    nt3_check_padding(step_tag, ap, B, M, N, bs, rs, SENTINEL);
  }
  snprintf(step_tag, sizeof(step_tag), "%s_sub_ip", tag);
  ew3_verify_all(step_tag, &A, 8, 0.0f, NULL, pat_a, pat_b, b1_pat_base, bs, rs,
                 b_bcast);

  mulElemMat3InPlace(&A, B_op);
  snprintf(step_tag, sizeof(step_tag), "%s_mul_ip_guard", tag);
  nt3_check_guards(step_tag, ap, span, guard, SENTINEL);
  if (padded) {
    snprintf(step_tag, sizeof(step_tag), "%s_mul_ip_pad", tag);
    nt3_check_padding(step_tag, ap, B, M, N, bs, rs, SENTINEL);
  }
  snprintf(step_tag, sizeof(step_tag), "%s_mul_ip", tag);
  {
    size_t ia = 0u;
    int errs = 0;
    for (uint32_t b = 0; b < B; ++b) {
      const float *ab = ap + (size_t)b * bs;
      size_t ib = b_bcast ? b1_pat_base : ia;
      for (uint32_t i = 0; i < M; ++i) {
        const float *ar = ab + (size_t)i * rs;
        for (uint32_t j = 0; j < N; ++j) {
          float exp = (pat_a[ia] - pat_b[ib]) * pat_b[ib];
          if (!float_bit_eq(ar[j], exp)) {
            if (errs < 6)
              check_fail(step_tag, ar[j], exp, b, i, j);
            else
              ++g_failures;
            ++errs;
          }
          if (++ia == NT3_PAT_LEN)
            ia = 0u;
          if (++ib == NT3_PAT_LEN)
            ib = 0u;
        }
        ia += rpad;
        if (ia >= NT3_PAT_LEN)
          ia -= NT3_PAT_LEN;
        ib += rpad;
        if (ib >= NT3_PAT_LEN)
          ib -= NT3_PAT_LEN;
      }
      ia += bpad;
      if (ia >= NT3_PAT_LEN)
        ia -= NT3_PAT_LEN;
    }
  }
}

static void test_wide_short_inplace3(void) {
  // Wide-short [2, 4, 131072] (1,048,576 > 512K, 8 flat rows):
  // exercises min_chunk = 1 parallel partitioning in addMat3InPlace, axpyMat3,
  // subtractMat3[InPlace], and mulElemMat3[InPlace] across compact/padded and
  // regular / A[1] / B[1]-broadcast layouts.
  const uint32_t B = 2u;
  const uint32_t M = 4u;
  const uint32_t N = 131072u;
  const uint32_t RPAD = 5u;
  const uint32_t BPAD = 7u;
  const size_t MAX_SPAN = (size_t)B * ((size_t)M * (N + RPAD) + BPAD);
  const size_t GUARD = 64u;
  const size_t MAX_OFF = 4u;
  const size_t RAW_CAP = GUARD + 16u + MAX_OFF + MAX_SPAN + GUARD;

  float *raw_a = (float *)malloc(RAW_CAP * sizeof(float));
  float *raw_b = (float *)malloc(RAW_CAP * sizeof(float));
  float *raw_c = (float *)malloc(RAW_CAP * sizeof(float));
  float *pat_a = (float *)malloc((size_t)NT3_PAT_LEN * sizeof(float));
  float *pat_b = (float *)malloc((size_t)NT3_PAT_LEN * sizeof(float));
  if (!raw_a || !raw_b || !raw_c || !pat_a || !pat_b) {
    fprintf(stderr, "FAIL [test_wide_short_inplace3]: allocation failed\n");
    ++g_failures;
    free(raw_a);
    free(raw_b);
    free(raw_c);
    free(pat_a);
    free(pat_b);
    return;
  }

  ew3_init_dyadic_patterns(pat_a, pat_b);

  float *base_a = nt3_align64_guard_base(raw_a, GUARD);
  float *base_b = nt3_align64_guard_base(raw_b, GUARD);
  float *base_c = nt3_align64_guard_base(raw_c, GUARD);

  verify_wide_short_inplace3_case("ws3_compact", 0u, 0u, 1u, 4u, 0, base_a,
                                  base_b, base_c, pat_a, pat_b, GUARD);
  verify_wide_short_inplace3_case("ws3_compact_b1", 0u, 0u, 4u, 1u, 1, base_a,
                                  base_b, base_c, pat_a, pat_b, GUARD);
  verify_wide_short_inplace3_case("ws3_padded", RPAD, BPAD, 1u, 4u, 0, base_a,
                                  base_b, base_c, pat_a, pat_b, GUARD);
  verify_wide_short_inplace3_case("ws3_padded_b1", RPAD, BPAD, 4u, 1u, 1,
                                  base_a, base_b, base_c, pat_a, pat_b, GUARD);

  free(raw_a);
  free(raw_b);
  free(raw_c);
  free(pat_a);
  free(pat_b);
}

// ============================================================================
// P0-2: Mat3 Tiny GEMM & Row/Col-GEMV Batch-Parallel + Broadcast Tests
// ============================================================================

static void verify_gemm3_nan_dc_beta0(const char *name, uint32_t batch,
                                      uint32_t M, uint32_t N, uint32_t K,
                                      uint32_t ba, uint32_t bb, int transA,
                                      int transB, float alpha, Rng *rng) {
  const uint32_t row_pad = 5u;
  const uint32_t batch_pad = 11u;
  const float SENTINEL = 54321.125f;

  uint32_t a_rows = transA ? K : M;
  uint32_t a_cols = transA ? M : K;
  uint32_t a_rs = a_cols + row_pad;
  uint32_t a_bs = a_rows * a_rs + batch_pad;
  float *a_buf = (float *)calloc((size_t)(ba + 1u) * a_bs + 1u, sizeof(float));

  uint32_t b_rows = transB ? N : K;
  uint32_t b_cols = transB ? K : N;
  uint32_t b_rs = b_cols + row_pad;
  uint32_t b_bs = b_rows * b_rs + batch_pad;
  float *b_buf = (float *)calloc((size_t)(bb + 1u) * b_bs + 1u, sizeof(float));

  uint32_t c_rs = N + row_pad;
  uint32_t c_bs = M * c_rs + batch_pad;
  size_t c_total = (size_t)(batch + 1u) * c_bs + 1u;
  float *c_buf = (float *)malloc(c_total * sizeof(float));
  fill_sentinel_buf(c_buf, c_total, SENTINEL);

  Mat3 A_base = {ba, a_rows, a_cols, a_bs, a_rs, 1u, a_buf};
  Mat3 B_base = {bb, b_rows, b_cols, b_bs, b_rs, 1u, b_buf};
  Mat3 C = {batch, M, N, c_bs, c_rs, 1u, c_buf};
  fill_rand3(&A_base, rng);
  fill_rand3(&B_base, rng);
  fillMat3(&C, NAN);

  Mat3 A = transA ? transposeMat3(&A_base) : A_base;
  Mat3 B = transB ? transposeMat3(&B_base) : B_base;

  double *ref = (double *)calloc((size_t)batch * M * N + 1u, sizeof(double));
  ref_gemm3(ref, &A, &B, alpha, &C, 0.0f, batch, M, N, K);

  gemmMat3(&C, &A, &B, alpha, &C, 0.0f);

  float tol = 1e-4f * (1.0f + sqrtf((float)K) * (fabsf(alpha) + 1.0f));
  int errs = 0;
  for (uint32_t b = 0; b < batch && errs < 3; ++b) {
    for (uint32_t i = 0; i < M && errs < 3; ++i) {
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        float got = get3(&C, b, i, j);
        float exp = (float)ref[((size_t)b * M + i) * N + j];
        if (!finite_close(got, exp, tol)) {
          check_fail(name, got, exp, b, i, j);
          ++errs;
        }
      }
    }
  }
  verify_pad_sentinels3(name, c_buf, batch, M, N, c_rs, c_bs, SENTINEL);

  free(a_buf);
  free(b_buf);
  free(c_buf);
  free(ref);
}

static void verify_gemm3_permuted_shape(const char *name, uint32_t B,
                                        uint32_t M, uint32_t N, uint32_t K,
                                        Rng *rng) {
  const float SENTINEL = 54321.125f;
  const uint32_t rpad = 3u, bpad = 5u;

  uint32_t a_rs = B + rpad, a_bs = K * a_rs + bpad;
  uint32_t b_rs = B + rpad, b_bs = N * b_rs + bpad;
  uint32_t c_rs = B + rpad, c_bs = N * c_rs + bpad;
  size_t a_tot = (size_t)(M + 1u) * a_bs + 1u;
  size_t b_tot = (size_t)(K + 1u) * b_bs + 1u;
  size_t c_tot = (size_t)(M + 1u) * c_bs + 1u;

  float *ab = (float *)calloc(a_tot, sizeof(float));
  float *bb = (float *)calloc(b_tot, sizeof(float));
  float *cb = (float *)malloc(c_tot * sizeof(float));
  float *db = (float *)calloc(c_tot, sizeof(float));
  double *ref = (double *)calloc((size_t)B * M * N + 1u, sizeof(double));
  fill_sentinel_buf(cb, c_tot, SENTINEL);

  Mat3 A_raw = {M, K, B, a_bs, a_rs, 1u, ab};
  Mat3 B_raw = {K, N, B, b_bs, b_rs, 1u, bb};
  Mat3 C_raw = {M, N, B, c_bs, c_rs, 1u, cb};
  Mat3 D_raw = {M, N, B, c_bs, c_rs, 1u, db};
  fill_rand3(&A_raw, rng);
  fill_rand3(&B_raw, rng);
  fill_rand3(&D_raw, rng);

  Mat3 A = permuteMat3(&A_raw, 2u, 0u, 1u);
  Mat3 Bv = permuteMat3(&B_raw, 2u, 0u, 1u);
  Mat3 C = permuteMat3(&C_raw, 2u, 0u, 1u);
  Mat3 D = permuteMat3(&D_raw, 2u, 0u, 1u);

  // D == C with NaN-filled C & beta == 0
  fillMat3(&C, NAN);
  ref_gemm3(ref, &A, &Bv, -1.25f, &C, 0.0f, B, M, N, K);
  gemmMat3(&C, &A, &Bv, -1.25f, &C, 0.0f);
  float tol = 1e-4f * (1.0f + sqrtf((float)K) * 2.5f);
  for (uint32_t b = 0; b < B; ++b)
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t j = 0; j < N; ++j) {
        float got = get3(&C, b, i, j);
        float exp = (float)ref[((size_t)b * M + i) * N + j];
        if (!finite_close(got, exp, tol)) {
          check_fail(name, got, exp, b, i, j);
          b = B;
          i = M;
          break;
        }
      }
  verify_pad_sentinels3(name, cb, M, N, B, c_rs, c_bs, SENTINEL);

  // D != C with alpha=-1.25, beta=0.75
  ref_gemm3(ref, &A, &Bv, -1.25f, &D, 0.75f, B, M, N, K);
  gemmMat3(&C, &A, &Bv, -1.25f, &D, 0.75f);
  for (uint32_t b = 0; b < B; ++b)
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t j = 0; j < N; ++j) {
        float got = get3(&C, b, i, j);
        float exp = (float)ref[((size_t)b * M + i) * N + j];
        if (!finite_close(got, exp, tol)) {
          check_fail(name, got, exp, b, i, j);
          b = B;
          i = M;
          break;
        }
      }
  verify_pad_sentinels3(name, cb, M, N, B, c_rs, c_bs, SENTINEL);

  free(ab);
  free(bb);
  free(cb);
  free(db);
  free(ref);
}

static void test_tiny_and_gemv3(Rng *rng) {
  // 1) Batched Tiny GEMM: [16, 4, 2, 3], [16, 4, 3, 2], [16, 7, 9, 13],
  //    and MT batch-parallel [256, 16, 16, 16] (1M >= 512K, slice = 4096).
  verify_gemm3_case("tiny3_16_4x2x3_NN", 16, 4, 2, 3, 16, 16, 16, 0, 0, 0, 0, 0,
                    1.0f, 0.0f, rng);
  verify_gemm3_case("tiny3_16_4x2x3_bcastB", 16, 4, 2, 3, 16, 1, 1, 0, 1, 0, 0,
                    1, -1.5f, 0.75f, rng);
  verify_gemm3_case("tiny3_16_4x2x3_bcastA_DC", 16, 4, 2, 3, 1, 16, 16, 1, 0, 0,
                    0, 2, 1.25f, -0.5f, rng);
  verify_gemm3_case("tiny3_16_4x2x3_TT_tC", 16, 4, 2, 3, 16, 16, 16, 1, 1, 1, 1,
                    1, 1.0f, 1.0f, rng);
  verify_gemm3_nan_dc_beta0("tiny3_16_4x2x3_nanDC", 16, 4, 2, 3, 16, 16, 0, 0,
                            -1.25f, rng);
  verify_gemm3_case("tiny3_16_4x3x2_NT", 16, 4, 3, 2, 16, 16, 1, 0, 1, 0, 0, 1,
                    -1.25f, 0.5f, rng);
  verify_gemm3_case("tiny3_16_7x9x13_DC", 16, 7, 9, 13, 16, 16, 16, 0, 1, 0, 0,
                    2, 1.5f, -0.75f, rng);
  verify_gemm3_case("tiny3_256_16x16x16_mt", 256, 16, 16, 16, 256, 256, 256, 0,
                    1, 0, 0, 2, -1.25f, 0.5f, rng);

  // 2) Batched Row-GEMV (M == 1): [16, 1, 65, 33] (B[1] broadcast & regular,
  //    B row-major & B^T col-major, strided A, D==C, beta==0 NaN protection),
  //    plus MT batch-parallel [64, 1, 129, 65] (536,640 >= 524,288).
  verify_gemm3_case("rgemv3_16_rm", 16, 1, 65, 33, 16, 16, 16, 0, 0, 0, 0, 0,
                    1.0f, 0.0f, rng);
  verify_gemm3_case("rgemv3_16_cm_DC", 16, 1, 65, 33, 16, 16, 16, 0, 1, 0, 0, 2,
                    -1.5f, 0.75f, rng);
  verify_gemm3_case("rgemv3_16_bcastB_rm", 16, 1, 65, 33, 16, 1, 1, 0, 0, 0, 0,
                    1, 1.25f, -0.75f, rng);
  verify_gemm3_case("rgemv3_16_bcastB_cm_DC", 16, 1, 65, 33, 16, 1, 16, 0, 1, 0,
                    0, 2, -1.25f, 1.0f, rng);
  verify_gemm3_case("rgemv3_16_stridedA_cm", 16, 1, 65, 33, 16, 16, 1, 1, 1, 0,
                    0, 1, -1.5f, 0.5f, rng);
  verify_gemm3_nan_dc_beta0("rgemv3_16_rm_nanDC", 16, 1, 65, 33, 16, 16, 0, 0,
                            1.0f, rng);
  verify_gemm3_nan_dc_beta0("rgemv3_16_cm_nanDC", 16, 1, 65, 33, 16, 16, 0, 1,
                            -1.5f, rng);
  verify_gemm3_nan_dc_beta0("rgemv3_16_bcastB_nanDC", 16, 1, 65, 33, 16, 1, 0,
                            1, -1.5f, rng);
  verify_gemm3_case("rgemv3_64_mt_rm", 64, 1, 129, 65, 64, 64, 64, 0, 0, 0, 0,
                    2, -1.25f, 0.5f, rng);
  verify_gemm3_case("rgemv3_64_mt_cm", 64, 1, 129, 65, 64, 64, 64, 0, 1, 0, 0,
                    2, -1.25f, 0.5f, rng);

  // 3) Batched Col-GEMV (N == 1): [16, 33, 1, 65] (A row-major & A^T col-major,
  //    A[1]/B[1] broadcast, D==C, beta==0 NaN protection) + MT [64, 129, 1, 65]
  verify_gemm3_case("cgemv3_16_Arm", 16, 33, 1, 65, 16, 16, 16, 0, 0, 0, 0, 0,
                    1.0f, 0.0f, rng);
  verify_gemm3_case("cgemv3_16_Acm_DC", 16, 33, 1, 65, 16, 16, 16, 1, 0, 0, 0,
                    2, -1.5f, 0.75f, rng);
  verify_gemm3_case("cgemv3_16_bcastB", 16, 33, 1, 65, 16, 1, 1, 0, 1, 0, 0, 1,
                    1.25f, -0.5f, rng);
  verify_gemm3_case("cgemv3_16_bcastA_DC", 16, 33, 1, 65, 1, 16, 16, 1, 1, 0, 0,
                    2, -1.25f, 1.0f, rng);
  verify_gemm3_nan_dc_beta0("cgemv3_16_Arm_nanDC", 16, 33, 1, 65, 16, 16, 0, 0,
                            1.0f, rng);
  verify_gemm3_nan_dc_beta0("cgemv3_16_Acm_nanDC", 16, 33, 1, 65, 16, 16, 1, 0,
                            -1.5f, rng);
  verify_gemm3_case("cgemv3_64_mt_Arm", 64, 129, 1, 65, 64, 64, 64, 0, 0, 0, 0,
                    2, -1.25f, 0.5f, rng);
  verify_gemm3_case("cgemv3_64_mt_Acm", 64, 129, 1, 65, 64, 64, 64, 1, 0, 0, 0,
                    2, -1.25f, 0.5f, rng);

  // 4) Permuted arbitrary double-non-1 stride Tiny / Row-GEMV / Col-GEMV
  verify_gemm3_permuted_shape("tiny3_perm_8_4x5x7", 8, 4, 5, 7, rng);
  verify_gemm3_permuted_shape("rgemv3_perm_8_1x17x19", 8, 1, 17, 19, rng);
  verify_gemm3_permuted_shape("cgemv3_perm_8_17x1x19", 8, 17, 1, 19, rng);
}

// ============================================================================
// P0-3: subtractMat3[InPlace] & mulElemMat3[InPlace] comprehensive coverage
// ============================================================================

static void test_sub_mul_elem3(Rng *rng) {
  const float SENTINEL = 54321.125f;

  // 1) Zero dimensions: safely no-op without modifying guard buffer.
  {
    const uint32_t zdims[3][3] = {{0u, 5u, 5u}, {3u, 0u, 5u}, {3u, 5u, 0u}};
    float guard[16];
    fill_sentinel_buf(guard, 16u, SENTINEL);
    for (size_t t = 0; t < 3u; ++t) {
      uint32_t B = zdims[t][0], M = zdims[t][1], N = zdims[t][2];
      Mat3 A = {B, M, N, 25u, 5u, 1u, guard};
      Mat3 Bm = {B, M, N, 25u, 5u, 1u, guard + 8u};
      Mat3 C = {B, M, N, 25u, 5u, 1u, guard};
      subtractMat3(&C, &A, &Bm);
      subtractMat3InPlace(&A, &Bm);
      mulElemMat3(&C, &A, &Bm);
      mulElemMat3InPlace(&A, &Bm);
      for (size_t k = 0; k < 16u; ++k) {
        if (!float_bit_eq(guard[k], SENTINEL)) {
          check_fail("sub_mul3_zero_guard", guard[k], SENTINEL, (uint32_t)t,
                     (uint32_t)k, 0u);
          break;
        }
      }
    }
  }

  // 2) Compact, padded, A[1]/B[1] broadcast, and permuted arbitrary strides.
  const uint32_t dims[][3] = {
      {1u, 1u, 1u},
      {5u, 7u, 19u},
      {17u, 13u, 35u},
      {32u, 65u, 67u},
  };
  for (size_t d = 0; d < sizeof(dims) / sizeof(dims[0]); ++d) {
    const uint32_t B = dims[d][0], M = dims[d][1], N = dims[d][2];
    for (int padded = 0; padded <= 1; ++padded) {
      const uint32_t rpad = padded ? 5u : 0u;
      const uint32_t bpad = padded ? 11u : 0u;
      const uint32_t rs = N + rpad;
      const uint32_t bs = M * rs + bpad;
      const size_t total = (size_t)(B + 1u) * bs + 1u;
      const size_t s1_tot = (size_t)2u * bs + 1u;

      float *ab = (float *)malloc(total * sizeof(float));
      float *a0 = (float *)malloc(total * sizeof(float));
      float *a1b = (float *)malloc(s1_tot * sizeof(float));
      float *bb = (float *)malloc(total * sizeof(float));
      float *b1b = (float *)malloc(s1_tot * sizeof(float));
      float *cb = (float *)malloc(total * sizeof(float));
      fill_sentinel_buf(ab, total, SENTINEL);
      fill_sentinel_buf(a1b, s1_tot, SENTINEL);
      fill_sentinel_buf(bb, total, SENTINEL);
      fill_sentinel_buf(b1b, s1_tot, SENTINEL);
      fill_sentinel_buf(cb, total, SENTINEL);

      Mat3 A = {B, M, N, bs, rs, 1u, ab};
      Mat3 A0 = {B, M, N, bs, rs, 1u, a0};
      Mat3 A1 = {1u, M, N, bs, rs, 1u, a1b};
      Mat3 Bm = {B, M, N, bs, rs, 1u, bb};
      Mat3 B1 = {1u, M, N, bs, rs, 1u, b1b};
      Mat3 C = {B, M, N, bs, rs, 1u, cb};
      fill_rand3(&A, rng);
      fill_rand3(&A1, rng);
      fill_rand3(&Bm, rng);
      fill_rand3(&B1, rng);
      memcpy(a0, ab, total * sizeof(float));

      // All 4 broadcast modes for subtractMat3 & mulElemMat3
      for (int bm = 0; bm < 4; ++bm) {
        const Mat3 *Ap = (bm & 1) ? &A1 : &A;
        const Mat3 *Bp = (bm & 2) ? &B1 : &Bm;

        subtractMat3(&C, Ap, Bp);
        if (padded)
          verify_pad_sentinels3("sub3_pad", cb, B, M, N, rs, bs, SENTINEL);
        for (uint32_t k = 0; k < B; ++k)
          for (uint32_t i = 0; i < M; ++i)
            for (uint32_t j = 0; j < N; ++j) {
              float va = get3(Ap, Ap->batch == 1u ? 0u : k, i, j);
              float vb = get3(Bp, Bp->batch == 1u ? 0u : k, i, j);
              if (!finite_close(get3(&C, k, i, j), (va - vb), 1e-6f)) {
                check_fail("subtractMat3", get3(&C, k, i, j), va - vb, k, i, j);
                k = B;
                i = M;
                break;
              }
            }

        mulElemMat3(&C, Ap, Bp);
        if (padded)
          verify_pad_sentinels3("mul3_pad", cb, B, M, N, rs, bs, SENTINEL);
        for (uint32_t k = 0; k < B; ++k)
          for (uint32_t i = 0; i < M; ++i)
            for (uint32_t j = 0; j < N; ++j) {
              float va = get3(Ap, Ap->batch == 1u ? 0u : k, i, j);
              float vb = get3(Bp, Bp->batch == 1u ? 0u : k, i, j);
              if (!finite_close(get3(&C, k, i, j), (va * vb), 1e-6f)) {
                check_fail("mulElemMat3", get3(&C, k, i, j), va * vb, k, i, j);
                k = B;
                i = M;
                break;
              }
            }
      }

      // In-place subtractMat3InPlace & mulElemMat3InPlace (regular + B[1])
      for (int bcast = 0; bcast <= 1; ++bcast) {
        const Mat3 *Bp = bcast ? &B1 : &Bm;

        memcpy(ab, a0, total * sizeof(float));
        subtractMat3InPlace(&A, Bp);
        if (padded)
          verify_pad_sentinels3("sub3_ip_pad", ab, B, M, N, rs, bs, SENTINEL);
        for (uint32_t k = 0; k < B; ++k)
          for (uint32_t i = 0; i < M; ++i)
            for (uint32_t j = 0; j < N; ++j) {
              float va = get3(&A0, k, i, j);
              float vb = get3(Bp, bcast ? 0u : k, i, j);
              if (!finite_close(get3(&A, k, i, j), (va - vb), 1e-6f)) {
                check_fail("subtractMat3InPlace", get3(&A, k, i, j), va - vb, k,
                           i, j);
                k = B;
                i = M;
                break;
              }
            }

        memcpy(ab, a0, total * sizeof(float));
        mulElemMat3InPlace(&A, Bp);
        if (padded)
          verify_pad_sentinels3("mul3_ip_pad", ab, B, M, N, rs, bs, SENTINEL);
        for (uint32_t k = 0; k < B; ++k)
          for (uint32_t i = 0; i < M; ++i)
            for (uint32_t j = 0; j < N; ++j) {
              float va = get3(&A0, k, i, j);
              float vb = get3(Bp, bcast ? 0u : k, i, j);
              if (!finite_close(get3(&A, k, i, j), (va * vb), 1e-6f)) {
                check_fail("mulElemMat3InPlace", get3(&A, k, i, j), va * vb, k,
                           i, j);
                k = B;
                i = M;
                break;
              }
            }
      }

      free(ab);
      free(a0);
      free(a1b);
      free(bb);
      free(b1b);
      free(cb);
    }

    // Permuted arbitrary strides (permuteMat3(2, 0, 1)) + broadcast + sentinels
    if (B <= 17u) {
      const uint32_t rpad = 3u, bpad = 7u;
      const uint32_t rs = B + rpad;
      const uint32_t bs = N * rs + bpad;
      const size_t total = (size_t)(M + 1u) * bs + 1u;
      const uint32_t rs1 = 1u + rpad;
      const uint32_t bs1 = N * rs1 + bpad;
      const size_t tot1 = (size_t)(M + 1u) * bs1 + 1u;

      float *ab = (float *)malloc(total * sizeof(float));
      float *a0 = (float *)malloc(total * sizeof(float));
      float *a1b = (float *)malloc(tot1 * sizeof(float));
      float *bb = (float *)malloc(total * sizeof(float));
      float *b1b = (float *)malloc(tot1 * sizeof(float));
      float *cb = (float *)malloc(total * sizeof(float));
      fill_sentinel_buf(ab, total, SENTINEL);
      fill_sentinel_buf(a1b, tot1, SENTINEL);
      fill_sentinel_buf(bb, total, SENTINEL);
      fill_sentinel_buf(b1b, tot1, SENTINEL);
      fill_sentinel_buf(cb, total, SENTINEL);

      Mat3 A_raw = {M, N, B, bs, rs, 1u, ab};
      Mat3 A0_raw = {M, N, B, bs, rs, 1u, a0};
      Mat3 A1_raw = {M, N, 1u, bs1, rs1, 1u, a1b};
      Mat3 B_raw = {M, N, B, bs, rs, 1u, bb};
      Mat3 B1_raw = {M, N, 1u, bs1, rs1, 1u, b1b};
      Mat3 C_raw = {M, N, B, bs, rs, 1u, cb};
      fill_rand3(&A_raw, rng);
      fill_rand3(&A1_raw, rng);
      fill_rand3(&B_raw, rng);
      fill_rand3(&B1_raw, rng);
      memcpy(a0, ab, total * sizeof(float));

      Mat3 AP = permuteMat3(&A_raw, 2u, 0u, 1u);
      Mat3 A0P = permuteMat3(&A0_raw, 2u, 0u, 1u);
      Mat3 A1P = permuteMat3(&A1_raw, 2u, 0u, 1u);
      Mat3 BP = permuteMat3(&B_raw, 2u, 0u, 1u);
      Mat3 B1P = permuteMat3(&B1_raw, 2u, 0u, 1u);
      Mat3 CP = permuteMat3(&C_raw, 2u, 0u, 1u);

      subtractMat3(&CP, &A1P, &BP);
      verify_pad_sentinels3("sub3_perm_a1_pad", cb, M, N, B, rs, bs, SENTINEL);
      for (uint32_t k = 0; k < B; ++k)
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j)
            if (!finite_close(get3(&CP, k, i, j),
                              (get3(&A1P, 0u, i, j) - get3(&BP, k, i, j)),
                              1e-6f)) {
              check_fail("sub3_perm_a1", get3(&CP, k, i, j),
                         get3(&A1P, 0u, i, j) - get3(&BP, k, i, j), k, i, j);
              k = B;
              i = M;
              break;
            }

      mulElemMat3(&CP, &AP, &B1P);
      verify_pad_sentinels3("mul3_perm_b1_pad", cb, M, N, B, rs, bs, SENTINEL);
      for (uint32_t k = 0; k < B; ++k)
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j)
            if (!finite_close(get3(&CP, k, i, j),
                              (get3(&AP, k, i, j) * get3(&B1P, 0u, i, j)),
                              1e-6f)) {
              check_fail("mul3_perm_b1", get3(&CP, k, i, j),
                         get3(&AP, k, i, j) * get3(&B1P, 0u, i, j), k, i, j);
              k = B;
              i = M;
              break;
            }

      subtractMat3InPlace(&AP, &B1P);
      verify_pad_sentinels3("sub3_ip_perm_pad", ab, M, N, B, rs, bs, SENTINEL);
      for (uint32_t k = 0; k < B; ++k)
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j)
            if (!finite_close(get3(&AP, k, i, j),
                              (get3(&A0P, k, i, j) - get3(&B1P, 0u, i, j)),
                              1e-6f)) {
              check_fail("sub3_ip_perm", get3(&AP, k, i, j),
                         get3(&A0P, k, i, j) - get3(&B1P, 0u, i, j), k, i, j);
              k = B;
              i = M;
              break;
            }

      memcpy(ab, a0, total * sizeof(float));
      mulElemMat3InPlace(&AP, &BP);
      verify_pad_sentinels3("mul3_ip_perm_pad", ab, M, N, B, rs, bs, SENTINEL);
      for (uint32_t k = 0; k < B; ++k)
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j)
            if (!finite_close(get3(&AP, k, i, j),
                              (get3(&A0P, k, i, j) * get3(&BP, k, i, j)),
                              1e-6f)) {
              check_fail("mul3_ip_perm", get3(&AP, k, i, j),
                         get3(&A0P, k, i, j) * get3(&BP, k, i, j), k, i, j);
              k = B;
              i = M;
              break;
            }

      free(ab);
      free(a0);
      free(a1b);
      free(bb);
      free(b1b);
      free(cb);
    }
  }
}

// ============================================================================
// P0-4: Mat3 Reductions (sum, mean, max, reduceSum/Mean/Max, argmax)
// ============================================================================

static int float_reduce3_eq(float got, double ref, double rel_tol,
                            double abs_tol) {
  if (isnan(ref))
    return isnan(got) != 0;
  if (isnan(got))
    return 0;
  if (isinf(ref))
    return isinf(got) && ((got > 0.0f) == (ref > 0.0));
  if (isinf(got))
    return 0;
  return fabs((double)got - ref) <= rel_tol * fabs(ref) + abs_tol;
}

static void ref_reduce3_full(const Mat3 *m, double *out_sum, double *out_mean,
                             float *out_max) {
  double s = 0.0;
  float best = 0.0f;
  int have_best = 0;
  for (uint32_t b = 0; b < m->batch; ++b) {
    for (uint32_t i = 0; i < m->rows; ++i) {
      for (uint32_t j = 0; j < m->cols; ++j) {
        float v = get3(m, b, i, j);
        s += (double)v;
        if (!have_best) {
          best = v;
          have_best = 1;
        } else if (!isnan(best) && (v > best || isnan(v))) {
          best = v;
        }
      }
    }
  }
  *out_sum = s;
  *out_mean = (m->batch > 0u && m->rows > 0u && m->cols > 0u)
                  ? (s / ((double)m->batch * (double)m->rows * (double)m->cols))
                  : 0.0;
  if (out_max)
    *out_max = best;
}

static void ref_reduce3_axis(const Mat3 *m, uint32_t axis, double *out_sum,
                             double *out_mean, float *out_max,
                             uint32_t *out_argmax) {
  const uint32_t B = m->batch, M = m->rows, N = m->cols;
  if (axis == 0u) {
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        size_t idx = (size_t)i * N + j;
        double s = 0.0;
        float best = 0.0f;
        uint32_t best_k = 0u;
        for (uint32_t b = 0; b < B; ++b) {
          float v = get3(m, b, i, j);
          s += (double)v;
          if (b == 0u) {
            best = v;
            best_k = 0u;
          } else if (!isnan(best) && (v > best || isnan(v))) {
            best = v;
            best_k = b;
          }
        }
        out_sum[idx] = s;
        out_mean[idx] = (B > 0u) ? (s / (double)B) : 0.0;
        if (out_max)
          out_max[idx] = best;
        if (out_argmax)
          out_argmax[idx] = best_k;
      }
    }
  } else if (axis == 1u) {
    for (uint32_t b = 0; b < B; ++b) {
      for (uint32_t j = 0; j < N; ++j) {
        size_t idx = (size_t)b * N + j;
        double s = 0.0;
        float best = 0.0f;
        uint32_t best_k = 0u;
        for (uint32_t i = 0; i < M; ++i) {
          float v = get3(m, b, i, j);
          s += (double)v;
          if (i == 0u) {
            best = v;
            best_k = 0u;
          } else if (!isnan(best) && (v > best || isnan(v))) {
            best = v;
            best_k = i;
          }
        }
        out_sum[idx] = s;
        out_mean[idx] = (M > 0u) ? (s / (double)M) : 0.0;
        if (out_max)
          out_max[idx] = best;
        if (out_argmax)
          out_argmax[idx] = best_k;
      }
    }
  } else {
    for (uint32_t b = 0; b < B; ++b) {
      for (uint32_t i = 0; i < M; ++i) {
        size_t idx = (size_t)b * M + i;
        double s = 0.0;
        float best = 0.0f;
        uint32_t best_k = 0u;
        for (uint32_t j = 0; j < N; ++j) {
          float v = get3(m, b, i, j);
          s += (double)v;
          if (j == 0u) {
            best = v;
            best_k = 0u;
          } else if (!isnan(best) && (v > best || isnan(v))) {
            best = v;
            best_k = j;
          }
        }
        out_sum[idx] = s;
        out_mean[idx] = (N > 0u) ? (s / (double)N) : 0.0;
        if (out_max)
          out_max[idx] = best;
        if (out_argmax)
          out_argmax[idx] = best_k;
      }
    }
  }
}

static void check_u32_guards3(const char *tag, const uint32_t *raw,
                              size_t guard, size_t len, uint32_t sentinel) {
  for (size_t g = 0; g < guard; ++g) {
    if (raw[g] != sentinel || raw[guard + len + g] != sentinel) {
      fprintf(stderr, "FAIL [%s]: u32 guard corrupt at %u\n", tag, (uint32_t)g);
      ++g_failures;
      return;
    }
  }
}

// dst_mode: 0=compact, 1=padded, 2=transposed(padded), 3=permuted(2,0,1 padded)
static void verify_reduce3_axes_case(const char *tag, const Mat3 *S,
                                     int dst_mode) {
  const float SENTINEL = 54321.125f;
  const uint32_t IDX_SENT = 0xDEADBEEFu;
  const size_t GUARD = 16u;
  const uint32_t B = S->batch, M = S->rows, N = S->cols;

  // Full reductions
  double r_sum = 0.0, r_mean = 0.0;
  float r_max = 0.0f;
  ref_reduce3_full(S, &r_sum, &r_mean, &r_max);
  if (!float_reduce3_eq(sumMat3(S), r_sum, 1e-5, 1e-5))
    check_fail(tag, sumMat3(S), (float)r_sum, 0u, 0u, 0u);
  if (!float_reduce3_eq(meanMat3(S), r_mean, 1e-5, 1e-5))
    check_fail(tag, meanMat3(S), (float)r_mean, 0u, 0u, 1u);
  if (!float_reduce3_eq(maxMat3(S), (double)r_max, 0.0, 0.0))
    check_fail(tag, maxMat3(S), r_max, 0u, 0u, 2u);

  for (uint32_t axis = 0u; axis < 3u; ++axis) {
    const uint32_t dB = (axis == 0u) ? 1u : B;
    const uint32_t dM = (axis == 1u) ? 1u : M;
    const uint32_t dN = (axis == 2u) ? 1u : N;
    const size_t out_n = (size_t)dB * dM * dN;

    uint32_t bB = dB, bM = dM, bN = dN;
    if (dst_mode == 2) {
      bM = dN;
      bN = dM;
    } else if (dst_mode == 3) {
      bB = dM;
      bM = dN;
      bN = dB;
    }
    const uint32_t rpad = (dst_mode == 0) ? 0u : 5u;
    const uint32_t bpad = (dst_mode == 0) ? 0u : 7u;
    const uint32_t rs = bN + rpad;
    const uint32_t bs = bM * rs + bpad;
    const size_t d_tot = (size_t)(bB + 1u) * bs + 1u;

    float *d_buf = (float *)malloc(d_tot * sizeof(float));
    uint32_t *i_raw =
        (uint32_t *)malloc((GUARD + out_n + GUARD) * sizeof(uint32_t));
    double *rs_ref = (double *)malloc(out_n * sizeof(double));
    double *rm_ref = (double *)malloc(out_n * sizeof(double));
    float *rx_ref = (float *)malloc(out_n * sizeof(float));
    uint32_t *ra_ref = (uint32_t *)malloc(out_n * sizeof(uint32_t));

    ref_reduce3_axis(S, axis, rs_ref, rm_ref, rx_ref, ra_ref);

    Mat3 D_base = {bB, bM, bN, bs, rs, 1u, d_buf};
    Mat3 D = D_base;
    if (dst_mode == 2)
      D = transposeMat3(&D_base);
    else if (dst_mode == 3)
      D = permuteMat3(&D_base, 2u, 0u, 1u);

    // reduceSumMat3
    fill_sentinel_buf(d_buf, d_tot, SENTINEL);
    reduceSumMat3(&D, S, axis);
    if (dst_mode != 0)
      verify_pad_sentinels3(tag, d_buf, bB, bM, bN, rs, bs, SENTINEL);
    for (uint32_t b = 0; b < dB; ++b)
      for (uint32_t i = 0; i < dM; ++i)
        for (uint32_t j = 0; j < dN; ++j) {
          size_t idx = ((size_t)b * dM + i) * dN + j;
          float got = get3(&D, b, i, j);
          if (!float_reduce3_eq(got, rs_ref[idx], 1e-5, 1e-5)) {
            check_fail(tag, got, (float)rs_ref[idx], b, i, j);
            b = dB;
            i = dM;
            break;
          }
        }

    // reduceMeanMat3
    fill_sentinel_buf(d_buf, d_tot, SENTINEL);
    reduceMeanMat3(&D, S, axis);
    if (dst_mode != 0)
      verify_pad_sentinels3(tag, d_buf, bB, bM, bN, rs, bs, SENTINEL);
    for (uint32_t b = 0; b < dB; ++b)
      for (uint32_t i = 0; i < dM; ++i)
        for (uint32_t j = 0; j < dN; ++j) {
          size_t idx = ((size_t)b * dM + i) * dN + j;
          float got = get3(&D, b, i, j);
          if (!float_reduce3_eq(got, rm_ref[idx], 1e-5, 1e-5)) {
            check_fail(tag, got, (float)rm_ref[idx], b, i, j);
            b = dB;
            i = dM;
            break;
          }
        }

    // reduceMaxMat3
    fill_sentinel_buf(d_buf, d_tot, SENTINEL);
    reduceMaxMat3(&D, S, axis);
    if (dst_mode != 0)
      verify_pad_sentinels3(tag, d_buf, bB, bM, bN, rs, bs, SENTINEL);
    for (uint32_t b = 0; b < dB; ++b)
      for (uint32_t i = 0; i < dM; ++i)
        for (uint32_t j = 0; j < dN; ++j) {
          size_t idx = ((size_t)b * dM + i) * dN + j;
          float got = get3(&D, b, i, j);
          if (!float_reduce3_eq(got, (double)rx_ref[idx], 0.0, 0.0)) {
            check_fail(tag, got, rx_ref[idx], b, i, j);
            b = dB;
            i = dM;
            break;
          }
        }

    // argmaxMat3
    for (size_t k = 0; k < GUARD + out_n + GUARD; ++k)
      i_raw[k] = IDX_SENT;
    argmaxMat3(i_raw + GUARD, S, axis);
    check_u32_guards3(tag, i_raw, GUARD, out_n, IDX_SENT);
    for (size_t k = 0; k < out_n; ++k) {
      if (i_raw[GUARD + k] != ra_ref[k]) {
        fprintf(stderr, "FAIL [%s argmax3 ax=%u] at %u: got=%u exp=%u\n", tag,
                axis, (uint32_t)k, i_raw[GUARD + k], ra_ref[k]);
        ++g_failures;
        break;
      }
    }

    free(d_buf);
    free(i_raw);
    free(rs_ref);
    free(rm_ref);
    free(rx_ref);
    free(ra_ref);
  }
}

static void test_reduce3(Rng *rng) {
  const float SENTINEL = 54321.125f;

  // 1) Empty tensors: {0,0,0}, {0,4,5}, {3,0,5}, {3,4,0}.
  {
    const uint32_t zdims[4][3] = {
        {0u, 0u, 0u}, {0u, 4u, 5u}, {3u, 0u, 5u}, {3u, 4u, 0u}};
    float guard[16];
    fill_sentinel_buf(guard, 16u, SENTINEL);
    for (size_t t = 0; t < 4u; ++t) {
      uint32_t B = zdims[t][0], M = zdims[t][1], N = zdims[t][2];
      Mat3 z = {B, M, N, 20u, 5u, 1u, guard};
      Mat3 zn = {B, M, N, 1u, 1u, 1u, NULL};
      if (sumMat3(&z) != 0.0f || meanMat3(&z) != 0.0f || sumMat3(&zn) != 0.0f ||
          meanMat3(&zn) != 0.0f) {
        fprintf(stderr, "FAIL [reduce3_empty (%u,%u,%u)]\n", B, M, N);
        ++g_failures;
      }
    }

    // Reduced dim == 0 & non-reduced dims > 0 -> fills dst with 0.0f (padded
    // sentinels preserved) across all 3 axes.
    for (uint32_t axis = 0u; axis < 3u; ++axis) {
      uint32_t sB = (axis == 0u) ? 0u : 3u;
      uint32_t sM = (axis == 1u) ? 0u : 4u;
      uint32_t sN = (axis == 2u) ? 0u : 5u;
      uint32_t dB = (axis == 0u) ? 1u : 3u;
      uint32_t dM = (axis == 1u) ? 1u : 4u;
      uint32_t dN = (axis == 2u) ? 1u : 5u;
      uint32_t rs = dN + 3u;
      uint32_t bs = dM * rs + 5u;
      size_t tot = (size_t)(dB + 1u) * bs + 1u;
      float *d_buf = (float *)malloc(tot * sizeof(float));
      Mat3 src = {sB, sM, sN, 20u, 5u, 1u, NULL};
      Mat3 dst = {dB, dM, dN, bs, rs, 1u, d_buf};

      fill_sentinel_buf(d_buf, tot, SENTINEL);
      fillMat3(&dst, NAN);
      reduceSumMat3(&dst, &src, axis);
      verify_pad_sentinels3("rsum3_empty_pad", d_buf, dB, dM, dN, rs, bs,
                            SENTINEL);
      for (uint32_t b = 0; b < dB; ++b)
        for (uint32_t i = 0; i < dM; ++i)
          for (uint32_t j = 0; j < dN; ++j)
            if (!float_bit_eq(get3(&dst, b, i, j), 0.0f))
              check_fail("rsum3_empty", get3(&dst, b, i, j), 0.0f, b, i, j);

      fillMat3(&dst, 77.5f);
      reduceMeanMat3(&dst, &src, axis);
      verify_pad_sentinels3("rmean3_empty_pad", d_buf, dB, dM, dN, rs, bs,
                            SENTINEL);
      for (uint32_t b = 0; b < dB; ++b)
        for (uint32_t i = 0; i < dM; ++i)
          for (uint32_t j = 0; j < dN; ++j)
            if (!float_bit_eq(get3(&dst, b, i, j), 0.0f))
              check_fail("rmean3_empty", get3(&dst, b, i, j), 0.0f, b, i, j);
      free(d_buf);
    }

    // Zero output dim no-ops for sum/mean/max/argmax.
    {
      Mat3 s305 = {3u, 0u, 5u, 20u, 5u, 1u, guard};
      Mat3 d105 = {1u, 0u, 5u, 20u, 5u, 1u, guard};
      Mat3 d301 = {3u, 0u, 1u, 4u, 1u, 1u, guard};
      Mat3 s045 = {0u, 4u, 5u, 20u, 5u, 1u, guard};
      Mat3 d015 = {0u, 1u, 5u, 5u, 5u, 1u, guard};
      reduceSumMat3(&d105, &s305, 0u);
      reduceMeanMat3(&d105, &s305, 0u);
      reduceMaxMat3(&d105, &s305, 0u);
      argmaxMat3(NULL, &s305, 0u);
      reduceSumMat3(&d015, &s045, 1u);
      reduceMeanMat3(&d015, &s045, 1u);
      reduceMaxMat3(&d015, &s045, 1u);
      argmaxMat3(NULL, &s045, 1u);
      reduceSumMat3(&d301, &s305, 2u);
      reduceMeanMat3(&d301, &s305, 2u);
      reduceMaxMat3(&d301, &s305, 2u);
      argmaxMat3(NULL, &s305, 2u);
      for (size_t k = 0; k < 16u; ++k) {
        if (!float_bit_eq(guard[k], SENTINEL)) {
          check_fail("reduce3_zero_out_guard", guard[k], SENTINEL, 0u,
                     (uint32_t)k, 0u);
          break;
        }
      }
    }
  }

  // 2) Full reductions across ALL 6 axis permutations + all-non-1 strides +
  //    NaN propagation + all-negative / -INFINITY.
  {
    const uint32_t B = 7u, M = 17u, N = 35u;
    const uint32_t rs = N + 5u, bs = M * rs + 9u;
    const size_t tot = (size_t)B * bs + 8u;
    float *buf = (float *)calloc(tot, sizeof(float));
    Mat3 Base = {B, M, N, bs, rs, 1u, buf};
    fill_rand3(&Base, rng);

    const uint32_t perms[6][3] = {
        {0u, 1u, 2u}, {0u, 2u, 1u}, {1u, 0u, 2u},
        {1u, 2u, 0u}, {2u, 0u, 1u}, {2u, 1u, 0u},
    };
    double ref_s = 0.0, ref_m = 0.0;
    float ref_x = 0.0f;
    ref_reduce3_full(&Base, &ref_s, &ref_m, &ref_x);

    for (int p = 0; p < 6; ++p) {
      Mat3 P = permuteMat3(&Base, perms[p][0], perms[p][1], perms[p][2]);
      if (!float_reduce3_eq(sumMat3(&P), ref_s, 1e-5, 1e-5) ||
          !float_reduce3_eq(meanMat3(&P), ref_m, 1e-5, 1e-5) ||
          !float_bit_eq(maxMat3(&P), ref_x)) {
        fprintf(stderr, "FAIL [reduce3_full_perm p=%d]\n", p);
        ++g_failures;
      }
    }

    // Plant NaN at first/mid/last and check maxMat3 across all 6 permutations.
    const uint32_t npts[3][3] = {
        {0u, 0u, 0u}, {B / 2u, M / 2u, N / 2u}, {B - 1u, M - 1u, N - 1u}};
    for (int pt = 0; pt < 3; ++pt) {
      fill_rand3(&Base, rng);
      Base.data[(size_t)npts[pt][0] * bs + (size_t)npts[pt][1] * rs +
                npts[pt][2]] = NAN;
      for (int p = 0; p < 6; ++p) {
        Mat3 P = permuteMat3(&Base, perms[p][0], perms[p][1], perms[p][2]);
        if (!isnan(maxMat3(&P))) {
          fprintf(stderr, "FAIL [max3_perm_nan pt=%d p=%d]\n", pt, p);
          ++g_failures;
        }
      }
    }

    // All-non-1 strides (cs=2, rs=N*2+3, bs=M*rs+5)
    {
      const uint32_t aB = 5u, aM = 7u, aN = 9u;
      const uint32_t acs = 2u, ars = aN * acs + 3u, abs = aM * ars + 5u;
      float *abuf = (float *)calloc((size_t)aB * abs + 8u, sizeof(float));
      Mat3 Arb = {aB, aM, aN, abs, ars, acs, abuf};
      fill_rand3(&Arb, rng);
      verify_reduce3_axes_case("red3_all_non1_stride", &Arb, 1);
      free(abuf);
    }

    free(buf);
  }

  // 3) 3-axis reductions across shapes & layouts (compact, padded, transposed,
  //    permuted(2,0,1)) with sentinel preservation.
  {
    const uint32_t shapes[][3] = {
        {1u, 1u, 1u},
        {5u, 7u, 19u},
        {9u, 17u, 37u},
    };
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); ++s) {
      const uint32_t B = shapes[s][0], M = shapes[s][1], N = shapes[s][2];
      for (int lay = 0; lay < 4; ++lay) {
        uint32_t bB = B, bM = M, bN = N;
        if (lay == 2) {
          bM = N;
          bN = M;
        } else if (lay == 3) {
          bB = M;
          bM = N;
          bN = B;
        }
        uint32_t rpad = (lay == 0) ? 0u : 5u;
        uint32_t bpad = (lay == 0) ? 0u : 9u;
        uint32_t rs = bN + rpad;
        uint32_t bs = bM * rs + bpad;
        float *buf =
            (float *)calloc((size_t)(bB + 1u) * bs + 1u, sizeof(float));
        Mat3 Base = {bB, bM, bN, bs, rs, 1u, buf};
        Mat3 V = Base;
        if (lay == 2)
          V = transposeMat3(&Base);
        else if (lay == 3)
          V = permuteMat3(&Base, 2u, 0u, 1u);
        fill_rand3(&V, rng);

        char tag[64];
        snprintf(tag, sizeof(tag), "red3_%ux%ux%u_L%d", B, M, N, lay);
        verify_reduce3_axes_case(tag, &V, lay);
        free(buf);
      }
    }
  }

  // 4) Edge cases across all 3 axes: all-negative, -INFINITY, ties, first NaN
  //    (with earlier +INFINITY & clean neighbors), and 1e38f overflow.
  {
    const uint32_t B = 9u, M = 13u, N = 19u;
    for (int perm = 0; perm <= 1; ++perm) {
      uint32_t bB = perm ? M : B;
      uint32_t bM = perm ? N : M;
      uint32_t bN = perm ? B : N;
      uint32_t rs = bN + 5u;
      uint32_t bs = bM * rs + 7u;
      float *buf = (float *)calloc((size_t)(bB + 1u) * bs + 1u, sizeof(float));
      Mat3 Base = {bB, bM, bN, bs, rs, 1u, buf};
      Mat3 V = perm ? permuteMat3(&Base, 2u, 0u, 1u) : Base;
      char tag[64];

      // All negative
      for (uint32_t b = 0; b < B; ++b)
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j)
            V.data[(size_t)b * V.batch_stride + (size_t)i * V.row_stride +
                   (size_t)j * V.col_stride] = -0.25f - rng_f(rng) * 100.0f;
      snprintf(tag, sizeof(tag), "red3_allneg_P%d", perm);
      verify_reduce3_axes_case(tag, &V, perm ? 3 : 1);

      // All -INFINITY + planted -FLT_MAX
      fillMat3(&V, -INFINITY);
      snprintf(tag, sizeof(tag), "red3_neginf_P%d", perm);
      verify_reduce3_axes_case(tag, &V, perm ? 3 : 1);
      V.data[(size_t)4u * V.batch_stride + (size_t)6u * V.row_stride +
             (size_t)11u * V.col_stride] = -FLT_MAX;
      V.data[(size_t)(B - 1u) * V.batch_stride +
             (size_t)(M - 1u) * V.row_stride +
             (size_t)(N - 1u) * V.col_stride] = -FLT_MAX;
      snprintf(tag, sizeof(tag), "red3_neginf_fltmax_P%d", perm);
      verify_reduce3_axes_case(tag, &V, perm ? 3 : 1);

      // Ties: all equal (-2.5f) -> smallest index 0; planted ties -> smallest
      fillMat3(&V, -2.5f);
      snprintf(tag, sizeof(tag), "red3_alleq_P%d", perm);
      verify_reduce3_axes_case(tag, &V, perm ? 3 : 1);

      fillMat3(&V, -5.0f);
      for (uint32_t b = 2u; b < B; b += 3u)
        for (uint32_t i = 3u; i < M; i += 4u)
          for (uint32_t j = 4u; j < N; j += 5u)
            V.data[(size_t)b * V.batch_stride + (size_t)i * V.row_stride +
                   (size_t)j * V.col_stride] = 17.5f;
      snprintf(tag, sizeof(tag), "red3_ties_P%d", perm);
      verify_reduce3_axes_case(tag, &V, perm ? 3 : 1);

      // First NaN index across all 3 axes (earlier +INF, multiple NaNs, tails,
      // clean neighbor slices).
      fill_rand3(&V, rng);
      V.data[0] = NAN; // (0, 0, 0)
      V.data[(size_t)1u * V.batch_stride + (size_t)2u * V.row_stride +
             (size_t)3u * V.col_stride] = INFINITY;
      V.data[(size_t)3u * V.batch_stride + (size_t)2u * V.row_stride +
             (size_t)3u * V.col_stride] = NAN;
      V.data[(size_t)7u * V.batch_stride + (size_t)2u * V.row_stride +
             (size_t)3u * V.col_stride] = NAN;
      V.data[(size_t)5u * V.batch_stride + (size_t)1u * V.row_stride +
             (size_t)8u * V.col_stride] = INFINITY;
      V.data[(size_t)5u * V.batch_stride + (size_t)6u * V.row_stride +
             (size_t)8u * V.col_stride] = NAN;
      V.data[(size_t)5u * V.batch_stride + (size_t)11u * V.row_stride +
             (size_t)8u * V.col_stride] = NAN;
      V.data[(size_t)2u * V.batch_stride + (size_t)9u * V.row_stride +
             (size_t)1u * V.col_stride] = INFINITY;
      V.data[(size_t)2u * V.batch_stride + (size_t)9u * V.row_stride +
             (size_t)10u * V.col_stride] = NAN;
      V.data[(size_t)2u * V.batch_stride + (size_t)9u * V.row_stride +
             (size_t)18u * V.col_stride] = NAN;
      V.data[(size_t)(B - 1u) * V.batch_stride +
             (size_t)(M - 1u) * V.row_stride +
             (size_t)(N - 1u) * V.col_stride] = NAN;
      snprintf(tag, sizeof(tag), "red3_nan_P%d", perm);
      verify_reduce3_axes_case(tag, &V, perm ? 3 : 1);

      free(buf);
    }

    // 1e38f overflow prevention across full mean & all 3 axes
    {
      const uint32_t OB = 20u, OM = 20u, ON = 24u;
      float *buf = (float *)malloc((size_t)OB * OM * ON * sizeof(float));
      Mat3 V = {OB, OM, ON, OM * ON, ON, 1u, buf};
      for (uint32_t b = 0; b < OB; ++b)
        for (uint32_t i = 0; i < OM; ++i)
          for (uint32_t j = 0; j < ON; ++j)
            buf[((size_t)b * OM + i) * ON + j] =
                (((b + i + j) & 1u) == 0u) ? 1e38f : 2e38f;
      const float exp_m = 1.5e38f;
      float gm = meanMat3(&V);
      if (!isfinite(gm) || fabsf(gm - exp_m) > 1e-5f * exp_m)
        check_fail("mean3_1e38", gm, exp_m, 0u, 0u, 0u);

      float *out = (float *)malloc((size_t)OB * OM * ON * sizeof(float));
      for (uint32_t axis = 0u; axis < 3u; ++axis) {
        uint32_t dB = (axis == 0u) ? 1u : OB;
        uint32_t dM = (axis == 1u) ? 1u : OM;
        uint32_t dN = (axis == 2u) ? 1u : ON;
        Mat3 D = {dB, dM, dN, dM * dN, dN, 1u, out};
        reduceMeanMat3(&D, &V, axis);
        size_t cnt = (size_t)dB * dM * dN;
        for (size_t k = 0; k < cnt; ++k) {
          if (!isfinite(out[k]) || fabsf(out[k] - exp_m) > 1e-5f * exp_m) {
            check_fail("rmean3_1e38", out[k], exp_m, axis, (uint32_t)k, 0u);
            break;
          }
        }
      }
      free(out);
      free(buf);
    }
  }

  // 5) Large Multi-Threaded (>= 512K) determinism & fallback paths.
  {
    const uint32_t B = 16u, M = 128u, N = 259u; // 530,432 >= 524,288
    const size_t max_out = (size_t)M * N;       // 33,152 >= B*N, B*M
    double *r_sum = (double *)malloc(max_out * sizeof(double));
    double *r_mean = (double *)malloc(max_out * sizeof(double));
    float *r_max = (float *)malloc(max_out * sizeof(float));
    uint32_t *r_arg = (uint32_t *)malloc(max_out * sizeof(uint32_t));
    float *d_t1 = (float *)malloc(max_out * sizeof(float));
    float *d_mt0 = (float *)malloc(max_out * sizeof(float));
    float *d_mt1 = (float *)malloc(max_out * sizeof(float));
    uint32_t *a_t1 = (uint32_t *)malloc(max_out * sizeof(uint32_t));
    uint32_t *a_mt = (uint32_t *)malloc(max_out * sizeof(uint32_t));

    for (int lay = 0; lay < 4; ++lay) {
      // 0: compact, 1: padded, 2: transposed, 3: permuted(2, 0, 1)
      uint32_t bB = B, bM = M, bN = N;
      if (lay == 2) {
        bM = N;
        bN = M;
      } else if (lay == 3) {
        bB = M;
        bM = N;
        bN = B;
      }
      uint32_t rpad = (lay == 0) ? 0u : 5u;
      uint32_t bpad = (lay == 0) ? 0u : 7u;
      uint32_t rs = bN + rpad;
      uint32_t bs = bM * rs + bpad;
      float *buf = (float *)malloc((size_t)(bB + 1u) * bs * sizeof(float));
      Mat3 Base = {bB, bM, bN, bs, rs, 1u, buf};
      Mat3 V = Base;
      if (lay == 2)
        V = transposeMat3(&Base);
      else if (lay == 3)
        V = permuteMat3(&Base, 2u, 0u, 1u);
      HashInitCtx hc = {0xABCD1234ULL + (uint64_t)lay * 997ULL};
      initMat3Parallel(&V, init_hash3_cb, &hc);

      double full_s = 0.0, full_m = 0.0;
      float full_x = 0.0f;
      ref_reduce3_full(&V, &full_s, &full_m, &full_x);

      mat2SetNumThreads(1u);
      float s_t1 = sumMat3(&V);
      float m_t1 = meanMat3(&V);
      float x_t1 = maxMat3(&V);
      if (!float_reduce3_eq(s_t1, full_s, 1e-5, 1e-5) ||
          !float_reduce3_eq(m_t1, full_m, 1e-5, 1e-5) ||
          !float_bit_eq(x_t1, full_x)) {
        fprintf(stderr, "FAIL [red3_mt_full_t1 L%d]\n", lay);
        ++g_failures;
      }

      const uint32_t t_seq[4] = {4u, 4u, 4u, 2u};
      float s_first = 0.0f, m_first = 0.0f;
      for (int run = 0; run < 4; ++run) {
        mat2SetNumThreads(t_seq[run]);
        float sg = sumMat3(&V);
        float mg = meanMat3(&V);
        float xg = maxMat3(&V);
        if (!float_reduce3_eq(sg, full_s, 1e-5, 1e-5) ||
            !float_reduce3_eq(mg, full_m, 1e-5, 1e-5) ||
            !float_bit_eq(xg, full_x)) {
          fprintf(stderr, "FAIL [red3_mt_full L%d run=%d]\n", lay, run);
          ++g_failures;
        }
        if (run == 0) {
          s_first = sg;
          m_first = mg;
        } else if (!float_bit_eq(sg, s_first) || !float_bit_eq(mg, m_first)) {
          fprintf(stderr, "FAIL [red3_mt_full_det L%d run=%d]\n", lay, run);
          ++g_failures;
        }
      }

      // Check all 3 axes at T=1 vs T=4 (x2) & T=2
      for (uint32_t axis = 0u; axis < 3u; ++axis) {
        uint32_t dB = (axis == 0u) ? 1u : B;
        uint32_t dM = (axis == 1u) ? 1u : M;
        uint32_t dN = (axis == 2u) ? 1u : N;
        size_t cnt = (size_t)dB * dM * dN;
        ref_reduce3_axis(&V, axis, r_sum, r_mean, r_max, r_arg);

        Mat3 D_t1 = {dB, dM, dN, dM * dN, dN, 1u, d_t1};
        Mat3 D_mt0 = {dB, dM, dN, dM * dN, dN, 1u, d_mt0};
        Mat3 D_mt1 = {dB, dM, dN, dM * dN, dN, 1u, d_mt1};

        mat2SetNumThreads(1u);
        reduceSumMat3(&D_t1, &V, axis);
        argmaxMat3(a_t1, &V, axis);

        for (int run = 0; run < 3; ++run) {
          mat2SetNumThreads(run < 2 ? 4u : 2u);
          Mat3 *Dc = (run == 0) ? &D_mt0 : &D_mt1;
          reduceSumMat3(Dc, &V, axis);
          for (size_t k = 0; k < cnt; ++k) {
            if (!float_reduce3_eq(Dc->data[k], r_sum[k], 1e-5, 1e-5) ||
                (run > 0 && !float_bit_eq(Dc->data[k], d_mt0[k]))) {
              check_fail("red3_mt_rsum", Dc->data[k], (float)r_sum[k], axis,
                         (uint32_t)lay, (uint32_t)k);
              break;
            }
          }
          if (run == 0 || run == 2) {
            reduceMeanMat3(&D_mt1, &V, axis);
            for (size_t k = 0; k < cnt; ++k) {
              if (!float_reduce3_eq(D_mt1.data[k], r_mean[k], 1e-5, 1e-5)) {
                check_fail("red3_mt_rmean", D_mt1.data[k], (float)r_mean[k],
                           axis, (uint32_t)lay, (uint32_t)k);
                break;
              }
            }
            reduceMaxMat3(&D_mt1, &V, axis);
            argmaxMat3(a_mt, &V, axis);
            for (size_t k = 0; k < cnt; ++k) {
              if (!float_bit_eq(D_mt1.data[k], r_max[k]) ||
                  a_mt[k] != r_arg[k] || a_mt[k] != a_t1[k]) {
                fprintf(stderr, "FAIL [red3_mt_max L%d ax=%u k=%u]\n", lay,
                        axis, (uint32_t)k);
                ++g_failures;
                break;
              }
            }
          }
        }
      }

      // Plant tail NaN at (B-1, M-1, N-1) on compact layout and verify MT NaN.
      if (lay == 0) {
        mat2SetNumThreads(4u);
        V.data[(size_t)(B - 1u) * V.batch_stride +
               (size_t)(M - 1u) * V.row_stride + (N - 1u)] = NAN;
        if (!isnan(maxMat3(&V))) {
          fprintf(stderr, "FAIL [red3_mt_nan max]\n");
          ++g_failures;
        }
        Mat3 D0 = {1u, M, N, M * N, N, 1u, d_mt0};
        Mat3 D1 = {B, 1u, N, N, N, 1u, d_mt0};
        Mat3 D2 = {B, M, 1u, M, 1u, 1u, d_mt0};
        reduceMaxMat3(&D0, &V, 0u);
        argmaxMat3(a_mt, &V, 0u);
        if (!isnan(d_mt0[(size_t)(M - 1u) * N + (N - 1u)]) ||
            a_mt[(size_t)(M - 1u) * N + (N - 1u)] != B - 1u ||
            isnan(d_mt0[0])) {
          fprintf(stderr, "FAIL [red3_mt_nan ax0]\n");
          ++g_failures;
        }
        reduceMaxMat3(&D1, &V, 1u);
        argmaxMat3(a_mt, &V, 1u);
        if (!isnan(d_mt0[(size_t)(B - 1u) * N + (N - 1u)]) ||
            a_mt[(size_t)(B - 1u) * N + (N - 1u)] != M - 1u ||
            isnan(d_mt0[0])) {
          fprintf(stderr, "FAIL [red3_mt_nan ax1]\n");
          ++g_failures;
        }
        reduceMaxMat3(&D2, &V, 2u);
        argmaxMat3(a_mt, &V, 2u);
        if (!isnan(d_mt0[(size_t)(B - 1u) * M + (M - 1u)]) ||
            a_mt[(size_t)(B - 1u) * M + (M - 1u)] != N - 1u ||
            isnan(d_mt0[0])) {
          fprintf(stderr, "FAIL [red3_mt_nan ax2]\n");
          ++g_failures;
        }
      }

      free(buf);
    }

    // Small-outer-dim MT fallback paths:
    //   [128, 2, 2051] padded axis=0 (M=2 < threads, row_stride != N)
    //   [2, 128, 2051] axis=1 (B=2 < threads)
    {
      mat2SetNumThreads(4u);
      const uint32_t FB = 128u, FM = 2u, FN = 2051u;
      const uint32_t rs = FN + 5u, bs = FM * rs + 7u;
      float *fbuf = (float *)malloc((size_t)FB * bs * sizeof(float));
      Mat3 F0 = {FB, FM, FN, bs, rs, 1u, fbuf};
      HashInitCtx h0 = {0x55667788ULL};
      initMat3Parallel(&F0, init_hash3_cb, &h0);
      verify_reduce3_axes_case("red3_mt_fallback_ax0", &F0, 1);

      Mat3 F1 = {2u, 128u, 2051u, 128u * rs + 7u, rs, 1u, fbuf};
      // Re-init as [2, 128, 2051] with same buffer (2*(128*2056+7) <=
      // 128*(2*2056+7))
      initMat3Parallel(&F1, init_hash3_cb, &h0);
      verify_reduce3_axes_case("red3_mt_fallback_ax1", &F1, 1);
      free(fbuf);
    }

    free(r_sum);
    free(r_mean);
    free(r_max);
    free(r_arg);
    free(d_t1);
    free(d_mt0);
    free(d_mt1);
    free(a_t1);
    free(a_mt);
    mat2SetNumThreads(0u);
  }
}

// ============================================================================
// P1: Mat3 Broadcast Elementwise, Block Map, and GEMM Bias Tests
// ============================================================================

static int ptr_ranges_disjoint3(const void *p, size_t pn, const void *q,
                                size_t qn) {
  uintptr_t a0 = (uintptr_t)p;
  uintptr_t a1 = a0 + pn * sizeof(float);
  uintptr_t b0 = (uintptr_t)q;
  uintptr_t b1 = b0 + qn * sizeof(float);
  return (a1 <= b0) || (b1 <= a0);
}

static float get_bcast3(const Mat3 *m, uint32_t b, uint32_t i, uint32_t j) {
  uint32_t bb = (m->batch == 1u) ? 0u : b;
  uint32_t ri = (m->rows == 1u) ? 0u : i;
  uint32_t cj = (m->cols == 1u) ? 0u : j;
  return get3(m, bb, ri, cj);
}

typedef struct {
  float *raw;
  float *base;
  size_t span;
  size_t guard;
  uint32_t store_b;
  uint32_t store_m;
  uint32_t store_n;
  uint32_t store_rs;
  uint32_t store_bs;
  Mat3 view;
} GuardedMat3;

// perm_mode: 0 = identity (0,1,2), 1 = transposeMat3 (0,2,1),
//            2 = permute (2,0,1), 3 = permute (1,2,0).
static GuardedMat3 alloc_guarded_mat3(uint32_t B, uint32_t M, uint32_t N,
                                      uint32_t rpad, uint32_t bpad,
                                      int perm_mode, float sentinel) {
  GuardedMat3 g;
  g.guard = 16u;
  if (perm_mode == 1) {
    g.store_b = B;
    g.store_m = N;
    g.store_n = M;
  } else if (perm_mode == 2) {
    // base is [M, N, B], permute(2,0,1) -> [B, M, N]
    g.store_b = M;
    g.store_m = N;
    g.store_n = B;
  } else if (perm_mode == 3) {
    // base is [N, B, M], permute(1,2,0) -> [B, M, N]
    g.store_b = N;
    g.store_m = B;
    g.store_n = M;
  } else {
    g.store_b = B;
    g.store_m = M;
    g.store_n = N;
  }
  g.store_rs = g.store_n + rpad;
  if (g.store_rs == 0u)
    g.store_rs = 1u;
  g.store_bs = g.store_m * g.store_rs + bpad;
  if (g.store_bs == 0u)
    g.store_bs = 1u;
  g.span = (size_t)g.store_b * g.store_bs;
  size_t total = g.guard + g.span + g.guard + 4u;
  g.raw = (float *)malloc(total * sizeof(float));
  for (size_t k = 0; k < total; ++k)
    g.raw[k] = sentinel;
  g.base = g.raw + g.guard;
  Mat3 base_v = {g.store_b,  g.store_m, g.store_n, g.store_bs,
                 g.store_rs, 1u,        g.base};
  if (perm_mode == 1)
    g.view = transposeMat3(&base_v);
  else if (perm_mode == 2)
    g.view = permuteMat3(&base_v, 2u, 0u, 1u);
  else if (perm_mode == 3)
    g.view = permuteMat3(&base_v, 1u, 2u, 0u);
  else
    g.view = base_v;
  return g;
}

static void check_guarded_mat3(const char *tag, const GuardedMat3 *g,
                               float sentinel) {
  nt3_check_guards(tag, g->base, g->span, g->guard, sentinel);
  if (g->store_b > 0u &&
      (g->store_rs > g->store_n || g->store_bs > g->store_m * g->store_rs)) {
    nt3_check_padding(tag, g->base, g->store_b, g->store_m, g->store_n,
                      g->store_bs, g->store_rs, sentinel);
  }
}

static void free_guarded_mat3(GuardedMat3 *g) {
  free(g->raw);
  g->raw = NULL;
  g->base = NULL;
}

typedef struct {
  uint64_t pos;
  const float *exp_src;
  int errors;
} Map3BcastSeqCtx;

static float map3_bcast_seq_cb(float x, void *ctx) {
  Map3BcastSeqCtx *c = (Map3BcastSeqCtx *)ctx;
  if (!float_bit_eq(x, c->exp_src[c->pos]))
    ++c->errors;
  float out = x * 1.5f + (float)((c->pos % 61u) + 1u) * 0.125f;
  ++c->pos;
  return out;
}

static float map3_bcast_pure_cb(float x, void *ctx) {
  const float *k = (const float *)ctx;
  return x * (*k) - 0.375f;
}

static void check_ew3_bcast_all64(const char *tag, uint32_t B, uint32_t M,
                                  uint32_t N, uint32_t rpad, uint32_t bpad,
                                  int perm_a, int perm_b, int perm_c,
                                  Rng *rng) {
  const float SENT = 54321.125f;
  GuardedMat3 C = alloc_guarded_mat3(B, M, N, rpad, bpad, perm_c, SENT);
  GuardedMat3 A_views[8];
  GuardedMat3 B_views[8];

  for (int mask = 0; mask < 8; ++mask) {
    uint32_t sb = (mask & 4) ? 1u : B;
    uint32_t sm = (mask & 2) ? 1u : M;
    uint32_t sn = (mask & 1) ? 1u : N;
    A_views[mask] = alloc_guarded_mat3(sb, sm, sn, rpad, bpad, perm_a, SENT);
    B_views[mask] = alloc_guarded_mat3(sb, sm, sn, rpad, bpad, perm_b, SENT);
    for (uint32_t b = 0; b < sb; ++b)
      for (uint32_t i = 0; i < sm; ++i)
        for (uint32_t j = 0; j < sn; ++j) {
          A_views[mask].view.data[(size_t)b * A_views[mask].view.batch_stride +
                                  (size_t)i * A_views[mask].view.row_stride +
                                  (size_t)j * A_views[mask].view.col_stride] =
              rng_f(rng) * 2.0f + 1.25f;
          B_views[mask].view.data[(size_t)b * B_views[mask].view.batch_stride +
                                  (size_t)i * B_views[mask].view.row_stride +
                                  (size_t)j * B_views[mask].view.col_stride] =
              rng_f(rng) * 2.0f - 3.5f;
        }
  }

  // All 64 (8 A shapes x 8 B shapes) orthogonal 3-D broadcast combinations.
  for (int ma = 0; ma < 8; ++ma) {
    for (int mb = 0; mb < 8; ++mb) {
      const Mat3 *A = &A_views[ma].view;
      const Mat3 *Bm = &B_views[mb].view;

      addMat3(&C.view, A, Bm);
      for (uint32_t b = 0; b < B; ++b)
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j) {
            float exp = get_bcast3(A, b, i, j) + get_bcast3(Bm, b, i, j);
            if (!finite_close(get3(&C.view, b, i, j), exp, 1e-6f)) {
              check_fail(tag, get3(&C.view, b, i, j), exp, b, i, j);
              goto fail_early;
            }
          }

      subtractMat3(&C.view, A, Bm);
      for (uint32_t b = 0; b < B; ++b)
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j) {
            float exp = get_bcast3(A, b, i, j) - get_bcast3(Bm, b, i, j);
            if (!finite_close(get3(&C.view, b, i, j), exp, 1e-6f)) {
              check_fail(tag, get3(&C.view, b, i, j), exp, b, i, j);
              goto fail_early;
            }
          }

      mulElemMat3(&C.view, A, Bm);
      for (uint32_t b = 0; b < B; ++b)
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j) {
            float exp = get_bcast3(A, b, i, j) * get_bcast3(Bm, b, i, j);
            if (!finite_close(get3(&C.view, b, i, j), exp, 1e-5f)) {
              check_fail(tag, get3(&C.view, b, i, j), exp, b, i, j);
              goto fail_early;
            }
          }
    }
  }

  // All 8 RHS shapes for InPlace ops, axpy (alpha=0, 1, -1.75), mapMat3[Par].
  {
    const float alphas[3] = {0.0f, 1.0f, -1.75f};
    size_t elems = (size_t)B * M * N;
    float *snap = (float *)malloc((elems + 1u) * sizeof(float));
    float *exp_src = (float *)malloc((elems + 1u) * sizeof(float));
    for (uint32_t b = 0; b < B; ++b)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j)
          snap[((size_t)b * M + i) * N + j] = get3(&A_views[0].view, b, i, j);

    for (int mb = 0; mb < 8; ++mb) {
      const Mat3 *Bm = &B_views[mb].view;

      copyMat3(&C.view, &A_views[0].view);
      addMat3InPlace(&C.view, Bm);
      for (uint32_t b = 0; b < B; ++b)
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j) {
            float exp =
                snap[((size_t)b * M + i) * N + j] + get_bcast3(Bm, b, i, j);
            if (!finite_close(get3(&C.view, b, i, j), exp, 1e-6f)) {
              check_fail("ew3_bcast_add_ip", get3(&C.view, b, i, j), exp, b, i,
                         j);
              goto rhs_done;
            }
          }

      copyMat3(&C.view, &A_views[0].view);
      subtractMat3InPlace(&C.view, Bm);
      for (uint32_t b = 0; b < B; ++b)
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j) {
            float exp =
                snap[((size_t)b * M + i) * N + j] - get_bcast3(Bm, b, i, j);
            if (!finite_close(get3(&C.view, b, i, j), exp, 1e-6f)) {
              check_fail("ew3_bcast_sub_ip", get3(&C.view, b, i, j), exp, b, i,
                         j);
              goto rhs_done;
            }
          }

      copyMat3(&C.view, &A_views[0].view);
      mulElemMat3InPlace(&C.view, Bm);
      for (uint32_t b = 0; b < B; ++b)
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j) {
            float exp =
                snap[((size_t)b * M + i) * N + j] * get_bcast3(Bm, b, i, j);
            if (!finite_close(get3(&C.view, b, i, j), exp, 1e-5f)) {
              check_fail("ew3_bcast_mul_ip", get3(&C.view, b, i, j), exp, b, i,
                         j);
              goto rhs_done;
            }
          }

      for (int ai = 0; ai < 3; ++ai) {
        copyMat3(&C.view, &A_views[0].view);
        axpyMat3(&C.view, alphas[ai], Bm);
        for (uint32_t b = 0; b < B; ++b)
          for (uint32_t i = 0; i < M; ++i)
            for (uint32_t j = 0; j < N; ++j) {
              float exp = snap[((size_t)b * M + i) * N + j] +
                          alphas[ai] * get_bcast3(Bm, b, i, j);
              if (!finite_close(get3(&C.view, b, i, j), exp, 1e-5f)) {
                check_fail("ew3_bcast_axpy", get3(&C.view, b, i, j), exp, b, i,
                           j);
                goto rhs_done;
              }
            }
      }

      for (uint32_t b = 0; b < B; ++b)
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j)
            exp_src[((size_t)b * M + i) * N + j] = get_bcast3(Bm, b, i, j);

      Map3BcastSeqCtx sctx = {0u, exp_src, 0};
      mapMat3(&C.view, Bm, map3_bcast_seq_cb, &sctx);
      if (sctx.errors != 0 || sctx.pos != (uint64_t)elems) {
        fprintf(stderr, "FAIL [%s mapMat3 seq]: errs=%d pos=%llu\n", tag,
                sctx.errors, (unsigned long long)sctx.pos);
        ++g_failures;
      } else {
        for (uint32_t b = 0; b < B; ++b)
          for (uint32_t i = 0; i < M; ++i)
            for (uint32_t j = 0; j < N; ++j) {
              uint64_t idx = ((uint64_t)b * M + i) * N + j;
              float exp =
                  exp_src[idx] * 1.5f + (float)((idx % 61u) + 1u) * 0.125f;
              if (!float_bit_eq(get3(&C.view, b, i, j), exp)) {
                check_fail("ew3_bcast_map_seq", get3(&C.view, b, i, j), exp, b,
                           i, j);
                goto rhs_done;
              }
            }
      }

      float scale = -2.25f;
      mapMat3Parallel(&C.view, Bm, map3_bcast_pure_cb, &scale);
      for (uint32_t b = 0; b < B; ++b)
        for (uint32_t i = 0; i < M; ++i)
          for (uint32_t j = 0; j < N; ++j) {
            float exp = get_bcast3(Bm, b, i, j) * scale - 0.375f;
            if (!float_bit_eq(get3(&C.view, b, i, j), exp)) {
              check_fail("ew3_bcast_map_par", get3(&C.view, b, i, j), exp, b, i,
                         j);
              goto rhs_done;
            }
          }
    }
  rhs_done:
    free(snap);
    free(exp_src);
  }

fail_early:
  check_guarded_mat3(tag, &C, SENT);
  for (int m = 0; m < 8; ++m) {
    check_guarded_mat3(tag, &A_views[m], SENT);
    check_guarded_mat3(tag, &B_views[m], SENT);
    free_guarded_mat3(&A_views[m]);
    free_guarded_mat3(&B_views[m]);
  }
  free_guarded_mat3(&C);
}

static void test_ew3_broadcast(Rng *rng) {
  const float SENT = 54321.125f;

  // 1) Exhaustive 64 orthogonal 3-D broadcast combos across packed, padded,
  //    transposed, and permuted 3-D views.
  check_ew3_bcast_all64("ew3_bcast_pack", 5u, 7u, 13u, 0u, 0u, 0, 0, 0, rng);
  check_ew3_bcast_all64("ew3_bcast_pad", 5u, 7u, 13u, 5u, 7u, 0, 0, 0, rng);
  check_ew3_bcast_all64("ew3_bcast_trans", 4u, 5u, 9u, 3u, 5u, 1, 1, 0, rng);
  check_ew3_bcast_all64("ew3_bcast_perm", 4u, 5u, 9u, 2u, 3u, 2, 3, 2, rng);

  // 2) Explicit mat3IsPacked & scalar cross-batch 1-D flattening at MT size
  //    (> 512K: [16, 181, 193] = 558,928 > 524,288) + mapMat3Parallel (> 64K).
  {
    const uint32_t B = 16u, M = 181u, N = 193u;
    GuardedMat3 A = alloc_guarded_mat3(B, M, N, 0u, 0u, 0, SENT);
    GuardedMat3 C = alloc_guarded_mat3(B, M, N, 0u, 0u, 0, SENT);
    GuardedMat3 S1 = alloc_guarded_mat3(1u, 1u, 1u, 0u, 0u, 0, SENT);
    GuardedMat3 S2 = alloc_guarded_mat3(1u, 1u, 1u, 0u, 0u, 0, SENT);
    GuardedMat3 BR = alloc_guarded_mat3(B, 1u, N, 0u, 0u, 0, SENT);
    GuardedMat3 A1 = alloc_guarded_mat3(1u, M, N, 0u, 0u, 0, SENT);
    GuardedMat3 BS = alloc_guarded_mat3(B, 1u, 1u, 0u, 0u, 0, SENT);

    HashInitCtx ha = {0x11112222ULL};
    HashInitCtx hbr = {0x33334444ULL};
    HashInitCtx ha1 = {0x55556666ULL};
    HashInitCtx hbs = {0x77778888ULL};
    initMat3Parallel(&A.view, init_hash3_cb, &ha);
    initMat3(&BR.view, init_hash3_cb, &hbr);
    initMat3(&A1.view, init_hash3_cb, &ha1);
    initMat3(&BS.view, init_hash3_cb, &hbs);
    S1.view.data[0] = 2.25f;
    S2.view.data[0] = -0.75f;

    // packed [B,M,N] + [1,1,1]
    addMat3(&C.view, &A.view, &S1.view);
    for (uint32_t b = 0; b < B; b += 3u)
      for (uint32_t i = 0; i < M; i += 17u)
        for (uint32_t j = 0; j < N; j += 19u) {
          float exp = get3(&A.view, b, i, j) + S1.view.data[0];
          if (!finite_close(get3(&C.view, b, i, j), exp, 1e-6f))
            check_fail("ew3_mt_pack_plus_sc", get3(&C.view, b, i, j), exp, b, i,
                       j);
        }

    // [1,1,1] - packed [B,M,N] (non-commutative!)
    subtractMat3(&C.view, &S1.view, &A.view);
    for (uint32_t b = 0; b < B; b += 3u)
      for (uint32_t i = 0; i < M; i += 17u)
        for (uint32_t j = 0; j < N; j += 19u) {
          float exp = S1.view.data[0] - get3(&A.view, b, i, j);
          if (!finite_close(get3(&C.view, b, i, j), exp, 1e-6f))
            check_fail("ew3_mt_sc_minus_pack", get3(&C.view, b, i, j), exp, b,
                       i, j);
        }

    // [1,1,1] + [1,1,1]
    addMat3(&C.view, &S1.view, &S2.view);
    for (uint32_t b = 0; b < B; b += 5u)
      for (uint32_t i = 0; i < M; i += 23u)
        for (uint32_t j = 0; j < N; j += 29u) {
          float exp = S1.view.data[0] + S2.view.data[0];
          if (!float_bit_eq(get3(&C.view, b, i, j), exp))
            check_fail("ew3_mt_sc_plus_sc", get3(&C.view, b, i, j), exp, b, i,
                       j);
        }

    // packed [B,M,N] + [B,1,N]
    addMat3(&C.view, &A.view, &BR.view);
    for (uint32_t b = 0; b < B; b += 3u)
      for (uint32_t i = 0; i < M; i += 17u)
        for (uint32_t j = 0; j < N; j += 19u) {
          float exp = get3(&A.view, b, i, j) + get3(&BR.view, b, 0u, j);
          if (!finite_close(get3(&C.view, b, i, j), exp, 1e-6f))
            check_fail("ew3_mt_pack_plus_B1N", get3(&C.view, b, i, j), exp, b,
                       i, j);
        }

    // [1,M,N] + [B,1,1]
    addMat3(&C.view, &A1.view, &BS.view);
    for (uint32_t b = 0; b < B; b += 3u)
      for (uint32_t i = 0; i < M; i += 17u)
        for (uint32_t j = 0; j < N; j += 19u) {
          float exp = get3(&A1.view, 0u, i, j) + get3(&BS.view, b, 0u, 0u);
          if (!finite_close(get3(&C.view, b, i, j), exp, 1e-6f))
            check_fail("ew3_mt_1MN_plus_B11", get3(&C.view, b, i, j), exp, b, i,
                       j);
        }

    // In-place & axpy with [1,1,1] and [B,1,N], plus mapMat3Parallel (> 64K)
    copyMat3(&C.view, &A.view);
    addMat3InPlace(&C.view, &S1.view);
    subtractMat3InPlace(&C.view, &S2.view);
    axpyMat3(&C.view, -0.5f, &BR.view);
    for (uint32_t b = 0; b < B; b += 5u)
      for (uint32_t i = 0; i < M; i += 29u)
        for (uint32_t j = 0; j < N; j += 31u) {
          float exp =
              (get3(&A.view, b, i, j) + S1.view.data[0] - S2.view.data[0]) -
              0.5f * get3(&BR.view, b, 0u, j);
          if (!finite_close(get3(&C.view, b, i, j), exp, 1e-5f))
            check_fail("ew3_mt_inplace_axpy", get3(&C.view, b, i, j), exp, b, i,
                       j);
        }

    float k = 1.75f;
    mapMat3Parallel(&C.view, &BR.view, map3_bcast_pure_cb, &k);
    for (uint32_t b = 0; b < B; b += 3u)
      for (uint32_t i = 0; i < M; i += 19u)
        for (uint32_t j = 0; j < N; j += 23u) {
          float exp = get3(&BR.view, b, 0u, j) * k - 0.375f;
          if (!float_bit_eq(get3(&C.view, b, i, j), exp))
            check_fail("ew3_mt_map_par", get3(&C.view, b, i, j), exp, b, i, j);
        }

    check_guarded_mat3("ew3_mt_guard", &C, SENT);
    free_guarded_mat3(&A);
    free_guarded_mat3(&C);
    free_guarded_mat3(&S1);
    free_guarded_mat3(&S2);
    free_guarded_mat3(&BR);
    free_guarded_mat3(&A1);
    free_guarded_mat3(&BS);
  }

  // 3) Zero-dim edge cases: [0,4,4], [4,0,4], [4,4,0], [0,0,0].
  {
    float guard_buf[32];
    for (size_t k = 0; k < 32u; ++k)
      guard_buf[k] = SENT;
    float r16[16];
    for (size_t k = 0; k < 16u; ++k)
      r16[k] = (float)(k + 1u);
    float s1[1] = {3.0f};
    Mat3 Z0 = {0u, 4u, 4u, 16u, 4u, 1u, guard_buf + 8u};
    Mat3 Z1 = {4u, 0u, 4u, 4u, 4u, 1u, guard_buf + 8u};
    Mat3 Z2 = {4u, 4u, 0u, 4u, 1u, 1u, guard_buf + 8u};
    Mat3 Z3 = {0u, 0u, 0u, 1u, 1u, 1u, guard_buf + 8u};
    Mat3 B0 = {1u, 4u, 4u, 16u, 4u, 1u, r16};
    Mat3 B1 = {4u, 1u, 4u, 4u, 4u, 1u, r16};
    Mat3 B2 = {4u, 4u, 1u, 4u, 1u, 1u, r16};
    Mat3 Sc = {1u, 1u, 1u, 1u, 1u, 1u, s1};
    Mat3 *zs[4] = {&Z0, &Z1, &Z2, &Z3};
    const Mat3 *bs[4] = {&B0, &B1, &B2, &Sc};
    float k = 2.0f;
    for (int zi = 0; zi < 4; ++zi) {
      addMat3(zs[zi], bs[zi], &Sc);
      subtractMat3(zs[zi], &Sc, bs[zi]);
      mulElemMat3(zs[zi], bs[zi], bs[zi]);
      addMat3InPlace(zs[zi], bs[zi]);
      subtractMat3InPlace(zs[zi], &Sc);
      mulElemMat3InPlace(zs[zi], bs[zi]);
      axpyMat3(zs[zi], 1.5f, bs[zi]);
      mapMat3(zs[zi], bs[zi], map3_bcast_pure_cb, &k);
      mapMat3Parallel(zs[zi], &Sc, map3_bcast_pure_cb, &k);
    }
    for (size_t i = 0; i < 32u; ++i) {
      if (!float_bit_eq(guard_buf[i], SENT)) {
        check_fail("ew3_bcast_zero_guard", guard_buf[i], SENT, 0u, 0u,
                   (uint32_t)i);
        break;
      }
    }
  }

  // 4) Large > 8M NT broadcast: [16, 513, 1029] = 8,446,032 > 2^23, reused
  //    across [1,1,N], [1,M,1] (both directions), and [1,1,1] with sentinels.
  {
    const uint32_t B = 16u, M = 513u, N = 1029u, RPAD = 5u, BPAD = 7u;
    const uint32_t RS = N + RPAD;
    const uint32_t BS = M * RS + BPAD;
    const size_t PAD_SPAN = (size_t)B * BS;
    const size_t CMP_SPAN = (size_t)B * M * N;
    const size_t GUARD = 32u;
    const size_t RAW_CAP = GUARD + 16u + 4u + PAD_SPAN + GUARD;

    float *raw_a = (float *)malloc(RAW_CAP * sizeof(float));
    float *raw_c = (float *)malloc(RAW_CAP * sizeof(float));
    float *row_b = (float *)malloc((size_t)N * sizeof(float));
    float *col_b = (float *)malloc((size_t)M * sizeof(float));
    float sc_a[1] = {3.25f};
    float sc_b[1] = {-1.5f};
    if (!raw_a || !raw_c || !row_b || !col_b) {
      fprintf(stderr, "FAIL [test_ew3_broadcast NT]: allocation failed\n");
      ++g_failures;
      free(raw_a);
      free(raw_c);
      free(row_b);
      free(col_b);
      return;
    }

    float *a_ptr = nt3_align64_guard_base(raw_a, GUARD) + 1u;
    float *c_ptr = nt3_align64_guard_base(raw_c, GUARD) + 1u;

    for (uint32_t j = 0; j < N; ++j)
      row_b[j] = (float)((int32_t)(j % 31u) - 15) * 0.5f;
    for (uint32_t i = 0; i < M; ++i)
      col_b[i] = (float)((int32_t)(i % 29u) - 14) * 0.25f;
    for (uint32_t b = 0; b < B; ++b) {
      float bb = (float)(b + 1u) * 0.125f;
      for (uint32_t i = 0; i < M; ++i) {
        float *rp = a_ptr + (size_t)b * BS + (size_t)i * RS;
        float bi = bb + (float)((int32_t)(i % 13u) - 6) * 0.25f;
        for (uint32_t j = 0; j < N; ++j)
          rp[j] = bi + (float)((int32_t)(j % 17u) - 8) * 0.5f;
      }
    }

    Mat3 A_pad = {B, M, N, BS, RS, 1u, a_ptr};
    Mat3 C_pad = {B, M, N, BS, RS, 1u, c_ptr};
    Mat3 RowB = {1u, 1u, N, N, N, 1u, row_b};
    Mat3 ColB = {1u, M, 1u, M, 1u, 1u, col_b};
    Mat3 ScA = {1u, 1u, 1u, 1u, 1u, 1u, sc_a};
    Mat3 ScB = {1u, 1u, 1u, 1u, 1u, 1u, sc_b};

    nt3_set_guards(c_ptr, PAD_SPAN, GUARD, SENT);
    nt3_set_padding(c_ptr, B, M, N, BS, RS, SENT);

    for (int tc = 0; tc < 4; ++tc) {
      if (tc == 0)
        addMat3(&C_pad, &A_pad, &RowB);
      else if (tc == 1)
        subtractMat3(&C_pad, &A_pad, &ColB);
      else if (tc == 2)
        subtractMat3(&C_pad, &ColB, &A_pad);
      else
        mulElemMat3(&C_pad, &A_pad, &ScB);

      int errs = 0;
      for (uint32_t b = 0; b < B && errs < 3; b += 3u) {
        for (uint32_t i = 0; i < M && errs < 3; i += 47u) {
          for (uint32_t j = 0; j < N && errs < 3; j += 67u) {
            float av = get3(&A_pad, b, i, j);
            float exp;
            if (tc == 0)
              exp = av + row_b[j];
            else if (tc == 1)
              exp = av - col_b[i];
            else if (tc == 2)
              exp = col_b[i] - av;
            else
              exp = av * sc_b[0];
            float got = get3(&C_pad, b, i, j);
            if (!float_bit_eq(got, exp)) {
              check_fail("ew3_bcast_nt_pad", got, exp, b, i, j);
              ++errs;
            }
          }
        }
      }
      // Always verify last element (B-1, M-1, N-1).
      {
        float av = get3(&A_pad, B - 1u, M - 1u, N - 1u);
        float exp = (tc == 0)   ? (av + row_b[N - 1u])
                    : (tc == 1) ? (av - col_b[M - 1u])
                    : (tc == 2) ? (col_b[M - 1u] - av)
                                : (av * sc_b[0]);
        float got = get3(&C_pad, B - 1u, M - 1u, N - 1u);
        if (!float_bit_eq(got, exp))
          check_fail("ew3_bcast_nt_pad_last", got, exp, B - 1u, M - 1u, N - 1u);
      }
    }
    nt3_check_guards("ew3_bcast_nt_pad_guard", c_ptr, PAD_SPAN, GUARD, SENT);
    nt3_check_padding("ew3_bcast_nt_pad_pad", c_ptr, B, M, N, BS, RS, SENT);

    // Compact packed +1 unaligned cross-batch scalar NT checks.
    Mat3 A_cmp = {B, M, N, M * N, N, 1u, a_ptr};
    Mat3 C_cmp = {B, M, N, M * N, N, 1u, c_ptr};
    nt3_set_guards(c_ptr, CMP_SPAN, GUARD, SENT);
    addMat3(&C_cmp, &A_cmp, &ScA);
    for (uint32_t b = 0; b < B; b += 5u)
      for (uint32_t i = 0; i < M; i += 61u)
        for (uint32_t j = 0; j < N; j += 83u) {
          float exp = get3(&A_cmp, b, i, j) + sc_a[0];
          if (!float_bit_eq(get3(&C_cmp, b, i, j), exp))
            check_fail("ew3_bcast_nt_cmp_as", get3(&C_cmp, b, i, j), exp, b, i,
                       j);
        }
    addMat3(&C_cmp, &ScA, &ScB);
    if (!float_bit_eq(get3(&C_cmp, 0u, 0u, 0u), sc_a[0] + sc_b[0]) ||
        !float_bit_eq(get3(&C_cmp, B - 1u, M - 1u, N - 1u), sc_a[0] + sc_b[0]))
      check_fail("ew3_bcast_nt_cmp_ss", get3(&C_cmp, B - 1u, M - 1u, N - 1u),
                 sc_a[0] + sc_b[0], B - 1u, M - 1u, N - 1u);
    nt3_check_guards("ew3_bcast_nt_cmp_guard", c_ptr, CMP_SPAN, GUARD, SENT);

    free(raw_a);
    free(raw_c);
    free(row_b);
    free(col_b);
  }
}

typedef struct {
  uint64_t pos;
  const float *exp_a;
  const float *exp_b;
  int check_disjoint;
  int errors;
} MapBlock3SeqCtx;

static void mb3_unary_seq_cb(float *dst, const float *src, uint32_t n,
                             void *ctx) {
  MapBlock3SeqCtx *c = (MapBlock3SeqCtx *)ctx;
  if (n == 0u) {
    ++c->errors;
    return;
  }
  if (c->check_disjoint && !ptr_ranges_disjoint3(dst, n, src, n))
    ++c->errors;
  for (uint32_t k = 0; k < n; ++k) {
    if (!float_bit_eq(src[k], c->exp_a[c->pos]))
      ++c->errors;
    dst[k] = src[k] * 2.0f + (float)((c->pos % 97u) + 1u) * 0.25f;
    ++c->pos;
  }
}

static void mb3_binary_seq_cb(float *dst, const float *a, const float *b,
                              uint32_t n, void *ctx) {
  MapBlock3SeqCtx *c = (MapBlock3SeqCtx *)ctx;
  if (n == 0u) {
    ++c->errors;
    return;
  }
  if (c->check_disjoint && (!ptr_ranges_disjoint3(dst, n, a, n) ||
                            !ptr_ranges_disjoint3(dst, n, b, n)))
    ++c->errors;
  for (uint32_t k = 0; k < n; ++k) {
    if (!float_bit_eq(a[k], c->exp_a[c->pos]) ||
        !float_bit_eq(b[k], c->exp_b[c->pos]))
      ++c->errors;
    dst[k] = (a[k] - b[k]) + (float)((c->pos % 89u) + 1u) * 0.125f;
    ++c->pos;
  }
}

typedef struct {
  int check_disjoint;
  int mode; // 0: affine/sub, 1: relu_bwd (b>0?a:0)
  float scale;
} MapBlock3ParCtx;

static void mb3_unary_par_cb(float *dst, const float *src, uint32_t n,
                             void *ctx) {
  const MapBlock3ParCtx *c = (const MapBlock3ParCtx *)ctx;
  if (n == 0u)
    return;
  if (c->check_disjoint && !ptr_ranges_disjoint3(dst, n, src, n)) {
    dst[0] = NAN;
    return;
  }
  for (uint32_t k = 0; k < n; ++k)
    dst[k] = src[k] * c->scale + 0.5f;
}

static void mb3_binary_par_cb(float *dst, const float *a, const float *b,
                              uint32_t n, void *ctx) {
  const MapBlock3ParCtx *c = (const MapBlock3ParCtx *)ctx;
  if (n == 0u)
    return;
  if (c->check_disjoint && (!ptr_ranges_disjoint3(dst, n, a, n) ||
                            !ptr_ranges_disjoint3(dst, n, b, n))) {
    dst[0] = NAN;
    return;
  }
  if (c->mode == 1) {
    for (uint32_t k = 0; k < n; ++k)
      dst[k] = (b[k] > 0.0f) ? a[k] : 0.0f;
  } else {
    for (uint32_t k = 0; k < n; ++k)
      dst[k] = a[k] - c->scale * b[k];
  }
}

static void test_map_block3(Rng *rng) {
  const float SENT = 54321.125f;

  // 1) Serial (b,i,j) ordering + disjoint-pointer check across packed, padded,
  //    permuted views and all broadcast axes (N=263 > stage len 256).
  {
    const uint32_t B = 3u, M = 5u, N = 263u;
    const size_t elems = (size_t)B * M * N;
    float *exp_a = (float *)malloc(elems * sizeof(float));
    float *exp_b = (float *)malloc(elems * sizeof(float));
    const uint32_t rpads[3] = {0u, 5u, 3u};
    const uint32_t bpads[3] = {0u, 7u, 5u};
    const int perms[3] = {0, 0, 2};
    const int masks[5] = {0, 4, 5, 6,
                          7}; // [B,M,N],[1,M,N],[1,M,1],[1,1,N],[1,1,1]

    for (int lay = 0; lay < 3; ++lay) {
      GuardedMat3 C =
          alloc_guarded_mat3(B, M, N, rpads[lay], bpads[lay], perms[lay], SENT);
      for (int mi = 0; mi < 5; ++mi) {
        int m = masks[mi];
        uint32_t sb = (m & 4) ? 1u : B;
        uint32_t sm = (m & 2) ? 1u : M;
        uint32_t sn = (m & 1) ? 1u : N;
        GuardedMat3 S = alloc_guarded_mat3(sb, sm, sn, rpads[lay], bpads[lay],
                                           perms[lay], SENT);
        fill_rand3(&S.view, rng);
        for (uint32_t b = 0; b < B; ++b)
          for (uint32_t i = 0; i < M; ++i)
            for (uint32_t j = 0; j < N; ++j)
              exp_a[((size_t)b * M + i) * N + j] = get_bcast3(&S.view, b, i, j);

        MapBlock3SeqCtx sctx = {0u, exp_a, NULL, 1, 0};
        mapBlockMat3(&C.view, &S.view, mb3_unary_seq_cb, &sctx);
        if (sctx.errors != 0 || sctx.pos != (uint64_t)elems) {
          fprintf(stderr, "FAIL [mapBlockMat3 seq lay=%d m=%d]: errs=%d\n", lay,
                  m, sctx.errors);
          ++g_failures;
        } else {
          for (uint32_t b = 0; b < B; ++b)
            for (uint32_t i = 0; i < M; ++i)
              for (uint32_t j = 0; j < N; ++j) {
                uint64_t idx = ((uint64_t)b * M + i) * N + j;
                float exp =
                    exp_a[idx] * 2.0f + (float)((idx % 97u) + 1u) * 0.25f;
                if (!float_bit_eq(get3(&C.view, b, i, j), exp)) {
                  check_fail("mapBlockMat3_seq", get3(&C.view, b, i, j), exp, b,
                             i, j);
                  goto mb3_u_next;
                }
              }
        }
      mb3_u_next:
        {
          MapBlock3ParCtx pctx = {1, 0, -1.5f};
          mapBlockMat3Parallel(&C.view, &S.view, mb3_unary_par_cb, &pctx);
          for (uint32_t b = 0; b < B; ++b)
            for (uint32_t i = 0; i < M; ++i)
              for (uint32_t j = 0; j < N; ++j) {
                float exp = exp_a[((size_t)b * M + i) * N + j] * (-1.5f) + 0.5f;
                if (!float_bit_eq(get3(&C.view, b, i, j), exp)) {
                  check_fail("mapBlockMat3Par_disjoint", get3(&C.view, b, i, j),
                             exp, b, i, j);
                  goto mb3_u_free;
                }
              }
        }
      mb3_u_free:
        free_guarded_mat3(&S);
      }

      // Binary serial ordering + disjoint check.
      const int pairs[5][2] = {{0, 0}, {0, 6}, {5, 0}, {6, 5}, {7, 7}};
      for (int pi = 0; pi < 5; ++pi) {
        int ma = pairs[pi][0], mb = pairs[pi][1];
        GuardedMat3 A = alloc_guarded_mat3((ma & 4) ? 1u : B, (ma & 2) ? 1u : M,
                                           (ma & 1) ? 1u : N, rpads[lay],
                                           bpads[lay], perms[lay], SENT);
        GuardedMat3 Bm = alloc_guarded_mat3(
            (mb & 4) ? 1u : B, (mb & 2) ? 1u : M, (mb & 1) ? 1u : N, rpads[lay],
            bpads[lay], perms[lay], SENT);
        fill_rand3(&A.view, rng);
        fill_rand3(&Bm.view, rng);
        for (uint32_t b = 0; b < B; ++b)
          for (uint32_t i = 0; i < M; ++i)
            for (uint32_t j = 0; j < N; ++j) {
              size_t idx = ((size_t)b * M + i) * N + j;
              exp_a[idx] = get_bcast3(&A.view, b, i, j);
              exp_b[idx] = get_bcast3(&Bm.view, b, i, j);
            }
        MapBlock3SeqCtx sctx = {0u, exp_a, exp_b, 1, 0};
        mapBlock2Mat3(&C.view, &A.view, &Bm.view, mb3_binary_seq_cb, &sctx);
        if (sctx.errors != 0 || sctx.pos != (uint64_t)elems) {
          fprintf(stderr, "FAIL [mapBlock2Mat3 seq lay=%d pi=%d]: errs=%d\n",
                  lay, pi, sctx.errors);
          ++g_failures;
        } else {
          for (uint32_t b = 0; b < B; ++b)
            for (uint32_t i = 0; i < M; ++i)
              for (uint32_t j = 0; j < N; ++j) {
                uint64_t idx = ((uint64_t)b * M + i) * N + j;
                float exp = (exp_a[idx] - exp_b[idx]) +
                            (float)((idx % 89u) + 1u) * 0.125f;
                if (!float_bit_eq(get3(&C.view, b, i, j), exp)) {
                  check_fail("mapBlock2Mat3_seq", get3(&C.view, b, i, j), exp,
                             b, i, j);
                  goto mb3_b_free;
                }
              }
        }
      mb3_b_free:
        free_guarded_mat3(&A);
        free_guarded_mat3(&Bm);
      }
      check_guarded_mat3("mb3_lay_guard", &C, SENT);
      free_guarded_mat3(&C);
    }
    free(exp_a);
    free(exp_b);
  }

  // 2) All 64 orthogonal 3-D broadcast combinations on mapBlock2Mat3Parallel.
  {
    const uint32_t B = 3u, M = 5u, N = 11u;
    GuardedMat3 C = alloc_guarded_mat3(B, M, N, 3u, 5u, 0, SENT);
    GuardedMat3 A[8], Bm[8];
    for (int m = 0; m < 8; ++m) {
      A[m] = alloc_guarded_mat3((m & 4) ? 1u : B, (m & 2) ? 1u : M,
                                (m & 1) ? 1u : N, 3u, 5u, 0, SENT);
      Bm[m] = alloc_guarded_mat3((m & 4) ? 1u : B, (m & 2) ? 1u : M,
                                 (m & 1) ? 1u : N, 3u, 5u, 0, SENT);
      fill_rand3(&A[m].view, rng);
      fill_rand3(&Bm[m].view, rng);
    }
    MapBlock3ParCtx rb_ctx = {1, 1, 1.0f};
    for (int ma = 0; ma < 8; ++ma) {
      for (int mb = 0; mb < 8; ++mb) {
        mapBlock2Mat3Parallel(&C.view, &A[ma].view, &Bm[mb].view,
                              mb3_binary_par_cb, &rb_ctx);
        for (uint32_t b = 0; b < B; ++b)
          for (uint32_t i = 0; i < M; ++i)
            for (uint32_t j = 0; j < N; ++j) {
              float av = get_bcast3(&A[ma].view, b, i, j);
              float bv = get_bcast3(&Bm[mb].view, b, i, j);
              float exp = (bv > 0.0f) ? av : 0.0f;
              if (!float_bit_eq(get3(&C.view, b, i, j), exp)) {
                check_fail("mb3_all64_relubwd", get3(&C.view, b, i, j), exp, b,
                           i, j);
                goto mb3_all64_done;
              }
            }
      }
    }
  mb3_all64_done:
    check_guarded_mat3("mb3_all64_guard", &C, SENT);
    for (int m = 0; m < 8; ++m) {
      free_guarded_mat3(&A[m]);
      free_guarded_mat3(&Bm[m]);
    }
    free_guarded_mat3(&C);
  }

  // 3) Exact same-view in-place (dst==src, dst==a, dst==b, dst==a==b) on
  //    packed, padded, permuted views (small serial + >64K parallel).
  {
    const uint32_t shapes[2][3] = {{3u, 5u, 261u}, {8u, 97u, 99u}};
    const uint32_t rpads[3] = {0u, 3u, 2u};
    const uint32_t bpads[3] = {0u, 5u, 3u};
    const int perms[3] = {0, 0, 1};
    for (int si = 0; si < 2; ++si) {
      uint32_t B = shapes[si][0], M = shapes[si][1], N = shapes[si][2];
      size_t elems = (size_t)B * M * N;
      float *orig_a = (float *)malloc(elems * sizeof(float));
      float *orig_b = (float *)malloc(elems * sizeof(float));
      for (int lay = 0; lay < 3; ++lay) {
        GuardedMat3 A = alloc_guarded_mat3(B, M, N, rpads[lay], bpads[lay],
                                           perms[lay], SENT);
        GuardedMat3 Bm = alloc_guarded_mat3(B, M, N, rpads[lay], bpads[lay],
                                            perms[lay], SENT);
        GuardedMat3 Row = alloc_guarded_mat3(1u, 1u, N, rpads[lay], bpads[lay],
                                             perms[lay], SENT);
        fill_rand3(&A.view, rng);
        fill_rand3(&Bm.view, rng);
        fill_rand3(&Row.view, rng);
        for (uint32_t b = 0; b < B; ++b)
          for (uint32_t i = 0; i < M; ++i)
            for (uint32_t j = 0; j < N; ++j) {
              size_t idx = ((size_t)b * M + i) * N + j;
              orig_a[idx] = get3(&A.view, b, i, j);
              orig_b[idx] = get3(&Bm.view, b, i, j);
            }

        MapBlock3ParCtx pctx = {0, 0, 2.0f};
        if (si == 0)
          mapBlockMat3(&A.view, &A.view, mb3_unary_par_cb, &pctx);
        else
          mapBlockMat3Parallel(&A.view, &A.view, mb3_unary_par_cb, &pctx);
        for (uint32_t b = 0; b < B; ++b)
          for (uint32_t i = 0; i < M; ++i)
            for (uint32_t j = 0; j < N; ++j) {
              float exp = orig_a[((size_t)b * M + i) * N + j] * 2.0f + 0.5f;
              if (!float_bit_eq(get3(&A.view, b, i, j), exp)) {
                check_fail("mb3_ip_unary", get3(&A.view, b, i, j), exp, b, i,
                           j);
                goto mb3_ip_next;
              }
            }

        // Restore A, test dst == a with non-broadcast Bm.
        for (uint32_t b = 0; b < B; ++b)
          for (uint32_t i = 0; i < M; ++i)
            for (uint32_t j = 0; j < N; ++j)
              A.view.data[(size_t)b * A.view.batch_stride +
                          (size_t)i * A.view.row_stride +
                          (size_t)j * A.view.col_stride] =
                  orig_a[((size_t)b * M + i) * N + j];
        if (si == 0)
          mapBlock2Mat3(&A.view, &A.view, &Bm.view, mb3_binary_par_cb, &pctx);
        else
          mapBlock2Mat3Parallel(&A.view, &A.view, &Bm.view, mb3_binary_par_cb,
                                &pctx);
        for (uint32_t b = 0; b < B; ++b)
          for (uint32_t i = 0; i < M; ++i)
            for (uint32_t j = 0; j < N; ++j) {
              size_t idx = ((size_t)b * M + i) * N + j;
              float exp = orig_a[idx] - 2.0f * orig_b[idx];
              if (!float_bit_eq(get3(&A.view, b, i, j), exp)) {
                check_fail("mb3_ip_dst_eq_a", get3(&A.view, b, i, j), exp, b, i,
                           j);
                goto mb3_ip_next;
              }
            }

        // dst == b with broadcast [1,1,N] as `a`.
        if (si == 0)
          mapBlock2Mat3(&Bm.view, &Row.view, &Bm.view, mb3_binary_par_cb,
                        &pctx);
        else
          mapBlock2Mat3Parallel(&Bm.view, &Row.view, &Bm.view,
                                mb3_binary_par_cb, &pctx);
        for (uint32_t b = 0; b < B; ++b)
          for (uint32_t i = 0; i < M; ++i)
            for (uint32_t j = 0; j < N; ++j) {
              float exp = get3(&Row.view, 0u, 0u, j) -
                          2.0f * orig_b[((size_t)b * M + i) * N + j];
              if (!float_bit_eq(get3(&Bm.view, b, i, j), exp)) {
                check_fail("mb3_ip_dst_eq_b", get3(&Bm.view, b, i, j), exp, b,
                           i, j);
                goto mb3_ip_next;
              }
            }

        // dst == a == b.
        for (uint32_t b = 0; b < B; ++b)
          for (uint32_t i = 0; i < M; ++i)
            for (uint32_t j = 0; j < N; ++j)
              A.view.data[(size_t)b * A.view.batch_stride +
                          (size_t)i * A.view.row_stride +
                          (size_t)j * A.view.col_stride] =
                  orig_a[((size_t)b * M + i) * N + j];
        if (si == 0)
          mapBlock2Mat3(&A.view, &A.view, &A.view, mb3_binary_par_cb, &pctx);
        else
          mapBlock2Mat3Parallel(&A.view, &A.view, &A.view, mb3_binary_par_cb,
                                &pctx);
        for (uint32_t b = 0; b < B; ++b)
          for (uint32_t i = 0; i < M; ++i)
            for (uint32_t j = 0; j < N; ++j) {
              float v = orig_a[((size_t)b * M + i) * N + j];
              float exp = v - 2.0f * v;
              if (!float_bit_eq(get3(&A.view, b, i, j), exp)) {
                check_fail("mb3_ip_dst_eq_ab", get3(&A.view, b, i, j), exp, b,
                           i, j);
                goto mb3_ip_next;
              }
            }

      mb3_ip_next:
        check_guarded_mat3("mb3_ip_A", &A, SENT);
        check_guarded_mat3("mb3_ip_B", &Bm, SENT);
        free_guarded_mat3(&A);
        free_guarded_mat3(&Bm);
        free_guarded_mat3(&Row);
      }
      free(orig_a);
      free(orig_b);
    }
  }

  // 3b) Multi-row parallel (> 64K: [8, 97, 99] = 76,824) disjoint broadcast
  //     paths across unary & binary ([1,1,N], [1,M,1], [1,1,1]).
  {
    mat2SetNumThreads(4u);
    const uint32_t B = 8u, M = 97u, N = 99u;
    GuardedMat3 C = alloc_guarded_mat3(B, M, N, 3u, 5u, 0, SENT);
    GuardedMat3 A = alloc_guarded_mat3(B, M, N, 3u, 5u, 0, SENT);
    GuardedMat3 R = alloc_guarded_mat3(1u, 1u, N, 3u, 5u, 0, SENT);
    GuardedMat3 K = alloc_guarded_mat3(1u, M, 1u, 3u, 5u, 0, SENT);
    GuardedMat3 S = alloc_guarded_mat3(1u, 1u, 1u, 0u, 0u, 0, SENT);
    HashInitCtx ha = {0x44440001ULL};
    HashInitCtx hr = {0x44440002ULL};
    HashInitCtx hk = {0x44440003ULL};
    initMat3Parallel(&A.view, init_hash3_cb, &ha);
    initMat3(&R.view, init_hash3_cb, &hr);
    initMat3(&K.view, init_hash3_cb, &hk);
    S.view.data[0] = -0.75f;

    MapBlock3ParCtx u_ctx = {1, 0, -1.25f};
    const Mat3 *usrcs[3] = {&R.view, &K.view, &S.view};
    for (int ui = 0; ui < 3; ++ui) {
      mapBlockMat3Parallel(&C.view, usrcs[ui], mb3_unary_par_cb, &u_ctx);
      for (uint32_t b = 0; b < B; b += 3u)
        for (uint32_t i = 0; i < M; i += 13u)
          for (uint32_t j = 0; j < N; j += 17u) {
            float exp = get_bcast3(usrcs[ui], b, i, j) * (-1.25f) + 0.5f;
            if (!float_bit_eq(get3(&C.view, b, i, j), exp))
              check_fail("mb3_par_multirow_u", get3(&C.view, b, i, j), exp, b,
                         i, j);
          }
    }
    MapBlock3ParCtx b_ctx = {1, 0, 1.5f};
    const Mat3 *bpairs[4][2] = {
        {&A.view, &R.view},
        {&K.view, &A.view},
        {&K.view, &R.view},
        {&A.view, &S.view},
    };
    for (int bi = 0; bi < 4; ++bi) {
      mapBlock2Mat3Parallel(&C.view, bpairs[bi][0], bpairs[bi][1],
                            mb3_binary_par_cb, &b_ctx);
      for (uint32_t b = 0; b < B; b += 3u)
        for (uint32_t i = 0; i < M; i += 13u)
          for (uint32_t j = 0; j < N; j += 17u) {
            float exp = get_bcast3(bpairs[bi][0], b, i, j) -
                        1.5f * get_bcast3(bpairs[bi][1], b, i, j);
            if (!float_bit_eq(get3(&C.view, b, i, j), exp))
              check_fail("mb3_par_multirow_b", get3(&C.view, b, i, j), exp, b,
                         i, j);
          }
    }
    check_guarded_mat3("mb3_par_multirow_guard", &C, SENT);
    free_guarded_mat3(&C);
    free_guarded_mat3(&A);
    free_guarded_mat3(&R);
    free_guarded_mat3(&K);
    free_guarded_mat3(&S);
    mat2SetNumThreads(0u);
  }

  // 4) Wide [1, 1, 131072] & odd [1, 1, 131111] 1-D parallel split + zero-dim.
  {
    mat2SetNumThreads(4u);
    const uint32_t widths[2] = {131072u, 131111u};
    for (int wi = 0; wi < 2; ++wi) {
      uint32_t N = widths[wi];
      GuardedMat3 A = alloc_guarded_mat3(1u, 1u, N, 0u, 0u, 0, SENT);
      GuardedMat3 B = alloc_guarded_mat3(1u, 1u, N, 0u, 0u, 0, SENT);
      GuardedMat3 C = alloc_guarded_mat3(1u, 1u, N, 0u, 0u, 0, SENT);
      GuardedMat3 S = alloc_guarded_mat3(1u, 1u, 1u, 0u, 0u, 0, SENT);
      HashInitCtx ha = {0xAA000000ULL + (uint64_t)wi};
      HashInitCtx hb = {0xBB000000ULL + (uint64_t)wi};
      initMat3Parallel(&A.view, init_hash3_cb, &ha);
      initMat3Parallel(&B.view, init_hash3_cb, &hb);
      S.view.data[0] = -1.25f;

      MapBlock3ParCtx u_ctx = {1, 0, 1.5f};
      mapBlockMat3Parallel(&C.view, &A.view, mb3_unary_par_cb, &u_ctx);
      for (uint32_t j = 0; j < N; ++j) {
        float exp = A.view.data[j] * 1.5f + 0.5f;
        if (!float_bit_eq(C.view.data[j], exp)) {
          check_fail("mb3_wide1d_u", C.view.data[j], exp, 0u, 0u, j);
          break;
        }
      }
      mapBlockMat3Parallel(&C.view, &S.view, mb3_unary_par_cb, &u_ctx);
      for (uint32_t j = 0; j < N; ++j) {
        float exp = S.view.data[0] * 1.5f + 0.5f;
        if (!float_bit_eq(C.view.data[j], exp)) {
          check_fail("mb3_wide1d_us", C.view.data[j], exp, 0u, 0u, j);
          break;
        }
      }

      MapBlock3ParCtx b_ctx = {1, 0, 2.0f};
      mapBlock2Mat3Parallel(&C.view, &A.view, &B.view, mb3_binary_par_cb,
                            &b_ctx);
      for (uint32_t j = 0; j < N; ++j) {
        float exp = A.view.data[j] - 2.0f * B.view.data[j];
        if (!float_bit_eq(C.view.data[j], exp)) {
          check_fail("mb3_wide1d_pp", C.view.data[j], exp, 0u, 0u, j);
          break;
        }
      }
      mapBlock2Mat3Parallel(&C.view, &A.view, &S.view, mb3_binary_par_cb,
                            &b_ctx);
      for (uint32_t j = 0; j < N; ++j) {
        float exp = A.view.data[j] - 2.0f * S.view.data[0];
        if (!float_bit_eq(C.view.data[j], exp)) {
          check_fail("mb3_wide1d_ps", C.view.data[j], exp, 0u, 0u, j);
          break;
        }
      }
      mapBlock2Mat3Parallel(&C.view, &S.view, &B.view, mb3_binary_par_cb,
                            &b_ctx);
      for (uint32_t j = 0; j < N; ++j) {
        float exp = S.view.data[0] - 2.0f * B.view.data[j];
        if (!float_bit_eq(C.view.data[j], exp)) {
          check_fail("mb3_wide1d_sp", C.view.data[j], exp, 0u, 0u, j);
          break;
        }
      }
      check_guarded_mat3("mb3_wide1d_guard", &C, SENT);
      free_guarded_mat3(&A);
      free_guarded_mat3(&B);
      free_guarded_mat3(&C);
      free_guarded_mat3(&S);
    }
    mat2SetNumThreads(0u);

    // Zero-dim checks.
    const uint32_t zdims[3][3] = {{0u, 4u, 4u}, {4u, 0u, 4u}, {4u, 4u, 0u}};
    GuardedMat3 S = alloc_guarded_mat3(1u, 1u, 1u, 0u, 0u, 0, SENT);
    S.view.data[0] = 1.0f;
    MapBlock3ParCtx pctx = {1, 0, 1.0f};
    for (int zi = 0; zi < 3; ++zi) {
      GuardedMat3 Z = alloc_guarded_mat3(zdims[zi][0], zdims[zi][1],
                                         zdims[zi][2], 0u, 0u, 0, SENT);
      mapBlockMat3(&Z.view, &S.view, mb3_unary_par_cb, &pctx);
      mapBlockMat3Parallel(&Z.view, &S.view, mb3_unary_par_cb, &pctx);
      mapBlock2Mat3(&Z.view, &S.view, &S.view, mb3_binary_par_cb, &pctx);
      mapBlock2Mat3Parallel(&Z.view, &S.view, &S.view, mb3_binary_par_cb,
                            &pctx);
      check_guarded_mat3("mb3_zero_guard", &Z, SENT);
      free_guarded_mat3(&Z);
    }
    free_guarded_mat3(&S);
  }
}

static void ref_gemm3_bias(double *ref, const Mat3 *A, const Mat3 *B,
                           float alpha, const Mat3 *D, float beta,
                           uint32_t batch, uint32_t M, uint32_t N, uint32_t K) {
  for (uint32_t b = 0; b < batch; ++b) {
    uint32_t ba = (A->batch == 1u) ? 0u : b;
    uint32_t bb = (B->batch == 1u) ? 0u : b;
    uint32_t bd = (D && D->batch == 1u) ? 0u : b;
    for (uint32_t i = 0; i < M; ++i) {
      uint32_t id = (D && D->rows == 1u) ? 0u : i;
      for (uint32_t j = 0; j < N; ++j) {
        double acc = 0.0;
        if (alpha != 0.0f) {
          for (uint32_t k = 0; k < K; ++k)
            acc += (double)get3(A, ba, i, k) * (double)get3(B, bb, k, j);
          acc *= (double)alpha;
        }
        if (D && beta != 0.0f)
          acc += (double)beta * (double)get3(D, bd, id, j);
        ref[((size_t)b * M + i) * N + j] = acc;
      }
    }
  }
}

static void verify_gemm3_bias_case(const char *tag, uint32_t B, uint32_t M,
                                   uint32_t N, uint32_t K, uint32_t ba,
                                   uint32_t bb, uint32_t bd, uint32_t dm,
                                   uint32_t rpad, uint32_t bpad, int perm_a,
                                   int perm_b, int perm_c, int perm_d,
                                   float alpha, float beta, Rng *rng) {
  const float SENT = 54321.125f;
  GuardedMat3 A = alloc_guarded_mat3(ba, M, K, rpad, bpad, perm_a, SENT);
  GuardedMat3 Bm = alloc_guarded_mat3(bb, K, N, rpad, bpad, perm_b, SENT);
  GuardedMat3 C = alloc_guarded_mat3(B, M, N, rpad, bpad, perm_c, SENT);
  GuardedMat3 D = alloc_guarded_mat3(bd, dm, N, perm_d ? 3u : rpad,
                                     perm_d ? 5u : bpad, perm_d, SENT);

  if (alpha == 0.0f) {
    fillMat3(&A.view, NAN);
    fillMat3(&Bm.view, NAN);
  } else {
    fill_rand3(&A.view, rng);
    fill_rand3(&Bm.view, rng);
  }
  fill_rand3(&D.view, rng);
  if (beta == 0.0f)
    fillMat3(&C.view, NAN);

  double *ref = (double *)calloc((size_t)B * M * N + 1u, sizeof(double));
  ref_gemm3_bias(ref, &A.view, &Bm.view, alpha, &D.view, beta, B, M, N, K);

  gemmMat3(&C.view, &A.view, &Bm.view, alpha, &D.view, beta);

  float tol = 1e-4f * (1.0f + sqrtf((float)(K > 0u ? K : 1u)) *
                                  (fabsf(alpha) + fabsf(beta) + 1.0f));
  int errs = 0;
  for (uint32_t b = 0; b < B && errs < 3; ++b) {
    for (uint32_t i = 0; i < M && errs < 3; ++i) {
      for (uint32_t j = 0; j < N && errs < 3; ++j) {
        float got = get3(&C.view, b, i, j);
        float exp = (float)ref[((size_t)b * M + i) * N + j];
        if (!finite_close(got, exp, tol)) {
          check_fail(tag, got, exp, b, i, j);
          ++errs;
        }
      }
    }
  }

  check_guarded_mat3(tag, &C, SENT);
  check_guarded_mat3(tag, &D, SENT);
  free(ref);
  free_guarded_mat3(&A);
  free_guarded_mat3(&Bm);
  free_guarded_mat3(&C);
  free_guarded_mat3(&D);
}

static void verify_gemm3_bias_all4d(const char *tag, uint32_t B, uint32_t M,
                                    uint32_t N, uint32_t K, uint32_t ba,
                                    uint32_t bb, uint32_t rpad, uint32_t bpad,
                                    int perm_c, int perm_d, float alpha,
                                    float beta, Rng *rng) {
  const uint32_t bds[4] = {B, 1u, B, 1u};
  const uint32_t dms[4] = {M, M, 1u, 1u};
  for (int d = 0; d < 4; ++d) {
    verify_gemm3_bias_case(tag, B, M, N, K, ba, bb, bds[d], dms[d], rpad, bpad,
                           0, 0, perm_c, perm_d, alpha, beta, rng);
  }
}

static void test_gemm3_bias(Rng *rng) {
  const float SENT = 54321.125f;

  // 1) alpha == 0 / K == 0: EXPLICIT packed (rpad=0, bpad=0) B=1 & B=4 with
  //    continuous [1,1,N], [B,1,N], [1,M,N], [B,M,N] D (regression test for
  //    mat3IsPacked under ASan!), plus padded + strided D + NAN A/B.
  verify_gemm3_bias_all4d("g3_bias_a0_pack_b1", 1u, 13u, 29u, 7u, 1u, 1u, 0u,
                          0u, 0, 0, 0.0f, -1.75f, rng);
  verify_gemm3_bias_all4d("g3_bias_a0_pack_b4", 4u, 13u, 29u, 7u, 4u, 4u, 0u,
                          0u, 0, 0, 0.0f, -1.75f, rng);
  verify_gemm3_bias_all4d("g3_bias_a0_pad_b4_strD", 4u, 13u, 29u, 7u, 4u, 4u,
                          5u, 7u, 1, 1, 0.0f, 2.25f, rng);
  verify_gemm3_bias_all4d("g3_bias_k0_pack_b1", 1u, 13u, 29u, 0u, 1u, 1u, 0u,
                          0u, 0, 0, 1.5f, -0.75f, rng);
  verify_gemm3_bias_all4d("g3_bias_k0_pack_b4", 4u, 13u, 29u, 0u, 4u, 4u, 0u,
                          0u, 0, 0, 1.5f, -0.75f, rng);

  // 2) batch == 1 (standard + Skinny [1, 4, 260] @ [1, 260, 517] + [1,1,517]).
  mat2SetNumThreads(4u);
  verify_gemm3_bias_all4d("g3_bias_b1_std", 1u, 19u, 23u, 27u, 1u, 1u, 5u, 7u,
                          1, 1, 1.25f, -0.5f, rng);
  verify_gemm3_bias_case("g3_bias_b1_skinny", 1u, 4u, 517u, 260u, 1u, 1u, 1u,
                         1u, 5u, 7u, 0, 0, 0, 0, 1.5f, -0.5f, rng);
  verify_gemm3_bias_case("g3_bias_b1_skinny_strD", 1u, 4u, 517u, 260u, 1u, 1u,
                         1u, 1u, 3u, 5u, 0, 1, 1, 1, 1.25f, 0.75f, rng);
  verify_gemm3_bias_case("g3_bias_b1_skinny_b0", 1u, 4u, 517u, 260u, 1u, 1u, 1u,
                         1u, 3u, 5u, 0, 0, 0, 0, 1.25f, 0.0f, rng);

  // 3) Mode 1: B->batch == 1 Linear ([6, 17, 65] @ [1, 65, 37] + all 4 D,
  //    plus multi-pc K=400).
  verify_gemm3_bias_all4d("g3_bias_mode1_all4d", 6u, 17u, 37u, 65u, 6u, 1u, 5u,
                          7u, 0, 0, 1.25f, -0.75f, rng);
  verify_gemm3_bias_all4d("g3_bias_mode1_tC_strD", 6u, 17u, 37u, 65u, 6u, 1u,
                          3u, 5u, 1, 1, -0.75f, 1.5f, rng);
  verify_gemm3_bias_case("g3_bias_mode1_b0_nan", 6u, 17u, 37u, 65u, 6u, 1u, 1u,
                         1u, 3u, 5u, 0, 0, 0, 0, 1.0f, 0.0f, rng);
  verify_gemm3_bias_case("g3_bias_mode1_k400_11N", 6u, 17u, 37u, 400u, 6u, 1u,
                         1u, 1u, 3u, 5u, 0, 1, 0, 1, 1.25f, -0.5f, rng);
  verify_gemm3_bias_case("g3_bias_mode1_k400_B1N", 6u, 17u, 37u, 400u, 6u, 1u,
                         6u, 1u, 3u, 5u, 1, 0, 1, 0, 0.75f, 1.25f, rng);

  // 4) Mode 2 direct: M == 1, N == 1 (with D[B,1,1] & D[1,1,1]), and Tiny
  //    [12, 4, 3] @ [12, 3, 2].
  verify_gemm3_bias_all4d("g3_bias_m2_rgemv", 12u, 1u, 19u, 23u, 12u, 12u, 3u,
                          5u, 0, 1, 1.25f, -0.5f, rng);
  verify_gemm3_bias_all4d("g3_bias_m2_cgemv", 12u, 19u, 1u, 23u, 12u, 12u, 3u,
                          5u, 1, 0, -0.75f, 1.5f, rng);
  verify_gemm3_bias_all4d("g3_bias_m2_tiny", 12u, 4u, 2u, 3u, 12u, 12u, 3u, 5u,
                          0, 0, 1.5f, -0.75f, rng);
  verify_gemm3_bias_all4d("g3_bias_m2_tiny_t", 12u, 4u, 2u, 3u, 12u, 12u, 3u,
                          5u, 1, 1, -1.25f, 0.5f, rng);

  // 5) Mode 2 packed: [10, 33, 40] @ [10, 40, 35] + all 4 D, plus multi-pc
  //    K=280 (> MAT3_BATCH_KC=256).
  verify_gemm3_bias_all4d("g3_bias_m2_pack", 10u, 33u, 35u, 40u, 10u, 10u, 5u,
                          7u, 0, 0, 1.25f, -0.75f, rng);
  verify_gemm3_bias_all4d("g3_bias_m2_pack_tC_strD", 10u, 33u, 35u, 40u, 10u,
                          10u, 3u, 5u, 1, 1, -0.5f, 1.25f, rng);
  verify_gemm3_bias_case("g3_bias_m2_pack_b0_nan", 10u, 33u, 35u, 40u, 10u, 10u,
                         1u, 1u, 3u, 5u, 0, 0, 0, 0, 1.0f, 0.0f, rng);
  verify_gemm3_bias_case("g3_bias_m2_pack_k280_11N", 10u, 33u, 35u, 280u, 10u,
                         10u, 1u, 1u, 3u, 5u, 0, 1, 0, 1, 1.5f, -0.5f, rng);
  verify_gemm3_bias_case("g3_bias_m2_pack_k280_B1N", 10u, 33u, 35u, 280u, 10u,
                         10u, 10u, 1u, 3u, 5u, 1, 0, 1, 0, -1.0f, 0.75f, rng);

  // 6) Permuted C (permute(2,0,1)) and permuted strided D across Mode 1 & 2.
  verify_gemm3_bias_case("g3_bias_perm_mode1", 6u, 15u, 21u, 19u, 6u, 1u, 1u,
                         1u, 3u, 5u, 2, 1, 2, 2, 1.25f, -0.5f, rng);
  verify_gemm3_bias_case("g3_bias_perm_mode2", 10u, 21u, 19u, 23u, 10u, 10u,
                         10u, 1u, 3u, 5u, 1, 2, 2, 2, -0.75f, 1.25f, rng);

  // 7) Mode 3 intra-slice:
  //    7a) few_large_batches (B=2 < threads=4, 129*133*131 = 2.25M >= 2^21):
  //        full exact check across all 4 D shapes.
  verify_gemm3_bias_all4d("g3_bias_mode3_few", 2u, 129u, 133u, 131u, 2u, 2u, 3u,
                          5u, 0, 0, 1.25f, -0.5f, rng);

  //    7b) slice_saturates (512^3 = 2^27 == MAT3_INTRA_SLICE_MIN_WORK):
  //        reusing one buffer for [1,1,512] and [2,1,512] with sampled + edge
  //        verification and full sentinel checks so TSan stays fast.
  {
    const uint32_t B = 2u, M = 512u, N = 512u, K = 512u;
    GuardedMat3 A = alloc_guarded_mat3(B, M, K, 5u, 7u, 0, SENT);
    GuardedMat3 Bm = alloc_guarded_mat3(B, K, N, 5u, 7u, 0, SENT);
    GuardedMat3 C = alloc_guarded_mat3(B, M, N, 5u, 7u, 0, SENT);
    GuardedMat3 D1 = alloc_guarded_mat3(1u, 1u, N, 3u, 5u, 0, SENT);
    GuardedMat3 Db = alloc_guarded_mat3(B, 1u, N, 3u, 5u, 0, SENT);
    HashInitCtx ha = {0x12340001ULL};
    HashInitCtx hb = {0x12340002ULL};
    HashInitCtx hd = {0x12340003ULL};
    initMat3Parallel(&A.view, init_hash3_cb, &ha);
    initMat3Parallel(&Bm.view, init_hash3_cb, &hb);
    initMat3(&D1.view, init_hash3_cb, &hd);
    initMat3(&Db.view, init_hash3_cb, &hd);

    const Mat3 *ds[2] = {&D1.view, &Db.view};
    const float alpha = 1.25f, beta = -0.5f;
    const float tol = 1e-4f * (1.0f + sqrtf((float)K) * 3.0f);
    for (int di = 0; di < 2; ++di) {
      gemmMat3(&C.view, &A.view, &Bm.view, alpha, ds[di], beta);
      const uint32_t r_pts[10] = {0u,   1u,   7u,   63u,  128u,
                                  255u, 256u, 383u, 510u, 511u};
      const uint32_t c_pts[10] = {0u,   1u,   15u,  64u,  127u,
                                  255u, 256u, 384u, 510u, 511u};
      int errs = 0;
      for (uint32_t b = 0; b < B && errs < 3; ++b) {
        uint32_t bd = (ds[di]->batch == 1u) ? 0u : b;
        for (size_t ri = 0; ri < 10u && errs < 3; ++ri) {
          uint32_t i = r_pts[ri];
          for (size_t ci = 0; ci < 10u && errs < 3; ++ci) {
            uint32_t j = c_pts[ci];
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k)
              acc += (double)get3(&A.view, b, i, k) *
                     (double)get3(&Bm.view, b, k, j);
            acc = (double)alpha * acc +
                  (double)beta * (double)get3(ds[di], bd, 0u, j);
            float got = get3(&C.view, b, i, j);
            if (!finite_close(got, (float)acc, tol)) {
              check_fail("g3_bias_mode3_512", got, (float)acc, b, i, j);
              ++errs;
            }
          }
        }
      }
    }
    check_guarded_mat3("g3_bias_mode3_512_C", &C, SENT);
    free_guarded_mat3(&A);
    free_guarded_mat3(&Bm);
    free_guarded_mat3(&C);
    free_guarded_mat3(&D1);
    free_guarded_mat3(&Db);
  }
  mat2SetNumThreads(0u);
}

static void concurrent3_block2_fn(float *dst, const float *a, const float *b,
                                  uint32_t n, void *ctx) {
  (void)ctx;
  for (uint32_t i = 0; i < n; ++i)
    dst[i] = b[i] > 0.0f ? a[i] : 0.0f;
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
  const uint32_t WB = 8, WM = 96, WN = 96; // 73,728 > 64K -> parallel init/map
  const uint32_t CB = 8, CM = 259, CN = 263; // 544,936 > 512K, odd dims
  const uint32_t SQB = 12, SQS = 211;        // 534,252 > 512K, odd square
  const uint32_t OB = 6, OM = 20, ON = 24;
  const uint32_t O_RS = ON + 3, O_BS = OM * O_RS + 5;
  const size_t O_TOTAL = (size_t)OB * O_BS;
  const uint32_t GB = 16u, GM = 33u, GK = 17u;
  float *a = (float *)malloc((size_t)B * M * K * sizeof(float));
  float *b = (float *)malloc((size_t)B * K * N * sizeof(float));
  float *b1 = (float *)malloc((size_t)K * N * sizeof(float));
  float *c = (float *)malloc((size_t)B * M * N * sizeof(float));
  float *d = (float *)malloc((size_t)M * N * sizeof(float));
  float *w = (float *)malloc((size_t)WB * WM * WN * sizeof(float));
  float *z = (float *)malloc((size_t)WB * WM * WN * sizeof(float));
  float *cp_src = (float *)malloc((size_t)CB * CM * CN * sizeof(float));
  float *cp_dst = (float *)malloc((size_t)CB * CM * CN * sizeof(float));
  float *cp_dst_t = (float *)malloc((size_t)CB * CN * CM * sizeof(float));
  float *sq3_buf = (float *)malloc((size_t)SQB * SQS * SQS * sizeof(float));
  float *ov_buf = (float *)malloc(O_TOTAL * sizeof(float));
  float *ov_ref = (float *)malloc(O_TOTAL * sizeof(float));
  float *ew_b = (float *)malloc((size_t)CB * CM * CN * sizeof(float));
  float *ew_c = (float *)malloc((size_t)CB * CM * CN * sizeof(float));
  float *red_max0 = (float *)malloc((size_t)CM * CN * sizeof(float));
  uint32_t *red_arg2 = (uint32_t *)malloc((size_t)CB * CM * sizeof(uint32_t));
  float *gv_a = (float *)malloc((size_t)GB * GK * sizeof(float));
  float *gv_b = (float *)malloc((size_t)GB * GK * GM * sizeof(float));
  float *gv_c = (float *)malloc((size_t)GB * GM * sizeof(float));
  float *bc_row = (float *)malloc((size_t)CN * sizeof(float));
  float *bc_col = (float *)malloc((size_t)CM * sizeof(float));
  float *w_row = (float *)malloc((size_t)WN * sizeof(float));
  float *d_bias = (float *)malloc((size_t)N * sizeof(float));

  Mat3 A = {B, M, K, M * K, K, 1, a};
  Mat3 Bm = {B, K, N, K * N, N, 1, b};
  Mat3 B1 = {1, K, N, K * N, N, 1, b1};
  Mat3 C = {B, M, N, M * N, N, 1, c};
  Mat3 D1 = {1, M, N, M * N, N, 1, d};
  Mat3 W = {WB, WM, WN, WM * WN, WN, 1, w};
  Mat3 Z = {WB, WM, WN, WM * WN, WN, 1, z};
  Mat3 CpSrc = {CB, CM, CN, CM * CN, CN, 1, cp_src};
  Mat3 CpDst = {CB, CM, CN, CM * CN, CN, 1, cp_dst};
  Mat3 CpSrcT = transposeMat3(&CpSrc);
  Mat3 CpDstT = {CB, CN, CM, CN * CM, CM, 1, cp_dst_t};
  Mat3 Sq3 = {SQB, SQS, SQS, SQS * SQS, SQS, 1, sq3_buf};
  Mat3 Sq3T = transposeMat3(&Sq3);
  Mat3 Ov = {OB, OM, ON, O_BS, O_RS, 1, ov_buf};
  Mat3 OvRef = {OB, OM, ON, O_BS, O_RS, 1, ov_ref};
  Mat3 EwB = {CB, CM, CN, CM * CN, CN, 1, ew_b};
  Mat3 EwC = {CB, CM, CN, CM * CN, CN, 1, ew_c};
  Mat3 RedMax0 = {1u, CM, CN, CM * CN, CN, 1u, red_max0};
  Mat3 GvA = {GB, 1u, GK, GK, GK, 1u, gv_a};
  Mat3 GvB = {GB, GK, GM, GK * GM, GM, 1u, gv_b};
  Mat3 GvC = {GB, 1u, GM, GM, GM, 1u, gv_c};
  Mat3 CgvA = {GB, GM, GK, GM * GK, GK, 1u, gv_b};
  Mat3 CgvB = {GB, GK, 1u, GK, 1u, 1u, gv_a};
  Mat3 CgvC = {GB, GM, 1u, GM, 1u, 1u, gv_c};
  Mat3 BcRow = {1u, 1u, CN, CN, CN, 1u, bc_row};
  Mat3 BcCol = {1u, CM, 1u, CM, 1u, 1u, bc_col};
  Mat3 WRow = {1u, 1u, WN, WN, WN, 1u, w_row};
  Mat3 DBias = {1u, 1u, N, N, N, 1u, d_bias};

  HashInitCtx ha = {0xA5A50000ULL + (uint64_t)ca->tid * 97ULL};
  HashInitCtx hcp = {0xC0910000ULL + (uint64_t)ca->tid * 131ULL};
  HashInitCtx hsq = {0x5A5A0000ULL + (uint64_t)ca->tid * 151ULL};
  HashInitCtx hov = {0x0F0F0000ULL + (uint64_t)ca->tid * 173ULL};
  HashInitCtx hew = {0x33440000ULL + (uint64_t)ca->tid * 191ULL};
  initMat3Parallel(&A, init_hash3_cb, &ha);
  initMat3Parallel(&CpSrc, init_hash3_cb, &hcp);
  initMat3Parallel(&Sq3, init_hash3_cb, &hsq);
  initMat3(&OvRef, init_hash3_cb, &hov);
  initMat3Parallel(&EwB, init_hash3_cb, &hew);
  fill_rand3(&Bm, &rng);
  fill_rand3(&B1, &rng);
  fill_rand3(&D1, &rng);
  fill_rand3(&GvA, &rng);
  fill_rand3(&GvB, &rng);
  fill_rand3(&BcRow, &rng);
  fill_rand3(&BcCol, &rng);
  fill_rand3(&WRow, &rng);
  fill_rand3(&DBias, &rng);

  const Mat3 *B_use = (ca->tid % 2 == 0) ? &B1 : &Bm;
  double *ref = (double *)malloc((size_t)B * M * N * sizeof(double));
  double *ref_bias = (double *)malloc((size_t)B * M * N * sizeof(double));
  double *ref_rg = (double *)malloc((size_t)GB * GM * sizeof(double));
  double *ref_cg = (double *)malloc((size_t)GB * GM * sizeof(double));
  double *ref_s0 = (double *)malloc((size_t)CM * CN * sizeof(double));
  double *ref_m0 = (double *)malloc((size_t)CM * CN * sizeof(double));
  float *ref_x0 = (float *)malloc((size_t)CM * CN * sizeof(float));
  double *ref_s2 = (double *)malloc((size_t)CB * CM * sizeof(double));
  double *ref_m2 = (double *)malloc((size_t)CB * CM * sizeof(double));
  uint32_t *ref_a2 = (uint32_t *)malloc((size_t)CB * CM * sizeof(uint32_t));
  ref_gemm3(ref, &A, B_use, 1.5f, &D1, -0.25f, B, M, N, K);
  ref_gemm3_bias(ref_bias, &A, B_use, 1.5f, &DBias, -0.25f, B, M, N, K);
  ref_gemm3(ref_rg, &GvA, &GvB, 1.0f, NULL, 0.0f, GB, 1u, GM, GK);
  ref_gemm3(ref_cg, &CgvA, &CgvB, 1.0f, NULL, 0.0f, GB, GM, 1u, GK);
  double ref_cp_sum = 0.0, ref_cp_mean = 0.0;
  float ref_cp_max = 0.0f;
  ref_reduce3_full(&CpSrc, &ref_cp_sum, &ref_cp_mean, &ref_cp_max);
  ref_reduce3_axis(&CpSrc, 0u, ref_s0, ref_m0, ref_x0, NULL);
  ref_reduce3_axis(&CpSrc, 2u, ref_s2, ref_m2, NULL, ref_a2);

  for (int iter = 0; iter < 12; ++iter) {
    HashInitCtx hw = {0xBEEF0000ULL + (uint64_t)ca->tid * 1009ULL +
                      (uint64_t)iter * 17ULL};
    initMat3Parallel(&W, init_hash3_cb, &hw);
    mapMat3Parallel(&Z, &W, map_sigmoid_cb, NULL);
    for (uint32_t k = 0; k < WB; k += 3)
      for (uint32_t i = 0; i < WM; i += 19)
        for (uint32_t j = 0; j < WN; j += 23) {
          float wgot = get3(&W, k, i, j);
          float wexp = init_hash3_cb(k, i, j, &hw);
          float zgot = get3(&Z, k, i, j);
          float zexp = 1.0f / (1.0f + expf(-wexp));
          if (!float_bit_eq(wgot, wexp) || !float_bit_eq(zgot, zexp))
            ++ca->errors;
        }

    // Disjoint multi-threaded copyMat3 (contiguous + transposed > 512K) and
    // batched multi-threaded in-place square transpose.
    const size_t cp_last = (size_t)CB * CM * CN - 1u;
    cp_dst[0] = -999.0f;
    cp_dst[cp_last] = -999.0f;
    copyMat3(&CpDst, &CpSrc);
    copyMat3(&CpDstT, &CpSrcT);
    copyMat3(&Sq3, &Sq3T);
    if (!float_bit_eq(cp_dst[0], cp_src[0]) ||
        !float_bit_eq(cp_dst[cp_last], cp_src[cp_last]))
      ++ca->errors;
    for (uint32_t k = 0; k < CB; k += 3)
      for (uint32_t i = 0; i < CM; i += 51)
        for (uint32_t j = 0; j < CN; j += 53) {
          if (!float_bit_eq(get3(&CpDst, k, i, j), get3(&CpSrc, k, i, j)) ||
              !float_bit_eq(get3(&CpDstT, k, j, i), get3(&CpSrc, k, i, j)))
            ++ca->errors;
        }
    const int sq_transposed = ((iter & 1) == 0);
    for (uint32_t k = 0; k < SQB; k += 3)
      for (uint32_t i = 0; i < SQS; i += 41)
        for (uint32_t j = 0; j < SQS; j += 43) {
          float exp = sq_transposed ? init_hash3_cb(k, j, i, &hsq)
                                    : init_hash3_cb(k, i, j, &hsq);
          if (!float_bit_eq(get3(&Sq3, k, i, j), exp))
            ++ca->errors;
        }

    // Overlapping 3-D shift (alternating forward / backward)
    memcpy(ov_buf, ov_ref, O_TOTAL * sizeof(float));
    uint32_t db = (iter & 1) ? 0u : 1u;
    uint32_t dr = (iter & 1) ? 0u : 2u;
    uint32_t dc = (iter & 1) ? 0u : 3u;
    uint32_t sb = (iter & 1) ? 1u : 0u;
    uint32_t sr = (iter & 1) ? 2u : 0u;
    uint32_t sc = (iter & 1) ? 3u : 0u;
    copySubMat3(&Ov, db, dr, dc, &Ov, sb, sr, sc, 4, 16, 18);
    for (uint32_t k = 0; k < OB; k += 2)
      for (uint32_t i = 0; i < OM; i += 5)
        for (uint32_t j = 0; j < ON; j += 6) {
          int in_dst = (k >= db && k < db + 4 && i >= dr && i < dr + 16 &&
                        j >= dc && j < dc + 18);
          float exp =
              in_dst ? get3(&OvRef, sb + (k - db), sr + (i - dr), sc + (j - dc))
                     : get3(&OvRef, k, i, j);
          if (!float_bit_eq(get3(&Ov, k, i, j), exp))
            ++ca->errors;
        }

    gemmMat3(&C, &A, B_use, 1.5f, &D1, -0.25f);
    for (uint32_t k = 0; k < B; k += 3)
      for (uint32_t i = 0; i < M; i += 5)
        for (uint32_t j = 0; j < N; j += 7) {
          float got = get3(&C, k, i, j);
          float exp = (float)ref[((size_t)k * M + i) * N + j];
          if (!finite_close(got, exp, 1e-3f))
            ++ca->errors;
        }

    // Concurrent P0-2: Batched Row-GEMV & Col-GEMV.
    mulMat3(&GvC, &GvA, &GvB);
    for (uint32_t b_i = 0; b_i < GB; b_i += 3u)
      for (uint32_t j = 0; j < GM; j += 7u)
        if (!finite_close(get3(&GvC, b_i, 0u, j),
                          (float)ref_rg[(size_t)b_i * GM + j], 1e-3f))
          ++ca->errors;
    mulMat3(&CgvC, &CgvA, &CgvB);
    for (uint32_t b_i = 0; b_i < GB; b_i += 3u)
      for (uint32_t i = 0; i < GM; i += 7u)
        if (!finite_close(get3(&CgvC, b_i, i, 0u),
                          (float)ref_cg[(size_t)b_i * GM + i], 1e-3f))
          ++ca->errors;

    // Concurrent P0-3: subtractMat3[InPlace] & mulElemMat3[InPlace] (>512K).
    subtractMat3(&EwC, &CpSrc, &EwB);
    subtractMat3InPlace(&EwC, &EwB);
    for (uint32_t k = 0; k < CB; k += 3u)
      for (uint32_t i = 0; i < CM; i += 51u)
        for (uint32_t j = 0; j < CN; j += 53u) {
          float exp = (get3(&CpSrc, k, i, j) - get3(&EwB, k, i, j)) -
                      get3(&EwB, k, i, j);
          if (!finite_close(get3(&EwC, k, i, j), exp, 1e-5f))
            ++ca->errors;
        }
    mulElemMat3(&EwC, &CpSrc, &EwB);
    mulElemMat3InPlace(&EwC, &EwB);
    for (uint32_t k = 0; k < CB; k += 3u)
      for (uint32_t i = 0; i < CM; i += 51u)
        for (uint32_t j = 0; j < CN; j += 53u) {
          float exp = (get3(&CpSrc, k, i, j) * get3(&EwB, k, i, j)) *
                      get3(&EwB, k, i, j);
          if (!finite_close(get3(&EwC, k, i, j), exp, 1e-4f))
            ++ca->errors;
        }

    // Concurrent P0-4: sumMat3 / maxMat3 / reduceMaxMat3 / argmaxMat3 (>512K).
    if (!float_reduce3_eq(sumMat3(&CpSrc), ref_cp_sum, 1e-5, 1e-4) ||
        !float_bit_eq(maxMat3(&CpSrc), ref_cp_max))
      ++ca->errors;
    reduceMaxMat3(&RedMax0, &CpSrc, 0u);
    argmaxMat3(red_arg2, &CpSrc, 2u);
    for (uint32_t i = 0; i < CM; i += 23u)
      for (uint32_t j = 0; j < CN; j += 29u)
        if (!float_bit_eq(red_max0[(size_t)i * CN + j],
                          ref_x0[(size_t)i * CN + j]))
          ++ca->errors;
    for (uint32_t k = 0; k < CB; k += 3u)
      for (uint32_t i = 0; i < CM; i += 19u)
        if (red_arg2[(size_t)k * CM + i] != ref_a2[(size_t)k * CM + i])
          ++ca->errors;

    // Concurrent P1: Mat3 broadcast, mapBlock2Mat3Parallel, gemmMat3 [1,1,N]
    // bias.
    addMat3(&EwC, &CpSrc, &BcRow);
    addMat3InPlace(&EwC, &BcCol);
    for (uint32_t k = 0; k < CB; k += 3u)
      for (uint32_t i = 0; i < CM; i += 51u)
        for (uint32_t j = 0; j < CN; j += 53u) {
          float exp = (get3(&CpSrc, k, i, j) + bc_row[j]) + bc_col[i];
          if (!finite_close(get3(&EwC, k, i, j), exp, 1e-5f))
            ++ca->errors;
        }
    mapBlock2Mat3Parallel(&Z, &W, &WRow, concurrent3_block2_fn, NULL);
    for (uint32_t k = 0; k < WB; k += 3u)
      for (uint32_t i = 0; i < WM; i += 19u)
        for (uint32_t j = 0; j < WN; j += 23u) {
          float exp = w_row[j] > 0.0f ? get3(&W, k, i, j) : 0.0f;
          if (!float_bit_eq(get3(&Z, k, i, j), exp))
            ++ca->errors;
        }
    gemmMat3(&C, &A, B_use, 1.5f, &DBias, -0.25f);
    for (uint32_t k = 0; k < B; k += 3u)
      for (uint32_t i = 0; i < M; i += 5u)
        for (uint32_t j = 0; j < N; j += 7u) {
          float got = get3(&C, k, i, j);
          float exp = (float)ref_bias[((size_t)k * M + i) * N + j];
          if (!finite_close(got, exp, 1e-3f))
            ++ca->errors;
        }
  }

  free(a);
  free(b);
  free(b1);
  free(c);
  free(d);
  free(w);
  free(z);
  free(cp_src);
  free(cp_dst);
  free(cp_dst_t);
  free(sq3_buf);
  free(ov_buf);
  free(ov_ref);
  free(ew_b);
  free(ew_c);
  free(red_max0);
  free(red_arg2);
  free(gv_a);
  free(gv_b);
  free(gv_c);
  free(bc_row);
  free(bc_col);
  free(w_row);
  free(d_bias);
  free(ref);
  free(ref_bias);
  free(ref_rg);
  free(ref_cg);
  free(ref_s0);
  free(ref_m0);
  free(ref_x0);
  free(ref_s2);
  free(ref_m2);
  free(ref_a2);
  TEST_THREAD_RETURN;
}

int main(void) {
  Rng rng;
  rng_seed(&rng, 2026);

  // 1. Views & axis permutations
  test_views();
  test_empty_slices();

  // 2. fillMat3, initMat3, initMat3Parallel
  test_init_fill3(&rng);

  // 3. subMat3, copyMat3, copySubMat3
  test_copy_sub3(&rng);
  test_copy_sub3_null_data_guards();

  // 4. mapMat3, mapMat3Parallel
  test_map3(&rng);

  // 4b. subMat3 composition across GEMM, elementwise, fill, init, map & permute
  test_submat3_composition(&rng);

  // 5. Zero dims & single-batch delegation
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

  // 6. Mode 1: broadcast B (B->batch == 1)
  verify_gemm3_case("bcastB_NN", 24, 17, 131, 97, 24, 1, 1, 0, 0, 0, 0, 1, 1.0f,
                    0.5f, &rng);
  verify_gemm3_case("bcastB_NT_transC", 16, 13, 29, 31, 16, 1, 16, 0, 1, 1, 0,
                    2, -1.5f, 0.75f, &rng);
  verify_gemm3_case("bcastAB", 12, 11, 15, 19, 1, 1, 12, 1, 1, 0, 1, 1, 0.75f,
                    1.25f, &rng);

  // 7. Mode 2: batch-parallel (many slices)
  verify_gemm3_case("batchPar_NN", 28, 65, 53, 47, 28, 28, 28, 0, 0, 0, 0, 0,
                    1.0f, 0.0f, &rng);
  verify_gemm3_case("batchPar_TT_bcastA_D", 20, 37, 41, 33, 1, 20, 1, 1, 1, 0,
                    1, 1, 1.5f, -0.5f, &rng);
  verify_gemm3_case("batchPar_inplace_transC", 18, 25, 29, 27, 18, 18, 18, 0, 1,
                    1, 1, 2, 0.5f, 1.5f, &rng);

  // 8. Mode 3: few batches of large matrices (intra-slice parallel)
  verify_gemm3_case("largeSlice_2", 2, 265, 277, 263, 2, 2, 1, 0, 1, 0, 0, 1,
                    1.0f, -0.5f, &rng);

  // 9. alpha == 0 & NaN protection
  verify_gemm3_case("alpha0_bcastD", 16, 21, 23, 19, 16, 16, 1, 0, 0, 0, 1, 1,
                    0.0f, 2.5f, &rng);
  verify_gemm3_case("alpha0_inplace", 16, 21, 23, 19, 16, 16, 16, 0, 0, 1, 1, 2,
                    0.0f, -1.5f, &rng);
  verify_gemm3_case("alpha0_beta0", 12, 19, 23, 17, 12, 12, 12, 0, 0, 1, 0, 0,
                    0.0f, 0.0f, &rng);

  // 10. Arbitrary axis permutation GEMM (row_stride != 1 && col_stride != 1)
  test_permuted_gemm3(&rng);

  // 11. 3D elementwise
  test_elementwise3(&rng);
  test_sub_mul_elem3(&rng);

  // 11b. P0-2 Batched Tiny GEMM & Row/Col-GEMV
  test_tiny_and_gemv3(&rng);

  // 11c. P0-4 Mat3 reductions (sum/mean/max/reduce*/argmax)
  test_reduce3(&rng);

  // 12. Large-magnitude & multi-block Mat3 GEMM precision
  test_gemm3_precision(&rng);

  // 12b. Tight pad=0 Mode 1 / Mode 2 AVX2 6x16 & K-unroll boundary GEMM
  test_gemm3_tight_boundaries(&rng);

  // 12c. mat3SameView degenerate-dimension aliasing regression
  test_gemm3_same_view_degenerate();

  // 12d. Large 3D non-temporal streaming write paths (>= 8M elements)
  test_large_nt_streaming3();

  // 12e. P2.5 large-batch packed 1D flatten + NT, small-slice non-packed/bcast,
  //      and wide-short in-place Mat3 elementwise coverage
  test_large_batch_packed_nt3();
  test_small_slice_nonpacked_bcast3();
  test_wide_short_inplace3();

  // 12f. P1: 3-D broadcast elementwise, block map, and Mat3 GEMM row-bias.
  test_ew3_broadcast(&rng);
  test_map_block3(&rng);
  test_gemm3_bias(&rng);

  // 13. Concurrent multi-caller reentrancy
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
