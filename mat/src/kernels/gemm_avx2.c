#include "kernels/gemm_kernel.h"

#if MAT2_HAVE_AVX2_STATIC || MAT2_HAVE_AVX2_RUNTIME
#include <immintrin.h>
#include <stddef.h>
#include <string.h>

#if MAT2_HAVE_AVX2_RUNTIME && (defined(__GNUC__) || defined(__clang__))
#define MAT2_AVX2_ATTR __attribute__((target("avx2,fma")))
#else
#define MAT2_AVX2_ATTR
#endif

#if MAT2_HAVE_AVX2_RUNTIME && defined(_MSC_VER) && !defined(__clang__)
#define MAT2_AVX2_EXIT() _mm256_zeroupper()
#else
#define MAT2_AVX2_EXIT() ((void)0)
#endif

// Transpose a 6x8 block (rows v0..v5, 8 k-columns each) into packed MR=6 layout
// `dst[kk * 6 + r]` (48 contiguous floats) via 12 non-overlapping 128-bit
// stores. Peak live YMM registers <= 8/16.
MAT2_AVX2_ATTR
static inline void avx2_store_a6_8cols(float *restrict dst, __m256 v0,
                                       __m256 v1, __m256 v2, __m256 v3,
                                       __m256 v4, __m256 v5) {
  __m256 t0 = _mm256_unpacklo_ps(v0, v1);
  __m256 t1 = _mm256_unpackhi_ps(v0, v1);
  __m256 t2 = _mm256_unpacklo_ps(v2, v3);
  __m256 t3 = _mm256_unpackhi_ps(v2, v3);

  __m256 q0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 q1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 q2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 q3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));

  __m256 u0 = _mm256_unpacklo_ps(v4, v5);
  __m256 u1 = _mm256_unpackhi_ps(v4, v5);

  __m256 m01 = _mm256_shuffle_ps(u0, q1, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 n01 = _mm256_shuffle_ps(q1, u0, _MM_SHUFFLE(3, 2, 3, 2));
  _mm_storeu_ps(dst + 0, _mm256_castps256_ps128(q0));
  _mm_storeu_ps(dst + 4, _mm256_castps256_ps128(m01));
  _mm_storeu_ps(dst + 8, _mm256_castps256_ps128(n01));
  _mm_storeu_ps(dst + 24, _mm256_extractf128_ps(q0, 1));
  _mm_storeu_ps(dst + 28, _mm256_extractf128_ps(m01, 1));
  _mm_storeu_ps(dst + 32, _mm256_extractf128_ps(n01, 1));

  __m256 m23 = _mm256_shuffle_ps(u1, q3, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 n23 = _mm256_shuffle_ps(q3, u1, _MM_SHUFFLE(3, 2, 3, 2));
  _mm_storeu_ps(dst + 12, _mm256_castps256_ps128(q2));
  _mm_storeu_ps(dst + 16, _mm256_castps256_ps128(m23));
  _mm_storeu_ps(dst + 20, _mm256_castps256_ps128(n23));
  _mm_storeu_ps(dst + 36, _mm256_extractf128_ps(q2, 1));
  _mm_storeu_ps(dst + 40, _mm256_extractf128_ps(m23, 1));
  _mm_storeu_ps(dst + 44, _mm256_extractf128_ps(n23, 1));
}

MAT2_AVX2_ATTR
void mat2GemmPackAAvx2_6(const float *a, uint32_t mr, uint32_t kc,
                         uint32_t a_row_stride, uint32_t a_col_stride,
                         float alpha, uint32_t MR, float *restrict dst) {
  (void)MR;
  if (kc == 0) {
    MAT2_AVX2_EXIT();
    return;
  }

  if (mr == 6 && a_col_stride == 1) {
    const float *r0 = a + (size_t)0 * a_row_stride;
    const float *r1 = a + (size_t)1 * a_row_stride;
    const float *r2 = a + (size_t)2 * a_row_stride;
    const float *r3 = a + (size_t)3 * a_row_stride;
    const float *r4 = a + (size_t)4 * a_row_stride;
    const float *r5 = a + (size_t)5 * a_row_stride;
    const uint32_t kc_vec = kc & ~7u;
    uint32_t k = 0;
    if (alpha == 1.0f) {
      for (; k < kc_vec; k += 8) {
        avx2_store_a6_8cols(dst, _mm256_loadu_ps(r0 + k),
                            _mm256_loadu_ps(r1 + k), _mm256_loadu_ps(r2 + k),
                            _mm256_loadu_ps(r3 + k), _mm256_loadu_ps(r4 + k),
                            _mm256_loadu_ps(r5 + k));
        dst += 48;
      }
      for (; k < kc; ++k) {
        dst[0] = r0[k];
        dst[1] = r1[k];
        dst[2] = r2[k];
        dst[3] = r3[k];
        dst[4] = r4[k];
        dst[5] = r5[k];
        dst += 6;
      }
    } else {
      __m256 va = _mm256_set1_ps(alpha);
      for (; k < kc_vec; k += 8) {
        avx2_store_a6_8cols(dst, _mm256_mul_ps(_mm256_loadu_ps(r0 + k), va),
                            _mm256_mul_ps(_mm256_loadu_ps(r1 + k), va),
                            _mm256_mul_ps(_mm256_loadu_ps(r2 + k), va),
                            _mm256_mul_ps(_mm256_loadu_ps(r3 + k), va),
                            _mm256_mul_ps(_mm256_loadu_ps(r4 + k), va),
                            _mm256_mul_ps(_mm256_loadu_ps(r5 + k), va));
        dst += 48;
      }
      for (; k < kc; ++k) {
        dst[0] = alpha * r0[k];
        dst[1] = alpha * r1[k];
        dst[2] = alpha * r2[k];
        dst[3] = alpha * r3[k];
        dst[4] = alpha * r4[k];
        dst[5] = alpha * r5[k];
        dst += 6;
      }
    }
    MAT2_AVX2_EXIT();
    return;
  }

  if (mr == 6 && a_row_stride == 1) {
    if (alpha == 1.0f) {
      for (uint32_t k = 0; k < kc; ++k) {
        const float *col = a + (size_t)k * a_col_stride;
        _mm_storeu_ps(dst, _mm_loadu_ps(col));
        dst[4] = col[4];
        dst[5] = col[5];
        dst += 6;
      }
    } else {
      __m128 va = _mm_set1_ps(alpha);
      for (uint32_t k = 0; k < kc; ++k) {
        const float *col = a + (size_t)k * a_col_stride;
        _mm_storeu_ps(dst, _mm_mul_ps(_mm_loadu_ps(col), va));
        dst[4] = alpha * col[4];
        dst[5] = alpha * col[5];
        dst += 6;
      }
    }
    MAT2_AVX2_EXIT();
    return;
  }

  const uint32_t m = mr < 6u ? mr : 6u;
  if (alpha == 1.0f) {
    for (uint32_t k = 0; k < kc; ++k) {
      const float *ak = a + (size_t)k * a_col_stride;
      for (uint32_t r = 0; r < m; ++r)
        dst[r] = ak[(size_t)r * a_row_stride];
      for (uint32_t r = m; r < 6u; ++r)
        dst[r] = 0.0f;
      dst += 6;
    }
  } else {
    for (uint32_t k = 0; k < kc; ++k) {
      const float *ak = a + (size_t)k * a_col_stride;
      for (uint32_t r = 0; r < m; ++r)
        dst[r] = alpha * ak[(size_t)r * a_row_stride];
      for (uint32_t r = m; r < 6u; ++r)
        dst[r] = 0.0f;
      dst += 6;
    }
  }
  MAT2_AVX2_EXIT();
}

// In-register 8x8 AVX2 float transpose from 8 strided source rows into
// stride-16 packB output: dst[kk * 16 + m] = src[m * s1 + kk].
// Keeps peak live YMM registers <= 10/16 to avoid stack spills on MSVC.
MAT2_AVX2_ATTR
static inline void avx2_transpose_8x8_to_packb16(float *restrict dst,
                                                 const float *r0,
                                                 const float *r4, size_t s1,
                                                 size_t s2, size_t s3) {
  __m256 a0 = _mm256_loadu_ps(r0);
  __m256 a1 = _mm256_loadu_ps(r0 + s1);
  __m256 t0 = _mm256_unpacklo_ps(a0, a1);
  __m256 t1 = _mm256_unpackhi_ps(a0, a1);
  __m256 a2 = _mm256_loadu_ps(r0 + s2);
  __m256 a3 = _mm256_loadu_ps(r0 + s3);
  __m256 t2 = _mm256_unpacklo_ps(a2, a3);
  __m256 t3 = _mm256_unpackhi_ps(a2, a3);
  __m256 s0_v = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s1_v = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s2_v = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s3_v = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));

  __m256 a4 = _mm256_loadu_ps(r4);
  __m256 a5 = _mm256_loadu_ps(r4 + s1);
  __m256 t4 = _mm256_unpacklo_ps(a4, a5);
  __m256 t5 = _mm256_unpackhi_ps(a4, a5);
  __m256 a6 = _mm256_loadu_ps(r4 + s2);
  __m256 a7 = _mm256_loadu_ps(r4 + s3);
  __m256 t6 = _mm256_unpacklo_ps(a6, a7);
  __m256 t7 = _mm256_unpackhi_ps(a6, a7);
  __m256 s4_v = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s5_v = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s6_v = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s7_v = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

  _mm256_storeu_ps(dst + 0 * 16, _mm256_permute2f128_ps(s0_v, s4_v, 0x20));
  _mm256_storeu_ps(dst + 4 * 16, _mm256_permute2f128_ps(s0_v, s4_v, 0x31));
  _mm256_storeu_ps(dst + 1 * 16, _mm256_permute2f128_ps(s1_v, s5_v, 0x20));
  _mm256_storeu_ps(dst + 5 * 16, _mm256_permute2f128_ps(s1_v, s5_v, 0x31));
  _mm256_storeu_ps(dst + 2 * 16, _mm256_permute2f128_ps(s2_v, s6_v, 0x20));
  _mm256_storeu_ps(dst + 6 * 16, _mm256_permute2f128_ps(s2_v, s6_v, 0x31));
  _mm256_storeu_ps(dst + 3 * 16, _mm256_permute2f128_ps(s3_v, s7_v, 0x20));
  _mm256_storeu_ps(dst + 7 * 16, _mm256_permute2f128_ps(s3_v, s7_v, 0x31));
}

MAT2_AVX2_ATTR
void mat2GemmPackBAvx2_16(const float *b, uint32_t kc, uint32_t nr,
                          uint32_t b_row_stride, uint32_t b_col_stride,
                          uint32_t NR, float *restrict dst) {
  (void)NR;
  if (kc == 0) {
    MAT2_AVX2_EXIT();
    return;
  }

  if (nr == 16 && b_col_stride == 1) {
    const size_t s1 = (size_t)b_row_stride;
    const size_t s2 = s1 * 2u;
    const size_t s3 = s1 * 3u;
    const uint32_t kc_vec = kc & ~3u;
    uint32_t k = 0;
    for (; k < kc_vec; k += 4) {
      const float *row = b + (size_t)k * s1;
      _mm256_storeu_ps(dst + 0, _mm256_loadu_ps(row + 0));
      _mm256_storeu_ps(dst + 8, _mm256_loadu_ps(row + 8));
      _mm256_storeu_ps(dst + 16, _mm256_loadu_ps(row + s1 + 0));
      _mm256_storeu_ps(dst + 24, _mm256_loadu_ps(row + s1 + 8));
      _mm256_storeu_ps(dst + 32, _mm256_loadu_ps(row + s2 + 0));
      _mm256_storeu_ps(dst + 40, _mm256_loadu_ps(row + s2 + 8));
      _mm256_storeu_ps(dst + 48, _mm256_loadu_ps(row + s3 + 0));
      _mm256_storeu_ps(dst + 56, _mm256_loadu_ps(row + s3 + 8));
      dst += 64;
    }
    for (; k < kc; ++k) {
      const float *row = b + (size_t)k * s1;
      _mm256_storeu_ps(dst + 0, _mm256_loadu_ps(row + 0));
      _mm256_storeu_ps(dst + 8, _mm256_loadu_ps(row + 8));
      dst += 16;
    }
    MAT2_AVX2_EXIT();
    return;
  }

  if (nr == 16 && b_row_stride == 1) {
    const size_t s1 = (size_t)b_col_stride;
    const size_t s2 = s1 * 2u;
    const size_t s3 = s1 * 3u;
    const size_t s4 = s1 * 4u;
    const uint32_t kc_vec = kc & ~7u;
    uint32_t k = 0;
    for (; k < kc_vec; k += 8) {
      const float *r0 = b + k;
      const float *r4 = r0 + s4;
      const float *r8 = r4 + s4;
      const float *r12 = r8 + s4;
      avx2_transpose_8x8_to_packb16(dst + 0, r0, r4, s1, s2, s3);
      avx2_transpose_8x8_to_packb16(dst + 8, r8, r12, s1, s2, s3);
      dst += 128;
    }
    for (; k < kc; ++k) {
      const float *r0 = b + k;
      const float *r4 = r0 + s4;
      const float *r8 = r4 + s4;
      const float *r12 = r8 + s4;
      dst[0] = r0[0];
      dst[1] = r0[s1];
      dst[2] = r0[s2];
      dst[3] = r0[s3];
      dst[4] = r4[0];
      dst[5] = r4[s1];
      dst[6] = r4[s2];
      dst[7] = r4[s3];
      dst[8] = r8[0];
      dst[9] = r8[s1];
      dst[10] = r8[s2];
      dst[11] = r8[s3];
      dst[12] = r12[0];
      dst[13] = r12[s1];
      dst[14] = r12[s2];
      dst[15] = r12[s3];
      dst += 16;
    }
    MAT2_AVX2_EXIT();
    return;
  }

  if (nr < 16 && b_col_stride == 1) {
    if (nr >= 8) {
      for (uint32_t k = 0; k < kc; ++k) {
        const float *row = b + (size_t)k * b_row_stride;
        _mm256_storeu_ps(dst, _mm256_loadu_ps(row));
        for (uint32_t j = 8; j < nr; ++j)
          dst[j] = row[j];
        for (uint32_t j = nr; j < 16u; ++j)
          dst[j] = 0.0f;
        dst += 16;
      }
    } else {
      for (uint32_t k = 0; k < kc; ++k) {
        const float *row = b + (size_t)k * b_row_stride;
        for (uint32_t j = 0; j < nr; ++j)
          dst[j] = row[j];
        for (uint32_t j = nr; j < 16u; ++j)
          dst[j] = 0.0f;
        dst += 16;
      }
    }
    MAT2_AVX2_EXIT();
    return;
  }

  const uint32_t n = nr < 16u ? nr : 16u;
  for (uint32_t k = 0; k < kc; ++k) {
    const float *row = b + (size_t)k * b_row_stride;
    for (uint32_t j = 0; j < n; ++j)
      dst[j] = row[(size_t)j * b_col_stride];
    for (uint32_t j = n; j < 16u; ++j)
      dst[j] = 0.0f;
    dst += 16;
  }
  MAT2_AVX2_EXIT();
}

// 12 __m256 accumulators + 2 B vectors + 1 broadcast A = 15/16 YMM registers.
#define AVX2_6X16_K_STEP(ap, bp)                                               \
  do {                                                                         \
    __m256 b0 = _mm256_loadu_ps((bp) + 0);                                     \
    __m256 b1 = _mm256_loadu_ps((bp) + 8);                                     \
    __m256 a;                                                                  \
    a = _mm256_broadcast_ss((ap) + 0);                                         \
    c00 = _mm256_fmadd_ps(a, b0, c00);                                         \
    c01 = _mm256_fmadd_ps(a, b1, c01);                                         \
    a = _mm256_broadcast_ss((ap) + 1);                                         \
    c10 = _mm256_fmadd_ps(a, b0, c10);                                         \
    c11 = _mm256_fmadd_ps(a, b1, c11);                                         \
    a = _mm256_broadcast_ss((ap) + 2);                                         \
    c20 = _mm256_fmadd_ps(a, b0, c20);                                         \
    c21 = _mm256_fmadd_ps(a, b1, c21);                                         \
    a = _mm256_broadcast_ss((ap) + 3);                                         \
    c30 = _mm256_fmadd_ps(a, b0, c30);                                         \
    c31 = _mm256_fmadd_ps(a, b1, c31);                                         \
    a = _mm256_broadcast_ss((ap) + 4);                                         \
    c40 = _mm256_fmadd_ps(a, b0, c40);                                         \
    c41 = _mm256_fmadd_ps(a, b1, c41);                                         \
    a = _mm256_broadcast_ss((ap) + 5);                                         \
    c50 = _mm256_fmadd_ps(a, b0, c50);                                         \
    c51 = _mm256_fmadd_ps(a, b1, c51);                                         \
  } while (0)

#define AVX2_STORE_ROW_OVERWRITE(row_ptr, v0, v1)                              \
  do {                                                                         \
    _mm256_storeu_ps((row_ptr) + 0, (v0));                                     \
    _mm256_storeu_ps((row_ptr) + 8, (v1));                                     \
  } while (0)

#define AVX2_STORE_ROW_ACCUM(row_ptr, v0, v1)                                  \
  do {                                                                         \
    _mm256_storeu_ps((row_ptr) + 0,                                            \
                     _mm256_add_ps(_mm256_loadu_ps((row_ptr) + 0), (v0)));     \
    _mm256_storeu_ps((row_ptr) + 8,                                            \
                     _mm256_add_ps(_mm256_loadu_ps((row_ptr) + 8), (v1)));     \
  } while (0)

#define AVX2_STORE_ROW_FUSED_D(c_ptr, d_ptr, v0, v1, vbeta)                    \
  do {                                                                         \
    _mm256_storeu_ps(                                                          \
        (c_ptr) + 0,                                                           \
        _mm256_fmadd_ps(_mm256_loadu_ps((d_ptr) + 0), (vbeta), (v0)));         \
    _mm256_storeu_ps(                                                          \
        (c_ptr) + 8,                                                           \
        _mm256_fmadd_ps(_mm256_loadu_ps((d_ptr) + 8), (vbeta), (v1)));         \
  } while (0)

// Note: c and d intentionally omit `restrict` because the GEMM contract allows
// D == C (in-place accumulate).
MAT2_AVX2_ATTR
static void gemmUkernelAvx2_6x16Full(uint32_t kc, const float *restrict pa,
                                     const float *restrict pb, float *c,
                                     uint32_t c_row_stride, const float *d,
                                     uint32_t d_row_stride, float beta,
                                     int has_d, int accumulate) {
#if !defined(_MSC_VER) || defined(__clang__)
  if (accumulate) {
    _mm_prefetch((const char *)(c + (size_t)0 * c_row_stride), _MM_HINT_T0);
    _mm_prefetch((const char *)(c + (size_t)1 * c_row_stride), _MM_HINT_T0);
    _mm_prefetch((const char *)(c + (size_t)2 * c_row_stride), _MM_HINT_T0);
    _mm_prefetch((const char *)(c + (size_t)3 * c_row_stride), _MM_HINT_T0);
    _mm_prefetch((const char *)(c + (size_t)4 * c_row_stride), _MM_HINT_T0);
    _mm_prefetch((const char *)(c + (size_t)5 * c_row_stride), _MM_HINT_T0);
  } else if (has_d) {
    _mm_prefetch((const char *)(d + (size_t)0 * d_row_stride), _MM_HINT_T0);
    _mm_prefetch((const char *)(d + (size_t)1 * d_row_stride), _MM_HINT_T0);
    _mm_prefetch((const char *)(d + (size_t)2 * d_row_stride), _MM_HINT_T0);
    _mm_prefetch((const char *)(d + (size_t)3 * d_row_stride), _MM_HINT_T0);
    _mm_prefetch((const char *)(d + (size_t)4 * d_row_stride), _MM_HINT_T0);
    _mm_prefetch((const char *)(d + (size_t)5 * d_row_stride), _MM_HINT_T0);
  }
#endif

  __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
  __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
  __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
  __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
  __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
  __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();

#if defined(_MSC_VER) && !defined(__clang__)
  // MSVC's scheduler aggressively hoists B loads across manually unrolled
  // k-steps (live B vectors exceed available YMMs and spill 8/12 accumulators
  // to the stack: 40 spills per 4-step iter on MSVC 19.x). A single-step loop
  // keeps live registers strictly at 15/16 YMM (0 spills, 24 insns/iter,
  // +38-42% on Windows x64).
  for (uint32_t k = 0; k < kc; ++k) {
    AVX2_6X16_K_STEP(pa, pb);
    pa += 6;
    pb += 16;
  }
#else
  uint32_t k = 0;
  for (; k + 4 <= kc; k += 4) {
    _mm_prefetch((const char *)(pb + 128), _MM_HINT_T0);
    _mm_prefetch((const char *)(pa + 48), _MM_HINT_T0);
    AVX2_6X16_K_STEP(pa + 0, pb + 0);
    AVX2_6X16_K_STEP(pa + 6, pb + 16);
    AVX2_6X16_K_STEP(pa + 12, pb + 32);
    AVX2_6X16_K_STEP(pa + 18, pb + 48);
    pa += 24;
    pb += 64;
  }
  for (; k < kc; ++k) {
    AVX2_6X16_K_STEP(pa, pb);
    pa += 6;
    pb += 16;
  }
#endif

  if (accumulate) {
    AVX2_STORE_ROW_ACCUM(c + (size_t)0 * c_row_stride, c00, c01);
    AVX2_STORE_ROW_ACCUM(c + (size_t)1 * c_row_stride, c10, c11);
    AVX2_STORE_ROW_ACCUM(c + (size_t)2 * c_row_stride, c20, c21);
    AVX2_STORE_ROW_ACCUM(c + (size_t)3 * c_row_stride, c30, c31);
    AVX2_STORE_ROW_ACCUM(c + (size_t)4 * c_row_stride, c40, c41);
    AVX2_STORE_ROW_ACCUM(c + (size_t)5 * c_row_stride, c50, c51);
  } else if (has_d) {
    __m256 vbeta = _mm256_set1_ps(beta);
    AVX2_STORE_ROW_FUSED_D(c + (size_t)0 * c_row_stride,
                           d + (size_t)0 * d_row_stride, c00, c01, vbeta);
    AVX2_STORE_ROW_FUSED_D(c + (size_t)1 * c_row_stride,
                           d + (size_t)1 * d_row_stride, c10, c11, vbeta);
    AVX2_STORE_ROW_FUSED_D(c + (size_t)2 * c_row_stride,
                           d + (size_t)2 * d_row_stride, c20, c21, vbeta);
    AVX2_STORE_ROW_FUSED_D(c + (size_t)3 * c_row_stride,
                           d + (size_t)3 * d_row_stride, c30, c31, vbeta);
    AVX2_STORE_ROW_FUSED_D(c + (size_t)4 * c_row_stride,
                           d + (size_t)4 * d_row_stride, c40, c41, vbeta);
    AVX2_STORE_ROW_FUSED_D(c + (size_t)5 * c_row_stride,
                           d + (size_t)5 * d_row_stride, c50, c51, vbeta);
  } else {
    AVX2_STORE_ROW_OVERWRITE(c + (size_t)0 * c_row_stride, c00, c01);
    AVX2_STORE_ROW_OVERWRITE(c + (size_t)1 * c_row_stride, c10, c11);
    AVX2_STORE_ROW_OVERWRITE(c + (size_t)2 * c_row_stride, c20, c21);
    AVX2_STORE_ROW_OVERWRITE(c + (size_t)3 * c_row_stride, c30, c31);
    AVX2_STORE_ROW_OVERWRITE(c + (size_t)4 * c_row_stride, c40, c41);
    AVX2_STORE_ROW_OVERWRITE(c + (size_t)5 * c_row_stride, c50, c51);
  }
}

static MAT2_NOINLINE MAT2_AVX2_ATTR void gemmUkernelAvx2_6x16Edge(
    uint32_t kc, const float *restrict pa, const float *restrict pb, float *c,
    uint32_t c_row_stride, uint32_t c_col_stride, const float *d,
    uint32_t d_row_stride, uint32_t d_col_stride, uint32_t mr, uint32_t nr,
    float beta, int has_d, int accumulate) {
  MAT2_ALIGN(32) float tmp[6 * 16];
  gemmUkernelAvx2_6x16Full(kc, pa, pb, tmp, 16, NULL, 0, 0.0f, 0, 0);
  MAT2_AVX2_EXIT();
  mat2GemmStoreTileGeneric(tmp, 16, c, c_row_stride, c_col_stride, d,
                           d_row_stride, d_col_stride, mr, nr, beta, has_d,
                           accumulate);
}

MAT2_AVX2_ATTR
void mat2GemmUkernelAvx2_6x16(uint32_t kc, const float *restrict pa,
                              const float *restrict pb, float *c,
                              uint32_t c_row_stride, uint32_t c_col_stride,
                              const float *d, uint32_t d_row_stride,
                              uint32_t d_col_stride, uint32_t mr, uint32_t nr,
                              float beta, int has_d, int accumulate) {
  if (mr == 6 && nr == 16 && c_col_stride == 1 &&
      (accumulate || !has_d || d_col_stride == 1)) {
    gemmUkernelAvx2_6x16Full(kc, pa, pb, c, c_row_stride, d, d_row_stride, beta,
                             has_d, accumulate);
    MAT2_AVX2_EXIT();
    return;
  }
  gemmUkernelAvx2_6x16Edge(kc, pa, pb, c, c_row_stride, c_col_stride, d,
                           d_row_stride, d_col_stride, mr, nr, beta, has_d,
                           accumulate);
}

// ============================== Row-GEMV (AVX2) =============================

MAT2_AVX2_ATTR
static inline float avx2_hsum_ps(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(s);
  s = _mm_add_ps(s, shuf);
  shuf = _mm_movehl_ps(shuf, s);
  s = _mm_add_ss(s, shuf);
  return _mm_cvtss_f32(s);
}

MAT2_AVX2_ATTR
void mat2GemmRowGemvRowMajorAvx2(const float *a, uint32_t a_col_stride,
                                 const float *b, uint32_t b_row_stride,
                                 float *c, uint32_t c_col_stride,
                                 const float *d, uint32_t d_col_stride,
                                 uint32_t n, uint32_t k, float alpha,
                                 float beta, int has_d) {
  if (n == 0 || k == 0) {
    MAT2_AVX2_EXIT();
    return;
  }

  MAT2_ALIGN(64) float acc[MATMUL_GEMV_ROWMAJOR_STRIP];
  const size_t b_rs = (size_t)b_row_stride;

  for (uint32_t j0 = 0; j0 < n; j0 += MATMUL_GEMV_ROWMAJOR_STRIP) {
    uint32_t len = (n - j0 < MATMUL_GEMV_ROWMAJOR_STRIP)
                       ? (n - j0)
                       : MATMUL_GEMV_ROWMAJOR_STRIP;
    const __m256 vzero = _mm256_setzero_ps();
    uint32_t jz = 0;
    for (; jz + 32u <= len; jz += 32u) {
      _mm256_storeu_ps(acc + jz + 0u, vzero);
      _mm256_storeu_ps(acc + jz + 8u, vzero);
      _mm256_storeu_ps(acc + jz + 16u, vzero);
      _mm256_storeu_ps(acc + jz + 24u, vzero);
    }
    for (; jz + 8u <= len; jz += 8u)
      _mm256_storeu_ps(acc + jz, vzero);
    for (; jz < len; ++jz)
      acc[jz] = 0.0f;

    const float *b_strip = b + j0;
    uint32_t kk = 0;
    for (; kk + 4u <= k; kk += 4u) {
      const float a0 = alpha * a[(size_t)(kk + 0u) * a_col_stride];
      const float a1 = alpha * a[(size_t)(kk + 1u) * a_col_stride];
      const float a2 = alpha * a[(size_t)(kk + 2u) * a_col_stride];
      const float a3 = alpha * a[(size_t)(kk + 3u) * a_col_stride];
      const __m256 va0 = _mm256_set1_ps(a0);
      const __m256 va1 = _mm256_set1_ps(a1);
      const __m256 va2 = _mm256_set1_ps(a2);
      const __m256 va3 = _mm256_set1_ps(a3);
      const float *r0 = b_strip + (size_t)kk * b_rs;
      const float *r1 = r0 + b_rs;
      const float *r2 = r1 + b_rs;
      const float *r3 = r2 + b_rs;

      uint32_t j = 0;
      for (; j + 32u <= len; j += 32u) {
        __m256 s0 = _mm256_loadu_ps(acc + j + 0u);
        __m256 s1 = _mm256_loadu_ps(acc + j + 8u);
        __m256 s2 = _mm256_loadu_ps(acc + j + 16u);
        __m256 s3 = _mm256_loadu_ps(acc + j + 24u);

        s0 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(r0 + j + 0u), s0);
        s1 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(r0 + j + 8u), s1);
        s2 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(r0 + j + 16u), s2);
        s3 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(r0 + j + 24u), s3);

        s0 = _mm256_fmadd_ps(va1, _mm256_loadu_ps(r1 + j + 0u), s0);
        s1 = _mm256_fmadd_ps(va1, _mm256_loadu_ps(r1 + j + 8u), s1);
        s2 = _mm256_fmadd_ps(va1, _mm256_loadu_ps(r1 + j + 16u), s2);
        s3 = _mm256_fmadd_ps(va1, _mm256_loadu_ps(r1 + j + 24u), s3);

        s0 = _mm256_fmadd_ps(va2, _mm256_loadu_ps(r2 + j + 0u), s0);
        s1 = _mm256_fmadd_ps(va2, _mm256_loadu_ps(r2 + j + 8u), s1);
        s2 = _mm256_fmadd_ps(va2, _mm256_loadu_ps(r2 + j + 16u), s2);
        s3 = _mm256_fmadd_ps(va2, _mm256_loadu_ps(r2 + j + 24u), s3);

        s0 = _mm256_fmadd_ps(va3, _mm256_loadu_ps(r3 + j + 0u), s0);
        s1 = _mm256_fmadd_ps(va3, _mm256_loadu_ps(r3 + j + 8u), s1);
        s2 = _mm256_fmadd_ps(va3, _mm256_loadu_ps(r3 + j + 16u), s2);
        s3 = _mm256_fmadd_ps(va3, _mm256_loadu_ps(r3 + j + 24u), s3);

        _mm256_storeu_ps(acc + j + 0u, s0);
        _mm256_storeu_ps(acc + j + 8u, s1);
        _mm256_storeu_ps(acc + j + 16u, s2);
        _mm256_storeu_ps(acc + j + 24u, s3);
      }
      for (; j + 8u <= len; j += 8u) {
        __m256 s0 = _mm256_loadu_ps(acc + j);
        s0 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(r0 + j), s0);
        s0 = _mm256_fmadd_ps(va1, _mm256_loadu_ps(r1 + j), s0);
        s0 = _mm256_fmadd_ps(va2, _mm256_loadu_ps(r2 + j), s0);
        s0 = _mm256_fmadd_ps(va3, _mm256_loadu_ps(r3 + j), s0);
        _mm256_storeu_ps(acc + j, s0);
      }
      for (; j < len; ++j)
        acc[j] += a0 * r0[j] + a1 * r1[j] + a2 * r2[j] + a3 * r3[j];
    }
    for (; kk < k; ++kk) {
      const float ak = alpha * a[(size_t)kk * a_col_stride];
      const __m256 vak = _mm256_set1_ps(ak);
      const float *rk = b_strip + (size_t)kk * b_rs;

      uint32_t j = 0;
      for (; j + 32u <= len; j += 32u) {
        _mm256_storeu_ps(acc + j + 0u,
                         _mm256_fmadd_ps(vak, _mm256_loadu_ps(rk + j + 0u),
                                         _mm256_loadu_ps(acc + j + 0u)));
        _mm256_storeu_ps(acc + j + 8u,
                         _mm256_fmadd_ps(vak, _mm256_loadu_ps(rk + j + 8u),
                                         _mm256_loadu_ps(acc + j + 8u)));
        _mm256_storeu_ps(acc + j + 16u,
                         _mm256_fmadd_ps(vak, _mm256_loadu_ps(rk + j + 16u),
                                         _mm256_loadu_ps(acc + j + 16u)));
        _mm256_storeu_ps(acc + j + 24u,
                         _mm256_fmadd_ps(vak, _mm256_loadu_ps(rk + j + 24u),
                                         _mm256_loadu_ps(acc + j + 24u)));
      }
      for (; j + 8u <= len; j += 8u)
        _mm256_storeu_ps(acc + j, _mm256_fmadd_ps(vak, _mm256_loadu_ps(rk + j),
                                                  _mm256_loadu_ps(acc + j)));
      for (; j < len; ++j)
        acc[j] += ak * rk[j];
    }

    float *c_dst = c + (size_t)j0 * c_col_stride;
    if (c_col_stride == 1u && !has_d) {
      uint32_t j = 0;
      for (; j + 32u <= len; j += 32u) {
        _mm256_storeu_ps(c_dst + j + 0u, _mm256_loadu_ps(acc + j + 0u));
        _mm256_storeu_ps(c_dst + j + 8u, _mm256_loadu_ps(acc + j + 8u));
        _mm256_storeu_ps(c_dst + j + 16u, _mm256_loadu_ps(acc + j + 16u));
        _mm256_storeu_ps(c_dst + j + 24u, _mm256_loadu_ps(acc + j + 24u));
      }
      for (; j + 8u <= len; j += 8u)
        _mm256_storeu_ps(c_dst + j, _mm256_loadu_ps(acc + j));
      for (; j < len; ++j)
        c_dst[j] = acc[j];
    } else if (c_col_stride == 1u && has_d && d_col_stride == 1u) {
      const float *d_src = d + j0;
      const __m256 vbeta = _mm256_set1_ps(beta);
      uint32_t j = 0;
      for (; j + 32u <= len; j += 32u) {
        _mm256_storeu_ps(c_dst + j + 0u,
                         _mm256_fmadd_ps(_mm256_loadu_ps(d_src + j + 0u), vbeta,
                                         _mm256_loadu_ps(acc + j + 0u)));
        _mm256_storeu_ps(c_dst + j + 8u,
                         _mm256_fmadd_ps(_mm256_loadu_ps(d_src + j + 8u), vbeta,
                                         _mm256_loadu_ps(acc + j + 8u)));
        _mm256_storeu_ps(c_dst + j + 16u,
                         _mm256_fmadd_ps(_mm256_loadu_ps(d_src + j + 16u),
                                         vbeta,
                                         _mm256_loadu_ps(acc + j + 16u)));
        _mm256_storeu_ps(c_dst + j + 24u,
                         _mm256_fmadd_ps(_mm256_loadu_ps(d_src + j + 24u),
                                         vbeta,
                                         _mm256_loadu_ps(acc + j + 24u)));
      }
      for (; j + 8u <= len; j += 8u)
        _mm256_storeu_ps(c_dst + j,
                         _mm256_fmadd_ps(_mm256_loadu_ps(d_src + j), vbeta,
                                         _mm256_loadu_ps(acc + j)));
      for (; j < len; ++j)
        c_dst[j] = acc[j] + beta * d_src[j];
    } else if (has_d) {
      const float *d_src = d + (size_t)j0 * d_col_stride;
      for (uint32_t j = 0; j < len; ++j)
        c_dst[(size_t)j * c_col_stride] =
            acc[j] + beta * d_src[(size_t)j * d_col_stride];
    } else {
      for (uint32_t j = 0; j < len; ++j)
        c_dst[(size_t)j * c_col_stride] = acc[j];
    }
  }
  MAT2_AVX2_EXIT();
}

MAT2_AVX2_ATTR
void mat2GemmRowGemvColMajorAvx2(const float *ax, const float *b,
                                 uint32_t b_col_stride, float *c,
                                 uint32_t c_col_stride, const float *d,
                                 uint32_t d_col_stride, uint32_t n, uint32_t kc,
                                 float beta, int has_d, int accumulate) {
  if (n == 0 || kc == 0) {
    MAT2_AVX2_EXIT();
    return;
  }

  const size_t b_cs = (size_t)b_col_stride;
  uint32_t j = 0;

  for (; j + 4u <= n; j += 4u) {
    const float *b0 = b + (size_t)(j + 0u) * b_cs;
    const float *b1 = b + (size_t)(j + 1u) * b_cs;
    const float *b2 = b + (size_t)(j + 2u) * b_cs;
    const float *b3 = b + (size_t)(j + 3u) * b_cs;

    __m256 s0a = _mm256_setzero_ps(), s0b = _mm256_setzero_ps();
    __m256 s1a = _mm256_setzero_ps(), s1b = _mm256_setzero_ps();
    __m256 s2a = _mm256_setzero_ps(), s2b = _mm256_setzero_ps();
    __m256 s3a = _mm256_setzero_ps(), s3b = _mm256_setzero_ps();

    uint32_t kk = 0;
    for (; kk + 16u <= kc; kk += 16u) {
      __m256 x0 = _mm256_loadu_ps(ax + kk);
      s0a = _mm256_fmadd_ps(x0, _mm256_loadu_ps(b0 + kk), s0a);
      s1a = _mm256_fmadd_ps(x0, _mm256_loadu_ps(b1 + kk), s1a);
      s2a = _mm256_fmadd_ps(x0, _mm256_loadu_ps(b2 + kk), s2a);
      s3a = _mm256_fmadd_ps(x0, _mm256_loadu_ps(b3 + kk), s3a);
      __m256 x1 = _mm256_loadu_ps(ax + kk + 8u);
      s0b = _mm256_fmadd_ps(x1, _mm256_loadu_ps(b0 + kk + 8u), s0b);
      s1b = _mm256_fmadd_ps(x1, _mm256_loadu_ps(b1 + kk + 8u), s1b);
      s2b = _mm256_fmadd_ps(x1, _mm256_loadu_ps(b2 + kk + 8u), s2b);
      s3b = _mm256_fmadd_ps(x1, _mm256_loadu_ps(b3 + kk + 8u), s3b);
    }
    for (; kk + 8u <= kc; kk += 8u) {
      __m256 x0 = _mm256_loadu_ps(ax + kk);
      s0a = _mm256_fmadd_ps(x0, _mm256_loadu_ps(b0 + kk), s0a);
      s1a = _mm256_fmadd_ps(x0, _mm256_loadu_ps(b1 + kk), s1a);
      s2a = _mm256_fmadd_ps(x0, _mm256_loadu_ps(b2 + kk), s2a);
      s3a = _mm256_fmadd_ps(x0, _mm256_loadu_ps(b3 + kk), s3a);
    }

    float sum0 = avx2_hsum_ps(_mm256_add_ps(s0a, s0b));
    float sum1 = avx2_hsum_ps(_mm256_add_ps(s1a, s1b));
    float sum2 = avx2_hsum_ps(_mm256_add_ps(s2a, s2b));
    float sum3 = avx2_hsum_ps(_mm256_add_ps(s3a, s3b));
    for (; kk < kc; ++kk) {
      const float x = ax[kk];
      sum0 += x * b0[kk];
      sum1 += x * b1[kk];
      sum2 += x * b2[kk];
      sum3 += x * b3[kk];
    }

    if (accumulate) {
      if (c_col_stride == 1u) {
        c[j + 0u] += sum0;
        c[j + 1u] += sum1;
        c[j + 2u] += sum2;
        c[j + 3u] += sum3;
      } else {
        c[(size_t)(j + 0u) * c_col_stride] += sum0;
        c[(size_t)(j + 1u) * c_col_stride] += sum1;
        c[(size_t)(j + 2u) * c_col_stride] += sum2;
        c[(size_t)(j + 3u) * c_col_stride] += sum3;
      }
    } else if (has_d) {
      if (c_col_stride == 1u && d_col_stride == 1u) {
        c[j + 0u] = sum0 + beta * d[j + 0u];
        c[j + 1u] = sum1 + beta * d[j + 1u];
        c[j + 2u] = sum2 + beta * d[j + 2u];
        c[j + 3u] = sum3 + beta * d[j + 3u];
      } else {
        c[(size_t)(j + 0u) * c_col_stride] =
            sum0 + beta * d[(size_t)(j + 0u) * d_col_stride];
        c[(size_t)(j + 1u) * c_col_stride] =
            sum1 + beta * d[(size_t)(j + 1u) * d_col_stride];
        c[(size_t)(j + 2u) * c_col_stride] =
            sum2 + beta * d[(size_t)(j + 2u) * d_col_stride];
        c[(size_t)(j + 3u) * c_col_stride] =
            sum3 + beta * d[(size_t)(j + 3u) * d_col_stride];
      }
    } else {
      if (c_col_stride == 1u) {
        c[j + 0u] = sum0;
        c[j + 1u] = sum1;
        c[j + 2u] = sum2;
        c[j + 3u] = sum3;
      } else {
        c[(size_t)(j + 0u) * c_col_stride] = sum0;
        c[(size_t)(j + 1u) * c_col_stride] = sum1;
        c[(size_t)(j + 2u) * c_col_stride] = sum2;
        c[(size_t)(j + 3u) * c_col_stride] = sum3;
      }
    }
  }

  for (; j < n; ++j) {
    const float *bj = b + (size_t)j * b_cs;
    __m256 sa = _mm256_setzero_ps(), sb = _mm256_setzero_ps();
    uint32_t kk = 0;
    for (; kk + 16u <= kc; kk += 16u) {
      sa = _mm256_fmadd_ps(_mm256_loadu_ps(ax + kk), _mm256_loadu_ps(bj + kk),
                           sa);
      sb = _mm256_fmadd_ps(_mm256_loadu_ps(ax + kk + 8u),
                           _mm256_loadu_ps(bj + kk + 8u), sb);
    }
    for (; kk + 8u <= kc; kk += 8u)
      sa = _mm256_fmadd_ps(_mm256_loadu_ps(ax + kk), _mm256_loadu_ps(bj + kk),
                           sa);
    float sum = avx2_hsum_ps(_mm256_add_ps(sa, sb));
    for (; kk < kc; ++kk)
      sum += ax[kk] * bj[kk];

    if (accumulate)
      c[(size_t)j * c_col_stride] += sum;
    else if (has_d)
      c[(size_t)j * c_col_stride] = sum + beta * d[(size_t)j * d_col_stride];
    else
      c[(size_t)j * c_col_stride] = sum;
  }
  MAT2_AVX2_EXIT();
}

// ============================== Tiny GEMM (AVX2) ============================

MAT2_AVX2_ATTR
static inline void avx2_tiny_store_vec8(__m256 v, float *c_dst, uint32_t c_cs,
                                        const float *d_src, uint32_t d_cs,
                                        float beta, int has_d) {
  if (c_cs == 1u && (!has_d || d_cs == 1u)) {
    if (has_d)
      _mm256_storeu_ps(c_dst, _mm256_fmadd_ps(_mm256_loadu_ps(d_src),
                                              _mm256_set1_ps(beta), v));
    else
      _mm256_storeu_ps(c_dst, v);
    return;
  }
  MAT2_ALIGN(32) float tmp[8];
  _mm256_storeu_ps(tmp, v);
  if (has_d) {
    for (uint32_t u = 0; u < 8u; ++u)
      c_dst[(size_t)u * c_cs] = tmp[u] + beta * d_src[(size_t)u * d_cs];
  } else {
    for (uint32_t u = 0; u < 8u; ++u)
      c_dst[(size_t)u * c_cs] = tmp[u];
  }
}

MAT2_AVX2_ATTR
static inline void avx2_tiny_store_vec4(__m128 v, float *c_dst, uint32_t c_cs,
                                        const float *d_src, uint32_t d_cs,
                                        float beta, int has_d) {
  if (c_cs == 1u && (!has_d || d_cs == 1u)) {
    if (has_d)
      _mm_storeu_ps(c_dst,
                    _mm_fmadd_ps(_mm_loadu_ps(d_src), _mm_set1_ps(beta), v));
    else
      _mm_storeu_ps(c_dst, v);
    return;
  }
  MAT2_ALIGN(16) float tmp[4];
  _mm_storeu_ps(tmp, v);
  if (has_d) {
    for (uint32_t u = 0; u < 4u; ++u)
      c_dst[(size_t)u * c_cs] = tmp[u] + beta * d_src[(size_t)u * d_cs];
  } else {
    for (uint32_t u = 0; u < 4u; ++u)
      c_dst[(size_t)u * c_cs] = tmp[u];
  }
}

MAT2_AVX2_ATTR
void mat2GemmTinyAvx2(const float *a, uint32_t a_row_stride,
                      uint32_t a_col_stride, const float *b,
                      uint32_t b_row_stride, uint32_t b_col_stride, float *c,
                      uint32_t c_row_stride, uint32_t c_col_stride,
                      const float *d, uint32_t d_row_stride,
                      uint32_t d_col_stride, uint32_t m, uint32_t n, uint32_t k,
                      float alpha, float beta, int has_d) {
  // T1: contiguous row-major A & B (a_col_stride unused when k == 1).
  if ((k == 1u || a_col_stride == 1u) && b_col_stride == 1u) {
    uint32_t i = 0;
    for (; i + 4u <= m; i += 4u) {
      const float *r0 = a + (size_t)(i + 0u) * a_row_stride;
      const float *r1 = a + (size_t)(i + 1u) * a_row_stride;
      const float *r2 = a + (size_t)(i + 2u) * a_row_stride;
      const float *r3 = a + (size_t)(i + 3u) * a_row_stride;
      float *c0_row = c + (size_t)(i + 0u) * c_row_stride;
      float *c1_row = c + (size_t)(i + 1u) * c_row_stride;
      float *c2_row = c + (size_t)(i + 2u) * c_row_stride;
      float *c3_row = c + (size_t)(i + 3u) * c_row_stride;
      const float *d0_row =
          has_d ? (d + (size_t)(i + 0u) * d_row_stride) : NULL;
      const float *d1_row =
          has_d ? (d + (size_t)(i + 1u) * d_row_stride) : NULL;
      const float *d2_row =
          has_d ? (d + (size_t)(i + 2u) * d_row_stride) : NULL;
      const float *d3_row =
          has_d ? (d + (size_t)(i + 3u) * d_row_stride) : NULL;

      uint32_t j = 0;
      for (; j + 16u <= n; j += 16u) {
        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
        __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
        __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
        for (uint32_t kk = 0; kk < k; ++kk) {
          const float *bk = b + (size_t)kk * b_row_stride + j;
          __m256 b0 = _mm256_loadu_ps(bk + 0u);
          __m256 b1 = _mm256_loadu_ps(bk + 8u);
          __m256 va;
          va = _mm256_set1_ps(alpha * r0[kk]);
          c00 = _mm256_fmadd_ps(va, b0, c00);
          c01 = _mm256_fmadd_ps(va, b1, c01);
          va = _mm256_set1_ps(alpha * r1[kk]);
          c10 = _mm256_fmadd_ps(va, b0, c10);
          c11 = _mm256_fmadd_ps(va, b1, c11);
          va = _mm256_set1_ps(alpha * r2[kk]);
          c20 = _mm256_fmadd_ps(va, b0, c20);
          c21 = _mm256_fmadd_ps(va, b1, c21);
          va = _mm256_set1_ps(alpha * r3[kk]);
          c30 = _mm256_fmadd_ps(va, b0, c30);
          c31 = _mm256_fmadd_ps(va, b1, c31);
        }
        const size_t c_off0 = (size_t)j * c_col_stride;
        const size_t c_off8 = (size_t)(j + 8u) * c_col_stride;
        const size_t d_off0 = (size_t)j * d_col_stride;
        const size_t d_off8 = (size_t)(j + 8u) * d_col_stride;
        avx2_tiny_store_vec8(c00, c0_row + c_off0, c_col_stride,
                             has_d ? d0_row + d_off0 : NULL, d_col_stride, beta,
                             has_d);
        avx2_tiny_store_vec8(c01, c0_row + c_off8, c_col_stride,
                             has_d ? d0_row + d_off8 : NULL, d_col_stride, beta,
                             has_d);
        avx2_tiny_store_vec8(c10, c1_row + c_off0, c_col_stride,
                             has_d ? d1_row + d_off0 : NULL, d_col_stride, beta,
                             has_d);
        avx2_tiny_store_vec8(c11, c1_row + c_off8, c_col_stride,
                             has_d ? d1_row + d_off8 : NULL, d_col_stride, beta,
                             has_d);
        avx2_tiny_store_vec8(c20, c2_row + c_off0, c_col_stride,
                             has_d ? d2_row + d_off0 : NULL, d_col_stride, beta,
                             has_d);
        avx2_tiny_store_vec8(c21, c2_row + c_off8, c_col_stride,
                             has_d ? d2_row + d_off8 : NULL, d_col_stride, beta,
                             has_d);
        avx2_tiny_store_vec8(c30, c3_row + c_off0, c_col_stride,
                             has_d ? d3_row + d_off0 : NULL, d_col_stride, beta,
                             has_d);
        avx2_tiny_store_vec8(c31, c3_row + c_off8, c_col_stride,
                             has_d ? d3_row + d_off8 : NULL, d_col_stride, beta,
                             has_d);
      }
      for (; j + 8u <= n; j += 8u) {
        __m256 c00 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps();
        __m256 c20 = _mm256_setzero_ps();
        __m256 c30 = _mm256_setzero_ps();
        for (uint32_t kk = 0; kk < k; ++kk) {
          __m256 b0 = _mm256_loadu_ps(b + (size_t)kk * b_row_stride + j);
          c00 = _mm256_fmadd_ps(_mm256_set1_ps(alpha * r0[kk]), b0, c00);
          c10 = _mm256_fmadd_ps(_mm256_set1_ps(alpha * r1[kk]), b0, c10);
          c20 = _mm256_fmadd_ps(_mm256_set1_ps(alpha * r2[kk]), b0, c20);
          c30 = _mm256_fmadd_ps(_mm256_set1_ps(alpha * r3[kk]), b0, c30);
        }
        const size_t c_off = (size_t)j * c_col_stride;
        const size_t d_off = (size_t)j * d_col_stride;
        avx2_tiny_store_vec8(c00, c0_row + c_off, c_col_stride,
                             has_d ? d0_row + d_off : NULL, d_col_stride, beta,
                             has_d);
        avx2_tiny_store_vec8(c10, c1_row + c_off, c_col_stride,
                             has_d ? d1_row + d_off : NULL, d_col_stride, beta,
                             has_d);
        avx2_tiny_store_vec8(c20, c2_row + c_off, c_col_stride,
                             has_d ? d2_row + d_off : NULL, d_col_stride, beta,
                             has_d);
        avx2_tiny_store_vec8(c30, c3_row + c_off, c_col_stride,
                             has_d ? d3_row + d_off : NULL, d_col_stride, beta,
                             has_d);
      }
      for (; j + 4u <= n; j += 4u) {
        __m128 c00 = _mm_setzero_ps();
        __m128 c10 = _mm_setzero_ps();
        __m128 c20 = _mm_setzero_ps();
        __m128 c30 = _mm_setzero_ps();
        for (uint32_t kk = 0; kk < k; ++kk) {
          __m128 b0 = _mm_loadu_ps(b + (size_t)kk * b_row_stride + j);
          c00 = _mm_fmadd_ps(_mm_set1_ps(alpha * r0[kk]), b0, c00);
          c10 = _mm_fmadd_ps(_mm_set1_ps(alpha * r1[kk]), b0, c10);
          c20 = _mm_fmadd_ps(_mm_set1_ps(alpha * r2[kk]), b0, c20);
          c30 = _mm_fmadd_ps(_mm_set1_ps(alpha * r3[kk]), b0, c30);
        }
        const size_t c_off = (size_t)j * c_col_stride;
        const size_t d_off = (size_t)j * d_col_stride;
        avx2_tiny_store_vec4(c00, c0_row + c_off, c_col_stride,
                             has_d ? d0_row + d_off : NULL, d_col_stride, beta,
                             has_d);
        avx2_tiny_store_vec4(c10, c1_row + c_off, c_col_stride,
                             has_d ? d1_row + d_off : NULL, d_col_stride, beta,
                             has_d);
        avx2_tiny_store_vec4(c20, c2_row + c_off, c_col_stride,
                             has_d ? d2_row + d_off : NULL, d_col_stride, beta,
                             has_d);
        avx2_tiny_store_vec4(c30, c3_row + c_off, c_col_stride,
                             has_d ? d3_row + d_off : NULL, d_col_stride, beta,
                             has_d);
      }
      for (; j < n; ++j) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint32_t kk = 0; kk < k; ++kk) {
          const float bj = b[(size_t)kk * b_row_stride + j];
          s0 += (alpha * r0[kk]) * bj;
          s1 += (alpha * r1[kk]) * bj;
          s2 += (alpha * r2[kk]) * bj;
          s3 += (alpha * r3[kk]) * bj;
        }
        const size_t c_off = (size_t)j * c_col_stride;
        if (has_d) {
          const size_t d_off = (size_t)j * d_col_stride;
          c0_row[c_off] = s0 + beta * d0_row[d_off];
          c1_row[c_off] = s1 + beta * d1_row[d_off];
          c2_row[c_off] = s2 + beta * d2_row[d_off];
          c3_row[c_off] = s3 + beta * d3_row[d_off];
        } else {
          c0_row[c_off] = s0;
          c1_row[c_off] = s1;
          c2_row[c_off] = s2;
          c3_row[c_off] = s3;
        }
      }
    }

    for (; i < m; ++i) {
      const float *r0 = a + (size_t)i * a_row_stride;
      float *c0_row = c + (size_t)i * c_row_stride;
      const float *d0_row = has_d ? (d + (size_t)i * d_row_stride) : NULL;
      uint32_t j = 0;
      for (; j + 16u <= n; j += 16u) {
        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
        for (uint32_t kk = 0; kk < k; ++kk) {
          const float *bk = b + (size_t)kk * b_row_stride + j;
          __m256 va = _mm256_set1_ps(alpha * r0[kk]);
          c00 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bk + 0u), c00);
          c01 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bk + 8u), c01);
        }
        avx2_tiny_store_vec8(c00, c0_row + (size_t)j * c_col_stride,
                             c_col_stride,
                             has_d ? d0_row + (size_t)j * d_col_stride : NULL,
                             d_col_stride, beta, has_d);
        avx2_tiny_store_vec8(
            c01, c0_row + (size_t)(j + 8u) * c_col_stride, c_col_stride,
            has_d ? d0_row + (size_t)(j + 8u) * d_col_stride : NULL,
            d_col_stride, beta, has_d);
      }
      for (; j + 8u <= n; j += 8u) {
        __m256 c00 = _mm256_setzero_ps();
        for (uint32_t kk = 0; kk < k; ++kk) {
          __m256 va = _mm256_set1_ps(alpha * r0[kk]);
          c00 = _mm256_fmadd_ps(
              va, _mm256_loadu_ps(b + (size_t)kk * b_row_stride + j), c00);
        }
        avx2_tiny_store_vec8(c00, c0_row + (size_t)j * c_col_stride,
                             c_col_stride,
                             has_d ? d0_row + (size_t)j * d_col_stride : NULL,
                             d_col_stride, beta, has_d);
      }
      for (; j + 4u <= n; j += 4u) {
        __m128 c00 = _mm_setzero_ps();
        for (uint32_t kk = 0; kk < k; ++kk) {
          __m128 va = _mm_set1_ps(alpha * r0[kk]);
          c00 = _mm_fmadd_ps(
              va, _mm_loadu_ps(b + (size_t)kk * b_row_stride + j), c00);
        }
        avx2_tiny_store_vec4(c00, c0_row + (size_t)j * c_col_stride,
                             c_col_stride,
                             has_d ? d0_row + (size_t)j * d_col_stride : NULL,
                             d_col_stride, beta, has_d);
      }
      for (; j < n; ++j) {
        float s0 = 0.0f;
        for (uint32_t kk = 0; kk < k; ++kk)
          s0 += (alpha * r0[kk]) * b[(size_t)kk * b_row_stride + j];
        if (has_d)
          c0_row[(size_t)j * c_col_stride] =
              s0 + beta * d0_row[(size_t)j * d_col_stride];
        else
          c0_row[(size_t)j * c_col_stride] = s0;
      }
    }
    MAT2_AVX2_EXIT();
    return;
  }

  // T2: A * B^T (both contiguous along K).
  if (k > 1u && a_col_stride == 1u && b_row_stride == 1u) {
    const __m256 valpha = _mm256_set1_ps(alpha);
    const size_t b_cs = (size_t)b_col_stride;
    for (uint32_t i = 0; i < m; ++i) {
      const float *a_row = a + (size_t)i * a_row_stride;
      float *c_row = c + (size_t)i * c_row_stride;
      const float *d_row = has_d ? (d + (size_t)i * d_row_stride) : NULL;

      uint32_t j = 0;
      for (; j + 4u <= n; j += 4u) {
        const float *b0 = b + (size_t)(j + 0u) * b_cs;
        const float *b1 = b + (size_t)(j + 1u) * b_cs;
        const float *b2 = b + (size_t)(j + 2u) * b_cs;
        const float *b3 = b + (size_t)(j + 3u) * b_cs;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        uint32_t kk = 0;
        for (; kk + 8u <= k; kk += 8u) {
          __m256 x = _mm256_mul_ps(_mm256_loadu_ps(a_row + kk), valpha);
          s0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(b0 + kk), s0);
          s1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(b1 + kk), s1);
          s2 = _mm256_fmadd_ps(x, _mm256_loadu_ps(b2 + kk), s2);
          s3 = _mm256_fmadd_ps(x, _mm256_loadu_ps(b3 + kk), s3);
        }
        float sum0 = avx2_hsum_ps(s0), sum1 = avx2_hsum_ps(s1);
        float sum2 = avx2_hsum_ps(s2), sum3 = avx2_hsum_ps(s3);
        for (; kk < k; ++kk) {
          const float x = alpha * a_row[kk];
          sum0 += x * b0[kk];
          sum1 += x * b1[kk];
          sum2 += x * b2[kk];
          sum3 += x * b3[kk];
        }
        if (has_d) {
          c_row[(size_t)(j + 0u) * c_col_stride] =
              sum0 + beta * d_row[(size_t)(j + 0u) * d_col_stride];
          c_row[(size_t)(j + 1u) * c_col_stride] =
              sum1 + beta * d_row[(size_t)(j + 1u) * d_col_stride];
          c_row[(size_t)(j + 2u) * c_col_stride] =
              sum2 + beta * d_row[(size_t)(j + 2u) * d_col_stride];
          c_row[(size_t)(j + 3u) * c_col_stride] =
              sum3 + beta * d_row[(size_t)(j + 3u) * d_col_stride];
        } else {
          c_row[(size_t)(j + 0u) * c_col_stride] = sum0;
          c_row[(size_t)(j + 1u) * c_col_stride] = sum1;
          c_row[(size_t)(j + 2u) * c_col_stride] = sum2;
          c_row[(size_t)(j + 3u) * c_col_stride] = sum3;
        }
      }
      for (; j < n; ++j) {
        const float *bj = b + (size_t)j * b_cs;
        __m256 s0 = _mm256_setzero_ps();
        uint32_t kk = 0;
        for (; kk + 8u <= k; kk += 8u) {
          __m256 x = _mm256_mul_ps(_mm256_loadu_ps(a_row + kk), valpha);
          s0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(bj + kk), s0);
        }
        float sum = avx2_hsum_ps(s0);
        for (; kk < k; ++kk)
          sum += (alpha * a_row[kk]) * bj[kk];
        if (has_d)
          c_row[(size_t)j * c_col_stride] =
              sum + beta * d_row[(size_t)j * d_col_stride];
        else
          c_row[(size_t)j * c_col_stride] = sum;
      }
    }
    MAT2_AVX2_EXIT();
    return;
  }

  // T3: general strided fallback.
  MAT2_AVX2_EXIT();
  mat2GemmTinyGeneric(a, a_row_stride, a_col_stride, b, b_row_stride,
                      b_col_stride, c, c_row_stride, c_col_stride, d,
                      d_row_stride, d_col_stride, m, n, k, alpha, beta, has_d);
}

#else
typedef int mat2_gemm_avx2_unused_tu;
#endif
