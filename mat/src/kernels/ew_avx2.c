#include "kernels/ew_kernel.h"

#if MAT2_HAVE_AVX2_STATIC || MAT2_HAVE_AVX2_RUNTIME
#include <immintrin.h>
#include <stddef.h>

#if MAT2_HAVE_AVX2_RUNTIME
#if defined(__GNUC__) || defined(__clang__)
#define MAT2_AVX2_ATTR __attribute__((target("avx2,fma")))
#else
#define MAT2_AVX2_ATTR
#endif
#define MAT2_EW_ADD_NAME mat2EwAddAvx2
#define MAT2_EW_ADD_IP_NAME mat2EwAddInPlaceAvx2
#define MAT2_EW_AXPY_NAME mat2EwAxpyAvx2
#define MAT2_EW_SCALE_NAME mat2EwScaleAvx2
#define MAT2_EW_SCALE_IP_NAME mat2EwScaleInPlaceAvx2
#define MAT2_EW_FILL_NAME mat2EwFillAvx2
#define MAT2_EW_COPY_NT_NAME mat2EwCopyNtAvx2
#define MAT2_EW_COPY_TRANS_NAME mat2EwCopyTransposedAvx2
#define MAT2_EW_TRANS_SQ_IP_NAME mat2EwTransposeSquareInPlaceBlockRowAvx2
#else
#define MAT2_AVX2_ATTR
#define MAT2_EW_ADD_NAME mat2EwAddContiguous
#define MAT2_EW_ADD_IP_NAME mat2EwAddInPlaceContiguous
#define MAT2_EW_AXPY_NAME mat2EwAxpyContiguous
#define MAT2_EW_SCALE_NAME mat2EwScaleContiguous
#define MAT2_EW_SCALE_IP_NAME mat2EwScaleInPlaceContiguous
#define MAT2_EW_FILL_NAME mat2EwFillContiguous
#define MAT2_EW_COPY_NT_NAME mat2EwCopyNtContiguous
#define MAT2_EW_COPY_TRANS_NAME mat2EwCopyTransposed
#define MAT2_EW_TRANS_SQ_IP_NAME mat2EwTransposeSquareInPlaceBlockRow
#endif

#if MAT2_HAVE_AVX2_RUNTIME && defined(_MSC_VER) && !defined(__clang__)
#define MAT2_AVX2_EXIT() _mm256_zeroupper()
#else
#define MAT2_AVX2_EXIT() ((void)0)
#endif

MAT2_AVX2_ATTR
static inline void avx2_ew_add_1d(float *restrict cr, const float *restrict ar,
                                  const float *restrict br, size_t count,
                                  int use_nt, int *did_nt) {
  size_t j = 0;
  if (use_nt && count >= 64u && (((uintptr_t)cr & 3u) == 0u)) {
    const size_t peel = (16u - (size_t)(((uintptr_t)cr >> 2) & 15u)) & 15u;
    for (; j < peel; ++j)
      cr[j] = ar[j] + br[j];
    for (; j + 32u <= count; j += 32u) {
      _mm256_stream_ps(cr + j + 0u,
                       _mm256_add_ps(_mm256_loadu_ps(ar + j + 0u),
                                     _mm256_loadu_ps(br + j + 0u)));
      _mm256_stream_ps(cr + j + 8u,
                       _mm256_add_ps(_mm256_loadu_ps(ar + j + 8u),
                                     _mm256_loadu_ps(br + j + 8u)));
      _mm256_stream_ps(cr + j + 16u,
                       _mm256_add_ps(_mm256_loadu_ps(ar + j + 16u),
                                     _mm256_loadu_ps(br + j + 16u)));
      _mm256_stream_ps(cr + j + 24u,
                       _mm256_add_ps(_mm256_loadu_ps(ar + j + 24u),
                                     _mm256_loadu_ps(br + j + 24u)));
    }
    if (j + 16u <= count) {
      _mm256_stream_ps(cr + j + 0u,
                       _mm256_add_ps(_mm256_loadu_ps(ar + j + 0u),
                                     _mm256_loadu_ps(br + j + 0u)));
      _mm256_stream_ps(cr + j + 8u,
                       _mm256_add_ps(_mm256_loadu_ps(ar + j + 8u),
                                     _mm256_loadu_ps(br + j + 8u)));
      j += 16u;
    }
    *did_nt = 1;
  } else {
    for (; j + 32u <= count; j += 32u) {
      _mm256_storeu_ps(cr + j + 0u,
                       _mm256_add_ps(_mm256_loadu_ps(ar + j + 0u),
                                     _mm256_loadu_ps(br + j + 0u)));
      _mm256_storeu_ps(cr + j + 8u,
                       _mm256_add_ps(_mm256_loadu_ps(ar + j + 8u),
                                     _mm256_loadu_ps(br + j + 8u)));
      _mm256_storeu_ps(cr + j + 16u,
                       _mm256_add_ps(_mm256_loadu_ps(ar + j + 16u),
                                     _mm256_loadu_ps(br + j + 16u)));
      _mm256_storeu_ps(cr + j + 24u,
                       _mm256_add_ps(_mm256_loadu_ps(ar + j + 24u),
                                     _mm256_loadu_ps(br + j + 24u)));
    }
  }
  for (; j + 8u <= count; j += 8u) {
    _mm256_storeu_ps(cr + j, _mm256_add_ps(_mm256_loadu_ps(ar + j),
                                           _mm256_loadu_ps(br + j)));
  }
  for (; j < count; ++j)
    cr[j] = ar[j] + br[j];
}

MAT2_AVX2_ATTR
void MAT2_EW_ADD_NAME(float *restrict c, const float *restrict a,
                      const float *restrict b, uint32_t N, uint32_t m0,
                      uint32_t m1, uint32_t c_row_stride, uint32_t a_row_stride,
                      uint32_t b_row_stride, int use_nt) {
  if (m0 >= m1 || N == 0)
    return;
  int did_nt = 0;
  if (c_row_stride == N && a_row_stride == N && b_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t total = (size_t)(m1 - m0) * (size_t)N;
    avx2_ew_add_1d(c + off, a + off, b + off, total, use_nt, &did_nt);
  } else {
    for (uint32_t i = m0; i < m1; ++i) {
      avx2_ew_add_1d(c + (size_t)i * c_row_stride, a + (size_t)i * a_row_stride,
                     b + (size_t)i * b_row_stride, (size_t)N, use_nt, &did_nt);
    }
  }
  if (did_nt)
    _mm_sfence();
  MAT2_AVX2_EXIT();
}

MAT2_AVX2_ATTR
static inline void avx2_ew_add_in_place_1d(float *restrict ar, const float *br,
                                           size_t count) {
  size_t j = 0;
  for (; j + 32u <= count; j += 32u) {
    _mm256_storeu_ps(ar + j + 0u, _mm256_add_ps(_mm256_loadu_ps(ar + j + 0u),
                                                _mm256_loadu_ps(br + j + 0u)));
    _mm256_storeu_ps(ar + j + 8u, _mm256_add_ps(_mm256_loadu_ps(ar + j + 8u),
                                                _mm256_loadu_ps(br + j + 8u)));
    _mm256_storeu_ps(ar + j + 16u,
                     _mm256_add_ps(_mm256_loadu_ps(ar + j + 16u),
                                   _mm256_loadu_ps(br + j + 16u)));
    _mm256_storeu_ps(ar + j + 24u,
                     _mm256_add_ps(_mm256_loadu_ps(ar + j + 24u),
                                   _mm256_loadu_ps(br + j + 24u)));
  }
  for (; j + 8u <= count; j += 8u) {
    _mm256_storeu_ps(ar + j, _mm256_add_ps(_mm256_loadu_ps(ar + j),
                                           _mm256_loadu_ps(br + j)));
  }
  for (; j < count; ++j)
    ar[j] += br[j];
}

MAT2_AVX2_ATTR
void MAT2_EW_ADD_IP_NAME(float *restrict a, const float *restrict b, uint32_t N,
                         uint32_t m0, uint32_t m1, uint32_t a_row_stride,
                         uint32_t b_row_stride) {
  if (m0 >= m1 || N == 0)
    return;
  if (a_row_stride == N && b_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    avx2_ew_add_in_place_1d(a + off, b + off, count);
  } else {
    for (uint32_t i = m0; i < m1; ++i) {
      avx2_ew_add_in_place_1d(a + (size_t)i * a_row_stride,
                              b + (size_t)i * b_row_stride, (size_t)N);
    }
  }
  MAT2_AVX2_EXIT();
}

MAT2_AVX2_ATTR
static inline void avx2_ew_axpy_1d(float *restrict yr, const float *xr,
                                   float alpha, __m256 va, size_t count) {
  size_t j = 0;
  for (; j + 32u <= count; j += 32u) {
    _mm256_storeu_ps(yr + j + 0u,
                     _mm256_fmadd_ps(va, _mm256_loadu_ps(xr + j + 0u),
                                     _mm256_loadu_ps(yr + j + 0u)));
    _mm256_storeu_ps(yr + j + 8u,
                     _mm256_fmadd_ps(va, _mm256_loadu_ps(xr + j + 8u),
                                     _mm256_loadu_ps(yr + j + 8u)));
    _mm256_storeu_ps(yr + j + 16u,
                     _mm256_fmadd_ps(va, _mm256_loadu_ps(xr + j + 16u),
                                     _mm256_loadu_ps(yr + j + 16u)));
    _mm256_storeu_ps(yr + j + 24u,
                     _mm256_fmadd_ps(va, _mm256_loadu_ps(xr + j + 24u),
                                     _mm256_loadu_ps(yr + j + 24u)));
  }
  for (; j + 8u <= count; j += 8u) {
    _mm256_storeu_ps(yr + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(xr + j),
                                             _mm256_loadu_ps(yr + j)));
  }
  for (; j < count; ++j)
    yr[j] += alpha * xr[j];
}

MAT2_AVX2_ATTR
void MAT2_EW_AXPY_NAME(float *restrict y, const float *restrict x, float alpha,
                       uint32_t N, uint32_t m0, uint32_t m1,
                       uint32_t y_row_stride, uint32_t x_row_stride) {
  if (m0 >= m1 || N == 0)
    return;
  __m256 va = _mm256_set1_ps(alpha);
  if (y_row_stride == N && x_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    avx2_ew_axpy_1d(y + off, x + off, alpha, va, count);
  } else {
    for (uint32_t i = m0; i < m1; ++i) {
      avx2_ew_axpy_1d(y + (size_t)i * y_row_stride,
                      x + (size_t)i * x_row_stride, alpha, va, (size_t)N);
    }
  }
  MAT2_AVX2_EXIT();
}

MAT2_AVX2_ATTR
static inline void avx2_ew_scale_1d(float *restrict cr,
                                    const float *restrict dr, float beta,
                                    __m256 vb, size_t count, int use_nt,
                                    int *did_nt) {
  size_t j = 0;
  if (use_nt && count >= 64u && (((uintptr_t)cr & 3u) == 0u)) {
    const size_t peel = (16u - (size_t)(((uintptr_t)cr >> 2) & 15u)) & 15u;
    for (; j < peel; ++j)
      cr[j] = beta * dr[j];
    for (; j + 32u <= count; j += 32u) {
      _mm256_stream_ps(cr + j + 0u,
                       _mm256_mul_ps(_mm256_loadu_ps(dr + j + 0u), vb));
      _mm256_stream_ps(cr + j + 8u,
                       _mm256_mul_ps(_mm256_loadu_ps(dr + j + 8u), vb));
      _mm256_stream_ps(cr + j + 16u,
                       _mm256_mul_ps(_mm256_loadu_ps(dr + j + 16u), vb));
      _mm256_stream_ps(cr + j + 24u,
                       _mm256_mul_ps(_mm256_loadu_ps(dr + j + 24u), vb));
    }
    if (j + 16u <= count) {
      _mm256_stream_ps(cr + j + 0u,
                       _mm256_mul_ps(_mm256_loadu_ps(dr + j + 0u), vb));
      _mm256_stream_ps(cr + j + 8u,
                       _mm256_mul_ps(_mm256_loadu_ps(dr + j + 8u), vb));
      j += 16u;
    }
    *did_nt = 1;
  } else {
    for (; j + 32u <= count; j += 32u) {
      _mm256_storeu_ps(cr + j + 0u,
                       _mm256_mul_ps(_mm256_loadu_ps(dr + j + 0u), vb));
      _mm256_storeu_ps(cr + j + 8u,
                       _mm256_mul_ps(_mm256_loadu_ps(dr + j + 8u), vb));
      _mm256_storeu_ps(cr + j + 16u,
                       _mm256_mul_ps(_mm256_loadu_ps(dr + j + 16u), vb));
      _mm256_storeu_ps(cr + j + 24u,
                       _mm256_mul_ps(_mm256_loadu_ps(dr + j + 24u), vb));
    }
  }
  for (; j + 8u <= count; j += 8u)
    _mm256_storeu_ps(cr + j, _mm256_mul_ps(_mm256_loadu_ps(dr + j), vb));
  for (; j < count; ++j)
    cr[j] = beta * dr[j];
}

MAT2_AVX2_ATTR
void MAT2_EW_SCALE_NAME(float *restrict c, const float *restrict d, float beta,
                        uint32_t N, uint32_t m0, uint32_t m1,
                        uint32_t c_row_stride, uint32_t d_row_stride,
                        int use_nt) {
  if (m0 >= m1 || N == 0)
    return;
  __m256 vb = _mm256_set1_ps(beta);
  int did_nt = 0;
  if (c_row_stride == N && d_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t total = (size_t)(m1 - m0) * (size_t)N;
    avx2_ew_scale_1d(c + off, d + off, beta, vb, total, use_nt, &did_nt);
  } else {
    for (uint32_t i = m0; i < m1; ++i) {
      avx2_ew_scale_1d(c + (size_t)i * c_row_stride,
                       d + (size_t)i * d_row_stride, beta, vb, (size_t)N,
                       use_nt, &did_nt);
    }
  }
  if (did_nt)
    _mm_sfence();
  MAT2_AVX2_EXIT();
}

MAT2_AVX2_ATTR
static inline void avx2_ew_scale_in_place_1d(float *cr, float beta, __m256 vb,
                                             size_t count) {
  size_t j = 0;
  for (; j + 32u <= count; j += 32u) {
    _mm256_storeu_ps(cr + j + 0u,
                     _mm256_mul_ps(_mm256_loadu_ps(cr + j + 0u), vb));
    _mm256_storeu_ps(cr + j + 8u,
                     _mm256_mul_ps(_mm256_loadu_ps(cr + j + 8u), vb));
    _mm256_storeu_ps(cr + j + 16u,
                     _mm256_mul_ps(_mm256_loadu_ps(cr + j + 16u), vb));
    _mm256_storeu_ps(cr + j + 24u,
                     _mm256_mul_ps(_mm256_loadu_ps(cr + j + 24u), vb));
  }
  for (; j + 8u <= count; j += 8u)
    _mm256_storeu_ps(cr + j, _mm256_mul_ps(_mm256_loadu_ps(cr + j), vb));
  for (; j < count; ++j)
    cr[j] *= beta;
}

MAT2_AVX2_ATTR
void MAT2_EW_SCALE_IP_NAME(float *c, float beta, uint32_t N, uint32_t m0,
                           uint32_t m1, uint32_t c_row_stride) {
  if (m0 >= m1 || N == 0)
    return;
  __m256 vb = _mm256_set1_ps(beta);
  if (c_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    avx2_ew_scale_in_place_1d(c + off, beta, vb, count);
  } else {
    for (uint32_t i = m0; i < m1; ++i) {
      avx2_ew_scale_in_place_1d(c + (size_t)i * c_row_stride, beta, vb,
                                (size_t)N);
    }
  }
  MAT2_AVX2_EXIT();
}

MAT2_AVX2_ATTR
static inline void avx2_ew_fill_1d(float *cr, float value, __m256 vv,
                                   size_t count, int use_nt, int *did_nt) {
  size_t j = 0;
  if (use_nt && count >= 64u && (((uintptr_t)cr & 3u) == 0u)) {
    const size_t peel = (16u - (size_t)(((uintptr_t)cr >> 2) & 15u)) & 15u;
    for (; j < peel; ++j)
      cr[j] = value;
    for (; j + 32u <= count; j += 32u) {
      _mm256_stream_ps(cr + j + 0u, vv);
      _mm256_stream_ps(cr + j + 8u, vv);
      _mm256_stream_ps(cr + j + 16u, vv);
      _mm256_stream_ps(cr + j + 24u, vv);
    }
    if (j + 16u <= count) {
      _mm256_stream_ps(cr + j + 0u, vv);
      _mm256_stream_ps(cr + j + 8u, vv);
      j += 16u;
    }
    *did_nt = 1;
  } else {
    for (; j + 32u <= count; j += 32u) {
      _mm256_storeu_ps(cr + j + 0u, vv);
      _mm256_storeu_ps(cr + j + 8u, vv);
      _mm256_storeu_ps(cr + j + 16u, vv);
      _mm256_storeu_ps(cr + j + 24u, vv);
    }
  }
  for (; j + 8u <= count; j += 8u)
    _mm256_storeu_ps(cr + j, vv);
  for (; j < count; ++j)
    cr[j] = value;
}

MAT2_AVX2_ATTR
void MAT2_EW_FILL_NAME(float *c, float value, uint32_t N, uint32_t m0,
                       uint32_t m1, uint32_t c_row_stride, int use_nt) {
  if (m0 >= m1 || N == 0)
    return;
  __m256 vv = _mm256_set1_ps(value);
  int did_nt = 0;
  if (c_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t total = (size_t)(m1 - m0) * (size_t)N;
    avx2_ew_fill_1d(c + off, value, vv, total, use_nt, &did_nt);
  } else {
    for (uint32_t i = m0; i < m1; ++i) {
      avx2_ew_fill_1d(c + (size_t)i * c_row_stride, value, vv, (size_t)N,
                      use_nt, &did_nt);
    }
  }
  if (did_nt)
    _mm_sfence();
  MAT2_AVX2_EXIT();
}

MAT2_AVX2_ATTR
static inline void avx2_ew_copy_nt_1d(float *restrict dst,
                                      const float *restrict src, size_t count,
                                      int *did_nt) {
  size_t j = 0;
  if (count >= 64u && (((uintptr_t)dst & 3u) == 0u)) {
    const size_t peel = (16u - (size_t)(((uintptr_t)dst >> 2) & 15u)) & 15u;
    for (; j < peel; ++j)
      dst[j] = src[j];
    for (; j + 32u <= count; j += 32u) {
      _mm256_stream_ps(dst + j + 0u, _mm256_loadu_ps(src + j + 0u));
      _mm256_stream_ps(dst + j + 8u, _mm256_loadu_ps(src + j + 8u));
      _mm256_stream_ps(dst + j + 16u, _mm256_loadu_ps(src + j + 16u));
      _mm256_stream_ps(dst + j + 24u, _mm256_loadu_ps(src + j + 24u));
    }
    if (j + 16u <= count) {
      _mm256_stream_ps(dst + j + 0u, _mm256_loadu_ps(src + j + 0u));
      _mm256_stream_ps(dst + j + 8u, _mm256_loadu_ps(src + j + 8u));
      j += 16u;
    }
    *did_nt = 1;
  } else {
    for (; j + 32u <= count; j += 32u) {
      _mm256_storeu_ps(dst + j + 0u, _mm256_loadu_ps(src + j + 0u));
      _mm256_storeu_ps(dst + j + 8u, _mm256_loadu_ps(src + j + 8u));
      _mm256_storeu_ps(dst + j + 16u, _mm256_loadu_ps(src + j + 16u));
      _mm256_storeu_ps(dst + j + 24u, _mm256_loadu_ps(src + j + 24u));
    }
  }
  for (; j + 8u <= count; j += 8u)
    _mm256_storeu_ps(dst + j, _mm256_loadu_ps(src + j));
  for (; j < count; ++j)
    dst[j] = src[j];
}

MAT2_AVX2_ATTR
void MAT2_EW_COPY_NT_NAME(float *restrict dst, const float *restrict src,
                          uint32_t N, uint32_t m0, uint32_t m1,
                          uint32_t dst_row_stride, uint32_t src_row_stride) {
  if (m0 >= m1 || N == 0)
    return;
  int did_nt = 0;
  if (dst_row_stride == N && src_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t total = (size_t)(m1 - m0) * (size_t)N;
    avx2_ew_copy_nt_1d(dst + off, src + off, total, &did_nt);
  } else {
    for (uint32_t i = m0; i < m1; ++i) {
      avx2_ew_copy_nt_1d(dst + (size_t)i * dst_row_stride,
                         src + (size_t)i * src_row_stride, (size_t)N, &did_nt);
    }
  }
  if (did_nt)
    _mm_sfence();
  MAT2_AVX2_EXIT();
}

// In-register 8x8 AVX2 float transpose from 8 strided source rows into a
// 32-stride staging buffer `buf`, writing `buf[(v + k) * 32 + u + m]`.
// Keeps peak live YMM registers <= 10/16 to avoid stack spills on MSVC.
MAT2_AVX2_ATTR
static inline void avx2_transpose_8x8_to_buf(float *restrict buf, uint32_t v,
                                             uint32_t u, const float *r0,
                                             const float *r4, size_t s1,
                                             size_t s2, size_t s3) {
  __m256 a0 = _mm256_loadu_ps(r0 + v);
  __m256 a1 = _mm256_loadu_ps(r0 + s1 + v);
  __m256 t0 = _mm256_unpacklo_ps(a0, a1);
  __m256 t1 = _mm256_unpackhi_ps(a0, a1);
  __m256 a2 = _mm256_loadu_ps(r0 + s2 + v);
  __m256 a3 = _mm256_loadu_ps(r0 + s3 + v);
  __m256 t2 = _mm256_unpacklo_ps(a2, a3);
  __m256 t3 = _mm256_unpackhi_ps(a2, a3);
  __m256 s0_v = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s1_v = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s2_v = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s3_v = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));

  __m256 a4 = _mm256_loadu_ps(r4 + v);
  __m256 a5 = _mm256_loadu_ps(r4 + s1 + v);
  __m256 t4 = _mm256_unpacklo_ps(a4, a5);
  __m256 t5 = _mm256_unpackhi_ps(a4, a5);
  __m256 a6 = _mm256_loadu_ps(r4 + s2 + v);
  __m256 a7 = _mm256_loadu_ps(r4 + s3 + v);
  __m256 t6 = _mm256_unpacklo_ps(a6, a7);
  __m256 t7 = _mm256_unpackhi_ps(a6, a7);
  __m256 s4_v = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s5_v = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s6_v = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s7_v = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

  _mm256_storeu_ps(buf + (size_t)(v + 0u) * 32u + u,
                   _mm256_permute2f128_ps(s0_v, s4_v, 0x20));
  _mm256_storeu_ps(buf + (size_t)(v + 4u) * 32u + u,
                   _mm256_permute2f128_ps(s0_v, s4_v, 0x31));
  _mm256_storeu_ps(buf + (size_t)(v + 1u) * 32u + u,
                   _mm256_permute2f128_ps(s1_v, s5_v, 0x20));
  _mm256_storeu_ps(buf + (size_t)(v + 5u) * 32u + u,
                   _mm256_permute2f128_ps(s1_v, s5_v, 0x31));
  _mm256_storeu_ps(buf + (size_t)(v + 2u) * 32u + u,
                   _mm256_permute2f128_ps(s2_v, s6_v, 0x20));
  _mm256_storeu_ps(buf + (size_t)(v + 6u) * 32u + u,
                   _mm256_permute2f128_ps(s2_v, s6_v, 0x31));
  _mm256_storeu_ps(buf + (size_t)(v + 3u) * 32u + u,
                   _mm256_permute2f128_ps(s3_v, s7_v, 0x20));
  _mm256_storeu_ps(buf + (size_t)(v + 7u) * 32u + u,
                   _mm256_permute2f128_ps(s3_v, s7_v, 0x31));
}

MAT2_AVX2_ATTR
static inline void avx2_transpose_to_buf32(float *restrict buf,
                                           const float *src, uint32_t src_rows,
                                           uint32_t src_cols,
                                           uint32_t src_row_stride) {
  const size_t s1 = (size_t)src_row_stride;
  const size_t s2 = s1 * 2u;
  const size_t s3 = s1 * 3u;
  const size_t s4 = s1 * 4u;
  if (src_rows == 32u && src_cols == 32u) {
    for (uint32_t u = 0; u < 32u; u += 8u) {
      const float *r0 = src + (size_t)u * s1;
      const float *r4 = r0 + s4;
      avx2_transpose_8x8_to_buf(buf, 0u, u, r0, r4, s1, s2, s3);
      avx2_transpose_8x8_to_buf(buf, 8u, u, r0, r4, s1, s2, s3);
      avx2_transpose_8x8_to_buf(buf, 16u, u, r0, r4, s1, s2, s3);
      avx2_transpose_8x8_to_buf(buf, 24u, u, r0, r4, s1, s2, s3);
    }
    return;
  }

  const uint32_t u_vec = src_rows & ~7u;
  const uint32_t v_vec = src_cols & ~7u;
  for (uint32_t u = 0; u < u_vec; u += 8u) {
    const float *r0 = src + (size_t)u * s1;
    const float *r4 = r0 + s4;
    for (uint32_t v = 0; v < v_vec; v += 8u)
      avx2_transpose_8x8_to_buf(buf, v, u, r0, r4, s1, s2, s3);
    for (uint32_t v = v_vec; v < src_cols; ++v) {
      buf[(size_t)v * 32u + (u + 0u)] = r0[v];
      buf[(size_t)v * 32u + (u + 1u)] = r0[s1 + v];
      buf[(size_t)v * 32u + (u + 2u)] = r0[s2 + v];
      buf[(size_t)v * 32u + (u + 3u)] = r0[s3 + v];
      buf[(size_t)v * 32u + (u + 4u)] = r4[v];
      buf[(size_t)v * 32u + (u + 5u)] = r4[s1 + v];
      buf[(size_t)v * 32u + (u + 6u)] = r4[s2 + v];
      buf[(size_t)v * 32u + (u + 7u)] = r4[s3 + v];
    }
  }
  for (uint32_t u = u_vec; u < src_rows; ++u) {
    const float *row = src + (size_t)u * s1;
    for (uint32_t v = 0; v < src_cols; ++v)
      buf[(size_t)v * 32u + u] = row[v];
  }
}

MAT2_AVX2_ATTR
static inline void avx2_copy_from_buf32(float *dst, const float *restrict buf,
                                        uint32_t dst_rows, uint32_t dst_cols,
                                        uint32_t dst_row_stride, int use_nt,
                                        int *did_nt) {
  if (dst_rows == 32u && dst_cols == 32u) {
    if (use_nt) {
      for (uint32_t v = 0; v < 32u; ++v) {
        float *d = dst + (size_t)v * dst_row_stride;
        const float *s = buf + (size_t)v * 32u;
        // Require 64B cache-line alignment so 128B (4 x YMM) streams exactly
        // two full x86 cache lines with zero partial WC buffer flushes.
        if (((uintptr_t)d & 63u) == 0u) {
          _mm256_stream_ps(d + 0u, _mm256_loadu_ps(s + 0u));
          _mm256_stream_ps(d + 8u, _mm256_loadu_ps(s + 8u));
          _mm256_stream_ps(d + 16u, _mm256_loadu_ps(s + 16u));
          _mm256_stream_ps(d + 24u, _mm256_loadu_ps(s + 24u));
          *did_nt = 1;
        } else {
          _mm256_storeu_ps(d + 0u, _mm256_loadu_ps(s + 0u));
          _mm256_storeu_ps(d + 8u, _mm256_loadu_ps(s + 8u));
          _mm256_storeu_ps(d + 16u, _mm256_loadu_ps(s + 16u));
          _mm256_storeu_ps(d + 24u, _mm256_loadu_ps(s + 24u));
        }
      }
      return;
    }
    for (uint32_t v = 0; v < 32u; ++v) {
      float *d = dst + (size_t)v * dst_row_stride;
      const float *s = buf + (size_t)v * 32u;
      _mm256_storeu_ps(d + 0u, _mm256_loadu_ps(s + 0u));
      _mm256_storeu_ps(d + 8u, _mm256_loadu_ps(s + 8u));
      _mm256_storeu_ps(d + 16u, _mm256_loadu_ps(s + 16u));
      _mm256_storeu_ps(d + 24u, _mm256_loadu_ps(s + 24u));
    }
    return;
  }

  for (uint32_t v = 0; v < dst_rows; ++v) {
    float *d = dst + (size_t)v * dst_row_stride;
    const float *s = buf + (size_t)v * 32u;
    uint32_t u = 0;
    for (; u + 8u <= dst_cols; u += 8u)
      _mm256_storeu_ps(d + u, _mm256_loadu_ps(s + u));
    for (; u < dst_cols; ++u)
      d[u] = s[u];
  }
}

MAT2_AVX2_ATTR
void MAT2_EW_COPY_TRANS_NAME(float *restrict dst, const float *restrict src,
                             uint32_t N, uint32_t m0, uint32_t m1,
                             uint32_t dst_row_stride, uint32_t dst_col_stride,
                             uint32_t src_row_stride, uint32_t src_col_stride,
                             int use_nt) {
  if (m0 >= m1 || N == 0)
    return;
  MAT2_ALIGN(64) float buf[MAT2_TRANSPOSE_TILE * MAT2_TRANSPOSE_TILE];
  int did_nt = 0;
  if (dst_col_stride == 1 && src_row_stride == 1) {
    // Peel leading columns to align full 32x32 NT tiles to 64B (16-float) cache
    // lines even on 16B-aligned malloc buffers (e.g. glibc page+16B / MSVC).
    uint32_t lead = 0u;
    if (use_nt && (((uintptr_t)dst & 3u) == 0u) &&
        (dst_row_stride % 16u == 0u)) {
      lead = (16u - (uint32_t)(((uintptr_t)dst >> 2) & 15u)) & 15u;
    }
    for (uint32_t ib = m0; ib < m1;) {
      const uint32_t bi =
          (m1 - ib) < MAT2_TRANSPOSE_TILE ? (m1 - ib) : MAT2_TRANSPOSE_TILE;
      for (uint32_t jb = 0; jb < N;) {
        const uint32_t step =
            (jb == 0u && lead > 0u) ? lead : MAT2_TRANSPOSE_TILE;
        const uint32_t bj = (N - jb) < step ? (N - jb) : step;
        avx2_transpose_to_buf32(buf, src + (size_t)jb * src_col_stride + ib, bj,
                                bi, src_col_stride);
        avx2_copy_from_buf32(dst + (size_t)ib * dst_row_stride + jb, buf, bi,
                             bj, dst_row_stride, use_nt, &did_nt);
        jb += bj;
      }
      ib += bi;
    }
  } else if (dst_row_stride == 1 && src_col_stride == 1) {
    uint32_t lead = 0u;
    if (use_nt && (((uintptr_t)(dst + m0) & 3u) == 0u) &&
        (dst_col_stride % 16u == 0u)) {
      lead = (16u - (uint32_t)(((uintptr_t)(dst + m0) >> 2) & 15u)) & 15u;
    }
    for (uint32_t ib = m0; ib < m1;) {
      const uint32_t step =
          (ib == m0 && lead > 0u) ? lead : MAT2_TRANSPOSE_TILE;
      const uint32_t bi = (m1 - ib) < step ? (m1 - ib) : step;
      for (uint32_t jb = 0; jb < N;) {
        const uint32_t bj =
            (N - jb) < MAT2_TRANSPOSE_TILE ? (N - jb) : MAT2_TRANSPOSE_TILE;
        avx2_transpose_to_buf32(buf, src + (size_t)ib * src_row_stride + jb, bi,
                                bj, src_row_stride);
        avx2_copy_from_buf32(dst + (size_t)jb * dst_col_stride + ib, buf, bj,
                             bi, dst_col_stride, use_nt, &did_nt);
        jb += bj;
      }
      ib += bi;
    }
  } else {
    mat2EwCopyStrided(dst, src, N, m0, m1, dst_row_stride, dst_col_stride,
                      src_row_stride, src_col_stride);
  }
  if (did_nt)
    _mm_sfence();
  MAT2_AVX2_EXIT();
}

MAT2_AVX2_ATTR
void MAT2_EW_TRANS_SQ_IP_NAME(float *p, uint32_t N, uint32_t rs, uint32_t br) {
  if (N == 0 || br >= mat2_ceil_div_u32(N, MAT2_TRANSPOSE_TILE))
    return;
  MAT2_ALIGN(64) float buf_a[MAT2_TRANSPOSE_TILE * MAT2_TRANSPOSE_TILE];
  MAT2_ALIGN(64) float buf_b[MAT2_TRANSPOSE_TILE * MAT2_TRANSPOSE_TILE];
  const uint32_t ib = br * MAT2_TRANSPOSE_TILE;
  const uint32_t bi =
      (N - ib) < MAT2_TRANSPOSE_TILE ? (N - ib) : MAT2_TRANSPOSE_TILE;
  int unused_nt = 0;

  float *diag = p + (size_t)ib * rs + ib;
  avx2_transpose_to_buf32(buf_a, diag, bi, bi, rs);
  avx2_copy_from_buf32(diag, buf_a, bi, bi, rs, 0, &unused_nt);

  for (uint32_t jb = ib + bi; jb < N;) {
    const uint32_t bj =
        (N - jb) < MAT2_TRANSPOSE_TILE ? (N - jb) : MAT2_TRANSPOSE_TILE;
    float *pa = p + (size_t)ib * rs + jb;
    float *pb = p + (size_t)jb * rs + ib;
    avx2_transpose_to_buf32(buf_a, pa, bi, bj, rs);
    avx2_transpose_to_buf32(buf_b, pb, bj, bi, rs);
    avx2_copy_from_buf32(pa, buf_b, bi, bj, rs, 0, &unused_nt);
    avx2_copy_from_buf32(pb, buf_a, bj, bi, rs, 0, &unused_nt);
    jb += bj;
  }
  MAT2_AVX2_EXIT();
}

#else
typedef int mat2_ew_avx2_unused_tu;
#endif
