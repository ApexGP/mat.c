#include "kernels/ew_kernel.h"

#if !MAT2_HAVE_NEON && !MAT2_HAVE_AVX2_STATIC
#include <stddef.h>

MAT2_SIMD
static void ewAddScalar(float *restrict c, const float *restrict a,
                        const float *restrict b, uint32_t N, uint32_t m0,
                        uint32_t m1, uint32_t c_row_stride,
                        uint32_t a_row_stride, uint32_t b_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict cr = c + (size_t)i * c_row_stride;
    const float *ar = a + (size_t)i * a_row_stride;
    const float *br = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      cr[j] = ar[j] + br[j];
  }
}

MAT2_SIMD
static void ewAddInPlaceScalar(float *restrict a, const float *restrict b,
                               uint32_t N, uint32_t m0, uint32_t m1,
                               uint32_t a_row_stride, uint32_t b_row_stride) {
  if (m0 >= m1 || N == 0)
    return;
  if (a_row_stride == N && b_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    float *restrict ar = a + off;
    const float *br = b + off;
    for (size_t j = 0; j < count; ++j)
      ar[j] += br[j];
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict ar = a + (size_t)i * a_row_stride;
    const float *br = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      ar[j] += br[j];
  }
}

MAT2_SIMD
static void ewAxpyScalar(float *restrict y, const float *restrict x,
                         float alpha, uint32_t N, uint32_t m0, uint32_t m1,
                         uint32_t y_row_stride, uint32_t x_row_stride) {
  if (m0 >= m1 || N == 0)
    return;
  if (y_row_stride == N && x_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    float *restrict yr = y + off;
    const float *xr = x + off;
    for (size_t j = 0; j < count; ++j)
      yr[j] += alpha * xr[j];
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict yr = y + (size_t)i * y_row_stride;
    const float *xr = x + (size_t)i * x_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      yr[j] += alpha * xr[j];
  }
}

MAT2_SIMD
static void ewScaleScalar(float *restrict c, const float *restrict d,
                          float beta, uint32_t N, uint32_t m0, uint32_t m1,
                          uint32_t c_row_stride, uint32_t d_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict cr = c + (size_t)i * c_row_stride;
    const float *dr = d + (size_t)i * d_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      cr[j] = beta * dr[j];
  }
}

MAT2_SIMD
static void ewScaleInPlaceScalar(float *c, float beta, uint32_t N, uint32_t m0,
                                 uint32_t m1, uint32_t c_row_stride) {
  if (m0 >= m1 || N == 0)
    return;
  if (c_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    float *cr = c + off;
    for (size_t j = 0; j < count; ++j)
      cr[j] *= beta;
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    float *cr = c + (size_t)i * c_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      cr[j] *= beta;
  }
}

MAT2_SIMD
static void ewFillScalar(float *c, float value, uint32_t N, uint32_t m0,
                         uint32_t m1, uint32_t c_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *cr = c + (size_t)i * c_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      cr[j] = value;
  }
}

void mat2EwAddContiguous(float *restrict c, const float *restrict a,
                         const float *restrict b, uint32_t N, uint32_t m0,
                         uint32_t m1, uint32_t c_row_stride,
                         uint32_t a_row_stride, uint32_t b_row_stride,
                         int use_nt) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwAddAvx2(c, a, b, N, m0, m1, c_row_stride, a_row_stride, b_row_stride,
                  use_nt);
    return;
  }
#endif
  (void)use_nt;
  ewAddScalar(c, a, b, N, m0, m1, c_row_stride, a_row_stride, b_row_stride);
}

void mat2EwAddInPlaceContiguous(float *restrict a, const float *restrict b,
                                uint32_t N, uint32_t m0, uint32_t m1,
                                uint32_t a_row_stride, uint32_t b_row_stride) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwAddInPlaceAvx2(a, b, N, m0, m1, a_row_stride, b_row_stride);
    return;
  }
#endif
  ewAddInPlaceScalar(a, b, N, m0, m1, a_row_stride, b_row_stride);
}

void mat2EwAxpyContiguous(float *restrict y, const float *restrict x,
                          float alpha, uint32_t N, uint32_t m0, uint32_t m1,
                          uint32_t y_row_stride, uint32_t x_row_stride) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwAxpyAvx2(y, x, alpha, N, m0, m1, y_row_stride, x_row_stride);
    return;
  }
#endif
  ewAxpyScalar(y, x, alpha, N, m0, m1, y_row_stride, x_row_stride);
}

void mat2EwScaleContiguous(float *restrict c, const float *restrict d,
                           float beta, uint32_t N, uint32_t m0, uint32_t m1,
                           uint32_t c_row_stride, uint32_t d_row_stride,
                           int use_nt) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwScaleAvx2(c, d, beta, N, m0, m1, c_row_stride, d_row_stride, use_nt);
    return;
  }
#endif
  (void)use_nt;
  ewScaleScalar(c, d, beta, N, m0, m1, c_row_stride, d_row_stride);
}

void mat2EwScaleInPlaceContiguous(float *c, float beta, uint32_t N, uint32_t m0,
                                  uint32_t m1, uint32_t c_row_stride) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwScaleInPlaceAvx2(c, beta, N, m0, m1, c_row_stride);
    return;
  }
#endif
  ewScaleInPlaceScalar(c, beta, N, m0, m1, c_row_stride);
}

void mat2EwFillContiguous(float *c, float value, uint32_t N, uint32_t m0,
                          uint32_t m1, uint32_t c_row_stride, int use_nt) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwFillAvx2(c, value, N, m0, m1, c_row_stride, use_nt);
    return;
  }
#endif
  (void)use_nt;
  ewFillScalar(c, value, N, m0, m1, c_row_stride);
}

void mat2EwCopyNtContiguous(float *restrict dst, const float *restrict src,
                            uint32_t N, uint32_t m0, uint32_t m1,
                            uint32_t dst_row_stride, uint32_t src_row_stride) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwCopyNtAvx2(dst, src, N, m0, m1, dst_row_stride, src_row_stride);
    return;
  }
#endif
  mat2EwCopyContiguous(dst, src, N, m0, m1, dst_row_stride, src_row_stride, 0);
}

static void
ewCopyTransposedScalar(float *restrict dst, const float *restrict src,
                       uint32_t N, uint32_t m0, uint32_t m1,
                       uint32_t dst_row_stride, uint32_t dst_col_stride,
                       uint32_t src_row_stride, uint32_t src_col_stride) {
  if (m0 >= m1 || N == 0)
    return;
  float tile[MAT2_TRANSPOSE_TILE][MAT2_TRANSPOSE_TILE + 1u];
  if (dst_col_stride == 1 && src_row_stride == 1) {
    for (uint32_t ib = m0; ib < m1;) {
      const uint32_t bi =
          (m1 - ib) < MAT2_TRANSPOSE_TILE ? (m1 - ib) : MAT2_TRANSPOSE_TILE;
      for (uint32_t jb = 0; jb < N;) {
        const uint32_t bj =
            (N - jb) < MAT2_TRANSPOSE_TILE ? (N - jb) : MAT2_TRANSPOSE_TILE;
        for (uint32_t jj = 0; jj < bj; ++jj) {
          const float *s = src + (size_t)(jb + jj) * src_col_stride + ib;
          for (uint32_t ii = 0; ii < bi; ++ii)
            tile[jj][ii] = s[ii];
        }
        for (uint32_t ii = 0; ii < bi; ++ii) {
          float *d = dst + (size_t)(ib + ii) * dst_row_stride + jb;
          for (uint32_t jj = 0; jj < bj; ++jj)
            d[jj] = tile[jj][ii];
        }
        jb += bj;
      }
      ib += bi;
    }
  } else if (dst_row_stride == 1 && src_col_stride == 1) {
    for (uint32_t ib = m0; ib < m1;) {
      const uint32_t bi =
          (m1 - ib) < MAT2_TRANSPOSE_TILE ? (m1 - ib) : MAT2_TRANSPOSE_TILE;
      for (uint32_t jb = 0; jb < N;) {
        const uint32_t bj =
            (N - jb) < MAT2_TRANSPOSE_TILE ? (N - jb) : MAT2_TRANSPOSE_TILE;
        for (uint32_t ii = 0; ii < bi; ++ii) {
          const float *s = src + (size_t)(ib + ii) * src_row_stride + jb;
          for (uint32_t jj = 0; jj < bj; ++jj)
            tile[ii][jj] = s[jj];
        }
        for (uint32_t jj = 0; jj < bj; ++jj) {
          float *d = dst + (size_t)(jb + jj) * dst_col_stride + ib;
          for (uint32_t ii = 0; ii < bi; ++ii)
            d[ii] = tile[ii][jj];
        }
        jb += bj;
      }
      ib += bi;
    }
  } else {
    mat2EwCopyStrided(dst, src, N, m0, m1, dst_row_stride, dst_col_stride,
                      src_row_stride, src_col_stride);
  }
}

static void ewTransposeSquareInPlaceBlockRowScalar(float *p, uint32_t N,
                                                   uint32_t rs, uint32_t br) {
  if (N == 0 || br >= mat2_ceil_div_u32(N, MAT2_TRANSPOSE_TILE))
    return;
  float tile_a[MAT2_TRANSPOSE_TILE][MAT2_TRANSPOSE_TILE + 1u];
  float tile_b[MAT2_TRANSPOSE_TILE][MAT2_TRANSPOSE_TILE + 1u];
  const uint32_t ib = br * MAT2_TRANSPOSE_TILE;
  const uint32_t bi =
      (N - ib) < MAT2_TRANSPOSE_TILE ? (N - ib) : MAT2_TRANSPOSE_TILE;

  for (uint32_t ii = 0; ii < bi; ++ii) {
    float *row_i = p + (size_t)(ib + ii) * rs;
    for (uint32_t jj = ii + 1u; jj < bi; ++jj) {
      float *row_j = p + (size_t)(ib + jj) * rs;
      float tmp = row_i[ib + jj];
      row_i[ib + jj] = row_j[ib + ii];
      row_j[ib + ii] = tmp;
    }
  }
  for (uint32_t jb = ib + bi; jb < N;) {
    const uint32_t bj =
        (N - jb) < MAT2_TRANSPOSE_TILE ? (N - jb) : MAT2_TRANSPOSE_TILE;
    for (uint32_t ii = 0; ii < bi; ++ii) {
      const float *src_a = p + (size_t)(ib + ii) * rs + jb;
      for (uint32_t jj = 0; jj < bj; ++jj)
        tile_a[ii][jj] = src_a[jj];
    }
    for (uint32_t jj = 0; jj < bj; ++jj) {
      const float *src_b = p + (size_t)(jb + jj) * rs + ib;
      for (uint32_t ii = 0; ii < bi; ++ii)
        tile_b[jj][ii] = src_b[ii];
    }
    for (uint32_t ii = 0; ii < bi; ++ii) {
      float *dst_a = p + (size_t)(ib + ii) * rs + jb;
      for (uint32_t jj = 0; jj < bj; ++jj)
        dst_a[jj] = tile_b[jj][ii];
    }
    for (uint32_t jj = 0; jj < bj; ++jj) {
      float *dst_b = p + (size_t)(jb + jj) * rs + ib;
      for (uint32_t ii = 0; ii < bi; ++ii)
        dst_b[ii] = tile_a[ii][jj];
    }
    jb += bj;
  }
}

void mat2EwCopyTransposed(float *restrict dst, const float *restrict src,
                          uint32_t N, uint32_t m0, uint32_t m1,
                          uint32_t dst_row_stride, uint32_t dst_col_stride,
                          uint32_t src_row_stride, uint32_t src_col_stride,
                          int use_nt) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwCopyTransposedAvx2(dst, src, N, m0, m1, dst_row_stride,
                             dst_col_stride, src_row_stride, src_col_stride,
                             use_nt);
    return;
  }
#endif
  (void)use_nt;
  ewCopyTransposedScalar(dst, src, N, m0, m1, dst_row_stride, dst_col_stride,
                         src_row_stride, src_col_stride);
}

void mat2EwTransposeSquareInPlaceBlockRow(float *p, uint32_t N, uint32_t rs,
                                          uint32_t br) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwTransposeSquareInPlaceBlockRowAvx2(p, N, rs, br);
    return;
  }
#endif
  ewTransposeSquareInPlaceBlockRowScalar(p, N, rs, br);
}

#else
typedef int mat2_ew_scalar_unused_tu;
#endif
