#include "kernels/ew_kernel.h"

#if !MAT2_HAVE_NEON && !MAT2_HAVE_AVX2_STATIC
#include <assert.h>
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
static void ewSubScalar(float *restrict c, const float *restrict a,
                        const float *restrict b, uint32_t N, uint32_t m0,
                        uint32_t m1, uint32_t c_row_stride,
                        uint32_t a_row_stride, uint32_t b_row_stride) {
  if (m0 >= m1 || N == 0)
    return;
  if (c_row_stride == N && a_row_stride == N && b_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    float *restrict cr = c + off;
    const float *ar = a + off;
    const float *br = b + off;
    for (size_t j = 0; j < count; ++j)
      cr[j] = ar[j] - br[j];
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict cr = c + (size_t)i * c_row_stride;
    const float *ar = a + (size_t)i * a_row_stride;
    const float *br = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      cr[j] = ar[j] - br[j];
  }
}

MAT2_SIMD
static void ewSubInPlaceScalar(float *restrict a, const float *restrict b,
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
      ar[j] -= br[j];
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict ar = a + (size_t)i * a_row_stride;
    const float *br = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      ar[j] -= br[j];
  }
}

MAT2_SIMD
static void ewMulScalar(float *restrict c, const float *restrict a,
                        const float *restrict b, uint32_t N, uint32_t m0,
                        uint32_t m1, uint32_t c_row_stride,
                        uint32_t a_row_stride, uint32_t b_row_stride) {
  if (m0 >= m1 || N == 0)
    return;
  if (c_row_stride == N && a_row_stride == N && b_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    float *restrict cr = c + off;
    const float *ar = a + off;
    const float *br = b + off;
    for (size_t j = 0; j < count; ++j)
      cr[j] = ar[j] * br[j];
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict cr = c + (size_t)i * c_row_stride;
    const float *ar = a + (size_t)i * a_row_stride;
    const float *br = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      cr[j] = ar[j] * br[j];
  }
}

MAT2_SIMD
static void ewMulInPlaceScalar(float *restrict a, const float *restrict b,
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
      ar[j] *= br[j];
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict ar = a + (size_t)i * a_row_stride;
    const float *br = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      ar[j] *= br[j];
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

void mat2EwSubContiguous(float *restrict c, const float *restrict a,
                         const float *restrict b, uint32_t N, uint32_t m0,
                         uint32_t m1, uint32_t c_row_stride,
                         uint32_t a_row_stride, uint32_t b_row_stride,
                         int use_nt) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwSubAvx2(c, a, b, N, m0, m1, c_row_stride, a_row_stride, b_row_stride,
                  use_nt);
    return;
  }
#endif
  (void)use_nt;
  ewSubScalar(c, a, b, N, m0, m1, c_row_stride, a_row_stride, b_row_stride);
}

void mat2EwSubInPlaceContiguous(float *restrict a, const float *restrict b,
                                uint32_t N, uint32_t m0, uint32_t m1,
                                uint32_t a_row_stride, uint32_t b_row_stride) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwSubInPlaceAvx2(a, b, N, m0, m1, a_row_stride, b_row_stride);
    return;
  }
#endif
  ewSubInPlaceScalar(a, b, N, m0, m1, a_row_stride, b_row_stride);
}

void mat2EwMulContiguous(float *restrict c, const float *restrict a,
                         const float *restrict b, uint32_t N, uint32_t m0,
                         uint32_t m1, uint32_t c_row_stride,
                         uint32_t a_row_stride, uint32_t b_row_stride,
                         int use_nt) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwMulAvx2(c, a, b, N, m0, m1, c_row_stride, a_row_stride, b_row_stride,
                  use_nt);
    return;
  }
#endif
  (void)use_nt;
  ewMulScalar(c, a, b, N, m0, m1, c_row_stride, a_row_stride, b_row_stride);
}

void mat2EwMulInPlaceContiguous(float *restrict a, const float *restrict b,
                                uint32_t N, uint32_t m0, uint32_t m1,
                                uint32_t a_row_stride, uint32_t b_row_stride) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwMulInPlaceAvx2(a, b, N, m0, m1, a_row_stride, b_row_stride);
    return;
  }
#endif
  ewMulInPlaceScalar(a, b, N, m0, m1, a_row_stride, b_row_stride);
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

// ======================= Col / Scalar Broadcast =============================

MAT2_SIMD
static void ewAddColScalar(float *restrict c, const float *restrict v,
                           const float *restrict s, uint32_t N, uint32_t m0,
                           uint32_t m1, uint32_t c_rs, uint32_t v_rs,
                           uint32_t s_rs) {
  if (m0 >= m1 || N == 0)
    return;
  if (s_rs == 0u && c_rs == N && v_rs == N) {
    const float sv = s[0];
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    float *restrict cr = c + off;
    const float *vr = v + off;
    for (size_t j = 0; j < count; ++j)
      cr[j] = vr[j] + sv;
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict cr = c + (size_t)i * c_rs;
    const float *vr = v + (size_t)i * v_rs;
    const float sv = s[(size_t)i * s_rs];
    for (uint32_t j = 0; j < N; ++j)
      cr[j] = vr[j] + sv;
  }
}

MAT2_SIMD
static void ewSubColScalar(float *restrict c, const float *restrict v,
                           const float *restrict s, uint32_t N, uint32_t m0,
                           uint32_t m1, uint32_t c_rs, uint32_t v_rs,
                           uint32_t s_rs, int reverse) {
  if (m0 >= m1 || N == 0)
    return;
  if (!reverse) {
    if (s_rs == 0u && c_rs == N && v_rs == N) {
      const float sv = s[0];
      const size_t off = (size_t)m0 * (size_t)N;
      const size_t count = (size_t)(m1 - m0) * (size_t)N;
      float *restrict cr = c + off;
      const float *vr = v + off;
      for (size_t j = 0; j < count; ++j)
        cr[j] = vr[j] - sv;
      return;
    }
    for (uint32_t i = m0; i < m1; ++i) {
      float *restrict cr = c + (size_t)i * c_rs;
      const float *vr = v + (size_t)i * v_rs;
      const float sv = s[(size_t)i * s_rs];
      for (uint32_t j = 0; j < N; ++j)
        cr[j] = vr[j] - sv;
    }
  } else {
    if (s_rs == 0u && c_rs == N && v_rs == N) {
      const float sv = s[0];
      const size_t off = (size_t)m0 * (size_t)N;
      const size_t count = (size_t)(m1 - m0) * (size_t)N;
      float *restrict cr = c + off;
      const float *vr = v + off;
      for (size_t j = 0; j < count; ++j)
        cr[j] = sv - vr[j];
      return;
    }
    for (uint32_t i = m0; i < m1; ++i) {
      float *restrict cr = c + (size_t)i * c_rs;
      const float *vr = v + (size_t)i * v_rs;
      const float sv = s[(size_t)i * s_rs];
      for (uint32_t j = 0; j < N; ++j)
        cr[j] = sv - vr[j];
    }
  }
}

MAT2_SIMD
static void ewMulColScalar(float *restrict c, const float *restrict v,
                           const float *restrict s, uint32_t N, uint32_t m0,
                           uint32_t m1, uint32_t c_rs, uint32_t v_rs,
                           uint32_t s_rs) {
  if (m0 >= m1 || N == 0)
    return;
  if (s_rs == 0u && c_rs == N && v_rs == N) {
    const float sv = s[0];
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    float *restrict cr = c + off;
    const float *vr = v + off;
    for (size_t j = 0; j < count; ++j)
      cr[j] = vr[j] * sv;
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict cr = c + (size_t)i * c_rs;
    const float *vr = v + (size_t)i * v_rs;
    const float sv = s[(size_t)i * s_rs];
    for (uint32_t j = 0; j < N; ++j)
      cr[j] = vr[j] * sv;
  }
}

MAT2_SIMD
static void ewAddInPlaceColScalar(float *restrict a, const float *restrict s,
                                  uint32_t N, uint32_t m0, uint32_t m1,
                                  uint32_t a_rs, uint32_t s_rs) {
  if (m0 >= m1 || N == 0)
    return;
  if (s_rs == 0u && a_rs == N) {
    const float sv = s[0];
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    float *restrict ar = a + off;
    for (size_t j = 0; j < count; ++j)
      ar[j] += sv;
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict ar = a + (size_t)i * a_rs;
    const float sv = s[(size_t)i * s_rs];
    for (uint32_t j = 0; j < N; ++j)
      ar[j] += sv;
  }
}

MAT2_SIMD
static void ewSubInPlaceColScalar(float *restrict a, const float *restrict s,
                                  uint32_t N, uint32_t m0, uint32_t m1,
                                  uint32_t a_rs, uint32_t s_rs) {
  if (m0 >= m1 || N == 0)
    return;
  if (s_rs == 0u && a_rs == N) {
    const float sv = s[0];
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    float *restrict ar = a + off;
    for (size_t j = 0; j < count; ++j)
      ar[j] -= sv;
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict ar = a + (size_t)i * a_rs;
    const float sv = s[(size_t)i * s_rs];
    for (uint32_t j = 0; j < N; ++j)
      ar[j] -= sv;
  }
}

MAT2_SIMD
static void ewMulInPlaceColScalar(float *restrict a, const float *restrict s,
                                  uint32_t N, uint32_t m0, uint32_t m1,
                                  uint32_t a_rs, uint32_t s_rs) {
  if (m0 >= m1 || N == 0)
    return;
  if (s_rs == 0u && a_rs == N) {
    const float sv = s[0];
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    float *restrict ar = a + off;
    for (size_t j = 0; j < count; ++j)
      ar[j] *= sv;
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict ar = a + (size_t)i * a_rs;
    const float sv = s[(size_t)i * s_rs];
    for (uint32_t j = 0; j < N; ++j)
      ar[j] *= sv;
  }
}

MAT2_SIMD
static void ewAxpyColScalar(float *restrict y, const float *restrict x,
                            float alpha, uint32_t N, uint32_t m0, uint32_t m1,
                            uint32_t y_rs, uint32_t x_rs) {
  if (m0 >= m1 || N == 0)
    return;
  if (x_rs == 0u && y_rs == N) {
    const float xv = x[0];
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    float *restrict yr = y + off;
    for (size_t j = 0; j < count; ++j)
      yr[j] += alpha * xv;
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict yr = y + (size_t)i * y_rs;
    const float xv = x[(size_t)i * x_rs];
    for (uint32_t j = 0; j < N; ++j)
      yr[j] += alpha * xv;
  }
}

MAT2_SIMD
static void ewBinaryColColScalar(float *restrict c, const float *restrict a,
                                 const float *restrict b, uint32_t N,
                                 uint32_t m0, uint32_t m1, uint32_t c_rs,
                                 uint32_t a_rs, uint32_t b_rs, int op) {
  if (m0 >= m1 || N == 0)
    return;
  assert(op >= 0 && op <= 2);
  if (a_rs == 0u && b_rs == 0u && c_rs == N) {
    const float av = a[0];
    const float bv = b[0];
    const float val =
        (op == 0) ? (av + bv) : ((op == 1) ? (av - bv) : (av * bv));
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    float *restrict cr = c + off;
    for (size_t j = 0; j < count; ++j)
      cr[j] = val;
    return;
  }
  if (op == 0) {
    for (uint32_t i = m0; i < m1; ++i) {
      const float val = a[(size_t)i * a_rs] + b[(size_t)i * b_rs];
      float *restrict cr = c + (size_t)i * c_rs;
      for (uint32_t j = 0; j < N; ++j)
        cr[j] = val;
    }
  } else if (op == 1) {
    for (uint32_t i = m0; i < m1; ++i) {
      const float val = a[(size_t)i * a_rs] - b[(size_t)i * b_rs];
      float *restrict cr = c + (size_t)i * c_rs;
      for (uint32_t j = 0; j < N; ++j)
        cr[j] = val;
    }
  } else {
    for (uint32_t i = m0; i < m1; ++i) {
      const float val = a[(size_t)i * a_rs] * b[(size_t)i * b_rs];
      float *restrict cr = c + (size_t)i * c_rs;
      for (uint32_t j = 0; j < N; ++j)
        cr[j] = val;
    }
  }
}

void mat2EwAddColContiguous(float *restrict c, const float *restrict v,
                            const float *restrict s, uint32_t N, uint32_t m0,
                            uint32_t m1, uint32_t c_rs, uint32_t v_rs,
                            uint32_t s_rs, int use_nt) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwAddColAvx2(c, v, s, N, m0, m1, c_rs, v_rs, s_rs, use_nt);
    return;
  }
#endif
  (void)use_nt;
  ewAddColScalar(c, v, s, N, m0, m1, c_rs, v_rs, s_rs);
}

void mat2EwSubColContiguous(float *restrict c, const float *restrict v,
                            const float *restrict s, uint32_t N, uint32_t m0,
                            uint32_t m1, uint32_t c_rs, uint32_t v_rs,
                            uint32_t s_rs, int reverse, int use_nt) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwSubColAvx2(c, v, s, N, m0, m1, c_rs, v_rs, s_rs, reverse, use_nt);
    return;
  }
#endif
  (void)use_nt;
  ewSubColScalar(c, v, s, N, m0, m1, c_rs, v_rs, s_rs, reverse);
}

void mat2EwMulColContiguous(float *restrict c, const float *restrict v,
                            const float *restrict s, uint32_t N, uint32_t m0,
                            uint32_t m1, uint32_t c_rs, uint32_t v_rs,
                            uint32_t s_rs, int use_nt) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwMulColAvx2(c, v, s, N, m0, m1, c_rs, v_rs, s_rs, use_nt);
    return;
  }
#endif
  (void)use_nt;
  ewMulColScalar(c, v, s, N, m0, m1, c_rs, v_rs, s_rs);
}

void mat2EwAddInPlaceColContiguous(float *restrict a, const float *restrict s,
                                   uint32_t N, uint32_t m0, uint32_t m1,
                                   uint32_t a_rs, uint32_t s_rs) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwAddInPlaceColAvx2(a, s, N, m0, m1, a_rs, s_rs);
    return;
  }
#endif
  ewAddInPlaceColScalar(a, s, N, m0, m1, a_rs, s_rs);
}

void mat2EwSubInPlaceColContiguous(float *restrict a, const float *restrict s,
                                   uint32_t N, uint32_t m0, uint32_t m1,
                                   uint32_t a_rs, uint32_t s_rs) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwSubInPlaceColAvx2(a, s, N, m0, m1, a_rs, s_rs);
    return;
  }
#endif
  ewSubInPlaceColScalar(a, s, N, m0, m1, a_rs, s_rs);
}

void mat2EwMulInPlaceColContiguous(float *restrict a, const float *restrict s,
                                   uint32_t N, uint32_t m0, uint32_t m1,
                                   uint32_t a_rs, uint32_t s_rs) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwMulInPlaceColAvx2(a, s, N, m0, m1, a_rs, s_rs);
    return;
  }
#endif
  ewMulInPlaceColScalar(a, s, N, m0, m1, a_rs, s_rs);
}

void mat2EwAxpyColContiguous(float *restrict y, const float *restrict x,
                             float alpha, uint32_t N, uint32_t m0, uint32_t m1,
                             uint32_t y_rs, uint32_t x_rs) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwAxpyColAvx2(y, x, alpha, N, m0, m1, y_rs, x_rs);
    return;
  }
#endif
  ewAxpyColScalar(y, x, alpha, N, m0, m1, y_rs, x_rs);
}

void mat2EwBinaryColColContiguous(float *restrict c, const float *restrict a,
                                  const float *restrict b, uint32_t N,
                                  uint32_t m0, uint32_t m1, uint32_t c_rs,
                                  uint32_t a_rs, uint32_t b_rs, int op,
                                  int use_nt) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwBinaryColColAvx2(c, a, b, N, m0, m1, c_rs, a_rs, b_rs, op, use_nt);
    return;
  }
#endif
  (void)use_nt;
  ewBinaryColColScalar(c, a, b, N, m0, m1, c_rs, a_rs, b_rs, op);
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

// =============================== Reductions =================================

MAT2_SIMD
static double ewSum1DScalar(const float *x, size_t count) {
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
  size_t j = 0u;
  for (; j + 4u <= count; j += 4u) {
    s0 += (double)x[j + 0u];
    s1 += (double)x[j + 1u];
    s2 += (double)x[j + 2u];
    s3 += (double)x[j + 3u];
  }
  double total = (s0 + s1) + (s2 + s3);
  for (; j < count; ++j)
    total += (double)x[j];
  return total;
}

static float ewMax1DScalar(const float *x, size_t count) {
  assert(count > 0);
  float best = x[0];
  if (best != best)
    return best;
  for (size_t j = 1u; j < count; ++j) {
    float v = x[j];
    if (v != v)
      return v;
    if (v > best)
      best = v;
  }
  return best;
}

static uint32_t ewArgmax1DScalar(const float *x, uint32_t count) {
  assert(count > 0);
  float best = x[0];
  if (best != best)
    return 0u;
  uint32_t best_idx = 0u;
  for (uint32_t j = 1u; j < count; ++j) {
    float v = x[j];
    if (v != v)
      return j;
    if (v > best) {
      best = v;
      best_idx = j;
    }
  }
  return best_idx;
}

MAT2_SIMD
static void ewColSumScalar(double *restrict acc, const float *restrict src,
                           uint32_t width, uint32_t m0, uint32_t m1,
                           uint32_t src_row_stride) {
  if (m0 >= m1 || width == 0u)
    return;
  for (uint32_t i = m0; i < m1; ++i) {
    const float *row = src + (size_t)i * src_row_stride;
    for (uint32_t j = 0u; j < width; ++j)
      acc[j] += (double)row[j];
  }
}

static void ewColMaxScalar(float *restrict best, const float *restrict src,
                           uint32_t width, uint32_t m0, uint32_t m1,
                           uint32_t src_row_stride) {
  if (m0 >= m1 || width == 0u)
    return;
  for (uint32_t i = m0; i < m1; ++i) {
    const float *row = src + (size_t)i * src_row_stride;
    for (uint32_t j = 0u; j < width; ++j) {
      float b = best[j];
      float v = row[j];
      if (b == b && (v > b || v != v))
        best[j] = v;
    }
  }
}

static void ewColArgmaxScalar(float *restrict best, uint32_t *restrict idx,
                              const float *restrict src, uint32_t width,
                              uint32_t m0, uint32_t m1,
                              uint32_t src_row_stride) {
  if (m0 >= m1 || width == 0u)
    return;
  for (uint32_t i = m0; i < m1; ++i) {
    const float *row = src + (size_t)i * src_row_stride;
    for (uint32_t j = 0u; j < width; ++j) {
      float b = best[j];
      float v = row[j];
      if (b == b && (v > b || v != v)) {
        best[j] = v;
        idx[j] = i;
      }
    }
  }
}

double mat2EwSum1D(const float *x, size_t count) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma())
    return mat2EwSum1DAvx2(x, count);
#endif
  return ewSum1DScalar(x, count);
}

float mat2EwMax1D(const float *x, size_t count) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma())
    return mat2EwMax1DAvx2(x, count);
#endif
  return ewMax1DScalar(x, count);
}

uint32_t mat2EwArgmax1D(const float *x, uint32_t count) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma())
    return mat2EwArgmax1DAvx2(x, count);
#endif
  return ewArgmax1DScalar(x, count);
}

void mat2EwColSumContiguous(double *restrict acc, const float *restrict src,
                            uint32_t width, uint32_t m0, uint32_t m1,
                            uint32_t src_row_stride) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwColSumAvx2(acc, src, width, m0, m1, src_row_stride);
    return;
  }
#endif
  ewColSumScalar(acc, src, width, m0, m1, src_row_stride);
}

void mat2EwColMaxContiguous(float *restrict best, const float *restrict src,
                            uint32_t width, uint32_t m0, uint32_t m1,
                            uint32_t src_row_stride) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwColMaxAvx2(best, src, width, m0, m1, src_row_stride);
    return;
  }
#endif
  ewColMaxScalar(best, src, width, m0, m1, src_row_stride);
}

void mat2EwColArgmaxContiguous(float *restrict best, uint32_t *restrict idx,
                               const float *restrict src, uint32_t width,
                               uint32_t m0, uint32_t m1,
                               uint32_t src_row_stride) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwColArgmaxAvx2(best, idx, src, width, m0, m1, src_row_stride);
    return;
  }
#endif
  ewColArgmaxScalar(best, idx, src, width, m0, m1, src_row_stride);
}

#else
typedef int mat2_ew_scalar_unused_tu;
#endif
