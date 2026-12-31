#include "kernels/ew_kernel.h"

#if MAT2_HAVE_NEON
#include <arm_neon.h>
#include <assert.h>
#include <stddef.h>

#if defined(__clang__) && defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_store)
#define MAT2_NEON_HAVE_CLANG_NT 1
#endif
#endif

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define MAT2_NEON_IN_SANITIZER 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define MAT2_NEON_IN_SANITIZER 1
#endif
#endif

// Stream 16 contiguous floats (64B) via non-temporal stores (`stnp q, q`).
// Caller must ensure `((uintptr_t)d & 15u) == 0u`.
static inline void neon_stream_store_16(float *d, float32x4_t v0,
                                        float32x4_t v1, float32x4_t v2,
                                        float32x4_t v3) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__aarch64__) &&       \
    !defined(MAT2_NEON_IN_SANITIZER)
  __asm__ __volatile__("stnp %q0, %q1, [%2]"
                       :
                       : "w"(v0), "w"(v1), "r"(d)
                       : "memory");
  __asm__ __volatile__("stnp %q0, %q1, [%2, #32]"
                       :
                       : "w"(v2), "w"(v3), "r"(d)
                       : "memory");
#elif defined(MAT2_NEON_HAVE_CLANG_NT)
  float32x4_t *dv = (float32x4_t *)(void *)d;
  __builtin_nontemporal_store(v0, dv + 0u);
  __builtin_nontemporal_store(v1, dv + 1u);
  __builtin_nontemporal_store(v2, dv + 2u);
  __builtin_nontemporal_store(v3, dv + 3u);
#else
  vst1q_f32(d + 0u, v0);
  vst1q_f32(d + 4u, v1);
  vst1q_f32(d + 8u, v2);
  vst1q_f32(d + 12u, v3);
#endif
}

static inline void neon_ew_add_1d(float *restrict cr, const float *restrict ar,
                                  const float *restrict br, size_t count,
                                  int use_nt) {
  size_t j = 0;
  if (use_nt && count >= 32u && (((uintptr_t)cr & 3u) == 0u)) {
    const size_t peel = (8u - (size_t)(((uintptr_t)cr >> 2) & 7u)) & 7u;
    for (; j < peel; ++j)
      cr[j] = ar[j] + br[j];
    for (; j + 16u <= count; j += 16u) {
      float32x4_t v0 =
          vaddq_f32(vld1q_f32(ar + j + 0u), vld1q_f32(br + j + 0u));
      float32x4_t v1 =
          vaddq_f32(vld1q_f32(ar + j + 4u), vld1q_f32(br + j + 4u));
      float32x4_t v2 =
          vaddq_f32(vld1q_f32(ar + j + 8u), vld1q_f32(br + j + 8u));
      float32x4_t v3 =
          vaddq_f32(vld1q_f32(ar + j + 12u), vld1q_f32(br + j + 12u));
      neon_stream_store_16(cr + j, v0, v1, v2, v3);
    }
  } else {
    for (; j + 16u <= count; j += 16u) {
      vst1q_f32(cr + j + 0u,
                vaddq_f32(vld1q_f32(ar + j + 0u), vld1q_f32(br + j + 0u)));
      vst1q_f32(cr + j + 4u,
                vaddq_f32(vld1q_f32(ar + j + 4u), vld1q_f32(br + j + 4u)));
      vst1q_f32(cr + j + 8u,
                vaddq_f32(vld1q_f32(ar + j + 8u), vld1q_f32(br + j + 8u)));
      vst1q_f32(cr + j + 12u,
                vaddq_f32(vld1q_f32(ar + j + 12u), vld1q_f32(br + j + 12u)));
    }
  }
  for (; j + 4u <= count; j += 4u)
    vst1q_f32(cr + j, vaddq_f32(vld1q_f32(ar + j), vld1q_f32(br + j)));
  for (; j < count; ++j)
    cr[j] = ar[j] + br[j];
}

void mat2EwAddContiguous(float *restrict c, const float *restrict a,
                         const float *restrict b, uint32_t N, uint32_t m0,
                         uint32_t m1, uint32_t c_row_stride,
                         uint32_t a_row_stride, uint32_t b_row_stride,
                         int use_nt) {
  if (m0 >= m1 || N == 0)
    return;
  if (c_row_stride == N && a_row_stride == N && b_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t total = (size_t)(m1 - m0) * (size_t)N;
    neon_ew_add_1d(c + off, a + off, b + off, total, use_nt);
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    neon_ew_add_1d(c + (size_t)i * c_row_stride, a + (size_t)i * a_row_stride,
                   b + (size_t)i * b_row_stride, (size_t)N, use_nt);
  }
}

static inline void neon_ew_add_in_place_1d(float *restrict ar, const float *br,
                                           size_t count) {
  size_t j = 0;
  for (; j + 16u <= count; j += 16u) {
    vst1q_f32(ar + j + 0u,
              vaddq_f32(vld1q_f32(ar + j + 0u), vld1q_f32(br + j + 0u)));
    vst1q_f32(ar + j + 4u,
              vaddq_f32(vld1q_f32(ar + j + 4u), vld1q_f32(br + j + 4u)));
    vst1q_f32(ar + j + 8u,
              vaddq_f32(vld1q_f32(ar + j + 8u), vld1q_f32(br + j + 8u)));
    vst1q_f32(ar + j + 12u,
              vaddq_f32(vld1q_f32(ar + j + 12u), vld1q_f32(br + j + 12u)));
  }
  for (; j + 4u <= count; j += 4u)
    vst1q_f32(ar + j, vaddq_f32(vld1q_f32(ar + j), vld1q_f32(br + j)));
  for (; j < count; ++j)
    ar[j] += br[j];
}

void mat2EwAddInPlaceContiguous(float *restrict a, const float *restrict b,
                                uint32_t N, uint32_t m0, uint32_t m1,
                                uint32_t a_row_stride, uint32_t b_row_stride) {
  if (m0 >= m1 || N == 0)
    return;
  if (a_row_stride == N && b_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    neon_ew_add_in_place_1d(a + off, b + off, count);
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    neon_ew_add_in_place_1d(a + (size_t)i * a_row_stride,
                            b + (size_t)i * b_row_stride, (size_t)N);
  }
}

static inline void neon_ew_sub_1d(float *restrict cr, const float *restrict ar,
                                  const float *restrict br, size_t count,
                                  int use_nt) {
  size_t j = 0;
  if (use_nt && count >= 32u && (((uintptr_t)cr & 3u) == 0u)) {
    const size_t peel = (8u - (size_t)(((uintptr_t)cr >> 2) & 7u)) & 7u;
    for (; j < peel; ++j)
      cr[j] = ar[j] - br[j];
    for (; j + 16u <= count; j += 16u) {
      float32x4_t v0 =
          vsubq_f32(vld1q_f32(ar + j + 0u), vld1q_f32(br + j + 0u));
      float32x4_t v1 =
          vsubq_f32(vld1q_f32(ar + j + 4u), vld1q_f32(br + j + 4u));
      float32x4_t v2 =
          vsubq_f32(vld1q_f32(ar + j + 8u), vld1q_f32(br + j + 8u));
      float32x4_t v3 =
          vsubq_f32(vld1q_f32(ar + j + 12u), vld1q_f32(br + j + 12u));
      neon_stream_store_16(cr + j, v0, v1, v2, v3);
    }
  } else {
    for (; j + 16u <= count; j += 16u) {
      vst1q_f32(cr + j + 0u,
                vsubq_f32(vld1q_f32(ar + j + 0u), vld1q_f32(br + j + 0u)));
      vst1q_f32(cr + j + 4u,
                vsubq_f32(vld1q_f32(ar + j + 4u), vld1q_f32(br + j + 4u)));
      vst1q_f32(cr + j + 8u,
                vsubq_f32(vld1q_f32(ar + j + 8u), vld1q_f32(br + j + 8u)));
      vst1q_f32(cr + j + 12u,
                vsubq_f32(vld1q_f32(ar + j + 12u), vld1q_f32(br + j + 12u)));
    }
  }
  for (; j + 4u <= count; j += 4u)
    vst1q_f32(cr + j, vsubq_f32(vld1q_f32(ar + j), vld1q_f32(br + j)));
  for (; j < count; ++j)
    cr[j] = ar[j] - br[j];
}

void mat2EwSubContiguous(float *restrict c, const float *restrict a,
                         const float *restrict b, uint32_t N, uint32_t m0,
                         uint32_t m1, uint32_t c_row_stride,
                         uint32_t a_row_stride, uint32_t b_row_stride,
                         int use_nt) {
  if (m0 >= m1 || N == 0)
    return;
  if (c_row_stride == N && a_row_stride == N && b_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t total = (size_t)(m1 - m0) * (size_t)N;
    neon_ew_sub_1d(c + off, a + off, b + off, total, use_nt);
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    neon_ew_sub_1d(c + (size_t)i * c_row_stride, a + (size_t)i * a_row_stride,
                   b + (size_t)i * b_row_stride, (size_t)N, use_nt);
  }
}

static inline void neon_ew_sub_in_place_1d(float *restrict ar, const float *br,
                                           size_t count) {
  size_t j = 0;
  for (; j + 16u <= count; j += 16u) {
    vst1q_f32(ar + j + 0u,
              vsubq_f32(vld1q_f32(ar + j + 0u), vld1q_f32(br + j + 0u)));
    vst1q_f32(ar + j + 4u,
              vsubq_f32(vld1q_f32(ar + j + 4u), vld1q_f32(br + j + 4u)));
    vst1q_f32(ar + j + 8u,
              vsubq_f32(vld1q_f32(ar + j + 8u), vld1q_f32(br + j + 8u)));
    vst1q_f32(ar + j + 12u,
              vsubq_f32(vld1q_f32(ar + j + 12u), vld1q_f32(br + j + 12u)));
  }
  for (; j + 4u <= count; j += 4u)
    vst1q_f32(ar + j, vsubq_f32(vld1q_f32(ar + j), vld1q_f32(br + j)));
  for (; j < count; ++j)
    ar[j] -= br[j];
}

void mat2EwSubInPlaceContiguous(float *restrict a, const float *restrict b,
                                uint32_t N, uint32_t m0, uint32_t m1,
                                uint32_t a_row_stride, uint32_t b_row_stride) {
  if (m0 >= m1 || N == 0)
    return;
  if (a_row_stride == N && b_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    neon_ew_sub_in_place_1d(a + off, b + off, count);
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    neon_ew_sub_in_place_1d(a + (size_t)i * a_row_stride,
                            b + (size_t)i * b_row_stride, (size_t)N);
  }
}

static inline void neon_ew_mul_1d(float *restrict cr, const float *restrict ar,
                                  const float *restrict br, size_t count,
                                  int use_nt) {
  size_t j = 0;
  if (use_nt && count >= 32u && (((uintptr_t)cr & 3u) == 0u)) {
    const size_t peel = (8u - (size_t)(((uintptr_t)cr >> 2) & 7u)) & 7u;
    for (; j < peel; ++j)
      cr[j] = ar[j] * br[j];
    for (; j + 16u <= count; j += 16u) {
      float32x4_t v0 =
          vmulq_f32(vld1q_f32(ar + j + 0u), vld1q_f32(br + j + 0u));
      float32x4_t v1 =
          vmulq_f32(vld1q_f32(ar + j + 4u), vld1q_f32(br + j + 4u));
      float32x4_t v2 =
          vmulq_f32(vld1q_f32(ar + j + 8u), vld1q_f32(br + j + 8u));
      float32x4_t v3 =
          vmulq_f32(vld1q_f32(ar + j + 12u), vld1q_f32(br + j + 12u));
      neon_stream_store_16(cr + j, v0, v1, v2, v3);
    }
  } else {
    for (; j + 16u <= count; j += 16u) {
      vst1q_f32(cr + j + 0u,
                vmulq_f32(vld1q_f32(ar + j + 0u), vld1q_f32(br + j + 0u)));
      vst1q_f32(cr + j + 4u,
                vmulq_f32(vld1q_f32(ar + j + 4u), vld1q_f32(br + j + 4u)));
      vst1q_f32(cr + j + 8u,
                vmulq_f32(vld1q_f32(ar + j + 8u), vld1q_f32(br + j + 8u)));
      vst1q_f32(cr + j + 12u,
                vmulq_f32(vld1q_f32(ar + j + 12u), vld1q_f32(br + j + 12u)));
    }
  }
  for (; j + 4u <= count; j += 4u)
    vst1q_f32(cr + j, vmulq_f32(vld1q_f32(ar + j), vld1q_f32(br + j)));
  for (; j < count; ++j)
    cr[j] = ar[j] * br[j];
}

void mat2EwMulContiguous(float *restrict c, const float *restrict a,
                         const float *restrict b, uint32_t N, uint32_t m0,
                         uint32_t m1, uint32_t c_row_stride,
                         uint32_t a_row_stride, uint32_t b_row_stride,
                         int use_nt) {
  if (m0 >= m1 || N == 0)
    return;
  if (c_row_stride == N && a_row_stride == N && b_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t total = (size_t)(m1 - m0) * (size_t)N;
    neon_ew_mul_1d(c + off, a + off, b + off, total, use_nt);
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    neon_ew_mul_1d(c + (size_t)i * c_row_stride, a + (size_t)i * a_row_stride,
                   b + (size_t)i * b_row_stride, (size_t)N, use_nt);
  }
}

static inline void neon_ew_mul_in_place_1d(float *restrict ar, const float *br,
                                           size_t count) {
  size_t j = 0;
  for (; j + 16u <= count; j += 16u) {
    vst1q_f32(ar + j + 0u,
              vmulq_f32(vld1q_f32(ar + j + 0u), vld1q_f32(br + j + 0u)));
    vst1q_f32(ar + j + 4u,
              vmulq_f32(vld1q_f32(ar + j + 4u), vld1q_f32(br + j + 4u)));
    vst1q_f32(ar + j + 8u,
              vmulq_f32(vld1q_f32(ar + j + 8u), vld1q_f32(br + j + 8u)));
    vst1q_f32(ar + j + 12u,
              vmulq_f32(vld1q_f32(ar + j + 12u), vld1q_f32(br + j + 12u)));
  }
  for (; j + 4u <= count; j += 4u)
    vst1q_f32(ar + j, vmulq_f32(vld1q_f32(ar + j), vld1q_f32(br + j)));
  for (; j < count; ++j)
    ar[j] *= br[j];
}

void mat2EwMulInPlaceContiguous(float *restrict a, const float *restrict b,
                                uint32_t N, uint32_t m0, uint32_t m1,
                                uint32_t a_row_stride, uint32_t b_row_stride) {
  if (m0 >= m1 || N == 0)
    return;
  if (a_row_stride == N && b_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    neon_ew_mul_in_place_1d(a + off, b + off, count);
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    neon_ew_mul_in_place_1d(a + (size_t)i * a_row_stride,
                            b + (size_t)i * b_row_stride, (size_t)N);
  }
}

static inline void neon_ew_axpy_1d(float *restrict yr, const float *xr,
                                   float alpha, float32x4_t va, size_t count) {
  size_t j = 0;
  for (; j + 16u <= count; j += 16u) {
    vst1q_f32(yr + j + 0u,
              vfmaq_f32(vld1q_f32(yr + j + 0u), vld1q_f32(xr + j + 0u), va));
    vst1q_f32(yr + j + 4u,
              vfmaq_f32(vld1q_f32(yr + j + 4u), vld1q_f32(xr + j + 4u), va));
    vst1q_f32(yr + j + 8u,
              vfmaq_f32(vld1q_f32(yr + j + 8u), vld1q_f32(xr + j + 8u), va));
    vst1q_f32(yr + j + 12u,
              vfmaq_f32(vld1q_f32(yr + j + 12u), vld1q_f32(xr + j + 12u), va));
  }
  for (; j + 4u <= count; j += 4u)
    vst1q_f32(yr + j, vfmaq_f32(vld1q_f32(yr + j), vld1q_f32(xr + j), va));
  for (; j < count; ++j)
    yr[j] += alpha * xr[j];
}

void mat2EwAxpyContiguous(float *restrict y, const float *restrict x,
                          float alpha, uint32_t N, uint32_t m0, uint32_t m1,
                          uint32_t y_row_stride, uint32_t x_row_stride) {
  if (m0 >= m1 || N == 0)
    return;
  float32x4_t va = vdupq_n_f32(alpha);
  if (y_row_stride == N && x_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    neon_ew_axpy_1d(y + off, x + off, alpha, va, count);
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    neon_ew_axpy_1d(y + (size_t)i * y_row_stride, x + (size_t)i * x_row_stride,
                    alpha, va, (size_t)N);
  }
}

static inline void neon_ew_scale_1d(float *restrict cr,
                                    const float *restrict dr, float beta,
                                    float32x4_t vb, size_t count, int use_nt) {
  size_t j = 0;
  if (use_nt && count >= 32u && (((uintptr_t)cr & 3u) == 0u)) {
    const size_t peel = (8u - (size_t)(((uintptr_t)cr >> 2) & 7u)) & 7u;
    for (; j < peel; ++j)
      cr[j] = beta * dr[j];
    for (; j + 16u <= count; j += 16u) {
      float32x4_t v0 = vmulq_f32(vld1q_f32(dr + j + 0u), vb);
      float32x4_t v1 = vmulq_f32(vld1q_f32(dr + j + 4u), vb);
      float32x4_t v2 = vmulq_f32(vld1q_f32(dr + j + 8u), vb);
      float32x4_t v3 = vmulq_f32(vld1q_f32(dr + j + 12u), vb);
      neon_stream_store_16(cr + j, v0, v1, v2, v3);
    }
  } else {
    for (; j + 16u <= count; j += 16u) {
      vst1q_f32(cr + j + 0u, vmulq_f32(vld1q_f32(dr + j + 0u), vb));
      vst1q_f32(cr + j + 4u, vmulq_f32(vld1q_f32(dr + j + 4u), vb));
      vst1q_f32(cr + j + 8u, vmulq_f32(vld1q_f32(dr + j + 8u), vb));
      vst1q_f32(cr + j + 12u, vmulq_f32(vld1q_f32(dr + j + 12u), vb));
    }
  }
  for (; j + 4u <= count; j += 4u)
    vst1q_f32(cr + j, vmulq_f32(vld1q_f32(dr + j), vb));
  for (; j < count; ++j)
    cr[j] = beta * dr[j];
}

void mat2EwScaleContiguous(float *restrict c, const float *restrict d,
                           float beta, uint32_t N, uint32_t m0, uint32_t m1,
                           uint32_t c_row_stride, uint32_t d_row_stride,
                           int use_nt) {
  if (m0 >= m1 || N == 0)
    return;
  float32x4_t vb = vdupq_n_f32(beta);
  if (c_row_stride == N && d_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t total = (size_t)(m1 - m0) * (size_t)N;
    neon_ew_scale_1d(c + off, d + off, beta, vb, total, use_nt);
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    neon_ew_scale_1d(c + (size_t)i * c_row_stride, d + (size_t)i * d_row_stride,
                     beta, vb, (size_t)N, use_nt);
  }
}

static inline void neon_ew_scale_in_place_1d(float *cr, float beta,
                                             float32x4_t vb, size_t count) {
  size_t j = 0;
  for (; j + 16u <= count; j += 16u) {
    vst1q_f32(cr + j + 0u, vmulq_f32(vld1q_f32(cr + j + 0u), vb));
    vst1q_f32(cr + j + 4u, vmulq_f32(vld1q_f32(cr + j + 4u), vb));
    vst1q_f32(cr + j + 8u, vmulq_f32(vld1q_f32(cr + j + 8u), vb));
    vst1q_f32(cr + j + 12u, vmulq_f32(vld1q_f32(cr + j + 12u), vb));
  }
  for (; j + 4u <= count; j += 4u)
    vst1q_f32(cr + j, vmulq_f32(vld1q_f32(cr + j), vb));
  for (; j < count; ++j)
    cr[j] *= beta;
}

void mat2EwScaleInPlaceContiguous(float *c, float beta, uint32_t N, uint32_t m0,
                                  uint32_t m1, uint32_t c_row_stride) {
  if (m0 >= m1 || N == 0)
    return;
  float32x4_t vb = vdupq_n_f32(beta);
  if (c_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    neon_ew_scale_in_place_1d(c + off, beta, vb, count);
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    neon_ew_scale_in_place_1d(c + (size_t)i * c_row_stride, beta, vb,
                              (size_t)N);
  }
}

static inline void neon_ew_fill_1d(float *cr, float value, float32x4_t vv,
                                   size_t count, int use_nt) {
  size_t j = 0;
  if (use_nt && count >= 32u && (((uintptr_t)cr & 3u) == 0u)) {
    const size_t peel = (8u - (size_t)(((uintptr_t)cr >> 2) & 7u)) & 7u;
    for (; j < peel; ++j)
      cr[j] = value;
    for (; j + 16u <= count; j += 16u)
      neon_stream_store_16(cr + j, vv, vv, vv, vv);
  } else {
    for (; j + 16u <= count; j += 16u) {
      vst1q_f32(cr + j + 0u, vv);
      vst1q_f32(cr + j + 4u, vv);
      vst1q_f32(cr + j + 8u, vv);
      vst1q_f32(cr + j + 12u, vv);
    }
  }
  for (; j + 4u <= count; j += 4u)
    vst1q_f32(cr + j, vv);
  for (; j < count; ++j)
    cr[j] = value;
}

void mat2EwFillContiguous(float *c, float value, uint32_t N, uint32_t m0,
                          uint32_t m1, uint32_t c_row_stride, int use_nt) {
  if (m0 >= m1 || N == 0)
    return;
  float32x4_t vv = vdupq_n_f32(value);
  if (c_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t total = (size_t)(m1 - m0) * (size_t)N;
    neon_ew_fill_1d(c + off, value, vv, total, use_nt);
    return;
  }
  for (uint32_t i = m0; i < m1; ++i)
    neon_ew_fill_1d(c + (size_t)i * c_row_stride, value, vv, (size_t)N, use_nt);
}

static inline void neon_ew_copy_nt_1d(float *restrict dst,
                                      const float *restrict src, size_t count) {
  size_t j = 0;
  if (count >= 32u && (((uintptr_t)dst & 3u) == 0u)) {
    const size_t peel = (8u - (size_t)(((uintptr_t)dst >> 2) & 7u)) & 7u;
    for (; j < peel; ++j)
      dst[j] = src[j];
    for (; j + 16u <= count; j += 16u) {
      float32x4_t v0 = vld1q_f32(src + j + 0u);
      float32x4_t v1 = vld1q_f32(src + j + 4u);
      float32x4_t v2 = vld1q_f32(src + j + 8u);
      float32x4_t v3 = vld1q_f32(src + j + 12u);
      neon_stream_store_16(dst + j, v0, v1, v2, v3);
    }
  } else {
    for (; j + 16u <= count; j += 16u) {
      vst1q_f32(dst + j + 0u, vld1q_f32(src + j + 0u));
      vst1q_f32(dst + j + 4u, vld1q_f32(src + j + 4u));
      vst1q_f32(dst + j + 8u, vld1q_f32(src + j + 8u));
      vst1q_f32(dst + j + 12u, vld1q_f32(src + j + 12u));
    }
  }
  for (; j + 4u <= count; j += 4u)
    vst1q_f32(dst + j, vld1q_f32(src + j));
  for (; j < count; ++j)
    dst[j] = src[j];
}

void mat2EwCopyNtContiguous(float *restrict dst, const float *restrict src,
                            uint32_t N, uint32_t m0, uint32_t m1,
                            uint32_t dst_row_stride, uint32_t src_row_stride) {
  if (m0 >= m1 || N == 0)
    return;
  if (dst_row_stride == N && src_row_stride == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t total = (size_t)(m1 - m0) * (size_t)N;
    neon_ew_copy_nt_1d(dst + off, src + off, total);
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    neon_ew_copy_nt_1d(dst + (size_t)i * dst_row_stride,
                       src + (size_t)i * src_row_stride, (size_t)N);
  }
}

// ======================= Col / Scalar Broadcast =============================

static inline void neon_ew_add_col_1d(float *restrict cr,
                                      const float *restrict vr, float sv,
                                      float32x4_t vs, size_t count,
                                      int use_nt) {
  size_t j = 0;
  if (use_nt && count >= 32u && (((uintptr_t)cr & 3u) == 0u)) {
    const size_t peel = (8u - (size_t)(((uintptr_t)cr >> 2) & 7u)) & 7u;
    for (; j < peel; ++j)
      cr[j] = vr[j] + sv;
    for (; j + 16u <= count; j += 16u) {
      float32x4_t v0 = vaddq_f32(vld1q_f32(vr + j + 0u), vs);
      float32x4_t v1 = vaddq_f32(vld1q_f32(vr + j + 4u), vs);
      float32x4_t v2 = vaddq_f32(vld1q_f32(vr + j + 8u), vs);
      float32x4_t v3 = vaddq_f32(vld1q_f32(vr + j + 12u), vs);
      neon_stream_store_16(cr + j, v0, v1, v2, v3);
    }
  } else {
    for (; j + 16u <= count; j += 16u) {
      vst1q_f32(cr + j + 0u, vaddq_f32(vld1q_f32(vr + j + 0u), vs));
      vst1q_f32(cr + j + 4u, vaddq_f32(vld1q_f32(vr + j + 4u), vs));
      vst1q_f32(cr + j + 8u, vaddq_f32(vld1q_f32(vr + j + 8u), vs));
      vst1q_f32(cr + j + 12u, vaddq_f32(vld1q_f32(vr + j + 12u), vs));
    }
  }
  for (; j + 4u <= count; j += 4u)
    vst1q_f32(cr + j, vaddq_f32(vld1q_f32(vr + j), vs));
  for (; j < count; ++j)
    cr[j] = vr[j] + sv;
}

void mat2EwAddColContiguous(float *restrict c, const float *restrict v,
                            const float *restrict s, uint32_t N, uint32_t m0,
                            uint32_t m1, uint32_t c_rs, uint32_t v_rs,
                            uint32_t s_rs, int use_nt) {
  if (m0 >= m1 || N == 0)
    return;
  if (s_rs == 0u && c_rs == N && v_rs == N) {
    const float sv = s[0];
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t total = (size_t)(m1 - m0) * (size_t)N;
    neon_ew_add_col_1d(c + off, v + off, sv, vdupq_n_f32(sv), total, use_nt);
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    const float sv = s[(size_t)i * s_rs];
    neon_ew_add_col_1d(c + (size_t)i * c_rs, v + (size_t)i * v_rs, sv,
                       vdupq_n_f32(sv), (size_t)N, use_nt);
  }
}

static inline void neon_ew_sub_col_1d(float *restrict cr,
                                      const float *restrict vr, float sv,
                                      float32x4_t vs, size_t count,
                                      int use_nt) {
  size_t j = 0;
  if (use_nt && count >= 32u && (((uintptr_t)cr & 3u) == 0u)) {
    const size_t peel = (8u - (size_t)(((uintptr_t)cr >> 2) & 7u)) & 7u;
    for (; j < peel; ++j)
      cr[j] = vr[j] - sv;
    for (; j + 16u <= count; j += 16u) {
      float32x4_t v0 = vsubq_f32(vld1q_f32(vr + j + 0u), vs);
      float32x4_t v1 = vsubq_f32(vld1q_f32(vr + j + 4u), vs);
      float32x4_t v2 = vsubq_f32(vld1q_f32(vr + j + 8u), vs);
      float32x4_t v3 = vsubq_f32(vld1q_f32(vr + j + 12u), vs);
      neon_stream_store_16(cr + j, v0, v1, v2, v3);
    }
  } else {
    for (; j + 16u <= count; j += 16u) {
      vst1q_f32(cr + j + 0u, vsubq_f32(vld1q_f32(vr + j + 0u), vs));
      vst1q_f32(cr + j + 4u, vsubq_f32(vld1q_f32(vr + j + 4u), vs));
      vst1q_f32(cr + j + 8u, vsubq_f32(vld1q_f32(vr + j + 8u), vs));
      vst1q_f32(cr + j + 12u, vsubq_f32(vld1q_f32(vr + j + 12u), vs));
    }
  }
  for (; j + 4u <= count; j += 4u)
    vst1q_f32(cr + j, vsubq_f32(vld1q_f32(vr + j), vs));
  for (; j < count; ++j)
    cr[j] = vr[j] - sv;
}

static inline void neon_ew_rsub_col_1d(float *restrict cr,
                                       const float *restrict vr, float sv,
                                       float32x4_t vs, size_t count,
                                       int use_nt) {
  size_t j = 0;
  if (use_nt && count >= 32u && (((uintptr_t)cr & 3u) == 0u)) {
    const size_t peel = (8u - (size_t)(((uintptr_t)cr >> 2) & 7u)) & 7u;
    for (; j < peel; ++j)
      cr[j] = sv - vr[j];
    for (; j + 16u <= count; j += 16u) {
      float32x4_t v0 = vsubq_f32(vs, vld1q_f32(vr + j + 0u));
      float32x4_t v1 = vsubq_f32(vs, vld1q_f32(vr + j + 4u));
      float32x4_t v2 = vsubq_f32(vs, vld1q_f32(vr + j + 8u));
      float32x4_t v3 = vsubq_f32(vs, vld1q_f32(vr + j + 12u));
      neon_stream_store_16(cr + j, v0, v1, v2, v3);
    }
  } else {
    for (; j + 16u <= count; j += 16u) {
      vst1q_f32(cr + j + 0u, vsubq_f32(vs, vld1q_f32(vr + j + 0u)));
      vst1q_f32(cr + j + 4u, vsubq_f32(vs, vld1q_f32(vr + j + 4u)));
      vst1q_f32(cr + j + 8u, vsubq_f32(vs, vld1q_f32(vr + j + 8u)));
      vst1q_f32(cr + j + 12u, vsubq_f32(vs, vld1q_f32(vr + j + 12u)));
    }
  }
  for (; j + 4u <= count; j += 4u)
    vst1q_f32(cr + j, vsubq_f32(vs, vld1q_f32(vr + j)));
  for (; j < count; ++j)
    cr[j] = sv - vr[j];
}

void mat2EwSubColContiguous(float *restrict c, const float *restrict v,
                            const float *restrict s, uint32_t N, uint32_t m0,
                            uint32_t m1, uint32_t c_rs, uint32_t v_rs,
                            uint32_t s_rs, int reverse, int use_nt) {
  if (m0 >= m1 || N == 0)
    return;
  if (!reverse) {
    if (s_rs == 0u && c_rs == N && v_rs == N) {
      const float sv = s[0];
      const size_t off = (size_t)m0 * (size_t)N;
      const size_t total = (size_t)(m1 - m0) * (size_t)N;
      neon_ew_sub_col_1d(c + off, v + off, sv, vdupq_n_f32(sv), total, use_nt);
      return;
    }
    for (uint32_t i = m0; i < m1; ++i) {
      const float sv = s[(size_t)i * s_rs];
      neon_ew_sub_col_1d(c + (size_t)i * c_rs, v + (size_t)i * v_rs, sv,
                         vdupq_n_f32(sv), (size_t)N, use_nt);
    }
  } else {
    if (s_rs == 0u && c_rs == N && v_rs == N) {
      const float sv = s[0];
      const size_t off = (size_t)m0 * (size_t)N;
      const size_t total = (size_t)(m1 - m0) * (size_t)N;
      neon_ew_rsub_col_1d(c + off, v + off, sv, vdupq_n_f32(sv), total, use_nt);
      return;
    }
    for (uint32_t i = m0; i < m1; ++i) {
      const float sv = s[(size_t)i * s_rs];
      neon_ew_rsub_col_1d(c + (size_t)i * c_rs, v + (size_t)i * v_rs, sv,
                          vdupq_n_f32(sv), (size_t)N, use_nt);
    }
  }
}

void mat2EwMulColContiguous(float *restrict c, const float *restrict v,
                            const float *restrict s, uint32_t N, uint32_t m0,
                            uint32_t m1, uint32_t c_rs, uint32_t v_rs,
                            uint32_t s_rs, int use_nt) {
  if (m0 >= m1 || N == 0)
    return;
  if (s_rs == 0u && c_rs == N && v_rs == N) {
    const float sv = s[0];
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t total = (size_t)(m1 - m0) * (size_t)N;
    neon_ew_scale_1d(c + off, v + off, sv, vdupq_n_f32(sv), total, use_nt);
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    const float sv = s[(size_t)i * s_rs];
    neon_ew_scale_1d(c + (size_t)i * c_rs, v + (size_t)i * v_rs, sv,
                     vdupq_n_f32(sv), (size_t)N, use_nt);
  }
}

static inline void neon_ew_add_in_place_col_1d(float *restrict ar, float sv,
                                               float32x4_t vs, size_t count) {
  size_t j = 0;
  for (; j + 16u <= count; j += 16u) {
    vst1q_f32(ar + j + 0u, vaddq_f32(vld1q_f32(ar + j + 0u), vs));
    vst1q_f32(ar + j + 4u, vaddq_f32(vld1q_f32(ar + j + 4u), vs));
    vst1q_f32(ar + j + 8u, vaddq_f32(vld1q_f32(ar + j + 8u), vs));
    vst1q_f32(ar + j + 12u, vaddq_f32(vld1q_f32(ar + j + 12u), vs));
  }
  for (; j + 4u <= count; j += 4u)
    vst1q_f32(ar + j, vaddq_f32(vld1q_f32(ar + j), vs));
  for (; j < count; ++j)
    ar[j] += sv;
}

void mat2EwAddInPlaceColContiguous(float *restrict a, const float *restrict s,
                                   uint32_t N, uint32_t m0, uint32_t m1,
                                   uint32_t a_rs, uint32_t s_rs) {
  if (m0 >= m1 || N == 0)
    return;
  if (s_rs == 0u && a_rs == N) {
    const float sv = s[0];
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    neon_ew_add_in_place_col_1d(a + off, sv, vdupq_n_f32(sv), count);
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    const float sv = s[(size_t)i * s_rs];
    neon_ew_add_in_place_col_1d(a + (size_t)i * a_rs, sv, vdupq_n_f32(sv),
                                (size_t)N);
  }
}

static inline void neon_ew_sub_in_place_col_1d(float *restrict ar, float sv,
                                               float32x4_t vs, size_t count) {
  size_t j = 0;
  for (; j + 16u <= count; j += 16u) {
    vst1q_f32(ar + j + 0u, vsubq_f32(vld1q_f32(ar + j + 0u), vs));
    vst1q_f32(ar + j + 4u, vsubq_f32(vld1q_f32(ar + j + 4u), vs));
    vst1q_f32(ar + j + 8u, vsubq_f32(vld1q_f32(ar + j + 8u), vs));
    vst1q_f32(ar + j + 12u, vsubq_f32(vld1q_f32(ar + j + 12u), vs));
  }
  for (; j + 4u <= count; j += 4u)
    vst1q_f32(ar + j, vsubq_f32(vld1q_f32(ar + j), vs));
  for (; j < count; ++j)
    ar[j] -= sv;
}

void mat2EwSubInPlaceColContiguous(float *restrict a, const float *restrict s,
                                   uint32_t N, uint32_t m0, uint32_t m1,
                                   uint32_t a_rs, uint32_t s_rs) {
  if (m0 >= m1 || N == 0)
    return;
  if (s_rs == 0u && a_rs == N) {
    const float sv = s[0];
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    neon_ew_sub_in_place_col_1d(a + off, sv, vdupq_n_f32(sv), count);
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    const float sv = s[(size_t)i * s_rs];
    neon_ew_sub_in_place_col_1d(a + (size_t)i * a_rs, sv, vdupq_n_f32(sv),
                                (size_t)N);
  }
}

void mat2EwMulInPlaceColContiguous(float *restrict a, const float *restrict s,
                                   uint32_t N, uint32_t m0, uint32_t m1,
                                   uint32_t a_rs, uint32_t s_rs) {
  if (m0 >= m1 || N == 0)
    return;
  if (s_rs == 0u && a_rs == N) {
    const float sv = s[0];
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    neon_ew_scale_in_place_1d(a + off, sv, vdupq_n_f32(sv), count);
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    const float sv = s[(size_t)i * s_rs];
    neon_ew_scale_in_place_1d(a + (size_t)i * a_rs, sv, vdupq_n_f32(sv),
                              (size_t)N);
  }
}

static inline void neon_ew_axpy_col_1d(float *restrict yr, float alpha,
                                       float32x4_t va, float xv, float32x4_t vx,
                                       size_t count) {
  size_t j = 0;
  for (; j + 16u <= count; j += 16u) {
    vst1q_f32(yr + j + 0u, vfmaq_f32(vld1q_f32(yr + j + 0u), va, vx));
    vst1q_f32(yr + j + 4u, vfmaq_f32(vld1q_f32(yr + j + 4u), va, vx));
    vst1q_f32(yr + j + 8u, vfmaq_f32(vld1q_f32(yr + j + 8u), va, vx));
    vst1q_f32(yr + j + 12u, vfmaq_f32(vld1q_f32(yr + j + 12u), va, vx));
  }
  for (; j + 4u <= count; j += 4u)
    vst1q_f32(yr + j, vfmaq_f32(vld1q_f32(yr + j), va, vx));
  for (; j < count; ++j)
    yr[j] += alpha * xv;
}

void mat2EwAxpyColContiguous(float *restrict y, const float *restrict x,
                             float alpha, uint32_t N, uint32_t m0, uint32_t m1,
                             uint32_t y_rs, uint32_t x_rs) {
  if (m0 >= m1 || N == 0)
    return;
  const float32x4_t va = vdupq_n_f32(alpha);
  if (x_rs == 0u && y_rs == N) {
    const float xv = x[0];
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    neon_ew_axpy_col_1d(y + off, alpha, va, xv, vdupq_n_f32(xv), count);
    return;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    const float xv = x[(size_t)i * x_rs];
    neon_ew_axpy_col_1d(y + (size_t)i * y_rs, alpha, va, xv, vdupq_n_f32(xv),
                        (size_t)N);
  }
}

void mat2EwBinaryColColContiguous(float *restrict c, const float *restrict a,
                                  const float *restrict b, uint32_t N,
                                  uint32_t m0, uint32_t m1, uint32_t c_rs,
                                  uint32_t a_rs, uint32_t b_rs, int op,
                                  int use_nt) {
  if (m0 >= m1 || N == 0)
    return;
  assert(op >= 0 && op <= 2);
  if (a_rs == 0u && b_rs == 0u && c_rs == N) {
    const float av = a[0];
    const float bv = b[0];
    const float val =
        (op == 0) ? (av + bv) : ((op == 1) ? (av - bv) : (av * bv));
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t total = (size_t)(m1 - m0) * (size_t)N;
    neon_ew_fill_1d(c + off, val, vdupq_n_f32(val), total, use_nt);
    return;
  }
  if (op == 0) {
    for (uint32_t i = m0; i < m1; ++i) {
      const float val = a[(size_t)i * a_rs] + b[(size_t)i * b_rs];
      neon_ew_fill_1d(c + (size_t)i * c_rs, val, vdupq_n_f32(val), (size_t)N,
                      use_nt);
    }
  } else if (op == 1) {
    for (uint32_t i = m0; i < m1; ++i) {
      const float val = a[(size_t)i * a_rs] - b[(size_t)i * b_rs];
      neon_ew_fill_1d(c + (size_t)i * c_rs, val, vdupq_n_f32(val), (size_t)N,
                      use_nt);
    }
  } else {
    for (uint32_t i = m0; i < m1; ++i) {
      const float val = a[(size_t)i * a_rs] * b[(size_t)i * b_rs];
      neon_ew_fill_1d(c + (size_t)i * c_rs, val, vdupq_n_f32(val), (size_t)N,
                      use_nt);
    }
  }
}

static inline void neon_ew_transpose_4x4(float32x4_t *r0, float32x4_t *r1,
                                         float32x4_t *r2, float32x4_t *r3) {
  float32x4_t t0 = vtrn1q_f32(*r0, *r1);
  float32x4_t t1 = vtrn2q_f32(*r0, *r1);
  float32x4_t t2 = vtrn1q_f32(*r2, *r3);
  float32x4_t t3 = vtrn2q_f32(*r2, *r3);
  *r0 = vreinterpretq_f32_f64(
      vzip1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
  *r1 = vreinterpretq_f32_f64(
      vzip1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
  *r2 = vreinterpretq_f32_f64(
      vzip2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
  *r3 = vreinterpretq_f32_f64(
      vzip2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
}

// Direct in-register 32x32 transpose without a staging buffer for L2-resident
// matrices (`!use_nt`), computing `out[r * out_stride + c] = in[c * in_stride +
// r]`. Cuts L1 load/store port traffic in half versus buffered staging.
static inline void neon_transpose_32x32_direct(float *restrict out,
                                               const float *restrict in,
                                               uint32_t out_stride,
                                               uint32_t in_stride) {
  for (uint32_t r = 0; r < 32u; r += 4u) {
    float *d0 = out + (size_t)(r + 0u) * out_stride;
    float *d1 = out + (size_t)(r + 1u) * out_stride;
    float *d2 = out + (size_t)(r + 2u) * out_stride;
    float *d3 = out + (size_t)(r + 3u) * out_stride;
    for (uint32_t c = 0; c < 32u; c += 4u) {
      const float *sb = in + (size_t)c * in_stride + r;
      float32x4_t q0 = vld1q_f32(sb + (size_t)0u * in_stride);
      float32x4_t q1 = vld1q_f32(sb + (size_t)1u * in_stride);
      float32x4_t q2 = vld1q_f32(sb + (size_t)2u * in_stride);
      float32x4_t q3 = vld1q_f32(sb + (size_t)3u * in_stride);
      neon_ew_transpose_4x4(&q0, &q1, &q2, &q3);
      vst1q_f32(d0 + c, q0);
      vst1q_f32(d1 + c, q1);
      vst1q_f32(d2 + c, q2);
      vst1q_f32(d3 + c, q3);
    }
  }
}

// Transpose a row-major `src_rows x src_cols` block (both <= 32) from `src`
// into a 32-stride staging buffer `buf`, producing `buf[v * 32 + u] =
// src[u * src_row_stride + v]`. Pure bit-movement ops preserve exact IEEE-754
// bit patterns (including -0.0f, subnormals, and quiet NaN payloads).
static inline void neon_transpose_to_buf32(float *restrict buf,
                                           const float *src, uint32_t src_rows,
                                           uint32_t src_cols,
                                           uint32_t src_row_stride) {
  if (src_rows == 32u && src_cols == 32u) {
    for (uint32_t u = 0; u < 32u; u += 4u) {
      const float *r0 = src + (size_t)(u + 0u) * src_row_stride;
      const float *r1 = src + (size_t)(u + 1u) * src_row_stride;
      const float *r2 = src + (size_t)(u + 2u) * src_row_stride;
      const float *r3 = src + (size_t)(u + 3u) * src_row_stride;
      for (uint32_t v = 0; v < 32u; v += 4u) {
        float32x4_t q0 = vld1q_f32(r0 + v);
        float32x4_t q1 = vld1q_f32(r1 + v);
        float32x4_t q2 = vld1q_f32(r2 + v);
        float32x4_t q3 = vld1q_f32(r3 + v);
        neon_ew_transpose_4x4(&q0, &q1, &q2, &q3);
        vst1q_f32(buf + (size_t)(v + 0u) * 32u + u, q0);
        vst1q_f32(buf + (size_t)(v + 1u) * 32u + u, q1);
        vst1q_f32(buf + (size_t)(v + 2u) * 32u + u, q2);
        vst1q_f32(buf + (size_t)(v + 3u) * 32u + u, q3);
      }
    }
    return;
  }

  const uint32_t u_vec = src_rows & ~3u;
  const uint32_t v_vec = src_cols & ~3u;
  for (uint32_t u = 0; u < u_vec; u += 4u) {
    const float *r0 = src + (size_t)(u + 0u) * src_row_stride;
    const float *r1 = src + (size_t)(u + 1u) * src_row_stride;
    const float *r2 = src + (size_t)(u + 2u) * src_row_stride;
    const float *r3 = src + (size_t)(u + 3u) * src_row_stride;
    for (uint32_t v = 0; v < v_vec; v += 4u) {
      float32x4_t q0 = vld1q_f32(r0 + v);
      float32x4_t q1 = vld1q_f32(r1 + v);
      float32x4_t q2 = vld1q_f32(r2 + v);
      float32x4_t q3 = vld1q_f32(r3 + v);
      neon_ew_transpose_4x4(&q0, &q1, &q2, &q3);
      vst1q_f32(buf + (size_t)(v + 0u) * 32u + u, q0);
      vst1q_f32(buf + (size_t)(v + 1u) * 32u + u, q1);
      vst1q_f32(buf + (size_t)(v + 2u) * 32u + u, q2);
      vst1q_f32(buf + (size_t)(v + 3u) * 32u + u, q3);
    }
    for (uint32_t v = v_vec; v < src_cols; ++v) {
      buf[(size_t)v * 32u + (u + 0u)] = r0[v];
      buf[(size_t)v * 32u + (u + 1u)] = r1[v];
      buf[(size_t)v * 32u + (u + 2u)] = r2[v];
      buf[(size_t)v * 32u + (u + 3u)] = r3[v];
    }
  }
  for (uint32_t u = u_vec; u < src_rows; ++u) {
    const float *row = src + (size_t)u * src_row_stride;
    for (uint32_t v = 0; v < src_cols; ++v)
      buf[(size_t)v * 32u + u] = row[v];
  }
}

// Stream 32 contiguous floats (128B = 1 Apple Silicon cache line / 2 Neoverse
// cache lines) via non-temporal stores (`stnp`) when `d` is 16B-aligned.
static inline void neon_store_nt_row32(float *d, const float *s) {
  neon_stream_store_16(d + 0u, vld1q_f32(s + 0u), vld1q_f32(s + 4u),
                       vld1q_f32(s + 8u), vld1q_f32(s + 12u));
  neon_stream_store_16(d + 16u, vld1q_f32(s + 16u), vld1q_f32(s + 20u),
                       vld1q_f32(s + 24u), vld1q_f32(s + 28u));
}

static inline void neon_copy_from_buf32(float *dst, const float *restrict buf,
                                        uint32_t dst_rows, uint32_t dst_cols,
                                        uint32_t dst_row_stride, int use_nt) {
  if (dst_rows == 32u && dst_cols == 32u) {
    if (use_nt) {
      for (uint32_t v = 0; v < 32u; ++v) {
        float *d = dst + (size_t)v * dst_row_stride;
        const float *s = buf + (size_t)v * 32u;
        if (((uintptr_t)d & 15u) == 0u) {
          neon_store_nt_row32(d, s);
        } else {
          vst1q_f32(d + 0u, vld1q_f32(s + 0u));
          vst1q_f32(d + 4u, vld1q_f32(s + 4u));
          vst1q_f32(d + 8u, vld1q_f32(s + 8u));
          vst1q_f32(d + 12u, vld1q_f32(s + 12u));
          vst1q_f32(d + 16u, vld1q_f32(s + 16u));
          vst1q_f32(d + 20u, vld1q_f32(s + 20u));
          vst1q_f32(d + 24u, vld1q_f32(s + 24u));
          vst1q_f32(d + 28u, vld1q_f32(s + 28u));
        }
      }
      return;
    }
    for (uint32_t v = 0; v < 32u; ++v) {
      float *d = dst + (size_t)v * dst_row_stride;
      const float *s = buf + (size_t)v * 32u;
      vst1q_f32(d + 0u, vld1q_f32(s + 0u));
      vst1q_f32(d + 4u, vld1q_f32(s + 4u));
      vst1q_f32(d + 8u, vld1q_f32(s + 8u));
      vst1q_f32(d + 12u, vld1q_f32(s + 12u));
      vst1q_f32(d + 16u, vld1q_f32(s + 16u));
      vst1q_f32(d + 20u, vld1q_f32(s + 20u));
      vst1q_f32(d + 24u, vld1q_f32(s + 24u));
      vst1q_f32(d + 28u, vld1q_f32(s + 28u));
    }
    return;
  }

  for (uint32_t v = 0; v < dst_rows; ++v) {
    float *d = dst + (size_t)v * dst_row_stride;
    const float *s = buf + (size_t)v * 32u;
    uint32_t u = 0;
    for (; u + 4u <= dst_cols; u += 4u)
      vst1q_f32(d + u, vld1q_f32(s + u));
    for (; u < dst_cols; ++u)
      d[u] = s[u];
  }
}

void mat2EwCopyTransposed(float *restrict dst, const float *restrict src,
                          uint32_t N, uint32_t m0, uint32_t m1,
                          uint32_t dst_row_stride, uint32_t dst_col_stride,
                          uint32_t src_row_stride, uint32_t src_col_stride,
                          int use_nt) {
  if (m0 >= m1 || N == 0)
    return;
  MAT2_ALIGN(64) float buf[MAT2_TRANSPOSE_TILE * MAT2_TRANSPOSE_TILE];
  if (dst_col_stride == 1 && src_row_stride == 1) {
    // Peel leading columns to align full 32x32 NT tiles to 128B cache lines
    // when row stride is a multiple of 32 floats.
    uint32_t lead = 0u;
    if (use_nt && (((uintptr_t)dst & 3u) == 0u) &&
        (dst_row_stride % MAT2_TRANSPOSE_TILE == 0u)) {
      lead = (MAT2_TRANSPOSE_TILE -
              (uint32_t)(((uintptr_t)dst >> 2) & (MAT2_TRANSPOSE_TILE - 1u))) &
             (MAT2_TRANSPOSE_TILE - 1u);
    }
    for (uint32_t ib = m0; ib < m1;) {
      const uint32_t bi =
          (m1 - ib) < MAT2_TRANSPOSE_TILE ? (m1 - ib) : MAT2_TRANSPOSE_TILE;
      for (uint32_t jb = 0; jb < N;) {
        const uint32_t step =
            (jb == 0u && lead > 0u) ? lead : MAT2_TRANSPOSE_TILE;
        const uint32_t bj = (N - jb) < step ? (N - jb) : step;
        float *db = dst + (size_t)ib * dst_row_stride + jb;
        const float *sb = src + (size_t)jb * src_col_stride + ib;
        if (!use_nt && bi == MAT2_TRANSPOSE_TILE && bj == MAT2_TRANSPOSE_TILE) {
          neon_transpose_32x32_direct(db, sb, dst_row_stride, src_col_stride);
        } else {
          neon_transpose_to_buf32(buf, sb, bj, bi, src_col_stride);
          neon_copy_from_buf32(db, buf, bi, bj, dst_row_stride, use_nt);
        }
        jb += bj;
      }
      ib += bi;
    }
  } else if (dst_row_stride == 1 && src_col_stride == 1) {
    uint32_t lead = 0u;
    if (use_nt && (((uintptr_t)(dst + m0) & 3u) == 0u) &&
        (dst_col_stride % MAT2_TRANSPOSE_TILE == 0u)) {
      lead = (MAT2_TRANSPOSE_TILE - (uint32_t)(((uintptr_t)(dst + m0) >> 2) &
                                               (MAT2_TRANSPOSE_TILE - 1u))) &
             (MAT2_TRANSPOSE_TILE - 1u);
    }
    for (uint32_t ib = m0; ib < m1;) {
      const uint32_t step =
          (ib == m0 && lead > 0u) ? lead : MAT2_TRANSPOSE_TILE;
      const uint32_t bi = (m1 - ib) < step ? (m1 - ib) : step;
      for (uint32_t jb = 0; jb < N;) {
        const uint32_t bj =
            (N - jb) < MAT2_TRANSPOSE_TILE ? (N - jb) : MAT2_TRANSPOSE_TILE;
        float *db = dst + (size_t)jb * dst_col_stride + ib;
        const float *sb = src + (size_t)ib * src_row_stride + jb;
        if (!use_nt && bi == MAT2_TRANSPOSE_TILE && bj == MAT2_TRANSPOSE_TILE) {
          neon_transpose_32x32_direct(db, sb, dst_col_stride, src_row_stride);
        } else {
          neon_transpose_to_buf32(buf, sb, bi, bj, src_row_stride);
          neon_copy_from_buf32(db, buf, bj, bi, dst_col_stride, use_nt);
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

void mat2EwTransposeSquareInPlaceBlockRow(float *p, uint32_t N, uint32_t rs,
                                          uint32_t br) {
  if (N == 0 || br >= mat2_ceil_div_u32(N, MAT2_TRANSPOSE_TILE))
    return;
  MAT2_ALIGN(64) float buf_a[MAT2_TRANSPOSE_TILE * MAT2_TRANSPOSE_TILE];
  MAT2_ALIGN(64) float buf_b[MAT2_TRANSPOSE_TILE * MAT2_TRANSPOSE_TILE];
  const uint32_t ib = br * MAT2_TRANSPOSE_TILE;
  const uint32_t bi =
      (N - ib) < MAT2_TRANSPOSE_TILE ? (N - ib) : MAT2_TRANSPOSE_TILE;

  // Diagonal tile (ib, ib).
  float *diag = p + (size_t)ib * rs + ib;
  neon_transpose_to_buf32(buf_a, diag, bi, bi, rs);
  neon_copy_from_buf32(diag, buf_a, bi, bi, rs, 0);

  // Upper/lower off-diagonal tile pairs (ib, jb) <-> (jb, ib).
  for (uint32_t jb = ib + bi; jb < N;) {
    const uint32_t bj =
        (N - jb) < MAT2_TRANSPOSE_TILE ? (N - jb) : MAT2_TRANSPOSE_TILE;
    float *pa = p + (size_t)ib * rs + jb;
    float *pb = p + (size_t)jb * rs + ib;
    neon_transpose_to_buf32(buf_a, pa, bi, bj, rs);
    neon_transpose_to_buf32(buf_b, pb, bj, bi, rs);
    neon_copy_from_buf32(pa, buf_b, bi, bj, rs, 0);
    neon_copy_from_buf32(pb, buf_a, bj, bi, rs, 0);
    jb += bj;
  }
}

// =============================== Reductions =================================

static inline double neon_sum4_to_f64(float32x4_t a0, float32x4_t a1,
                                      float32x4_t a2, float32x4_t a3) {
  float64x2_t d0 = vaddq_f64(vcvt_f64_f32(vget_low_f32(a0)),
                             vcvt_f64_f32(vget_high_f32(a0)));
  float64x2_t d1 = vaddq_f64(vcvt_f64_f32(vget_low_f32(a1)),
                             vcvt_f64_f32(vget_high_f32(a1)));
  float64x2_t d2 = vaddq_f64(vcvt_f64_f32(vget_low_f32(a2)),
                             vcvt_f64_f32(vget_high_f32(a2)));
  float64x2_t d3 = vaddq_f64(vcvt_f64_f32(vget_low_f32(a3)),
                             vcvt_f64_f32(vget_high_f32(a3)));
  float64x2_t s = vaddq_f64(vaddq_f64(d0, d1), vaddq_f64(d2, d3));
  return vgetq_lane_f64(s, 0) + vgetq_lane_f64(s, 1);
}

double mat2EwSum1D(const float *x, size_t count) {
  double total = 0.0;
  size_t j = 0u;
  while (j + 16u <= count) {
    size_t rem = count - j;
    size_t blk = rem < 256u ? (rem & ~(size_t)15u) : 256u;
    size_t end = j + blk;
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    for (size_t k = j; k < end; k += 16u) {
      a0 = vaddq_f32(a0, vld1q_f32(x + k + 0u));
      a1 = vaddq_f32(a1, vld1q_f32(x + k + 4u));
      a2 = vaddq_f32(a2, vld1q_f32(x + k + 8u));
      a3 = vaddq_f32(a3, vld1q_f32(x + k + 12u));
    }
    double block_sum = neon_sum4_to_f64(a0, a1, a2, a3);
    if (block_sum - block_sum != 0.0) {
      block_sum = 0.0;
      for (size_t k = j; k < end; ++k)
        block_sum += (double)x[k];
    }
    total += block_sum;
    j = end;
  }
  if (j + 4u <= count) {
    float64x2_t ds = vdupq_n_f64(0.0);
    for (; j + 4u <= count; j += 4u) {
      float32x4_t v = vld1q_f32(x + j);
      ds = vaddq_f64(ds, vcvt_f64_f32(vget_low_f32(v)));
      ds = vaddq_f64(ds, vcvt_f64_f32(vget_high_f32(v)));
    }
    total += vgetq_lane_f64(ds, 0) + vgetq_lane_f64(ds, 1);
  }
  for (; j < count; ++j)
    total += (double)x[j];
  return total;
}

float mat2EwMax1D(const float *x, size_t count) {
  assert(count > 0);
  size_t j = 0u;
  float best = x[0];
  if (count >= 16u) {
    float32x4_t m0 = vld1q_f32(x + 0u);
    float32x4_t m1 = vld1q_f32(x + 4u);
    float32x4_t m2 = vld1q_f32(x + 8u);
    float32x4_t m3 = vld1q_f32(x + 12u);
    j = 16u;
    for (; j + 16u <= count; j += 16u) {
      m0 = vmaxq_f32(m0, vld1q_f32(x + j + 0u));
      m1 = vmaxq_f32(m1, vld1q_f32(x + j + 4u));
      m2 = vmaxq_f32(m2, vld1q_f32(x + j + 8u));
      m3 = vmaxq_f32(m3, vld1q_f32(x + j + 12u));
    }
    float32x4_t m = vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
    for (; j + 4u <= count; j += 4u)
      m = vmaxq_f32(m, vld1q_f32(x + j));
    best = vmaxvq_f32(m);
  } else if (count >= 4u) {
    float32x4_t m = vld1q_f32(x);
    j = 4u;
    for (; j + 4u <= count; j += 4u)
      m = vmaxq_f32(m, vld1q_f32(x + j));
    best = vmaxvq_f32(m);
  } else {
    j = 1u;
  }
  for (; j < count; ++j) {
    float v = x[j];
    if (best == best && (v > best || v != v))
      best = v;
  }
  return best;
}

static inline uint32_t neon_find_eq_first(const float *xb, uint32_t len,
                                          float target) {
  float32x4_t vt = vdupq_n_f32(target);
  uint32_t k = 0u;
  for (; k + 4u <= len; k += 4u) {
    uint32x4_t eq = vceqq_f32(vld1q_f32(xb + k), vt);
    if (vmaxvq_u32(eq) != 0u) {
      for (uint32_t t = 0u; t < 4u; ++t) {
        if (xb[k + t] == target)
          return k + t;
      }
    }
  }
  for (; k < len; ++k) {
    if (xb[k] == target)
      return k;
  }
  return 0u;
}

uint32_t mat2EwArgmax1D(const float *x, uint32_t count) {
  assert(count > 0);
  float best = x[0];
  if (best != best)
    return 0u;
  uint32_t best_idx = 0u;
  if (count < 32u) {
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
  for (uint32_t b = 0u; b < count;) {
    uint32_t len = (count - b) < 256u ? (count - b) : 256u;
    const float *xb = x + b;
    float bmax = mat2EwMax1D(xb, (size_t)len);
    if (bmax != bmax) {
      for (uint32_t k = 0u; k < len; ++k) {
        if (xb[k] != xb[k])
          return b + k;
      }
    }
    if (bmax > best) {
      best = bmax;
      best_idx = b + neon_find_eq_first(xb, len, bmax);
    }
    b += len;
  }
  return best_idx;
}

void mat2EwColSumContiguous(double *restrict acc, const float *restrict src,
                            uint32_t width, uint32_t m0, uint32_t m1,
                            uint32_t src_row_stride) {
  if (m0 >= m1 || width == 0u)
    return;
  for (uint32_t i = m0; i < m1; ++i) {
    const float *row = src + (size_t)i * src_row_stride;
    uint32_t j = 0u;
    for (; j + 8u <= width; j += 8u) {
      float32x4_t f0 = vld1q_f32(row + j + 0u);
      float32x4_t f1 = vld1q_f32(row + j + 4u);
      vst1q_f64(acc + j + 0u, vaddq_f64(vld1q_f64(acc + j + 0u),
                                        vcvt_f64_f32(vget_low_f32(f0))));
      vst1q_f64(acc + j + 2u, vaddq_f64(vld1q_f64(acc + j + 2u),
                                        vcvt_f64_f32(vget_high_f32(f0))));
      vst1q_f64(acc + j + 4u, vaddq_f64(vld1q_f64(acc + j + 4u),
                                        vcvt_f64_f32(vget_low_f32(f1))));
      vst1q_f64(acc + j + 6u, vaddq_f64(vld1q_f64(acc + j + 6u),
                                        vcvt_f64_f32(vget_high_f32(f1))));
    }
    for (; j + 4u <= width; j += 4u) {
      float32x4_t f0 = vld1q_f32(row + j);
      vst1q_f64(acc + j + 0u, vaddq_f64(vld1q_f64(acc + j + 0u),
                                        vcvt_f64_f32(vget_low_f32(f0))));
      vst1q_f64(acc + j + 2u, vaddq_f64(vld1q_f64(acc + j + 2u),
                                        vcvt_f64_f32(vget_high_f32(f0))));
    }
    for (; j < width; ++j)
      acc[j] += (double)row[j];
  }
}

void mat2EwColMaxContiguous(float *restrict best, const float *restrict src,
                            uint32_t width, uint32_t m0, uint32_t m1,
                            uint32_t src_row_stride) {
  if (m0 >= m1 || width == 0u)
    return;
  for (uint32_t i = m0; i < m1; ++i) {
    const float *row = src + (size_t)i * src_row_stride;
    uint32_t j = 0u;
    for (; j + 16u <= width; j += 16u) {
      vst1q_f32(best + j + 0u,
                vmaxq_f32(vld1q_f32(best + j + 0u), vld1q_f32(row + j + 0u)));
      vst1q_f32(best + j + 4u,
                vmaxq_f32(vld1q_f32(best + j + 4u), vld1q_f32(row + j + 4u)));
      vst1q_f32(best + j + 8u,
                vmaxq_f32(vld1q_f32(best + j + 8u), vld1q_f32(row + j + 8u)));
      vst1q_f32(best + j + 12u,
                vmaxq_f32(vld1q_f32(best + j + 12u), vld1q_f32(row + j + 12u)));
    }
    for (; j + 4u <= width; j += 4u)
      vst1q_f32(best + j, vmaxq_f32(vld1q_f32(best + j), vld1q_f32(row + j)));
    for (; j < width; ++j) {
      float b = best[j];
      float v = row[j];
      if (b == b && (v > b || v != v))
        best[j] = v;
    }
  }
}

void mat2EwColArgmaxContiguous(float *restrict best, uint32_t *restrict idx,
                               const float *restrict src, uint32_t width,
                               uint32_t m0, uint32_t m1,
                               uint32_t src_row_stride) {
  if (m0 >= m1 || width == 0u)
    return;
  for (uint32_t i = m0; i < m1; ++i) {
    const float *row = src + (size_t)i * src_row_stride;
    const uint32x4_t vrow = vdupq_n_u32(i);
    uint32_t j = 0u;
    for (; j + 8u <= width; j += 8u) {
      float32x4_t b0 = vld1q_f32(best + j + 0u);
      float32x4_t v0 = vld1q_f32(row + j + 0u);
      uint32x4_t take0 = vbicq_u32(vceqq_f32(b0, b0), vcleq_f32(v0, b0));
      vst1q_f32(best + j + 0u, vbslq_f32(take0, v0, b0));
      vst1q_u32(idx + j + 0u, vbslq_u32(take0, vrow, vld1q_u32(idx + j + 0u)));

      float32x4_t b1 = vld1q_f32(best + j + 4u);
      float32x4_t v1 = vld1q_f32(row + j + 4u);
      uint32x4_t take1 = vbicq_u32(vceqq_f32(b1, b1), vcleq_f32(v1, b1));
      vst1q_f32(best + j + 4u, vbslq_f32(take1, v1, b1));
      vst1q_u32(idx + j + 4u, vbslq_u32(take1, vrow, vld1q_u32(idx + j + 4u)));
    }
    for (; j + 4u <= width; j += 4u) {
      float32x4_t b0 = vld1q_f32(best + j);
      float32x4_t v0 = vld1q_f32(row + j);
      uint32x4_t take0 = vbicq_u32(vceqq_f32(b0, b0), vcleq_f32(v0, b0));
      vst1q_f32(best + j, vbslq_f32(take0, v0, b0));
      vst1q_u32(idx + j, vbslq_u32(take0, vrow, vld1q_u32(idx + j)));
    }
    for (; j < width; ++j) {
      float b = best[j];
      float v = row[j];
      if (b == b && (v > b || v != v)) {
        best[j] = v;
        idx[j] = i;
      }
    }
  }
}

#else
typedef int mat2_ew_neon_unused_tu;
#endif
