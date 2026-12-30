#include "kernels/gemm_kernel.h"

#if MAT2_HAVE_NEON
#include <arm_neon.h>
#include <stddef.h>
#include <string.h>

// In-register 4x4 float transpose helper for NEON packing.
static inline void neon_transpose_4x4(float32x4_t *r0, float32x4_t *r1,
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

void mat2GemmPackANeon8(const float *a, uint32_t mr, uint32_t kc,
                        uint32_t a_row_stride, uint32_t a_col_stride,
                        float alpha, uint32_t MR, float *restrict dst) {
  (void)MR;
  if (mr == 8 && a_col_stride == 1) {
    const float *r0 = a + (size_t)0 * a_row_stride;
    const float *r1 = a + (size_t)1 * a_row_stride;
    const float *r2 = a + (size_t)2 * a_row_stride;
    const float *r3 = a + (size_t)3 * a_row_stride;
    const float *r4 = a + (size_t)4 * a_row_stride;
    const float *r5 = a + (size_t)5 * a_row_stride;
    const float *r6 = a + (size_t)6 * a_row_stride;
    const float *r7 = a + (size_t)7 * a_row_stride;
    uint32_t k = 0;
    if (alpha == 1.0f) {
      for (; k + 4 <= kc; k += 4) {
        float32x4_t a0 = vld1q_f32(r0 + k);
        float32x4_t a1 = vld1q_f32(r1 + k);
        float32x4_t a2 = vld1q_f32(r2 + k);
        float32x4_t a3 = vld1q_f32(r3 + k);
        neon_transpose_4x4(&a0, &a1, &a2, &a3);

        float32x4_t a4 = vld1q_f32(r4 + k);
        float32x4_t a5 = vld1q_f32(r5 + k);
        float32x4_t a6 = vld1q_f32(r6 + k);
        float32x4_t a7 = vld1q_f32(r7 + k);
        neon_transpose_4x4(&a4, &a5, &a6, &a7);

        vst1q_f32(dst + 0, a0);
        vst1q_f32(dst + 4, a4);
        vst1q_f32(dst + 8, a1);
        vst1q_f32(dst + 12, a5);
        vst1q_f32(dst + 16, a2);
        vst1q_f32(dst + 20, a6);
        vst1q_f32(dst + 24, a3);
        vst1q_f32(dst + 28, a7);
        dst += 32;
      }
      for (; k < kc; ++k) {
        dst[0] = r0[k];
        dst[1] = r1[k];
        dst[2] = r2[k];
        dst[3] = r3[k];
        dst[4] = r4[k];
        dst[5] = r5[k];
        dst[6] = r6[k];
        dst[7] = r7[k];
        dst += 8;
      }
    } else {
      float32x4_t va = vdupq_n_f32(alpha);
      for (; k + 4 <= kc; k += 4) {
        float32x4_t a0 = vmulq_f32(vld1q_f32(r0 + k), va);
        float32x4_t a1 = vmulq_f32(vld1q_f32(r1 + k), va);
        float32x4_t a2 = vmulq_f32(vld1q_f32(r2 + k), va);
        float32x4_t a3 = vmulq_f32(vld1q_f32(r3 + k), va);
        neon_transpose_4x4(&a0, &a1, &a2, &a3);

        float32x4_t a4 = vmulq_f32(vld1q_f32(r4 + k), va);
        float32x4_t a5 = vmulq_f32(vld1q_f32(r5 + k), va);
        float32x4_t a6 = vmulq_f32(vld1q_f32(r6 + k), va);
        float32x4_t a7 = vmulq_f32(vld1q_f32(r7 + k), va);
        neon_transpose_4x4(&a4, &a5, &a6, &a7);

        vst1q_f32(dst + 0, a0);
        vst1q_f32(dst + 4, a4);
        vst1q_f32(dst + 8, a1);
        vst1q_f32(dst + 12, a5);
        vst1q_f32(dst + 16, a2);
        vst1q_f32(dst + 20, a6);
        vst1q_f32(dst + 24, a3);
        vst1q_f32(dst + 28, a7);
        dst += 32;
      }
      for (; k < kc; ++k) {
        dst[0] = alpha * r0[k];
        dst[1] = alpha * r1[k];
        dst[2] = alpha * r2[k];
        dst[3] = alpha * r3[k];
        dst[4] = alpha * r4[k];
        dst[5] = alpha * r5[k];
        dst[6] = alpha * r6[k];
        dst[7] = alpha * r7[k];
        dst += 8;
      }
    }
    return;
  }

  if (mr == 8 && a_row_stride == 1) {
    if (alpha == 1.0f) {
      for (uint32_t k = 0; k < kc; ++k) {
        const float *col = a + (size_t)k * a_col_stride;
        vst1q_f32(dst + 0, vld1q_f32(col + 0));
        vst1q_f32(dst + 4, vld1q_f32(col + 4));
        dst += 8;
      }
    } else {
      float32x4_t va = vdupq_n_f32(alpha);
      for (uint32_t k = 0; k < kc; ++k) {
        const float *col = a + (size_t)k * a_col_stride;
        vst1q_f32(dst + 0, vmulq_f32(vld1q_f32(col + 0), va));
        vst1q_f32(dst + 4, vmulq_f32(vld1q_f32(col + 4), va));
        dst += 8;
      }
    }
    return;
  }

  for (uint32_t k = 0; k < kc; ++k) {
    const float *ak = a + (size_t)k * a_col_stride;
    for (uint32_t r = 0; r < mr; ++r)
      dst[r] = alpha * ak[(size_t)r * a_row_stride];
    for (uint32_t r = mr; r < 8; ++r)
      dst[r] = 0.0f;
    dst += 8;
  }
}

void mat2GemmPackBNeon12(const float *b, uint32_t kc, uint32_t nr,
                         uint32_t b_row_stride, uint32_t b_col_stride,
                         uint32_t NR, float *restrict dst) {
  (void)NR;
  if (nr == 12 && b_col_stride == 1) {
    for (uint32_t k = 0; k < kc; ++k) {
      const float *row = b + (size_t)k * b_row_stride;
      vst1q_f32(dst + 0, vld1q_f32(row + 0));
      vst1q_f32(dst + 4, vld1q_f32(row + 4));
      vst1q_f32(dst + 8, vld1q_f32(row + 8));
      dst += 12;
    }
    return;
  }

  if (nr == 12 && b_row_stride == 1) {
    const float *c0 = b + (size_t)0 * b_col_stride;
    const float *c1 = b + (size_t)1 * b_col_stride;
    const float *c2 = b + (size_t)2 * b_col_stride;
    const float *c3 = b + (size_t)3 * b_col_stride;
    const float *c4 = b + (size_t)4 * b_col_stride;
    const float *c5 = b + (size_t)5 * b_col_stride;
    const float *c6 = b + (size_t)6 * b_col_stride;
    const float *c7 = b + (size_t)7 * b_col_stride;
    const float *c8 = b + (size_t)8 * b_col_stride;
    const float *c9 = b + (size_t)9 * b_col_stride;
    const float *c10 = b + (size_t)10 * b_col_stride;
    const float *c11 = b + (size_t)11 * b_col_stride;
    uint32_t k = 0;
    for (; k + 4 <= kc; k += 4) {
      float32x4_t v0 = vld1q_f32(c0 + k);
      float32x4_t v1 = vld1q_f32(c1 + k);
      float32x4_t v2 = vld1q_f32(c2 + k);
      float32x4_t v3 = vld1q_f32(c3 + k);
      neon_transpose_4x4(&v0, &v1, &v2, &v3);

      float32x4_t v4 = vld1q_f32(c4 + k);
      float32x4_t v5 = vld1q_f32(c5 + k);
      float32x4_t v6 = vld1q_f32(c6 + k);
      float32x4_t v7 = vld1q_f32(c7 + k);
      neon_transpose_4x4(&v4, &v5, &v6, &v7);

      float32x4_t v8 = vld1q_f32(c8 + k);
      float32x4_t v9 = vld1q_f32(c9 + k);
      float32x4_t v10 = vld1q_f32(c10 + k);
      float32x4_t v11 = vld1q_f32(c11 + k);
      neon_transpose_4x4(&v8, &v9, &v10, &v11);

      vst1q_f32(dst + 0, v0);
      vst1q_f32(dst + 4, v4);
      vst1q_f32(dst + 8, v8);
      vst1q_f32(dst + 12, v1);
      vst1q_f32(dst + 16, v5);
      vst1q_f32(dst + 20, v9);
      vst1q_f32(dst + 24, v2);
      vst1q_f32(dst + 28, v6);
      vst1q_f32(dst + 32, v10);
      vst1q_f32(dst + 36, v3);
      vst1q_f32(dst + 40, v7);
      vst1q_f32(dst + 44, v11);
      dst += 48;
    }
    for (; k < kc; ++k) {
      dst[0] = c0[k];
      dst[1] = c1[k];
      dst[2] = c2[k];
      dst[3] = c3[k];
      dst[4] = c4[k];
      dst[5] = c5[k];
      dst[6] = c6[k];
      dst[7] = c7[k];
      dst[8] = c8[k];
      dst[9] = c9[k];
      dst[10] = c10[k];
      dst[11] = c11[k];
      dst += 12;
    }
    return;
  }

  for (uint32_t k = 0; k < kc; ++k) {
    const float *row = b + (size_t)k * b_row_stride;
    for (uint32_t j = 0; j < nr; ++j)
      dst[j] = row[(size_t)j * b_col_stride];
    for (uint32_t j = nr; j < 12; ++j)
      dst[j] = 0.0f;
    dst += 12;
  }
}

// 24 float32x4_t accumulators + 2 A vectors + 3 B vectors = 29/32 registers.
#define NEON_8X12_K_STEP(ap, bp)                                               \
  do {                                                                         \
    float32x4_t a0 = vld1q_f32((ap) + 0);                                      \
    float32x4_t a1 = vld1q_f32((ap) + 4);                                      \
    float32x4_t b0 = vld1q_f32((bp) + 0);                                      \
    float32x4_t b1 = vld1q_f32((bp) + 4);                                      \
    float32x4_t b2 = vld1q_f32((bp) + 8);                                      \
    c00 = vfmaq_laneq_f32(c00, b0, a0, 0);                                     \
    c01 = vfmaq_laneq_f32(c01, b1, a0, 0);                                     \
    c02 = vfmaq_laneq_f32(c02, b2, a0, 0);                                     \
    c10 = vfmaq_laneq_f32(c10, b0, a0, 1);                                     \
    c11 = vfmaq_laneq_f32(c11, b1, a0, 1);                                     \
    c12 = vfmaq_laneq_f32(c12, b2, a0, 1);                                     \
    c20 = vfmaq_laneq_f32(c20, b0, a0, 2);                                     \
    c21 = vfmaq_laneq_f32(c21, b1, a0, 2);                                     \
    c22 = vfmaq_laneq_f32(c22, b2, a0, 2);                                     \
    c30 = vfmaq_laneq_f32(c30, b0, a0, 3);                                     \
    c31 = vfmaq_laneq_f32(c31, b1, a0, 3);                                     \
    c32 = vfmaq_laneq_f32(c32, b2, a0, 3);                                     \
    c40 = vfmaq_laneq_f32(c40, b0, a1, 0);                                     \
    c41 = vfmaq_laneq_f32(c41, b1, a1, 0);                                     \
    c42 = vfmaq_laneq_f32(c42, b2, a1, 0);                                     \
    c50 = vfmaq_laneq_f32(c50, b0, a1, 1);                                     \
    c51 = vfmaq_laneq_f32(c51, b1, a1, 1);                                     \
    c52 = vfmaq_laneq_f32(c52, b2, a1, 1);                                     \
    c60 = vfmaq_laneq_f32(c60, b0, a1, 2);                                     \
    c61 = vfmaq_laneq_f32(c61, b1, a1, 2);                                     \
    c62 = vfmaq_laneq_f32(c62, b2, a1, 2);                                     \
    c70 = vfmaq_laneq_f32(c70, b0, a1, 3);                                     \
    c71 = vfmaq_laneq_f32(c71, b1, a1, 3);                                     \
    c72 = vfmaq_laneq_f32(c72, b2, a1, 3);                                     \
  } while (0)

#define NEON_STORE_ROW_OVERWRITE(row_ptr, v0, v1, v2)                          \
  do {                                                                         \
    vst1q_f32((row_ptr) + 0, (v0));                                            \
    vst1q_f32((row_ptr) + 4, (v1));                                            \
    vst1q_f32((row_ptr) + 8, (v2));                                            \
  } while (0)

#define NEON_STORE_ROW_ACCUM(row_ptr, v0, v1, v2)                              \
  do {                                                                         \
    vst1q_f32((row_ptr) + 0, vaddq_f32(vld1q_f32((row_ptr) + 0), (v0)));       \
    vst1q_f32((row_ptr) + 4, vaddq_f32(vld1q_f32((row_ptr) + 4), (v1)));       \
    vst1q_f32((row_ptr) + 8, vaddq_f32(vld1q_f32((row_ptr) + 8), (v2)));       \
  } while (0)

#define NEON_STORE_ROW_FUSED_D(c_ptr, d_ptr, v0, v1, v2, vbeta)                \
  do {                                                                         \
    vst1q_f32((c_ptr) + 0, vfmaq_f32((v0), vld1q_f32((d_ptr) + 0), (vbeta)));  \
    vst1q_f32((c_ptr) + 4, vfmaq_f32((v1), vld1q_f32((d_ptr) + 4), (vbeta)));  \
    vst1q_f32((c_ptr) + 8, vfmaq_f32((v2), vld1q_f32((d_ptr) + 8), (vbeta)));  \
  } while (0)

// Note: c and d intentionally omit `restrict` because the GEMM contract allows
// D == C (in-place accumulate).
static void gemmUkernelNeon8x12Full(uint32_t kc, const float *restrict pa,
                                    const float *restrict pb, float *c,
                                    uint32_t c_row_stride, const float *d,
                                    uint32_t d_row_stride, float beta,
                                    int has_d, int accumulate) {
  float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f),
              c02 = vdupq_n_f32(0.0f);
  float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f),
              c12 = vdupq_n_f32(0.0f);
  float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f),
              c22 = vdupq_n_f32(0.0f);
  float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f),
              c32 = vdupq_n_f32(0.0f);
  float32x4_t c40 = vdupq_n_f32(0.0f), c41 = vdupq_n_f32(0.0f),
              c42 = vdupq_n_f32(0.0f);
  float32x4_t c50 = vdupq_n_f32(0.0f), c51 = vdupq_n_f32(0.0f),
              c52 = vdupq_n_f32(0.0f);
  float32x4_t c60 = vdupq_n_f32(0.0f), c61 = vdupq_n_f32(0.0f),
              c62 = vdupq_n_f32(0.0f);
  float32x4_t c70 = vdupq_n_f32(0.0f), c71 = vdupq_n_f32(0.0f),
              c72 = vdupq_n_f32(0.0f);

  uint32_t k = 0;
  for (; k + 4 <= kc; k += 4) {
#if defined(__GNUC__) || defined(__clang__)
    // Prefetch 8 k-steps ahead once per 4-step unroll (amortizes issue cost on
    // Apple Silicon while helping weaker prefetchers like Cortex-A72).
    __builtin_prefetch(pa + 64, 0, 3);
    __builtin_prefetch(pb + 96, 0, 3);
    __builtin_prefetch(pb + 128, 0, 3);
#endif
    NEON_8X12_K_STEP(pa + 0, pb + 0);
    NEON_8X12_K_STEP(pa + 8, pb + 12);
    NEON_8X12_K_STEP(pa + 16, pb + 24);
    NEON_8X12_K_STEP(pa + 24, pb + 36);
    pa += 32;
    pb += 48;
  }
  for (; k < kc; ++k) {
    NEON_8X12_K_STEP(pa, pb);
    pa += 8;
    pb += 12;
  }

  if (accumulate) {
    NEON_STORE_ROW_ACCUM(c + (size_t)0 * c_row_stride, c00, c01, c02);
    NEON_STORE_ROW_ACCUM(c + (size_t)1 * c_row_stride, c10, c11, c12);
    NEON_STORE_ROW_ACCUM(c + (size_t)2 * c_row_stride, c20, c21, c22);
    NEON_STORE_ROW_ACCUM(c + (size_t)3 * c_row_stride, c30, c31, c32);
    NEON_STORE_ROW_ACCUM(c + (size_t)4 * c_row_stride, c40, c41, c42);
    NEON_STORE_ROW_ACCUM(c + (size_t)5 * c_row_stride, c50, c51, c52);
    NEON_STORE_ROW_ACCUM(c + (size_t)6 * c_row_stride, c60, c61, c62);
    NEON_STORE_ROW_ACCUM(c + (size_t)7 * c_row_stride, c70, c71, c72);
  } else if (has_d) {
    float32x4_t vbeta = vdupq_n_f32(beta);
    NEON_STORE_ROW_FUSED_D(c + (size_t)0 * c_row_stride,
                           d + (size_t)0 * d_row_stride, c00, c01, c02, vbeta);
    NEON_STORE_ROW_FUSED_D(c + (size_t)1 * c_row_stride,
                           d + (size_t)1 * d_row_stride, c10, c11, c12, vbeta);
    NEON_STORE_ROW_FUSED_D(c + (size_t)2 * c_row_stride,
                           d + (size_t)2 * d_row_stride, c20, c21, c22, vbeta);
    NEON_STORE_ROW_FUSED_D(c + (size_t)3 * c_row_stride,
                           d + (size_t)3 * d_row_stride, c30, c31, c32, vbeta);
    NEON_STORE_ROW_FUSED_D(c + (size_t)4 * c_row_stride,
                           d + (size_t)4 * d_row_stride, c40, c41, c42, vbeta);
    NEON_STORE_ROW_FUSED_D(c + (size_t)5 * c_row_stride,
                           d + (size_t)5 * d_row_stride, c50, c51, c52, vbeta);
    NEON_STORE_ROW_FUSED_D(c + (size_t)6 * c_row_stride,
                           d + (size_t)6 * d_row_stride, c60, c61, c62, vbeta);
    NEON_STORE_ROW_FUSED_D(c + (size_t)7 * c_row_stride,
                           d + (size_t)7 * d_row_stride, c70, c71, c72, vbeta);
  } else {
    NEON_STORE_ROW_OVERWRITE(c + (size_t)0 * c_row_stride, c00, c01, c02);
    NEON_STORE_ROW_OVERWRITE(c + (size_t)1 * c_row_stride, c10, c11, c12);
    NEON_STORE_ROW_OVERWRITE(c + (size_t)2 * c_row_stride, c20, c21, c22);
    NEON_STORE_ROW_OVERWRITE(c + (size_t)3 * c_row_stride, c30, c31, c32);
    NEON_STORE_ROW_OVERWRITE(c + (size_t)4 * c_row_stride, c40, c41, c42);
    NEON_STORE_ROW_OVERWRITE(c + (size_t)5 * c_row_stride, c50, c51, c52);
    NEON_STORE_ROW_OVERWRITE(c + (size_t)6 * c_row_stride, c60, c61, c62);
    NEON_STORE_ROW_OVERWRITE(c + (size_t)7 * c_row_stride, c70, c71, c72);
  }
}

// Kept out-of-line so its stack array `tmp` does not force a stack frame or
// stack canary onto the hot full-tile path of mat2GemmUkernelNeon8x12.
static MAT2_NOINLINE void gemmUkernelNeon8x12Edge(
    uint32_t kc, const float *restrict pa, const float *restrict pb, float *c,
    uint32_t c_row_stride, uint32_t c_col_stride, const float *d,
    uint32_t d_row_stride, uint32_t d_col_stride, uint32_t mr, uint32_t nr,
    float beta, int has_d, int accumulate) {
  MAT2_ALIGN(16) float tmp[8 * 12];
  gemmUkernelNeon8x12Full(kc, pa, pb, tmp, 12, NULL, 0, 0.0f, 0, 0);
  mat2GemmStoreTileGeneric(tmp, 12, c, c_row_stride, c_col_stride, d,
                           d_row_stride, d_col_stride, mr, nr, beta, has_d,
                           accumulate);
}

void mat2GemmUkernelNeon8x12(uint32_t kc, const float *restrict pa,
                             const float *restrict pb, float *c,
                             uint32_t c_row_stride, uint32_t c_col_stride,
                             const float *d, uint32_t d_row_stride,
                             uint32_t d_col_stride, uint32_t mr, uint32_t nr,
                             float beta, int has_d, int accumulate) {
  if (mr == 8 && nr == 12 && c_col_stride == 1 &&
      (accumulate || !has_d || d_col_stride == 1)) {
    gemmUkernelNeon8x12Full(kc, pa, pb, c, c_row_stride, d, d_row_stride, beta,
                            has_d, accumulate);
    return;
  }
  gemmUkernelNeon8x12Edge(kc, pa, pb, c, c_row_stride, c_col_stride, d,
                          d_row_stride, d_col_stride, mr, nr, beta, has_d,
                          accumulate);
}

// ============================== Row-GEMV (NEON) =============================

void mat2GemmRowGemvRowMajorNeon(const float *a, uint32_t a_col_stride,
                                 const float *b, uint32_t b_row_stride,
                                 float *c, uint32_t c_col_stride,
                                 const float *d, uint32_t d_col_stride,
                                 uint32_t n, uint32_t k, float alpha,
                                 float beta, int has_d) {
  if (n == 0 || k == 0)
    return;

  MAT2_ALIGN(64) float acc[MATMUL_GEMV_ROWMAJOR_STRIP];
  const size_t b_rs = (size_t)b_row_stride;

  for (uint32_t j0 = 0; j0 < n; j0 += MATMUL_GEMV_ROWMAJOR_STRIP) {
    uint32_t len = (n - j0 < MATMUL_GEMV_ROWMAJOR_STRIP)
                       ? (n - j0)
                       : MATMUL_GEMV_ROWMAJOR_STRIP;
    memset(acc, 0, (size_t)len * sizeof(float));

    const float *b_strip = b + j0;
    uint32_t kk = 0;
    for (; kk + 4u <= k; kk += 4u) {
      const float a0 = alpha * a[(size_t)(kk + 0u) * a_col_stride];
      const float a1 = alpha * a[(size_t)(kk + 1u) * a_col_stride];
      const float a2 = alpha * a[(size_t)(kk + 2u) * a_col_stride];
      const float a3 = alpha * a[(size_t)(kk + 3u) * a_col_stride];
      const float32x4_t va0 = vdupq_n_f32(a0);
      const float32x4_t va1 = vdupq_n_f32(a1);
      const float32x4_t va2 = vdupq_n_f32(a2);
      const float32x4_t va3 = vdupq_n_f32(a3);
      const float *r0 = b_strip + (size_t)kk * b_rs;
      const float *r1 = r0 + b_rs;
      const float *r2 = r1 + b_rs;
      const float *r3 = r2 + b_rs;

      uint32_t j = 0;
      for (; j + 16u <= len; j += 16u) {
        float32x4_t s0 = vld1q_f32(acc + j + 0u);
        float32x4_t s1 = vld1q_f32(acc + j + 4u);
        float32x4_t s2 = vld1q_f32(acc + j + 8u);
        float32x4_t s3 = vld1q_f32(acc + j + 12u);

        s0 = vfmaq_f32(s0, va0, vld1q_f32(r0 + j + 0u));
        s1 = vfmaq_f32(s1, va0, vld1q_f32(r0 + j + 4u));
        s2 = vfmaq_f32(s2, va0, vld1q_f32(r0 + j + 8u));
        s3 = vfmaq_f32(s3, va0, vld1q_f32(r0 + j + 12u));

        s0 = vfmaq_f32(s0, va1, vld1q_f32(r1 + j + 0u));
        s1 = vfmaq_f32(s1, va1, vld1q_f32(r1 + j + 4u));
        s2 = vfmaq_f32(s2, va1, vld1q_f32(r1 + j + 8u));
        s3 = vfmaq_f32(s3, va1, vld1q_f32(r1 + j + 12u));

        s0 = vfmaq_f32(s0, va2, vld1q_f32(r2 + j + 0u));
        s1 = vfmaq_f32(s1, va2, vld1q_f32(r2 + j + 4u));
        s2 = vfmaq_f32(s2, va2, vld1q_f32(r2 + j + 8u));
        s3 = vfmaq_f32(s3, va2, vld1q_f32(r2 + j + 12u));

        s0 = vfmaq_f32(s0, va3, vld1q_f32(r3 + j + 0u));
        s1 = vfmaq_f32(s1, va3, vld1q_f32(r3 + j + 4u));
        s2 = vfmaq_f32(s2, va3, vld1q_f32(r3 + j + 8u));
        s3 = vfmaq_f32(s3, va3, vld1q_f32(r3 + j + 12u));

        vst1q_f32(acc + j + 0u, s0);
        vst1q_f32(acc + j + 4u, s1);
        vst1q_f32(acc + j + 8u, s2);
        vst1q_f32(acc + j + 12u, s3);
      }
      for (; j + 4u <= len; j += 4u) {
        float32x4_t s0 = vld1q_f32(acc + j);
        s0 = vfmaq_f32(s0, va0, vld1q_f32(r0 + j));
        s0 = vfmaq_f32(s0, va1, vld1q_f32(r1 + j));
        s0 = vfmaq_f32(s0, va2, vld1q_f32(r2 + j));
        s0 = vfmaq_f32(s0, va3, vld1q_f32(r3 + j));
        vst1q_f32(acc + j, s0);
      }
      for (; j < len; ++j)
        acc[j] += a0 * r0[j] + a1 * r1[j] + a2 * r2[j] + a3 * r3[j];
    }
    for (; kk < k; ++kk) {
      const float ak = alpha * a[(size_t)kk * a_col_stride];
      const float32x4_t vak = vdupq_n_f32(ak);
      const float *rk = b_strip + (size_t)kk * b_rs;

      uint32_t j = 0;
      for (; j + 16u <= len; j += 16u) {
        vst1q_f32(acc + j + 0u, vfmaq_f32(vld1q_f32(acc + j + 0u), vak,
                                          vld1q_f32(rk + j + 0u)));
        vst1q_f32(acc + j + 4u, vfmaq_f32(vld1q_f32(acc + j + 4u), vak,
                                          vld1q_f32(rk + j + 4u)));
        vst1q_f32(acc + j + 8u, vfmaq_f32(vld1q_f32(acc + j + 8u), vak,
                                          vld1q_f32(rk + j + 8u)));
        vst1q_f32(acc + j + 12u, vfmaq_f32(vld1q_f32(acc + j + 12u), vak,
                                           vld1q_f32(rk + j + 12u)));
      }
      for (; j + 4u <= len; j += 4u)
        vst1q_f32(acc + j,
                  vfmaq_f32(vld1q_f32(acc + j), vak, vld1q_f32(rk + j)));
      for (; j < len; ++j)
        acc[j] += ak * rk[j];
    }

    float *c_dst = c + (size_t)j0 * c_col_stride;
    if (c_col_stride == 1u && !has_d) {
      memcpy(c_dst, acc, (size_t)len * sizeof(float));
    } else if (c_col_stride == 1u && has_d && d_col_stride == 1u) {
      const float *d_src = d + j0;
      const float32x4_t vbeta = vdupq_n_f32(beta);
      uint32_t j = 0;
      for (; j + 16u <= len; j += 16u) {
        vst1q_f32(c_dst + j + 0u, vfmaq_f32(vld1q_f32(acc + j + 0u),
                                            vld1q_f32(d_src + j + 0u), vbeta));
        vst1q_f32(c_dst + j + 4u, vfmaq_f32(vld1q_f32(acc + j + 4u),
                                            vld1q_f32(d_src + j + 4u), vbeta));
        vst1q_f32(c_dst + j + 8u, vfmaq_f32(vld1q_f32(acc + j + 8u),
                                            vld1q_f32(d_src + j + 8u), vbeta));
        vst1q_f32(c_dst + j + 12u,
                  vfmaq_f32(vld1q_f32(acc + j + 12u),
                            vld1q_f32(d_src + j + 12u), vbeta));
      }
      for (; j + 4u <= len; j += 4u)
        vst1q_f32(c_dst + j,
                  vfmaq_f32(vld1q_f32(acc + j), vld1q_f32(d_src + j), vbeta));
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
}

void mat2GemmRowGemvColMajorNeon(const float *ax, const float *b,
                                 uint32_t b_col_stride, float *c,
                                 uint32_t c_col_stride, const float *d,
                                 uint32_t d_col_stride, uint32_t n, uint32_t kc,
                                 float beta, int has_d, int accumulate) {
  if (n == 0 || kc == 0)
    return;

  const size_t b_cs = (size_t)b_col_stride;
  uint32_t j = 0;

  for (; j + 4u <= n; j += 4u) {
    const float *b0 = b + (size_t)(j + 0u) * b_cs;
    const float *b1 = b + (size_t)(j + 1u) * b_cs;
    const float *b2 = b + (size_t)(j + 2u) * b_cs;
    const float *b3 = b + (size_t)(j + 3u) * b_cs;

    float32x4_t s0a = vdupq_n_f32(0.0f), s0b = vdupq_n_f32(0.0f);
    float32x4_t s1a = vdupq_n_f32(0.0f), s1b = vdupq_n_f32(0.0f);
    float32x4_t s2a = vdupq_n_f32(0.0f), s2b = vdupq_n_f32(0.0f);
    float32x4_t s3a = vdupq_n_f32(0.0f), s3b = vdupq_n_f32(0.0f);

    uint32_t kk = 0;
    for (; kk + 8u <= kc; kk += 8u) {
      float32x4_t x0 = vld1q_f32(ax + kk);
      float32x4_t x1 = vld1q_f32(ax + kk + 4u);
      s0a = vfmaq_f32(s0a, x0, vld1q_f32(b0 + kk));
      s1a = vfmaq_f32(s1a, x0, vld1q_f32(b1 + kk));
      s2a = vfmaq_f32(s2a, x0, vld1q_f32(b2 + kk));
      s3a = vfmaq_f32(s3a, x0, vld1q_f32(b3 + kk));
      s0b = vfmaq_f32(s0b, x1, vld1q_f32(b0 + kk + 4u));
      s1b = vfmaq_f32(s1b, x1, vld1q_f32(b1 + kk + 4u));
      s2b = vfmaq_f32(s2b, x1, vld1q_f32(b2 + kk + 4u));
      s3b = vfmaq_f32(s3b, x1, vld1q_f32(b3 + kk + 4u));
    }
    for (; kk + 4u <= kc; kk += 4u) {
      float32x4_t x0 = vld1q_f32(ax + kk);
      s0a = vfmaq_f32(s0a, x0, vld1q_f32(b0 + kk));
      s1a = vfmaq_f32(s1a, x0, vld1q_f32(b1 + kk));
      s2a = vfmaq_f32(s2a, x0, vld1q_f32(b2 + kk));
      s3a = vfmaq_f32(s3a, x0, vld1q_f32(b3 + kk));
    }

    float sum0 = vaddvq_f32(vaddq_f32(s0a, s0b));
    float sum1 = vaddvq_f32(vaddq_f32(s1a, s1b));
    float sum2 = vaddvq_f32(vaddq_f32(s2a, s2b));
    float sum3 = vaddvq_f32(vaddq_f32(s3a, s3b));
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
    float32x4_t sa = vdupq_n_f32(0.0f), sb = vdupq_n_f32(0.0f);
    uint32_t kk = 0;
    for (; kk + 8u <= kc; kk += 8u) {
      sa = vfmaq_f32(sa, vld1q_f32(ax + kk), vld1q_f32(bj + kk));
      sb = vfmaq_f32(sb, vld1q_f32(ax + kk + 4u), vld1q_f32(bj + kk + 4u));
    }
    for (; kk + 4u <= kc; kk += 4u)
      sa = vfmaq_f32(sa, vld1q_f32(ax + kk), vld1q_f32(bj + kk));
    float sum = vaddvq_f32(vaddq_f32(sa, sb));
    for (; kk < kc; ++kk)
      sum += ax[kk] * bj[kk];

    if (accumulate)
      c[(size_t)j * c_col_stride] += sum;
    else if (has_d)
      c[(size_t)j * c_col_stride] = sum + beta * d[(size_t)j * d_col_stride];
    else
      c[(size_t)j * c_col_stride] = sum;
  }
}

// ============================== Tiny GEMM (NEON) ============================

static inline void neon_tiny_store_vec4(float32x4_t v, float *c_dst,
                                        uint32_t c_cs, const float *d_src,
                                        uint32_t d_cs, float beta, int has_d) {
  if (c_cs == 1u && (!has_d || d_cs == 1u)) {
    if (has_d)
      vst1q_f32(c_dst, vfmaq_f32(v, vld1q_f32(d_src), vdupq_n_f32(beta)));
    else
      vst1q_f32(c_dst, v);
    return;
  }
  MAT2_ALIGN(16) float tmp[4];
  vst1q_f32(tmp, v);
  if (has_d) {
    for (uint32_t u = 0; u < 4u; ++u)
      c_dst[(size_t)u * c_cs] = tmp[u] + beta * d_src[(size_t)u * d_cs];
  } else {
    for (uint32_t u = 0; u < 4u; ++u)
      c_dst[(size_t)u * c_cs] = tmp[u];
  }
}

void mat2GemmTinyNeon(const float *a, uint32_t a_row_stride,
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
      for (; j + 8u <= n; j += 8u) {
        float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
        float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);
        float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f);
        float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f);
        for (uint32_t kk = 0; kk < k; ++kk) {
          const float *bk = b + (size_t)kk * b_row_stride + j;
          float32x4_t b0 = vld1q_f32(bk + 0u);
          float32x4_t b1 = vld1q_f32(bk + 4u);
          float32x4_t va;
          va = vdupq_n_f32(alpha * r0[kk]);
          c00 = vfmaq_f32(c00, va, b0);
          c01 = vfmaq_f32(c01, va, b1);
          va = vdupq_n_f32(alpha * r1[kk]);
          c10 = vfmaq_f32(c10, va, b0);
          c11 = vfmaq_f32(c11, va, b1);
          va = vdupq_n_f32(alpha * r2[kk]);
          c20 = vfmaq_f32(c20, va, b0);
          c21 = vfmaq_f32(c21, va, b1);
          va = vdupq_n_f32(alpha * r3[kk]);
          c30 = vfmaq_f32(c30, va, b0);
          c31 = vfmaq_f32(c31, va, b1);
        }
        const size_t c_off0 = (size_t)j * c_col_stride;
        const size_t c_off4 = (size_t)(j + 4u) * c_col_stride;
        const size_t d_off0 = (size_t)j * d_col_stride;
        const size_t d_off4 = (size_t)(j + 4u) * d_col_stride;
        neon_tiny_store_vec4(c00, c0_row + c_off0, c_col_stride,
                             has_d ? d0_row + d_off0 : NULL, d_col_stride, beta,
                             has_d);
        neon_tiny_store_vec4(c01, c0_row + c_off4, c_col_stride,
                             has_d ? d0_row + d_off4 : NULL, d_col_stride, beta,
                             has_d);
        neon_tiny_store_vec4(c10, c1_row + c_off0, c_col_stride,
                             has_d ? d1_row + d_off0 : NULL, d_col_stride, beta,
                             has_d);
        neon_tiny_store_vec4(c11, c1_row + c_off4, c_col_stride,
                             has_d ? d1_row + d_off4 : NULL, d_col_stride, beta,
                             has_d);
        neon_tiny_store_vec4(c20, c2_row + c_off0, c_col_stride,
                             has_d ? d2_row + d_off0 : NULL, d_col_stride, beta,
                             has_d);
        neon_tiny_store_vec4(c21, c2_row + c_off4, c_col_stride,
                             has_d ? d2_row + d_off4 : NULL, d_col_stride, beta,
                             has_d);
        neon_tiny_store_vec4(c30, c3_row + c_off0, c_col_stride,
                             has_d ? d3_row + d_off0 : NULL, d_col_stride, beta,
                             has_d);
        neon_tiny_store_vec4(c31, c3_row + c_off4, c_col_stride,
                             has_d ? d3_row + d_off4 : NULL, d_col_stride, beta,
                             has_d);
      }
      for (; j + 4u <= n; j += 4u) {
        float32x4_t c00 = vdupq_n_f32(0.0f);
        float32x4_t c10 = vdupq_n_f32(0.0f);
        float32x4_t c20 = vdupq_n_f32(0.0f);
        float32x4_t c30 = vdupq_n_f32(0.0f);
        for (uint32_t kk = 0; kk < k; ++kk) {
          float32x4_t b0 = vld1q_f32(b + (size_t)kk * b_row_stride + j);
          c00 = vfmaq_f32(c00, vdupq_n_f32(alpha * r0[kk]), b0);
          c10 = vfmaq_f32(c10, vdupq_n_f32(alpha * r1[kk]), b0);
          c20 = vfmaq_f32(c20, vdupq_n_f32(alpha * r2[kk]), b0);
          c30 = vfmaq_f32(c30, vdupq_n_f32(alpha * r3[kk]), b0);
        }
        const size_t c_off = (size_t)j * c_col_stride;
        const size_t d_off = (size_t)j * d_col_stride;
        neon_tiny_store_vec4(c00, c0_row + c_off, c_col_stride,
                             has_d ? d0_row + d_off : NULL, d_col_stride, beta,
                             has_d);
        neon_tiny_store_vec4(c10, c1_row + c_off, c_col_stride,
                             has_d ? d1_row + d_off : NULL, d_col_stride, beta,
                             has_d);
        neon_tiny_store_vec4(c20, c2_row + c_off, c_col_stride,
                             has_d ? d2_row + d_off : NULL, d_col_stride, beta,
                             has_d);
        neon_tiny_store_vec4(c30, c3_row + c_off, c_col_stride,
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
      for (; j + 8u <= n; j += 8u) {
        float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
        for (uint32_t kk = 0; kk < k; ++kk) {
          const float *bk = b + (size_t)kk * b_row_stride + j;
          float32x4_t va = vdupq_n_f32(alpha * r0[kk]);
          c00 = vfmaq_f32(c00, va, vld1q_f32(bk + 0u));
          c01 = vfmaq_f32(c01, va, vld1q_f32(bk + 4u));
        }
        neon_tiny_store_vec4(c00, c0_row + (size_t)j * c_col_stride,
                             c_col_stride,
                             has_d ? d0_row + (size_t)j * d_col_stride : NULL,
                             d_col_stride, beta, has_d);
        neon_tiny_store_vec4(
            c01, c0_row + (size_t)(j + 4u) * c_col_stride, c_col_stride,
            has_d ? d0_row + (size_t)(j + 4u) * d_col_stride : NULL,
            d_col_stride, beta, has_d);
      }
      for (; j + 4u <= n; j += 4u) {
        float32x4_t c00 = vdupq_n_f32(0.0f);
        for (uint32_t kk = 0; kk < k; ++kk) {
          float32x4_t va = vdupq_n_f32(alpha * r0[kk]);
          c00 =
              vfmaq_f32(c00, va, vld1q_f32(b + (size_t)kk * b_row_stride + j));
        }
        neon_tiny_store_vec4(c00, c0_row + (size_t)j * c_col_stride,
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
    return;
  }

  // T2: A * B^T (both contiguous along K).
  if (k > 1u && a_col_stride == 1u && b_row_stride == 1u) {
    const float32x4_t valpha = vdupq_n_f32(alpha);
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
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
        uint32_t kk = 0;
        for (; kk + 4u <= k; kk += 4u) {
          float32x4_t x = vmulq_f32(vld1q_f32(a_row + kk), valpha);
          s0 = vfmaq_f32(s0, x, vld1q_f32(b0 + kk));
          s1 = vfmaq_f32(s1, x, vld1q_f32(b1 + kk));
          s2 = vfmaq_f32(s2, x, vld1q_f32(b2 + kk));
          s3 = vfmaq_f32(s3, x, vld1q_f32(b3 + kk));
        }
        float sum0 = vaddvq_f32(s0), sum1 = vaddvq_f32(s1);
        float sum2 = vaddvq_f32(s2), sum3 = vaddvq_f32(s3);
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
        float32x4_t s0 = vdupq_n_f32(0.0f);
        uint32_t kk = 0;
        for (; kk + 4u <= k; kk += 4u) {
          float32x4_t x = vmulq_f32(vld1q_f32(a_row + kk), valpha);
          s0 = vfmaq_f32(s0, x, vld1q_f32(bj + kk));
        }
        float sum = vaddvq_f32(s0);
        for (; kk < k; ++kk)
          sum += (alpha * a_row[kk]) * bj[kk];
        if (has_d)
          c_row[(size_t)j * c_col_stride] =
              sum + beta * d_row[(size_t)j * d_col_stride];
        else
          c_row[(size_t)j * c_col_stride] = sum;
      }
    }
    return;
  }

  // T3: general strided fallback.
  mat2GemmTinyGeneric(a, a_row_stride, a_col_stride, b, b_row_stride,
                      b_col_stride, c, c_row_stride, c_col_stride, d,
                      d_row_stride, d_col_stride, m, n, k, alpha, beta, has_d);
}

#else
typedef int mat2_gemm_neon_unused_tu;
#endif
