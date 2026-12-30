#include "kernels/gemm_kernel.h"
#include <stddef.h>
#include <string.h>

void mat2GemmStoreTileGeneric(const float *tmp, uint32_t tmp_stride, float *c,
                              uint32_t c_row_stride, uint32_t c_col_stride,
                              const float *d, uint32_t d_row_stride,
                              uint32_t d_col_stride, uint32_t mr, uint32_t nr,
                              float beta, int has_d, int accumulate) {
  if (accumulate) {
    for (uint32_t i = 0; i < mr; ++i) {
      const float *src = tmp + (size_t)i * tmp_stride;
      float *c_row = c + (size_t)i * c_row_stride;
      if (c_col_stride == 1) {
        for (uint32_t j = 0; j < nr; ++j)
          c_row[j] += src[j];
      } else {
        for (uint32_t j = 0; j < nr; ++j)
          c_row[(size_t)j * c_col_stride] += src[j];
      }
    }
  } else if (has_d) {
    for (uint32_t i = 0; i < mr; ++i) {
      const float *src = tmp + (size_t)i * tmp_stride;
      float *c_row = c + (size_t)i * c_row_stride;
      const float *d_row = d + (size_t)i * d_row_stride;
      if (c_col_stride == 1 && d_col_stride == 1) {
        for (uint32_t j = 0; j < nr; ++j)
          c_row[j] = src[j] + beta * d_row[j];
      } else {
        for (uint32_t j = 0; j < nr; ++j)
          c_row[(size_t)j * c_col_stride] =
              src[j] + beta * d_row[(size_t)j * d_col_stride];
      }
    }
  } else {
    for (uint32_t i = 0; i < mr; ++i) {
      const float *src = tmp + (size_t)i * tmp_stride;
      float *c_row = c + (size_t)i * c_row_stride;
      if (c_col_stride == 1) {
        for (uint32_t j = 0; j < nr; ++j)
          c_row[j] = src[j];
      } else {
        for (uint32_t j = 0; j < nr; ++j)
          c_row[(size_t)j * c_col_stride] = src[j];
      }
    }
  }
}

void mat2GemmPackAGeneric(const float *a, uint32_t mr, uint32_t kc,
                          uint32_t a_row_stride, uint32_t a_col_stride,
                          float alpha, uint32_t MR, float *restrict dst) {
  if (alpha == 1.0f) {
    for (uint32_t k = 0; k < kc; ++k) {
      const float *ak = a + (size_t)k * a_col_stride;
      for (uint32_t r = 0; r < mr; ++r)
        dst[r] = ak[(size_t)r * a_row_stride];
      for (uint32_t r = mr; r < MR; ++r)
        dst[r] = 0.0f;
      dst += MR;
    }
  } else {
    for (uint32_t k = 0; k < kc; ++k) {
      const float *ak = a + (size_t)k * a_col_stride;
      for (uint32_t r = 0; r < mr; ++r)
        dst[r] = alpha * ak[(size_t)r * a_row_stride];
      for (uint32_t r = mr; r < MR; ++r)
        dst[r] = 0.0f;
      dst += MR;
    }
  }
}

void mat2GemmPackBGeneric(const float *b, uint32_t kc, uint32_t nr,
                          uint32_t b_row_stride, uint32_t b_col_stride,
                          uint32_t NR, float *restrict dst) {
  if (b_col_stride == 1 && nr == NR) {
    for (uint32_t k = 0; k < kc; ++k) {
      memcpy(dst, b + (size_t)k * b_row_stride, (size_t)NR * sizeof(float));
      dst += NR;
    }
    return;
  }
  for (uint32_t k = 0; k < kc; ++k) {
    const float *row = b + (size_t)k * b_row_stride;
    for (uint32_t j = 0; j < nr; ++j)
      dst[j] = row[(size_t)j * b_col_stride];
    for (uint32_t j = nr; j < NR; ++j)
      dst[j] = 0.0f;
    dst += NR;
  }
}

void mat2GemmPackBPanelsRange(void *context, uint32_t p0, uint32_t p1) {
  const Mat2PackBContext *ctx = (const Mat2PackBContext *)context;
  const uint32_t nr_step = ctx->nr;
  for (uint32_t p = p0; p < p1; ++p) {
    uint32_t j = p * nr_step;
    uint32_t nr = (ctx->nc - j < nr_step) ? (ctx->nc - j) : nr_step;
    const float *b_src = ctx->b + (size_t)j * ctx->b_col_stride;
    float *b_dst = ctx->pack_b + (size_t)p * ctx->kc * nr_step;
    ctx->pack_b_fn(b_src, ctx->kc, nr, ctx->b_row_stride, ctx->b_col_stride,
                   nr_step, b_dst);
  }
}

Mat2PackBScratch mat2GemmAcquirePackB(uint32_t N, uint32_t K, uint32_t NR,
                                      uint32_t max_kc_cap, uint32_t max_nc_cap,
                                      float *stack_buf, size_t stack_cap) {
  if (NR == 0)
    NR = 1u;
  uint32_t kc_block = max_kc_cap > 0 ? max_kc_cap : 1u;
  uint32_t max_kc = (K > 0 && K < kc_block) ? K : kc_block;
  if (K == 0)
    max_kc = 1u;
  uint32_t nc_block;
  if (max_nc_cap > 0) {
    nc_block = (max_nc_cap / NR) * NR;
  } else {
    size_t cap_floats = (size_t)MATMUL_PACKB_MAX_BYTES / sizeof(float);
    size_t cap_nc = (cap_floats / max_kc / NR) * NR;
    nc_block = (cap_nc > (size_t)UINT32_MAX) ? ((UINT32_MAX / NR) * NR)
                                             : (uint32_t)cap_nc;
  }
  if (nc_block < NR)
    nc_block = NR;

  uint32_t max_nc = N < nc_block ? N : nc_block;
  uint64_t max_nc_padded = mat2_round_up_u64(max_nc, NR);

  Mat2PackBScratch scratch = {stack_buf, NULL, kc_block, nc_block};
  size_t max_alloc_floats = SIZE_MAX / sizeof(float);
  if (max_nc_padded <= (uint64_t)(max_alloc_floats / max_kc)) {
    size_t pack_b_floats = (size_t)max_nc_padded * (size_t)max_kc;
    if (pack_b_floats <= stack_cap)
      return scratch;
    float *heap =
        (float *)mat2_aligned_alloc(64, pack_b_floats * sizeof(float));
    if (heap) {
      scratch.data = heap;
      scratch.heap = heap;
      return scratch;
    }
  }

  // OOM fallback into stack_buf: clamp kc_block <= max_kc_cap so stack-local
  // packA[MAT2_GEMM_MAX_MR * max_kc_cap] can never overflow, and respect
  // max_nc_cap when set. Caller guarantees stack_cap >= NR.
  uint32_t fallback_kc = kc_block < 64u ? kc_block : 64u;
  uint32_t fallback_nc = (uint32_t)((stack_cap / fallback_kc / NR) * NR);
  if (fallback_nc < NR) {
    fallback_nc = NR;
    uint32_t fit_kc = (uint32_t)(stack_cap / NR);
    if (fit_kc == 0)
      fit_kc = 1u;
    if (fit_kc < fallback_kc)
      fallback_kc = fit_kc;
  }
  if (max_nc_cap > 0 && fallback_nc > nc_block)
    fallback_nc = nc_block;
  scratch.kc_block = fallback_kc;
  scratch.nc_block = fallback_nc;
  return scratch;
}

// ==================== Shared GEMV / Tiny GEMM helpers =======================

void mat2GemmPrepScaledVec(const float *a, uint32_t a_col_stride, uint32_t kc,
                           float alpha, float *restrict dst) {
  if (a_col_stride == 1u) {
    if (alpha == 1.0f) {
      memcpy(dst, a, (size_t)kc * sizeof(float));
    } else {
      for (uint32_t k = 0; k < kc; ++k)
        dst[k] = alpha * a[k];
    }
  } else if (alpha == 1.0f) {
    for (uint32_t k = 0; k < kc; ++k)
      dst[k] = a[(size_t)k * a_col_stride];
  } else {
    for (uint32_t k = 0; k < kc; ++k)
      dst[k] = alpha * a[(size_t)k * a_col_stride];
  }
}

void mat2GemmRowGemvStrided(const float *a, uint32_t a_col_stride,
                            const float *b, uint32_t b_row_stride,
                            uint32_t b_col_stride, float *c,
                            uint32_t c_col_stride, const float *d,
                            uint32_t d_col_stride, uint32_t n, uint32_t k,
                            float alpha, float beta, int has_d) {
  const size_t a_cs = (size_t)a_col_stride;
  const size_t b_rs = (size_t)b_row_stride;
  const size_t b_cs = (size_t)b_col_stride;
  for (uint32_t j = 0; j < n; ++j) {
    const float *b_col = b + (size_t)j * b_cs;
    float sum = 0.0f;
    for (uint32_t kk = 0; kk < k; ++kk)
      sum += (alpha * a[(size_t)kk * a_cs]) * b_col[(size_t)kk * b_rs];
    if (has_d)
      c[(size_t)j * c_col_stride] = sum + beta * d[(size_t)j * d_col_stride];
    else
      c[(size_t)j * c_col_stride] = sum;
  }
}

void mat2GemmTinyGeneric(const float *a, uint32_t a_row_stride,
                         uint32_t a_col_stride, const float *b,
                         uint32_t b_row_stride, uint32_t b_col_stride, float *c,
                         uint32_t c_row_stride, uint32_t c_col_stride,
                         const float *d, uint32_t d_row_stride,
                         uint32_t d_col_stride, uint32_t m, uint32_t n,
                         uint32_t k, float alpha, float beta, int has_d) {
  const size_t a_cs = (size_t)a_col_stride;
  const size_t b_rs = (size_t)b_row_stride;
  const size_t b_cs = (size_t)b_col_stride;
  for (uint32_t i = 0; i < m; ++i) {
    const float *a_row = a + (size_t)i * a_row_stride;
    float *c_row = c + (size_t)i * c_row_stride;
    const float *d_row = has_d ? (d + (size_t)i * d_row_stride) : NULL;
    for (uint32_t j = 0; j < n; ++j) {
      const float *b_col = b + (size_t)j * b_cs;
      float sum = 0.0f;
      for (uint32_t kk = 0; kk < k; ++kk)
        sum += (alpha * a_row[(size_t)kk * a_cs]) * b_col[(size_t)kk * b_rs];
      if (has_d)
        c_row[(size_t)j * c_col_stride] =
            sum + beta * d_row[(size_t)j * d_col_stride];
      else
        c_row[(size_t)j * c_col_stride] = sum;
    }
  }
}

// Kept out-of-line so the 16 KB ax_stack buffer is only allocated when scaling
// or gathering A for G2 (never on the zero-copy alpha == 1 && a_cs == 1 path).
static MAT2_NOINLINE void gemv_colmajor_scaled_inline(
    const Mat2GemmArch *arch, const float *a, uint32_t a_col_stride,
    const float *b, uint32_t b_col_stride, float *c, uint32_t c_col_stride,
    const float *d, uint32_t d_col_stride, uint32_t n, uint32_t k, float alpha,
    float beta, int has_d) {
  MAT2_ALIGN(64) float ax_stack[MATMUL_GEMV_AX_BLOCK];
  for (uint32_t pc = 0; pc < k; pc += MATMUL_GEMV_AX_BLOCK) {
    uint32_t kc =
        (k - pc < MATMUL_GEMV_AX_BLOCK) ? (k - pc) : MATMUL_GEMV_AX_BLOCK;
    mat2GemmPrepScaledVec(a + (size_t)pc * a_col_stride, a_col_stride, kc,
                          alpha, ax_stack);
    arch->row_gemv_cm(ax_stack, b + pc, b_col_stride, c, c_col_stride, d,
                      d_col_stride, n, kc, beta, has_d, pc > 0u);
  }
}

void mat2GemmRowGemvInline(const Mat2GemmArch *arch, const float *a,
                           uint32_t a_col_stride, const float *b,
                           uint32_t b_row_stride, uint32_t b_col_stride,
                           float *c, uint32_t c_col_stride, const float *d,
                           uint32_t d_col_stride, uint32_t n, uint32_t k,
                           float alpha, float beta, int has_d) {
  if (n == 0 || k == 0)
    return;
  if (n == 1u && k == 1u) {
    float val = (alpha * a[0]) * b[0];
    c[0] = has_d ? (val + beta * d[0]) : val;
    return;
  }

  const int g2_ok = (k > 1u && b_row_stride == 1u);
  const int g1_ok = (n > 1u && b_col_stride == 1u);

  if (g2_ok && (!g1_ok || k >= n)) {
    if (a_col_stride == 1u && alpha == 1.0f) {
      arch->row_gemv_cm(a, b, b_col_stride, c, c_col_stride, d, d_col_stride, n,
                        k, beta, has_d, 0);
    } else {
      gemv_colmajor_scaled_inline(arch, a, a_col_stride, b, b_col_stride, c,
                                  c_col_stride, d, d_col_stride, n, k, alpha,
                                  beta, has_d);
    }
    return;
  }

  if (g1_ok) {
    arch->row_gemv_rm(a, a_col_stride, b, b_row_stride, c, c_col_stride, d,
                      d_col_stride, n, k, alpha, beta, has_d);
    return;
  }

  mat2GemmRowGemvStrided(a, a_col_stride, b, b_row_stride, b_col_stride, c,
                         c_col_stride, d, d_col_stride, n, k, alpha, beta,
                         has_d);
}

#if !MAT2_HAVE_NEON && !MAT2_HAVE_AVX2_STATIC
void mat2GemmUkernelScalar4x8(uint32_t kc, const float *restrict pa,
                              const float *restrict pb, float *c,
                              uint32_t c_row_stride, uint32_t c_col_stride,
                              const float *d, uint32_t d_row_stride,
                              uint32_t d_col_stride, uint32_t mr, uint32_t nr,
                              float beta, int has_d, int accumulate) {
  MAT2_ALIGN(32) float acc[4 * 8] = {0};

  for (uint32_t k = 0; k < kc; ++k) {
    float a0 = pa[0], a1 = pa[1], a2 = pa[2], a3 = pa[3];
    for (uint32_t j = 0; j < 8; ++j) {
      float bj = pb[j];
      acc[0 * 8 + j] += a0 * bj;
      acc[1 * 8 + j] += a1 * bj;
      acc[2 * 8 + j] += a2 * bj;
      acc[3 * 8 + j] += a3 * bj;
    }
    pa += 4;
    pb += 8;
  }

  mat2GemmStoreTileGeneric(acc, 8, c, c_row_stride, c_col_stride, d,
                           d_row_stride, d_col_stride, mr, nr, beta, has_d,
                           accumulate);
}

void mat2GemmRowGemvRowMajorScalar(const float *a, uint32_t a_col_stride,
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
      const float *r0 = b_strip + (size_t)kk * b_rs;
      const float *r1 = r0 + b_rs;
      const float *r2 = r1 + b_rs;
      const float *r3 = r2 + b_rs;

      uint32_t j = 0;
      for (; j + 8u <= len; j += 8u) {
        for (uint32_t u = 0; u < 8u; ++u)
          acc[j + u] +=
              a0 * r0[j + u] + a1 * r1[j + u] + a2 * r2[j + u] + a3 * r3[j + u];
      }
      for (; j < len; ++j)
        acc[j] += a0 * r0[j] + a1 * r1[j] + a2 * r2[j] + a3 * r3[j];
    }
    for (; kk < k; ++kk) {
      const float ak = alpha * a[(size_t)kk * a_col_stride];
      const float *rk = b_strip + (size_t)kk * b_rs;
      for (uint32_t j = 0; j < len; ++j)
        acc[j] += ak * rk[j];
    }

    float *c_dst = c + (size_t)j0 * c_col_stride;
    if (c_col_stride == 1u && !has_d) {
      memcpy(c_dst, acc, (size_t)len * sizeof(float));
    } else if (c_col_stride == 1u && has_d && d_col_stride == 1u) {
      const float *d_src = d + j0;
      for (uint32_t j = 0; j < len; ++j)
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

void mat2GemmRowGemvColMajorScalar(const float *ax, const float *b,
                                   uint32_t b_col_stride, float *c,
                                   uint32_t c_col_stride, const float *d,
                                   uint32_t d_col_stride, uint32_t n,
                                   uint32_t kc, float beta, int has_d,
                                   int accumulate) {
  if (n == 0 || kc == 0)
    return;

  const size_t b_cs = (size_t)b_col_stride;
  uint32_t j = 0;
  for (; j + 4u <= n; j += 4u) {
    const float *b0 = b + (size_t)(j + 0u) * b_cs;
    const float *b1 = b + (size_t)(j + 1u) * b_cs;
    const float *b2 = b + (size_t)(j + 2u) * b_cs;
    const float *b3 = b + (size_t)(j + 3u) * b_cs;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint32_t kk = 0; kk < kc; ++kk) {
      const float x = ax[kk];
      s0 += x * b0[kk];
      s1 += x * b1[kk];
      s2 += x * b2[kk];
      s3 += x * b3[kk];
    }
    if (accumulate) {
      c[(size_t)(j + 0u) * c_col_stride] += s0;
      c[(size_t)(j + 1u) * c_col_stride] += s1;
      c[(size_t)(j + 2u) * c_col_stride] += s2;
      c[(size_t)(j + 3u) * c_col_stride] += s3;
    } else if (has_d) {
      c[(size_t)(j + 0u) * c_col_stride] =
          s0 + beta * d[(size_t)(j + 0u) * d_col_stride];
      c[(size_t)(j + 1u) * c_col_stride] =
          s1 + beta * d[(size_t)(j + 1u) * d_col_stride];
      c[(size_t)(j + 2u) * c_col_stride] =
          s2 + beta * d[(size_t)(j + 2u) * d_col_stride];
      c[(size_t)(j + 3u) * c_col_stride] =
          s3 + beta * d[(size_t)(j + 3u) * d_col_stride];
    } else {
      c[(size_t)(j + 0u) * c_col_stride] = s0;
      c[(size_t)(j + 1u) * c_col_stride] = s1;
      c[(size_t)(j + 2u) * c_col_stride] = s2;
      c[(size_t)(j + 3u) * c_col_stride] = s3;
    }
  }
  for (; j < n; ++j) {
    const float *bj = b + (size_t)j * b_cs;
    float sum = 0.0f;
    for (uint32_t kk = 0; kk < kc; ++kk)
      sum += ax[kk] * bj[kk];
    if (accumulate)
      c[(size_t)j * c_col_stride] += sum;
    else if (has_d)
      c[(size_t)j * c_col_stride] = sum + beta * d[(size_t)j * d_col_stride];
    else
      c[(size_t)j * c_col_stride] = sum;
  }
}

void mat2GemmTinyScalar(const float *a, uint32_t a_row_stride,
                        uint32_t a_col_stride, const float *b,
                        uint32_t b_row_stride, uint32_t b_col_stride, float *c,
                        uint32_t c_row_stride, uint32_t c_col_stride,
                        const float *d, uint32_t d_row_stride,
                        uint32_t d_col_stride, uint32_t m, uint32_t n,
                        uint32_t k, float alpha, float beta, int has_d) {
  // T1: contiguous row-major A & B (a_col_stride unused when k == 1).
  if ((k == 1u || a_col_stride == 1u) && b_col_stride == 1u) {
    MAT2_ALIGN(64) float acc[64];
    for (uint32_t i = 0; i < m; ++i) {
      const float *a_row = a + (size_t)i * a_row_stride;
      float *c_row = c + (size_t)i * c_row_stride;
      const float *d_row = has_d ? (d + (size_t)i * d_row_stride) : NULL;
      for (uint32_t j0 = 0; j0 < n; j0 += 64u) {
        uint32_t len = (n - j0 < 64u) ? (n - j0) : 64u;
        const float a0 = alpha * a_row[0];
        const float *b0 = b + j0;
        for (uint32_t j = 0; j < len; ++j)
          acc[j] = a0 * b0[j];
        for (uint32_t kk = 1u; kk < k; ++kk) {
          const float ak = alpha * a_row[kk];
          const float *bk = b + (size_t)kk * b_row_stride + j0;
          for (uint32_t j = 0; j < len; ++j)
            acc[j] += ak * bk[j];
        }
        if (c_col_stride == 1u && !has_d) {
          memcpy(c_row + j0, acc, (size_t)len * sizeof(float));
        } else if (c_col_stride == 1u && has_d && d_col_stride == 1u) {
          for (uint32_t j = 0; j < len; ++j)
            c_row[j0 + j] = acc[j] + beta * d_row[j0 + j];
        } else if (has_d) {
          for (uint32_t j = 0; j < len; ++j)
            c_row[(size_t)(j0 + j) * c_col_stride] =
                acc[j] + beta * d_row[(size_t)(j0 + j) * d_col_stride];
        } else {
          for (uint32_t j = 0; j < len; ++j)
            c_row[(size_t)(j0 + j) * c_col_stride] = acc[j];
        }
      }
    }
    return;
  }

  // T2: A * B^T (both contiguous along K).
  if (k > 1u && a_col_stride == 1u && b_row_stride == 1u) {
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
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint32_t kk = 0; kk < k; ++kk) {
          const float x = alpha * a_row[kk];
          s0 += x * b0[kk];
          s1 += x * b1[kk];
          s2 += x * b2[kk];
          s3 += x * b3[kk];
        }
        if (has_d) {
          c_row[(size_t)(j + 0u) * c_col_stride] =
              s0 + beta * d_row[(size_t)(j + 0u) * d_col_stride];
          c_row[(size_t)(j + 1u) * c_col_stride] =
              s1 + beta * d_row[(size_t)(j + 1u) * d_col_stride];
          c_row[(size_t)(j + 2u) * c_col_stride] =
              s2 + beta * d_row[(size_t)(j + 2u) * d_col_stride];
          c_row[(size_t)(j + 3u) * c_col_stride] =
              s3 + beta * d_row[(size_t)(j + 3u) * d_col_stride];
        } else {
          c_row[(size_t)(j + 0u) * c_col_stride] = s0;
          c_row[(size_t)(j + 1u) * c_col_stride] = s1;
          c_row[(size_t)(j + 2u) * c_col_stride] = s2;
          c_row[(size_t)(j + 3u) * c_col_stride] = s3;
        }
      }
      for (; j < n; ++j) {
        const float *bj = b + (size_t)j * b_cs;
        float sum = 0.0f;
        for (uint32_t kk = 0; kk < k; ++kk)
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
#endif

Mat2GemmArch mat2GemmSelectArch(void) {
#if MAT2_HAVE_NEON
  Mat2GemmArch arch = {8u,
                       12u,
                       mat2GemmPackANeon8,
                       mat2GemmPackBNeon12,
                       mat2GemmUkernelNeon8x12,
                       mat2GemmRowGemvRowMajorNeon,
                       mat2GemmRowGemvColMajorNeon,
                       mat2GemmTinyNeon};
  return arch;
#elif MAT2_HAVE_AVX2_STATIC
  Mat2GemmArch arch = {6u,
                       16u,
                       mat2GemmPackAAvx2_6,
                       mat2GemmPackBAvx2_16,
                       mat2GemmUkernelAvx2_6x16,
                       mat2GemmRowGemvRowMajorAvx2,
                       mat2GemmRowGemvColMajorAvx2,
                       mat2GemmTinyAvx2};
  return arch;
#elif MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    Mat2GemmArch arch = {6u,
                         16u,
                         mat2GemmPackAAvx2_6,
                         mat2GemmPackBAvx2_16,
                         mat2GemmUkernelAvx2_6x16,
                         mat2GemmRowGemvRowMajorAvx2,
                         mat2GemmRowGemvColMajorAvx2,
                         mat2GemmTinyAvx2};
    return arch;
  }
  Mat2GemmArch arch = {4u,
                       8u,
                       mat2GemmPackAGeneric,
                       mat2GemmPackBGeneric,
                       mat2GemmUkernelScalar4x8,
                       mat2GemmRowGemvRowMajorScalar,
                       mat2GemmRowGemvColMajorScalar,
                       mat2GemmTinyScalar};
  return arch;
#else
  Mat2GemmArch arch = {4u,
                       8u,
                       mat2GemmPackAGeneric,
                       mat2GemmPackBGeneric,
                       mat2GemmUkernelScalar4x8,
                       mat2GemmRowGemvRowMajorScalar,
                       mat2GemmRowGemvColMajorScalar,
                       mat2GemmTinyScalar};
  return arch;
#endif
}
