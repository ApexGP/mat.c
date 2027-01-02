#include "internal.h"
#include "kernels/ew_kernel.h"
#include "kernels/gemm_kernel.h"
#include "utils.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "FAIL [%s]\n", msg);                                     \
      ++g_failures;                                                            \
    }                                                                          \
  } while (0)

static int float_bits_eq(float a, float b) {
  return memcmp(&a, &b, sizeof(float)) == 0;
}

// A sequential initializer may depend on the preceding store, including
// across the boundary between an unrolled group and the scalar tail.
static float init_prev3(uint32_t b, uint32_t i, uint32_t j, void *ctx) {
  const Mat3 *m = (const Mat3 *)ctx;
  const float *row =
      m->data + (size_t)b * m->batch_stride + (size_t)i * m->row_stride;
  return j == 0 ? 1.0f : row[j - 1] + 1.0f;
}

static float init_prev2(uint32_t i, uint32_t j, void *ctx) {
  return init_prev3(0, i, j, ctx);
}

static void test_init_store_order(void) {
  for (uint32_t n = 0; n <= 17; ++n) {
    float data[80] = {0};
    Mat3 m = {2, 2, n, 40, 20, 1, data};
    Mat2 slice = sliceMat3(&m, 0);
    initMat2(&slice, init_prev2, &m);
    for (uint32_t i = 0; i < 80; ++i)
      CHECK(data[i] == (i < 40 && i % 20 < n ? (float)(i % 20 + 1) : 0.0f),
            "initMat2 store order and padding");
    memset(data, 0, sizeof(data));
    initMat3(&m, init_prev3, &m);
    for (uint32_t i = 0; i < 80; ++i)
      CHECK(data[i] == (i % 20 < n ? (float)(i % 20 + 1) : 0.0f),
            "initMat3 store order and padding");
  }
}

static void test_sum_boundaries(void) {
  // Include every vector and scalar remainder with no trailing padding.
  for (size_t n = 0; n <= 65; ++n) {
    float *data = (float *)malloc((n + 1) * sizeof(float));
    CHECK(data != NULL, "sum boundary allocation");
    if (!data)
      return;
    float *x = data + 1;
    double expected = 0.0;
    for (size_t i = 0; i < n; ++i) {
      x[i] = (float)((int)(i % 13) - 6);
      expected += x[i];
    }
    CHECK(mat2EwSum1D(x, n) == expected, "sum block and tail bounds");
    if (n) {
      x[n - 1] = NAN;
      CHECK(isnan(mat2EwSum1D(x, n)), "sum final NaN");
    }
    free(data);
  }
}

static float pack_test_val(uint32_t r, uint32_t c) {
  // Exact nonzero dyadic rationals in [-6.75f, 7.25f] (odd multiples of 0.25f)
  // so multiplying by alpha = -2.25f has zero rounding error across scalar and
  // SIMD implementations.
  int32_t v = (int32_t)((r * 37u + c * 13u + 5u) % 29u) - 14;
  return (float)v * 0.5f + 0.25f;
}

static size_t build_unique_u32(uint32_t *out, const uint32_t *raw, size_t n,
                               uint32_t max_val) {
  size_t cnt = 0;
  for (size_t i = 0; i < n; ++i) {
    uint32_t v = raw[i];
    if (v == 0u)
      v = 1u;
    if (v > max_val)
      v = max_val;
    int dup = 0;
    for (size_t j = 0; j < cnt; ++j) {
      if (out[j] == v) {
        dup = 1;
        break;
      }
    }
    if (!dup)
      out[cnt++] = v;
  }
  return cnt;
}

static void test_pack_a_fn(const char *tag, Mat2PackAFn pack_a, uint32_t MR) {
  const float SENTINEL = 77777.5f;
  const uint32_t mr_raw[6] = {1u, 2u, 3u, 4u, MR > 1u ? MR - 1u : 1u, MR};
  uint32_t mrs[6];
  size_t n_mrs = build_unique_u32(mrs, mr_raw, 6u, MR);

  const uint32_t kcs[] = {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 15u, 16u, 17u, 33u};
  const float alphas[] = {1.0f, -2.25f, 0.0f};
  const char *layout_names[3] = {"row_major", "col_major", "arb_stride"};

  for (size_t im = 0; im < n_mrs; ++im) {
    uint32_t mr = mrs[im];
    for (size_t ik = 0; ik < sizeof(kcs) / sizeof(kcs[0]); ++ik) {
      uint32_t kc = kcs[ik];
      size_t dst_n = (size_t)kc * MR;
      size_t dst_alloc = dst_n + 16u;
      float *dst = (float *)mat2_aligned_alloc(64u, dst_alloc * sizeof(float));
      CHECK(dst != NULL, "pack_a dst alloc");
      if (!dst)
        continue;

      for (int layout = 0; layout < 3; ++layout) {
        uint32_t rs, cs;
        size_t src_n;
        if (layout == 0) {
          // Row-major, pad = 0: exact mr * kc buffer.
          rs = kc;
          cs = 1u;
          src_n = (size_t)mr * kc;
        } else if (layout == 1) {
          // Col-major / transposed, pad = 0: exact kc * mr buffer.
          rs = 1u;
          cs = mr;
          src_n = (size_t)kc * mr;
        } else {
          // Arbitrary double non-1 strides, tight up to the last valid element.
          rs = 3u;
          cs = mr * 3u + 2u;
          src_n = (size_t)(mr - 1u) * rs + (size_t)(kc - 1u) * cs + 1u;
        }

        float *src = (float *)malloc(src_n * sizeof(float));
        CHECK(src != NULL, "pack_a src alloc");
        if (!src)
          continue;

        if (layout == 2) {
          for (size_t idx = 0; idx < src_n; ++idx)
            src[idx] = NAN;
        }
        for (uint32_t r = 0; r < mr; ++r)
          for (uint32_t k = 0; k < kc; ++k)
            src[(size_t)r * rs + (size_t)k * cs] = pack_test_val(r, k);

        for (size_t ia = 0; ia < sizeof(alphas) / sizeof(alphas[0]); ++ia) {
          float alpha = alphas[ia];
          for (size_t idx = 0; idx < dst_alloc; ++idx)
            dst[idx] = SENTINEL;

          pack_a(src, mr, kc, rs, cs, alpha, MR, dst);

          int local_err = 0;
          for (uint32_t k = 0; k < kc && local_err < 3; ++k) {
            for (uint32_t r = 0; r < mr && local_err < 3; ++r) {
              float val = pack_test_val(r, k);
              float exp = (alpha == 1.0f) ? val : (alpha * val);
              float got = dst[(size_t)k * MR + r];
              int ok = (alpha == 0.0f) ? (!isnan(got) && got == 0.0f)
                                       : (!isnan(got) && got == exp);
              if (!ok) {
                fprintf(stderr,
                        "FAIL [%s %s mr=%u/%u kc=%u alpha=%.2f] at (k=%u,r=%u):"
                        " got=%.6f exp=%.6f\n",
                        tag, layout_names[layout], mr, MR, kc, alpha, k, r, got,
                        exp);
                ++g_failures;
                ++local_err;
              }
            }
            for (uint32_t r = mr; r < MR && local_err < 3; ++r) {
              float got = dst[(size_t)k * MR + r];
              if (isnan(got) || got != 0.0f ||
                  (alpha >= 0.0f && signbit(got) != 0)) {
                fprintf(stderr,
                        "FAIL [%s %s pad mr=%u/%u kc=%u alpha=%.2f] at "
                        "(k=%u,r=%u): got=%.6f exp=0.0\n",
                        tag, layout_names[layout], mr, MR, kc, alpha, k, r,
                        got);
                ++g_failures;
                ++local_err;
              }
            }
          }
          for (size_t idx = dst_n; idx < dst_alloc; ++idx) {
            if (!float_bits_eq(dst[idx], SENTINEL)) {
              fprintf(stderr,
                      "FAIL [%s %s dst_guard mr=%u/%u kc=%u]: idx=%zu "
                      "got=%.6f exp=%.6f\n",
                      tag, layout_names[layout], mr, MR, kc, idx, dst[idx],
                      SENTINEL);
              ++g_failures;
              break;
            }
          }
        }
        free(src);
      }
      mat2_aligned_free(dst);
    }
  }
}

static void test_pack_b_fn(const char *tag, Mat2PackBFn pack_b, uint32_t NR) {
  const float SENTINEL = 77777.5f;
  const uint32_t nr_raw[7] = {1u, 2u, 7u, 8u, 9u, NR > 1u ? NR - 1u : 1u, NR};
  uint32_t nrs[7];
  size_t n_nrs = build_unique_u32(nrs, nr_raw, 7u, NR);

  const uint32_t kcs[] = {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 15u, 16u, 17u, 33u};
  const char *layout_names[3] = {"row_major", "col_major", "arb_stride"};

  for (size_t in = 0; in < n_nrs; ++in) {
    uint32_t nr = nrs[in];
    for (size_t ik = 0; ik < sizeof(kcs) / sizeof(kcs[0]); ++ik) {
      uint32_t kc = kcs[ik];
      size_t dst_n = (size_t)kc * NR;
      size_t dst_alloc = dst_n + 16u;
      float *dst = (float *)mat2_aligned_alloc(64u, dst_alloc * sizeof(float));
      CHECK(dst != NULL, "pack_b dst alloc");
      if (!dst)
        continue;

      for (int layout = 0; layout < 3; ++layout) {
        uint32_t rs, cs;
        size_t src_n;
        if (layout == 0) {
          // Row-major, pad = 0: exact kc * nr buffer.
          rs = nr;
          cs = 1u;
          src_n = (size_t)kc * nr;
        } else if (layout == 1) {
          // Col-major / transposed, pad = 0: exact nr * kc buffer.
          rs = 1u;
          cs = kc;
          src_n = (size_t)nr * kc;
        } else {
          // Arbitrary double non-1 strides, tight up to the last valid element.
          rs = 3u;
          cs = kc * 3u + 2u;
          src_n = (size_t)(kc - 1u) * rs + (size_t)(nr - 1u) * cs + 1u;
        }

        float *src = (float *)malloc(src_n * sizeof(float));
        CHECK(src != NULL, "pack_b src alloc");
        if (!src)
          continue;

        if (layout == 2) {
          for (size_t idx = 0; idx < src_n; ++idx)
            src[idx] = NAN;
        }
        for (uint32_t k = 0; k < kc; ++k)
          for (uint32_t j = 0; j < nr; ++j)
            src[(size_t)k * rs + (size_t)j * cs] = pack_test_val(k, j);

        for (size_t idx = 0; idx < dst_alloc; ++idx)
          dst[idx] = SENTINEL;

        pack_b(src, kc, nr, rs, cs, NR, dst);

        int local_err = 0;
        for (uint32_t k = 0; k < kc && local_err < 3; ++k) {
          for (uint32_t j = 0; j < nr && local_err < 3; ++j) {
            float exp = pack_test_val(k, j);
            float got = dst[(size_t)k * NR + j];
            if (!float_bits_eq(got, exp)) {
              fprintf(stderr,
                      "FAIL [%s %s nr=%u/%u kc=%u] at (k=%u,j=%u): "
                      "got=%.6f exp=%.6f\n",
                      tag, layout_names[layout], nr, NR, kc, k, j, got, exp);
              ++g_failures;
              ++local_err;
            }
          }
          for (uint32_t j = nr; j < NR && local_err < 3; ++j) {
            float got = dst[(size_t)k * NR + j];
            if (isnan(got) || got != 0.0f || signbit(got) != 0) {
              fprintf(stderr,
                      "FAIL [%s %s pad nr=%u/%u kc=%u] at (k=%u,j=%u): "
                      "got=%.6f exp=+0.0\n",
                      tag, layout_names[layout], nr, NR, kc, k, j, got);
              ++g_failures;
              ++local_err;
            }
          }
        }
        for (size_t idx = dst_n; idx < dst_alloc; ++idx) {
          if (!float_bits_eq(dst[idx], SENTINEL)) {
            fprintf(stderr,
                    "FAIL [%s %s dst_guard nr=%u/%u kc=%u]: idx=%zu "
                    "got=%.6f exp=%.6f\n",
                    tag, layout_names[layout], nr, NR, kc, idx, dst[idx],
                    SENTINEL);
            ++g_failures;
            break;
          }
        }
        free(src);
      }
      mat2_aligned_free(dst);
    }
  }
}

static void test_gemm_packers(void) {
  Mat2GemmArch arch = mat2GemmSelectArch();
  CHECK(arch.mr > 0u && arch.mr <= MAT2_GEMM_MAX_MR, "arch.mr valid");
  CHECK(arch.nr > 0u, "arch.nr valid");
  CHECK(arch.pack_a != NULL && arch.pack_b != NULL && arch.ukernel != NULL,
        "arch fns non-null");

  test_pack_a_fn("arch_pack_a", arch.pack_a, arch.mr);
  test_pack_b_fn("arch_pack_b", arch.pack_b, arch.nr);

  // Also cover the generic packers directly when the active architecture uses
  // SIMD-specialized packers (e.g., NEON 8x12 or AVX2 6x16).
  if (arch.pack_a != mat2GemmPackAGeneric) {
    test_pack_a_fn("generic_pack_a_6", mat2GemmPackAGeneric, 6u);
    test_pack_a_fn("generic_pack_a_4", mat2GemmPackAGeneric, 4u);
  }
  if (arch.pack_b != mat2GemmPackBGeneric) {
    test_pack_b_fn("generic_pack_b_16", mat2GemmPackBGeneric, 16u);
    test_pack_b_fn("generic_pack_b_8", mat2GemmPackBGeneric, 8u);
  }
}

int main(void) {
  // 1. Overflow-safe integer helpers at uint32_t extremes.
  CHECK(mat2_ceil_div_u32(UINT32_MAX, 1u) == UINT32_MAX, "ceil_div max/1");
  CHECK(mat2_ceil_div_u32(UINT32_MAX, 8u) == 536870912u, "ceil_div max/8");
  CHECK(mat2_ceil_div_u32(0u, 12u) == 0u, "ceil_div 0/12");
  CHECK(mat2_round_up_u64((uint64_t)UINT32_MAX, 16u) == 4294967296ULL,
        "round_up_u64 max");
  CHECK(mat2_round_up_u64(32u, 16u) == 32u, "round_up_u64 exact");

  // 2. Small GEMM stays on stack without heap allocation.
  MAT2_ALIGN(64) float stack_buf[MATMUL_STACK_PACKB_FLOATS];
  Mat2PackBScratch s_small = mat2GemmAcquirePackB(
      32u, 64u, 12u, MATMUL_KC, 0u, stack_buf, MATMUL_STACK_PACKB_FLOATS);
  CHECK(s_small.data == stack_buf && s_small.heap == NULL, "small uses stack");
  CHECK(s_small.kc_block == MATMUL_KC, "small kc_block");
  mat2GemmReleasePackB(&s_small);

  // 3. Large GEMM allocates 64-byte aligned heap buffer and releases cleanly.
  Mat2PackBScratch s_large = mat2GemmAcquirePackB(
      1024u, 384u, 12u, MATMUL_KC, 0u, stack_buf, MATMUL_STACK_PACKB_FLOATS);
  CHECK(s_large.heap != NULL && s_large.data == s_large.heap,
        "large uses heap");
  CHECK(((uintptr_t)s_large.data & 63u) == 0u, "large 64B aligned");
  mat2GemmReleasePackB(&s_large);
  CHECK(s_large.heap == NULL, "release nulls heap");

  // 4. OOM / overflow fallback into stack_buf:
  // Passing max_kc_cap = UINT32_MAX and max_nc_cap = UINT32_MAX exceeds
  // SIZE_MAX / sizeof(float), exercising the stack fallback deterministically
  // without triggering allocator aborts under ASan.
  Mat2PackBScratch s_oom =
      mat2GemmAcquirePackB(UINT32_MAX, UINT32_MAX, 12u, UINT32_MAX, UINT32_MAX,
                           stack_buf, MATMUL_STACK_PACKB_FLOATS);
  CHECK(s_oom.data == stack_buf && s_oom.heap == NULL, "oom uses stack_buf");
  CHECK(s_oom.kc_block > 0u && s_oom.kc_block <= 64u, "oom kc_block <= 64");
  CHECK(s_oom.nc_block >= 12u && (s_oom.nc_block % 12u) == 0u,
        "oom nc_block aligned to NR");
  CHECK((size_t)s_oom.kc_block * s_oom.nc_block <= MATMUL_STACK_PACKB_FLOATS,
        "oom fits in stack_buf");
  mat2GemmReleasePackB(&s_oom);

  // 5. Tiny stack_cap OOM fallback clamps kc_block to fit within stack_cap.
  Mat2PackBScratch s_tiny = mat2GemmAcquirePackB(
      UINT32_MAX, UINT32_MAX, 16u, UINT32_MAX, UINT32_MAX, stack_buf, 128u);
  CHECK(s_tiny.data == stack_buf && s_tiny.heap == NULL, "tiny oom stack");
  CHECK(s_tiny.nc_block == 16u && s_tiny.kc_block == 8u, "tiny oom 16x8");
  CHECK((size_t)s_tiny.kc_block * s_tiny.nc_block <= 128u, "tiny oom fits");
  mat2GemmReleasePackB(&s_tiny);

  // 6. Degenerate K == 0 / NR == 0 preconditions do not divide by zero.
  Mat2PackBScratch s_deg = mat2GemmAcquirePackB(
      64u, 0u, 0u, 32u, 48u, stack_buf, MATMUL_STACK_PACKB_FLOATS);
  CHECK(s_deg.data == stack_buf && s_deg.kc_block == 32u, "degenerate safe");
  mat2GemmReleasePackB(&s_deg);

  // 7. Direct pad=0 tight-buffer unit tests for arch.pack_a & arch.pack_b.
  test_gemm_packers();

  // 8. Misaligned & tight-end SIMD sum boundary checks.
  test_sum_boundaries();

  // 9. Sequential callback dependencies and row padding.
  test_init_store_order();

  if (g_failures == 0) {
    printf("ALL INTERNAL TESTS PASSED\n");
    return 0;
  }
  fprintf(stderr, "INTERNAL TOTAL FAILURES: %d\n", g_failures);
  return 1;
}
