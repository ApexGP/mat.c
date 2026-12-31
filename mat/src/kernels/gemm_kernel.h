#ifndef MAT2_KERNELS_GEMM_KERNEL_H
#define MAT2_KERNELS_GEMM_KERNEL_H

#include "internal.h"
#include <stdint.h>

// Maximum MR / NR across all supported GEMM microkernels (8x12 on NEON, 6x16
// on AVX2, 4x8 on scalar fallback). Used to size stack-local pack micro-panels.
#define MAT2_GEMM_MAX_MR 8u
#define MAT2_GEMM_MAX_NR 16u

// Shared GEMM blocking & threading tuning parameters across Mat2 / Mat3 / MatN:
// - KC = 384 keeps stack-local packA (<= 8 * 384 * 4 = 12 KB) 100% L1D-resident
//   on both P-cores and smaller E-cores while cutting C write-back traffic and
//   thread-pool barriers by 33% vs KC = 256.
// - Adaptive NC expands up to MATMUL_PACKB_MAX_BYTES (4 MB) so matrices up to
//   N ~ 2700 fit in a single jc pass (packing A only once and slashing outer
//   barriers), while huge matrices stream with bounded 4 MB scratch memory.
#ifndef MATMUL_KC
#define MATMUL_KC 384u
#endif
#ifndef MATMUL_PACKB_MAX_BYTES
#define MATMUL_PACKB_MAX_BYTES (4u * 1024u * 1024u)
#endif
#ifndef MATMUL_THREAD_MIN_WORK
#define MATMUL_THREAD_MIN_WORK (1u << 19)
#endif
#ifndef MATMUL_EPILOGUE_THREAD_MIN_WORK
#define MATMUL_EPILOGUE_THREAD_MIN_WORK (1u << 19)
#endif
#ifndef MATMUL_PACKB_THREAD_MIN_WORK
#define MATMUL_PACKB_THREAD_MIN_WORK (1u << 16)
#endif
#ifndef MATMUL_TINY_MAX_WORK
#define MATMUL_TINY_MAX_WORK 4096u
#endif
#ifndef MATMUL_GEMV_THREAD_MIN_WORK
#define MATMUL_GEMV_THREAD_MIN_WORK (1u << 19)
#endif
#ifndef MATMUL_SKINNY_THREAD_MIN_WORK
#define MATMUL_SKINNY_THREAD_MIN_WORK (1u << 19)
#endif
#ifndef MATMUL_SKINNY_KC
#define MATMUL_SKINNY_KC 256u
#endif

// Small GEMMs fit packB on the stack and avoid heap allocation entirely.
#define MATMUL_STACK_PACKB_FLOATS 4096u

// Stack buffer lengths for pack-free GEMV kernels (zero heap allocation).
#ifndef MATMUL_GEMV_ROWMAJOR_STRIP
#define MATMUL_GEMV_ROWMAJOR_STRIP 1024u
#endif
#ifndef MATMUL_GEMV_AX_BLOCK
#define MATMUL_GEMV_AX_BLOCK 4096u
#endif

// Overflow-safe check for M*N*K <= MATMUL_TINY_MAX_WORK (requires m, n, k >=
// 1).
static inline int mat2GemmIsTiny(uint32_t m, uint32_t n, uint32_t k) {
  const uint64_t limit = (uint64_t)MATMUL_TINY_MAX_WORK;
  const uint64_t mn = (uint64_t)m * (uint64_t)n;
  return mn <= limit && (uint64_t)k <= limit / mn;
}

typedef void (*Mat2PackAFn)(const float *a, uint32_t mr, uint32_t kc,
                            uint32_t a_row_stride, uint32_t a_col_stride,
                            float alpha, uint32_t MR, float *restrict dst);

typedef void (*Mat2PackBFn)(const float *b, uint32_t kc, uint32_t nr,
                            uint32_t b_row_stride, uint32_t b_col_stride,
                            uint32_t NR, float *restrict dst);

typedef void (*Mat2MicroKernelFn)(uint32_t kc, const float *restrict pa,
                                  const float *restrict pb, float *c,
                                  uint32_t c_row_stride, uint32_t c_col_stride,
                                  const float *d, uint32_t d_row_stride,
                                  uint32_t d_col_stride, uint32_t mr,
                                  uint32_t nr, float beta, int has_d,
                                  int accumulate);

// Row-GEMV G1: B has unit col_stride (row-major B[k, j] = b[k*b_row_stride+j]).
// Computes C[0, 0..n-1] = alpha * A[0, 0..k-1] @ B[0..k-1, 0..n-1] + beta * D.
// `c` and `d` intentionally omit `restrict` to allow D == C in-place.
typedef void (*Mat2RowGemvRowMajorFn)(const float *a, uint32_t a_col_stride,
                                      const float *b, uint32_t b_row_stride,
                                      float *c, uint32_t c_col_stride,
                                      const float *d, uint32_t d_col_stride,
                                      uint32_t n, uint32_t k, float alpha,
                                      float beta, int has_d);

// Row-GEMV G2: B has unit row_stride (col-major B[k, j] = b[j*b_col_stride+k]),
// and `ax` is a contiguous kc-float vector already equal to alpha * A[0..kc-1].
// When `accumulate` is non-zero, adds into `c` instead of applying `beta * d`.
// `c` and `d` intentionally omit `restrict` to allow D == C in-place.
typedef void (*Mat2RowGemvColMajorFn)(const float *ax, const float *b,
                                      uint32_t b_col_stride, float *c,
                                      uint32_t c_col_stride, const float *d,
                                      uint32_t d_col_stride, uint32_t n,
                                      uint32_t kc, float beta, int has_d,
                                      int accumulate);

// Direct pack-free Tiny GEMM for small M x N x K (M > 1, N > 1, K >= 1).
// `c` and `d` intentionally omit `restrict` to allow D == C in-place.
typedef void (*Mat2TinyGemmFn)(const float *a, uint32_t a_row_stride,
                               uint32_t a_col_stride, const float *b,
                               uint32_t b_row_stride, uint32_t b_col_stride,
                               float *c, uint32_t c_row_stride,
                               uint32_t c_col_stride, const float *d,
                               uint32_t d_row_stride, uint32_t d_col_stride,
                               uint32_t m, uint32_t n, uint32_t k, float alpha,
                               float beta, int has_d);

typedef struct {
  uint32_t mr;
  uint32_t nr;
  Mat2PackAFn pack_a;
  Mat2PackBFn pack_b;
  Mat2MicroKernelFn ukernel;
  Mat2RowGemvRowMajorFn row_gemv_rm;
  Mat2RowGemvColMajorFn row_gemv_cm;
  Mat2TinyGemmFn tiny_gemm;
} Mat2GemmArch;

// Select the best GEMM microkernel architecture for the current CPU.
Mat2GemmArch mat2GemmSelectArch(void);

// Shared pack-free GEMV / Tiny GEMM helpers (used by Mat2 and Mat3).
void mat2GemmPrepScaledVec(const float *a, uint32_t a_col_stride, uint32_t kc,
                           float alpha, float *restrict dst);
void mat2GemmRowGemvStrided(const float *a, uint32_t a_col_stride,
                            const float *b, uint32_t b_row_stride,
                            uint32_t b_col_stride, float *c,
                            uint32_t c_col_stride, const float *d,
                            uint32_t d_col_stride, uint32_t n, uint32_t k,
                            float alpha, float beta, int has_d);
void mat2GemmTinyGeneric(const float *a, uint32_t a_row_stride,
                         uint32_t a_col_stride, const float *b,
                         uint32_t b_row_stride, uint32_t b_col_stride, float *c,
                         uint32_t c_row_stride, uint32_t c_col_stride,
                         const float *d, uint32_t d_row_stride,
                         uint32_t d_col_stride, uint32_t m, uint32_t n,
                         uint32_t k, float alpha, float beta, int has_d);
void mat2GemmRowGemvInline(const Mat2GemmArch *arch, const float *a,
                           uint32_t a_col_stride, const float *b,
                           uint32_t b_row_stride, uint32_t b_col_stride,
                           float *c, uint32_t c_col_stride, const float *d,
                           uint32_t d_col_stride, uint32_t n, uint32_t k,
                           float alpha, float beta, int has_d);

static inline void
mat2GemmTinyInline(const Mat2GemmArch *arch, const float *a,
                   uint32_t a_row_stride, uint32_t a_col_stride, const float *b,
                   uint32_t b_row_stride, uint32_t b_col_stride, float *c,
                   uint32_t c_row_stride, uint32_t c_col_stride, const float *d,
                   uint32_t d_row_stride, uint32_t d_col_stride, uint32_t m,
                   uint32_t n, uint32_t k, float alpha, float beta, int has_d) {
  arch->tiny_gemm(a, a_row_stride, a_col_stride, b, b_row_stride, b_col_stride,
                  c, c_row_stride, c_col_stride, d, d_row_stride, d_col_stride,
                  m, n, k, alpha, beta, has_d);
}

// Generic edge / strided tile write-back shared across all microkernels.
void mat2GemmStoreTileGeneric(const float *tmp, uint32_t tmp_stride, float *c,
                              uint32_t c_row_stride, uint32_t c_col_stride,
                              const float *d, uint32_t d_row_stride,
                              uint32_t d_col_stride, uint32_t mr, uint32_t nr,
                              float beta, int has_d, int accumulate);

// Generic packing helpers (used by scalar fallback).
void mat2GemmPackAGeneric(const float *a, uint32_t mr, uint32_t kc,
                          uint32_t a_row_stride, uint32_t a_col_stride,
                          float alpha, uint32_t MR, float *restrict dst);
void mat2GemmPackBGeneric(const float *b, uint32_t kc, uint32_t nr,
                          uint32_t b_row_stride, uint32_t b_col_stride,
                          uint32_t NR, float *restrict dst);

// Shared packB parallel panel packer and scratch-buffer acquisition helper.
typedef struct {
  const float *b;
  float *pack_b;
  uint32_t kc;
  uint32_t nc;
  uint32_t b_row_stride;
  uint32_t b_col_stride;
  uint32_t nr;
  Mat2PackBFn pack_b_fn;
} Mat2PackBContext;

void mat2GemmPackBPanelsRange(void *context, uint32_t p0, uint32_t p1);

typedef struct {
  float *data;
  float *heap;
  uint32_t kc_block;
  uint32_t nc_block;
} Mat2PackBScratch;

// Size and allocate packB scratch (using stack_buf for small GEMMs or on OOM).
// Preconditions: N > 0, K > 0, NR > 0, stack_cap >= NR (typically
// MATMUL_STACK_PACKB_FLOATS). If max_nc_cap == 0, nc_block adapts up to
// MATMUL_PACKB_MAX_BYTES. Guarantees kc_block <= max_kc_cap so stack-local
// packA never overflows.
Mat2PackBScratch mat2GemmAcquirePackB(uint32_t N, uint32_t K, uint32_t NR,
                                      uint32_t max_kc_cap, uint32_t max_nc_cap,
                                      float *stack_buf, size_t stack_cap);

static inline void mat2GemmReleasePackB(Mat2PackBScratch *scratch) {
  if (scratch->heap) {
    mat2_aligned_free(scratch->heap);
    scratch->heap = NULL;
  }
}

#if MAT2_HAVE_NEON
void mat2GemmPackANeon8(const float *a, uint32_t mr, uint32_t kc,
                        uint32_t a_row_stride, uint32_t a_col_stride,
                        float alpha, uint32_t MR, float *restrict dst);
void mat2GemmPackBNeon12(const float *b, uint32_t kc, uint32_t nr,
                         uint32_t b_row_stride, uint32_t b_col_stride,
                         uint32_t NR, float *restrict dst);
void mat2GemmUkernelNeon8x12(uint32_t kc, const float *restrict pa,
                             const float *restrict pb, float *c,
                             uint32_t c_row_stride, uint32_t c_col_stride,
                             const float *d, uint32_t d_row_stride,
                             uint32_t d_col_stride, uint32_t mr, uint32_t nr,
                             float beta, int has_d, int accumulate);
void mat2GemmRowGemvRowMajorNeon(const float *a, uint32_t a_col_stride,
                                 const float *b, uint32_t b_row_stride,
                                 float *c, uint32_t c_col_stride,
                                 const float *d, uint32_t d_col_stride,
                                 uint32_t n, uint32_t k, float alpha,
                                 float beta, int has_d);
void mat2GemmRowGemvColMajorNeon(const float *ax, const float *b,
                                 uint32_t b_col_stride, float *c,
                                 uint32_t c_col_stride, const float *d,
                                 uint32_t d_col_stride, uint32_t n, uint32_t kc,
                                 float beta, int has_d, int accumulate);
void mat2GemmTinyNeon(const float *a, uint32_t a_row_stride,
                      uint32_t a_col_stride, const float *b,
                      uint32_t b_row_stride, uint32_t b_col_stride, float *c,
                      uint32_t c_row_stride, uint32_t c_col_stride,
                      const float *d, uint32_t d_row_stride,
                      uint32_t d_col_stride, uint32_t m, uint32_t n, uint32_t k,
                      float alpha, float beta, int has_d);
#endif

#if MAT2_HAVE_AVX2_STATIC || MAT2_HAVE_AVX2_RUNTIME
void mat2GemmPackAAvx2_6(const float *a, uint32_t mr, uint32_t kc,
                         uint32_t a_row_stride, uint32_t a_col_stride,
                         float alpha, uint32_t MR, float *restrict dst);
void mat2GemmPackBAvx2_16(const float *b, uint32_t kc, uint32_t nr,
                          uint32_t b_row_stride, uint32_t b_col_stride,
                          uint32_t NR, float *restrict dst);
void mat2GemmUkernelAvx2_6x16(uint32_t kc, const float *restrict pa,
                              const float *restrict pb, float *c,
                              uint32_t c_row_stride, uint32_t c_col_stride,
                              const float *d, uint32_t d_row_stride,
                              uint32_t d_col_stride, uint32_t mr, uint32_t nr,
                              float beta, int has_d, int accumulate);
void mat2GemmRowGemvRowMajorAvx2(const float *a, uint32_t a_col_stride,
                                 const float *b, uint32_t b_row_stride,
                                 float *c, uint32_t c_col_stride,
                                 const float *d, uint32_t d_col_stride,
                                 uint32_t n, uint32_t k, float alpha,
                                 float beta, int has_d);
void mat2GemmRowGemvColMajorAvx2(const float *ax, const float *b,
                                 uint32_t b_col_stride, float *c,
                                 uint32_t c_col_stride, const float *d,
                                 uint32_t d_col_stride, uint32_t n, uint32_t kc,
                                 float beta, int has_d, int accumulate);
void mat2GemmTinyAvx2(const float *a, uint32_t a_row_stride,
                      uint32_t a_col_stride, const float *b,
                      uint32_t b_row_stride, uint32_t b_col_stride, float *c,
                      uint32_t c_row_stride, uint32_t c_col_stride,
                      const float *d, uint32_t d_row_stride,
                      uint32_t d_col_stride, uint32_t m, uint32_t n, uint32_t k,
                      float alpha, float beta, int has_d);
#endif

#if !MAT2_HAVE_NEON && !MAT2_HAVE_AVX2_STATIC
void mat2GemmUkernelScalar4x8(uint32_t kc, const float *restrict pa,
                              const float *restrict pb, float *c,
                              uint32_t c_row_stride, uint32_t c_col_stride,
                              const float *d, uint32_t d_row_stride,
                              uint32_t d_col_stride, uint32_t mr, uint32_t nr,
                              float beta, int has_d, int accumulate);
void mat2GemmRowGemvRowMajorScalar(const float *a, uint32_t a_col_stride,
                                   const float *b, uint32_t b_row_stride,
                                   float *c, uint32_t c_col_stride,
                                   const float *d, uint32_t d_col_stride,
                                   uint32_t n, uint32_t k, float alpha,
                                   float beta, int has_d);
void mat2GemmRowGemvColMajorScalar(const float *ax, const float *b,
                                   uint32_t b_col_stride, float *c,
                                   uint32_t c_col_stride, const float *d,
                                   uint32_t d_col_stride, uint32_t n,
                                   uint32_t kc, float beta, int has_d,
                                   int accumulate);
void mat2GemmTinyScalar(const float *a, uint32_t a_row_stride,
                        uint32_t a_col_stride, const float *b,
                        uint32_t b_row_stride, uint32_t b_col_stride, float *c,
                        uint32_t c_row_stride, uint32_t c_col_stride,
                        const float *d, uint32_t d_row_stride,
                        uint32_t d_col_stride, uint32_t m, uint32_t n,
                        uint32_t k, float alpha, float beta, int has_d);
#endif

#endif // MAT2_KERNELS_GEMM_KERNEL_H
