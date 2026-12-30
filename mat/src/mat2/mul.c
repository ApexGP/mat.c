#include "mul.h"
#include "internal.h"
#include "kernels/ew_kernel.h"
#include "kernels/gemm_kernel.h"
#include "mat2/mul_internal.h"
#include "runtime/parallel.h"
#include <assert.h>
#include <stddef.h>
#include <stdlib.h>

// ============================== macro panel =================================

typedef struct {
  const Mat2 *A;
  Mat2 *C;
  const Mat2 *D;
  const float *pack_b;
  uint32_t jc;
  uint32_t pc;
  uint32_t nc;
  uint32_t kc;
  float alpha;
  float beta;
  int has_d;
  int accumulate;
  Mat2GemmArch arch;
} MacroPanelContext;

static void gemm_macro_rows_range(void *context, uint32_t m0, uint32_t m1) {
  const MacroPanelContext *ctx = (const MacroPanelContext *)context;
  const uint32_t MR = ctx->arch.mr;
  const uint32_t NR = ctx->arch.nr;
  const uint32_t kc = ctx->kc;
  const uint32_t nc = ctx->nc;
  const uint32_t jc = ctx->jc;
  const uint32_t pc = ctx->pc;
  const Mat2 *A = ctx->A;
  Mat2 *C = ctx->C;
  const Mat2 *D = ctx->D;

  // Stack-local MR x KC micro-panel of A (<= 12 KB): stays L1D-resident while
  // streaming across all NR panels in packB.
  MAT2_ALIGN(64) float pack_a[MAT2_GEMM_MAX_MR * MATMUL_KC];

  for (uint32_t i = m0; i < m1;) {
    uint32_t mr = (m1 - i < MR) ? (m1 - i) : MR;
    const float *a_src =
        A->data + (size_t)i * A->row_stride + (size_t)pc * A->col_stride;
    ctx->arch.pack_a(a_src, mr, kc, A->row_stride, A->col_stride, ctx->alpha,
                     MR, pack_a);

    const float *pb = ctx->pack_b;
    for (uint32_t j = 0; j < nc;) {
      uint32_t nr = (nc - j < NR) ? (nc - j) : NR;
      float *c_dst = C->data + (size_t)i * C->row_stride +
                     (size_t)(jc + j) * C->col_stride;
      const float *d_src = ctx->has_d ? (D->data + (size_t)i * D->row_stride +
                                         (size_t)(jc + j) * D->col_stride)
                                      : NULL;
      ctx->arch.ukernel(kc, pack_a, pb, c_dst, C->row_stride, C->col_stride,
                        d_src, ctx->has_d ? D->row_stride : 0,
                        ctx->has_d ? D->col_stride : 0, mr, nr, ctx->beta,
                        ctx->has_d, ctx->accumulate);
      pb += (size_t)kc * NR;
      j += nr;
    }
    i += mr;
  }
}

// ============================== epilogue helpers ============================

static int mat2SameView(const Mat2 *x, const Mat2 *y) {
  return x->data == y->data && x->rows == y->rows && x->cols == y->cols &&
         (x->rows == 1u || x->row_stride == y->row_stride) &&
         (x->cols == 1u || x->col_stride == y->col_stride);
}

typedef struct {
  Mat2 *C;
  const Mat2 *D;
  float beta;
  uint32_t N;
  int in_place;
  int use_nt;
} Mat2ScaleRange;

static void mat2ScaleApply(void *context, uint32_t m0, uint32_t m1) {
  const Mat2ScaleRange *range = (const Mat2ScaleRange *)context;
  const Mat2 *C = range->C;
  if (range->in_place) {
    if (C->col_stride == 1)
      mat2EwScaleInPlaceContiguous(C->data, range->beta, range->N, m0, m1,
                                   C->row_stride);
    else
      mat2EwScaleInPlaceStrided(C->data, range->beta, range->N, m0, m1,
                                C->row_stride, C->col_stride);
  } else {
    const Mat2 *D = range->D;
    if (C->col_stride == 1 && D->col_stride == 1)
      mat2EwScaleContiguous(C->data, D->data, range->beta, range->N, m0, m1,
                            C->row_stride, D->row_stride, range->use_nt);
    else
      mat2EwScaleStrided(C->data, D->data, range->beta, range->N, m0, m1,
                         C->row_stride, C->col_stride, D->row_stride,
                         D->col_stride);
  }
}

typedef struct {
  Mat2 *C;
  uint32_t N;
  int use_nt;
} Mat2ClearRange;

static void mat2ClearApply(void *context, uint32_t m0, uint32_t m1) {
  const Mat2ClearRange *range = (const Mat2ClearRange *)context;
  const Mat2 *C = range->C;
  if (C->col_stride == 1)
    mat2EwClearContiguous(C->data, range->N, m0, m1, C->row_stride,
                          range->use_nt);
  else
    mat2EwClearStrided(C->data, range->N, m0, m1, C->row_stride, C->col_stride);
}

void mat2Clear(Mat2 *C) {
  if (C->rows == 0 || C->cols == 0)
    return;
  const uint64_t total_work = (uint64_t)C->rows * (uint64_t)C->cols;
  const int use_nt = mat2EwShouldUseNt(total_work, MAT2_EW_NT_MIN_WORK);
  const uint32_t min_chunk = C->cols >= 128u ? 1u : 16u;
  Mat2ClearRange range = {C, C->cols, use_nt};
  mat2ParallelRowsChunked(C->rows, min_chunk, total_work,
                          MATMUL_EPILOGUE_THREAD_MIN_WORK, mat2ClearApply,
                          &range);
}

void mat2Scale(Mat2 *C, const Mat2 *D, float beta) {
  if (C->rows == 0 || C->cols == 0)
    return;
  if (!D) {
    mat2Clear(C);
    return;
  }
  int in_place = mat2SameView(C, D);
  if (in_place && beta == 1.0f)
    return;
  const uint64_t total_work = (uint64_t)C->rows * (uint64_t)C->cols;
  const int use_nt =
      in_place ? 0 : mat2EwShouldUseNt(total_work, MAT2_EW_NT_MIN_WORK);
  const uint32_t min_chunk = C->cols >= 128u ? 1u : 16u;
  Mat2ScaleRange range = {C, D, beta, C->cols, in_place, use_nt};
  mat2ParallelRowsChunked(C->rows, min_chunk, total_work,
                          MATMUL_EPILOGUE_THREAD_MIN_WORK, mat2ScaleApply,
                          &range);
}

// ============================ pack-free GEMV ================================

typedef struct {
  const float *a;
  const float *b;
  float *c;
  const float *d;
  uint32_t a_col_stride;
  uint32_t b_row_stride;
  uint32_t b_col_stride;
  uint32_t c_col_stride;
  uint32_t d_col_stride;
  uint32_t k;
  float alpha;
  float beta;
  int has_d;
  int accumulate;
  Mat2GemmArch arch;
} RowGemvRangeCtx;

static void gemv_rowmajor_range(void *context, uint32_t n0, uint32_t n1) {
  const RowGemvRangeCtx *ctx = (const RowGemvRangeCtx *)context;
  ctx->arch.row_gemv_rm(
      ctx->a, ctx->a_col_stride, ctx->b + n0, ctx->b_row_stride,
      ctx->c + (size_t)n0 * ctx->c_col_stride, ctx->c_col_stride,
      ctx->has_d ? (ctx->d + (size_t)n0 * ctx->d_col_stride) : NULL,
      ctx->d_col_stride, n1 - n0, ctx->k, ctx->alpha, ctx->beta, ctx->has_d);
}

static void gemv_colmajor_range(void *context, uint32_t n0, uint32_t n1) {
  const RowGemvRangeCtx *ctx = (const RowGemvRangeCtx *)context;
  ctx->arch.row_gemv_cm(
      ctx->a, ctx->b + (size_t)n0 * ctx->b_col_stride, ctx->b_col_stride,
      ctx->c + (size_t)n0 * ctx->c_col_stride, ctx->c_col_stride,
      ctx->has_d ? (ctx->d + (size_t)n0 * ctx->d_col_stride) : NULL,
      ctx->d_col_stride, n1 - n0, ctx->k, ctx->beta, ctx->has_d,
      ctx->accumulate);
}

static void gemv_strided_range(void *context, uint32_t n0, uint32_t n1) {
  const RowGemvRangeCtx *ctx = (const RowGemvRangeCtx *)context;
  mat2GemmRowGemvStrided(
      ctx->a, ctx->a_col_stride, ctx->b + (size_t)n0 * ctx->b_col_stride,
      ctx->b_row_stride, ctx->b_col_stride,
      ctx->c + (size_t)n0 * ctx->c_col_stride, ctx->c_col_stride,
      ctx->has_d ? (ctx->d + (size_t)n0 * ctx->d_col_stride) : NULL,
      ctx->d_col_stride, n1 - n0, ctx->k, ctx->alpha, ctx->beta, ctx->has_d);
}

// Kept out-of-line so the 16 KB ax_stack buffer is never pushed onto the stack
// of zero-copy GEMV or packed GEMM calls.
static MAT2_NOINLINE void gemv_colmajor_scaled_parallel(
    const Mat2GemmArch *arch, const float *a, uint32_t a_col_stride,
    const float *b, uint32_t b_col_stride, float *c, uint32_t c_col_stride,
    const float *d, uint32_t d_col_stride, uint32_t N, uint32_t K, float alpha,
    float beta, int has_d) {
  MAT2_ALIGN(64) float ax_stack[MATMUL_GEMV_AX_BLOCK];
  for (uint32_t pc = 0; pc < K; pc += MATMUL_GEMV_AX_BLOCK) {
    uint32_t kc =
        (K - pc < MATMUL_GEMV_AX_BLOCK) ? (K - pc) : MATMUL_GEMV_AX_BLOCK;
    mat2GemmPrepScaledVec(a + (size_t)pc * a_col_stride, a_col_stride, kc,
                          alpha, ax_stack);
    RowGemvRangeCtx ctx = {
        ax_stack,     b + pc,       c,  d,    1u,   1u,    b_col_stride,
        c_col_stride, d_col_stride, kc, 1.0f, beta, has_d, pc > 0u,
        *arch,
    };
    mat2ParallelRowsChunked(N, 4u, (uint64_t)kc * (uint64_t)N,
                            MATMUL_GEMV_THREAD_MIN_WORK, gemv_colmajor_range,
                            &ctx);
  }
}

static void gemv_row_mat2(const Mat2GemmArch *arch, const float *a,
                          uint32_t a_col_stride, const float *b,
                          uint32_t b_row_stride, uint32_t b_col_stride,
                          float *c, uint32_t c_col_stride, const float *d,
                          uint32_t d_col_stride, uint32_t N, uint32_t K,
                          float alpha, float beta, int has_d) {
  const uint64_t work = (uint64_t)K * (uint64_t)N;
  if (work < MATMUL_GEMV_THREAD_MIN_WORK || N < 2u) {
    mat2GemmRowGemvInline(arch, a, a_col_stride, b, b_row_stride, b_col_stride,
                          c, c_col_stride, d, d_col_stride, N, K, alpha, beta,
                          has_d);
    return;
  }

  const int g2_ok = (K > 1u && b_row_stride == 1u);
  const int g1_ok = (N > 1u && b_col_stride == 1u);

  if (g2_ok && (!g1_ok || K >= N)) {
    if (a_col_stride == 1u && alpha == 1.0f) {
      RowGemvRangeCtx ctx = {
          a,
          b,
          c,
          d,
          1u,
          1u,
          b_col_stride,
          c_col_stride,
          d_col_stride,
          K,
          1.0f,
          beta,
          has_d,
          0,
          *arch,
      };
      mat2ParallelRowsChunked(N, 4u, work, MATMUL_GEMV_THREAD_MIN_WORK,
                              gemv_colmajor_range, &ctx);
    } else {
      gemv_colmajor_scaled_parallel(arch, a, a_col_stride, b, b_col_stride, c,
                                    c_col_stride, d, d_col_stride, N, K, alpha,
                                    beta, has_d);
    }
    return;
  }

  if (g1_ok) {
    RowGemvRangeCtx ctx = {
        a,
        b,
        c,
        d,
        a_col_stride,
        b_row_stride,
        1u,
        c_col_stride,
        d_col_stride,
        K,
        alpha,
        beta,
        has_d,
        0,
        *arch,
    };
    mat2ParallelRowsChunked(N, 64u, work, MATMUL_GEMV_THREAD_MIN_WORK,
                            gemv_rowmajor_range, &ctx);
    return;
  }

  RowGemvRangeCtx ctx = {
      a,
      b,
      c,
      d,
      a_col_stride,
      b_row_stride,
      b_col_stride,
      c_col_stride,
      d_col_stride,
      K,
      alpha,
      beta,
      has_d,
      0,
      *arch,
  };
  mat2ParallelRowsChunked(N, 16u, work, MATMUL_GEMV_THREAD_MIN_WORK,
                          gemv_strided_range, &ctx);
}

// ============================== GEMM driver =================================

// Kept out-of-line so the 16 KB stack_pack_b buffer (and Windows __chkstk
// probe) is never allocated on the Tiny GEMM or pack-free GEMV fast paths.
static MAT2_NOINLINE void gemm_mat2_packed(Mat2 *C, const Mat2 *A,
                                           const Mat2 *B, float alpha,
                                           const Mat2 *D, float beta, int has_d,
                                           Mat2GemmArch arch) {
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const uint32_t K = A->cols;
  const uint32_t MR = arch.mr;
  const uint32_t NR = arch.nr;

  MAT2_ALIGN(64) float stack_pack_b[MATMUL_STACK_PACKB_FLOATS];
  Mat2PackBScratch pb_scratch = mat2GemmAcquirePackB(
      N, K, NR, MATMUL_KC, 0, stack_pack_b, MATMUL_STACK_PACKB_FLOATS);
  const uint32_t kc_block = pb_scratch.kc_block;
  const uint32_t nc_block = pb_scratch.nc_block;
  float *const pack_b = pb_scratch.data;

  const uint32_t row_chunk_align = MR * 2u;

  for (uint32_t jc = 0; jc < N;) {
    uint32_t nc = (N - jc < nc_block) ? (N - jc) : nc_block;
    uint32_t n_panels = mat2_ceil_div_u32(nc, NR);

    for (uint32_t pc = 0; pc < K;) {
      uint32_t kc = (K - pc < kc_block) ? (K - pc) : kc_block;

      Mat2PackBContext pb_ctx = {
          B->data + (size_t)pc * B->row_stride + (size_t)jc * B->col_stride,
          pack_b,
          kc,
          nc,
          B->row_stride,
          B->col_stride,
          NR,
          arch.pack_b,
      };
      mat2ParallelRowsChunked(n_panels, 2, (uint64_t)kc * nc,
                              MATMUL_PACKB_THREAD_MIN_WORK,
                              mat2GemmPackBPanelsRange, &pb_ctx);

      MacroPanelContext m_ctx = {
          A, C, D, pack_b, jc, pc, nc, kc, alpha, beta, has_d, pc > 0, arch,
      };
      mat2ParallelRowsChunked(M, row_chunk_align, (uint64_t)M * nc * kc,
                              MATMUL_THREAD_MIN_WORK, gemm_macro_rows_range,
                              &m_ctx);
      pc += kc;
    }
    jc += nc;
  }

  mat2GemmReleasePackB(&pb_scratch);
}

static void gemmMat2Impl(Mat2 *C, const Mat2 *A, const Mat2 *B, float alpha,
                         const Mat2 *D, float beta) {
  assert(C != NULL && A != NULL && B != NULL);
  assert(A->rows == C->rows && B->cols == C->cols && A->cols == B->rows);
  assert(D == NULL || beta == 0.0f ||
         (D->rows == C->rows && D->cols == C->cols));

  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const uint32_t K = A->cols;

  if (M == 0 || N == 0)
    return;
  if (alpha == 0.0f || K == 0) {
    if (beta == 0.0f || !D)
      mat2Clear(C);
    else
      mat2Scale(C, D, beta);
    return;
  }

  const int has_d = (D != NULL && beta != 0.0f);
  const Mat2GemmArch arch = mat2GemmSelectArch();

  // Pack-free Row-GEMV fast path (M == 1).
  if (M == 1u) {
    gemv_row_mat2(&arch, A->data, A->col_stride, B->data, B->row_stride,
                  B->col_stride, C->data, C->col_stride, has_d ? D->data : NULL,
                  has_d ? D->col_stride : 0u, N, K, alpha, beta, has_d);
    return;
  }

  // Pack-free Col-GEMV fast path (N == 1): reuse Row-GEMV via transposed view
  // C^T[1, M] = alpha * B^T[1, K] @ A^T[K, M] + beta * D^T[1, M].
  if (N == 1u) {
    gemv_row_mat2(&arch, B->data, B->row_stride, A->data, A->col_stride,
                  A->row_stride, C->data, C->row_stride, has_d ? D->data : NULL,
                  has_d ? D->row_stride : 0u, M, K, alpha, beta, has_d);
    return;
  }

  // Pack-free Tiny GEMM fast path (M > 1 && N > 1 && M*N*K <= limit).
  if (mat2GemmIsTiny(M, N, K)) {
    mat2GemmTinyInline(&arch, A->data, A->row_stride, A->col_stride, B->data,
                       B->row_stride, B->col_stride, C->data, C->row_stride,
                       C->col_stride, has_d ? D->data : NULL,
                       has_d ? D->row_stride : 0u, has_d ? D->col_stride : 0u,
                       M, N, K, alpha, beta, has_d);
    return;
  }

  gemm_mat2_packed(C, A, B, alpha, D, beta, has_d, arch);
}

// ============================== public API ==================================

void mulMat2(Mat2 *C, const Mat2 *A, const Mat2 *B) {
  gemmMat2Impl(C, A, B, 1.0f, NULL, 0.0f);
}

void gemmMat2(Mat2 *C, const Mat2 *A, const Mat2 *B, float alpha, const Mat2 *D,
              float beta) {
  gemmMat2Impl(C, A, B, alpha, D, beta);
}
