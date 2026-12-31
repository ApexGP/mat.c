#include "mul.h"
#include "internal.h"
#include "kernels/ew_kernel.h"
#include "kernels/gemm_kernel.h"
#include "mat2/mul_internal.h"
#include "runtime/parallel.h"
#include <assert.h>
#include <stddef.h>
#include <stdlib.h>

// Per-thread scratch caps for batch-parallel mode.
#define MAT3_BATCH_KC 256u
#define MAT3_BATCH_NC 384u

// Above this many multiply-adds per slice (e.g. 512^3), running all cores on
// one slice at a time keeps the shared L2/SLC working set small and prevents
// coarse-grained E-core tail stragglers on heterogeneous ARM CPUs.
#ifndef MAT3_INTRA_SLICE_MIN_WORK
#define MAT3_INTRA_SLICE_MIN_WORK (1ULL << 27)
#endif

// ============================== 3D epilogue =================================

static int mat3SameView(const Mat3 *x, const Mat3 *y) {
  return x->data == y->data && x->batch == y->batch && x->rows == y->rows &&
         x->cols == y->cols &&
         (x->batch == 1u || x->batch_stride == y->batch_stride) &&
         (x->rows == 1u || x->row_stride == y->row_stride) &&
         (x->cols == 1u || x->col_stride == y->col_stride);
}

static inline int mat3IsPacked(const Mat3 *x, uint32_t B, uint32_t M,
                               uint32_t N) {
  return x->batch == B && x->rows == M && x->cols == N && x->col_stride == 1u &&
         (M == 1u || x->row_stride == N) &&
         (B == 1u || x->batch_stride == (uint64_t)M * (uint64_t)N);
}

typedef struct {
  Mat3 *C;
  uint32_t M;
  uint32_t N;
  int packed;
  int use_nt;
} Mat3ClearCtx;

static void clear3FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const Mat3ClearCtx *ctx = (const Mat3ClearCtx *)context;
  const Mat3 *C = ctx->C;
  const uint32_t M = ctx->M;
  const uint32_t N = ctx->N;

  if (ctx->packed) {
    mat2EwClearContiguous(C->data, N, r0, r1, N, ctx->use_nt);
    return;
  }

  const int contig = (C->col_stride == 1);

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t i1 = i0 + (r1 - r);
    if (i1 > M)
      i1 = M;

    float *c_base = C->data + (size_t)b * C->batch_stride;
    if (contig)
      mat2EwClearContiguous(c_base, N, i0, i1, C->row_stride, ctx->use_nt);
    else
      mat2EwClearStrided(c_base, N, i0, i1, C->row_stride, C->col_stride);
    r += (i1 - i0);
  }
}

static void clearMat3(Mat3 *C) {
  if (C->batch == 0 || C->rows == 0 || C->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)C->batch * C->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < C->batch; ++b) {
      Mat2 cs = sliceMat3(C, b);
      mat2Clear(&cs);
    }
    return;
  }
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const int packed = mat3IsPacked(C, C->batch, M, N);
  const uint64_t total_work = total_rows * (uint64_t)N;
  const uint64_t slice_elems = (uint64_t)M * (uint64_t)N;
  const int use_nt = (packed || slice_elems >= MAT2_EW_SLICE_NT_MIN_ELEMS)
                         ? mat2EwShouldUseNt(total_work, MAT2_EW_NT_MIN_WORK)
                         : 0;
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  Mat3ClearCtx ctx = {C, M, N, packed, use_nt};
  mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_work,
                          MATMUL_EPILOGUE_THREAD_MIN_WORK, clear3FlatRows,
                          &ctx);
}

typedef struct {
  Mat3 *C;
  const Mat3 *D;
  float beta;
  uint32_t M;
  uint32_t N;
  int in_place;
  int packed;
  int use_nt;
} Mat3ScaleCtx;

static void scale3FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const Mat3ScaleCtx *ctx = (const Mat3ScaleCtx *)context;
  const Mat3 *C = ctx->C;
  const Mat3 *D = ctx->D;
  const uint32_t M = ctx->M;
  const uint32_t N = ctx->N;

  if (ctx->packed) {
    if (ctx->in_place)
      mat2EwScaleInPlaceContiguous(C->data, ctx->beta, N, r0, r1, N);
    else
      mat2EwScaleContiguous(C->data, D->data, ctx->beta, N, r0, r1, N, N,
                            ctx->use_nt);
    return;
  }

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t i1 = i0 + (r1 - r);
    if (i1 > M)
      i1 = M;

    float *c_base = C->data + (size_t)b * C->batch_stride;
    if (ctx->in_place) {
      if (C->col_stride == 1)
        mat2EwScaleInPlaceContiguous(c_base, ctx->beta, N, i0, i1,
                                     C->row_stride);
      else
        mat2EwScaleInPlaceStrided(c_base, ctx->beta, N, i0, i1, C->row_stride,
                                  C->col_stride);
    } else {
      const float *d_base =
          D->data + (D->batch == 1 ? 0 : (size_t)b * D->batch_stride);
      const uint32_t d_rs = (D->rows == 1u && M > 1u) ? 0u : D->row_stride;
      if (C->col_stride == 1 && D->col_stride == 1)
        mat2EwScaleContiguous(c_base, d_base, ctx->beta, N, i0, i1,
                              C->row_stride, d_rs, ctx->use_nt);
      else
        mat2EwScaleStrided(c_base, d_base, ctx->beta, N, i0, i1, C->row_stride,
                           C->col_stride, d_rs, D->col_stride);
    }
    r += (i1 - i0);
  }
}

static void scaleMat3(Mat3 *C, const Mat3 *D, float beta) {
  if (C->batch == 0 || C->rows == 0 || C->cols == 0)
    return;
  if (!D) {
    clearMat3(C);
    return;
  }
  int in_place = mat3SameView(C, D);
  if (in_place && beta == 1.0f)
    return;
  uint64_t total_rows = (uint64_t)C->batch * C->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < C->batch; ++b) {
      Mat2 cs = sliceMat3(C, b);
      Mat2 ds = sliceMat3(D, D->batch == 1 ? 0 : b);
      mat2Scale(&cs, &ds, beta);
    }
    return;
  }
  const uint32_t batch = C->batch;
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const int packed =
      in_place ? mat3IsPacked(C, batch, M, N)
               : (mat3IsPacked(C, batch, M, N) && mat3IsPacked(D, batch, M, N));
  const uint64_t total_work = total_rows * (uint64_t)N;
  const uint64_t slice_elems = (uint64_t)M * (uint64_t)N;
  const int use_nt =
      (!in_place && (packed || slice_elems >= MAT2_EW_SLICE_NT_MIN_ELEMS))
          ? mat2EwShouldUseNt(total_work, MAT2_EW_NT_MIN_WORK)
          : 0;
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  Mat3ScaleCtx ctx = {C, D, beta, M, N, in_place, packed, use_nt};
  mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_work,
                          MATMUL_EPILOGUE_THREAD_MIN_WORK, scale3FlatRows,
                          &ctx);
}

// ================== Mode 1: Broadcast B (shared packB) ======================
// When B->batch == 1 and C->batch > 1 (e.g. batched linear X[B,M,K] @
// W[1,K,N]), pack W once per (jc, pc) block and parallelize across all (batch,
// row_strip) pairs so W is never repacked and every core stays busy even for
// small M.

typedef struct {
  const Mat3 *A;
  Mat3 *C;
  const Mat3 *D;
  const float *pack_b;
  uint32_t M;
  uint32_t m_strips;
  uint32_t jc;
  uint32_t pc;
  uint32_t nc;
  uint32_t kc;
  uint32_t d_rs;
  float alpha;
  float beta;
  int has_d;
  int accumulate;
  Mat2GemmArch arch;
} BroadcastBCtx;

static void broadcast_b_strips_range(void *context, uint32_t s0, uint32_t s1) {
  const BroadcastBCtx *ctx = (const BroadcastBCtx *)context;
  const uint32_t MR = ctx->arch.mr;
  const uint32_t NR = ctx->arch.nr;
  const uint32_t M = ctx->M;
  const uint32_t m_strips = ctx->m_strips;
  const uint32_t kc = ctx->kc;
  const uint32_t nc = ctx->nc;
  const uint32_t jc = ctx->jc;
  const uint32_t pc = ctx->pc;
  const Mat3 *A = ctx->A;
  Mat3 *C = ctx->C;
  const Mat3 *D = ctx->D;
  const uint32_t d_rs = ctx->d_rs;
  const uint32_t d_cs = ctx->has_d ? D->col_stride : 0u;

  MAT2_ALIGN(64) float pack_a[MAT2_GEMM_MAX_MR * MATMUL_KC];

  for (uint32_t s = s0; s < s1; ++s) {
    uint32_t b = s / m_strips;
    uint32_t i = (s % m_strips) * MR;
    uint32_t mr = (M - i < MR) ? (M - i) : MR;

    const float *a_base =
        A->data + (A->batch == 1 ? 0 : (size_t)b * A->batch_stride);
    const float *a_src =
        a_base + (size_t)i * A->row_stride + (size_t)pc * A->col_stride;
    ctx->arch.pack_a(a_src, mr, kc, A->row_stride, A->col_stride, ctx->alpha,
                     MR, pack_a);

    float *c_base = C->data + (size_t)b * C->batch_stride;
    const float *d_base =
        ctx->has_d
            ? (D->data + (D->batch == 1 ? 0 : (size_t)b * D->batch_stride))
            : NULL;

    const float *pb = ctx->pack_b;
    for (uint32_t j = 0; j < nc;) {
      uint32_t nr = (nc - j < NR) ? (nc - j) : NR;
      float *c_dst =
          c_base + (size_t)i * C->row_stride + (size_t)(jc + j) * C->col_stride;
      const float *d_src =
          ctx->has_d ? (d_base + (size_t)i * d_rs + (size_t)(jc + j) * d_cs)
                     : NULL;
      ctx->arch.ukernel(kc, pack_a, pb, c_dst, C->row_stride, C->col_stride,
                        d_src, d_rs, d_cs, mr, nr, ctx->beta, ctx->has_d,
                        ctx->accumulate);
      pb += (size_t)kc * NR;
      j += nr;
    }
  }
}

static void gemm_mat3_broadcast_b(Mat3 *C, const Mat3 *A, const Mat3 *B,
                                  float alpha, const Mat3 *D, float beta,
                                  int has_d, uint32_t d_rs,
                                  const Mat2GemmArch *arch) {
  const uint32_t batch = C->batch;
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const uint32_t K = A->cols;
  const uint32_t MR = arch->mr;
  const uint32_t NR = arch->nr;

  uint32_t m_strips = mat2_ceil_div_u32(M, MR);
  uint64_t total_strips = (uint64_t)batch * m_strips;
  if (total_strips > UINT32_MAX) {
    for (uint32_t b = 0; b < batch; ++b) {
      Mat2 cs = sliceMat3(C, b);
      Mat2 as = sliceMat3(A, A->batch == 1 ? 0 : b);
      Mat2 bs = sliceMat3(B, 0);
      Mat2 ds = has_d ? sliceMat3(D, D->batch == 1 ? 0 : b) : cs;
      gemmMat2(&cs, &as, &bs, alpha, has_d ? &ds : NULL, beta);
    }
    return;
  }

  MAT2_ALIGN(64) float stack_pack_b[MATMUL_STACK_PACKB_FLOATS];
  Mat2PackBScratch pb_scratch = mat2GemmAcquirePackB(
      N, K, NR, MATMUL_KC, 0, stack_pack_b, MATMUL_STACK_PACKB_FLOATS);
  const uint32_t kc_block = pb_scratch.kc_block;
  const uint32_t nc_block = pb_scratch.nc_block;
  float *const pack_b = pb_scratch.data;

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
          arch->pack_b,
      };
      mat2ParallelRowsChunked(n_panels, 2, (uint64_t)kc * nc,
                              MATMUL_PACKB_THREAD_MIN_WORK,
                              mat2GemmPackBPanelsRange, &pb_ctx);

      BroadcastBCtx b_ctx = {
          A,  C,  D,    pack_b, M,    m_strips, jc,     pc,
          nc, kc, d_rs, alpha,  beta, has_d,    pc > 0, *arch,
      };
      mat2ParallelRowsChunked(
          (uint32_t)total_strips, 2, (uint64_t)batch * M * nc * kc,
          MATMUL_THREAD_MIN_WORK, broadcast_b_strips_range, &b_ctx);
      pc += kc;
    }
    jc += nc;
  }

  mat2GemmReleasePackB(&pb_scratch);
}

// ==================== Mode 2: Batch-parallel GEMM ===========================
// For many independent slices (e.g. Multi-Head Attention [B,M,K] x [B,K,N]),
// distribute batches across threads with zero intra-slice barriers and a
// small per-chunk reusable packB buffer.

typedef struct {
  Mat3 *C;
  const Mat3 *A;
  const Mat3 *B;
  const Mat3 *D;
  uint32_t d_rs;
  float alpha;
  float beta;
  int has_d;
  Mat2GemmArch arch;
} BatchGemmCtx;

static MAT2_NOINLINE void batch_gemm_direct_range(const BatchGemmCtx *ctx,
                                                  uint32_t b0, uint32_t b1) {
  const Mat3 *A = ctx->A;
  const Mat3 *B = ctx->B;
  Mat3 *C = ctx->C;
  const Mat3 *D = ctx->D;
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const uint32_t K = A->cols;
  const uint32_t d_rs = ctx->d_rs;
  const uint32_t d_cs = ctx->has_d ? D->col_stride : 0u;

  for (uint32_t b = b0; b < b1; ++b) {
    const float *a_base =
        A->data + (A->batch == 1 ? 0 : (size_t)b * A->batch_stride);
    const float *b_base =
        B->data + (B->batch == 1 ? 0 : (size_t)b * B->batch_stride);
    float *c_base = C->data + (size_t)b * C->batch_stride;
    const float *d_base =
        ctx->has_d
            ? (D->data + (D->batch == 1 ? 0 : (size_t)b * D->batch_stride))
            : NULL;

    if (M == 1u) {
      mat2GemmRowGemvInline(&ctx->arch, a_base, A->col_stride, b_base,
                            B->row_stride, B->col_stride, c_base, C->col_stride,
                            d_base, d_cs, N, K, ctx->alpha, ctx->beta,
                            ctx->has_d);
    } else if (N == 1u) {
      mat2GemmRowGemvInline(&ctx->arch, b_base, B->row_stride, a_base,
                            A->col_stride, A->row_stride, c_base, C->row_stride,
                            d_base, d_rs, M, K, ctx->alpha, ctx->beta,
                            ctx->has_d);
    } else {
      mat2GemmTinyInline(&ctx->arch, a_base, A->row_stride, A->col_stride,
                         b_base, B->row_stride, B->col_stride, c_base,
                         C->row_stride, C->col_stride, d_base, d_rs, d_cs, M, N,
                         K, ctx->alpha, ctx->beta, ctx->has_d);
    }
  }
}

static MAT2_NOINLINE void batch_gemm_packed_range(const BatchGemmCtx *ctx,
                                                  uint32_t b0, uint32_t b1) {
  const Mat3 *A = ctx->A;
  const Mat3 *B = ctx->B;
  Mat3 *C = ctx->C;
  const Mat3 *D = ctx->D;
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const uint32_t K = A->cols;
  const uint32_t MR = ctx->arch.mr;
  const uint32_t NR = ctx->arch.nr;
  const uint32_t d_rs = ctx->d_rs;
  const uint32_t d_cs = ctx->has_d ? D->col_stride : 0u;

  MAT2_ALIGN(64) float stack_pack_b[MATMUL_STACK_PACKB_FLOATS];
  MAT2_ALIGN(64) float pack_a[MAT2_GEMM_MAX_MR * MAT3_BATCH_KC];
  Mat2PackBScratch pb_scratch =
      mat2GemmAcquirePackB(N, K, NR, MAT3_BATCH_KC, MAT3_BATCH_NC, stack_pack_b,
                           MATMUL_STACK_PACKB_FLOATS);
  const uint32_t kc_block = pb_scratch.kc_block;
  const uint32_t nc_block = pb_scratch.nc_block;
  float *const pack_b = pb_scratch.data;

  for (uint32_t b = b0; b < b1; ++b) {
    const float *a_base =
        A->data + (A->batch == 1 ? 0 : (size_t)b * A->batch_stride);
    const float *b_base =
        B->data + (B->batch == 1 ? 0 : (size_t)b * B->batch_stride);
    float *c_base = C->data + (size_t)b * C->batch_stride;
    const float *d_base =
        ctx->has_d
            ? (D->data + (D->batch == 1 ? 0 : (size_t)b * D->batch_stride))
            : NULL;

    for (uint32_t jc = 0; jc < N;) {
      uint32_t nc = (N - jc < nc_block) ? (N - jc) : nc_block;
      uint32_t n_panels = mat2_ceil_div_u32(nc, NR);

      for (uint32_t pc = 0; pc < K;) {
        uint32_t kc = (K - pc < kc_block) ? (K - pc) : kc_block;

        for (uint32_t p = 0; p < n_panels; ++p) {
          uint32_t j = p * NR;
          uint32_t nr = (nc - j < NR) ? (nc - j) : NR;
          const float *b_src = b_base + (size_t)pc * B->row_stride +
                               (size_t)(jc + j) * B->col_stride;
          ctx->arch.pack_b(b_src, kc, nr, B->row_stride, B->col_stride, NR,
                           pack_b + (size_t)p * kc * NR);
        }

        for (uint32_t i = 0; i < M;) {
          uint32_t mr = (M - i < MR) ? (M - i) : MR;
          const float *a_src =
              a_base + (size_t)i * A->row_stride + (size_t)pc * A->col_stride;
          ctx->arch.pack_a(a_src, mr, kc, A->row_stride, A->col_stride,
                           ctx->alpha, MR, pack_a);

          const float *pb = pack_b;
          for (uint32_t j = 0; j < nc;) {
            uint32_t nr = (nc - j < NR) ? (nc - j) : NR;
            float *c_dst = c_base + (size_t)i * C->row_stride +
                           (size_t)(jc + j) * C->col_stride;
            const float *d_src =
                ctx->has_d
                    ? (d_base + (size_t)i * d_rs + (size_t)(jc + j) * d_cs)
                    : NULL;
            ctx->arch.ukernel(kc, pack_a, pb, c_dst, C->row_stride,
                              C->col_stride, d_src, d_rs, d_cs, mr, nr,
                              ctx->beta, ctx->has_d, pc > 0);
            pb += (size_t)kc * NR;
            j += nr;
          }
          i += mr;
        }
        pc += kc;
      }
      jc += nc;
    }
  }

  mat2GemmReleasePackB(&pb_scratch);
}

static void batch_gemm_range(void *context, uint32_t b0, uint32_t b1) {
  const BatchGemmCtx *ctx = (const BatchGemmCtx *)context;
  const uint32_t M = ctx->C->rows;
  const uint32_t N = ctx->C->cols;
  const uint32_t K = ctx->A->cols;

  if (M == 1u || N == 1u || mat2GemmIsTiny(M, N, K)) {
    batch_gemm_direct_range(ctx, b0, b1);
    return;
  }
  batch_gemm_packed_range(ctx, b0, b1);
}

// ============================== public API ==================================

void gemmMat3(Mat3 *C, const Mat3 *A, const Mat3 *B, float alpha, const Mat3 *D,
              float beta) {
  assert(C != NULL && A != NULL && B != NULL);
  assert(A->rows == C->rows && B->cols == C->cols && A->cols == B->rows);
  assert(A->batch == C->batch || A->batch == 1u);
  assert(B->batch == C->batch || B->batch == 1u);
  assert(D == NULL || beta == 0.0f ||
         ((D->batch == C->batch || D->batch == 1u) &&
          (D->rows == C->rows || D->rows == 1u) && D->cols == C->cols));

  const uint32_t batch = C->batch;
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const uint32_t K = A->cols;

  if (batch == 0 || M == 0 || N == 0)
    return;
  if (alpha == 0.0f || K == 0) {
    if (beta == 0.0f || !D)
      clearMat3(C);
    else
      scaleMat3(C, D, beta);
    return;
  }

  const int has_d = (D != NULL && beta != 0.0f);
  const uint32_t d_rs = (has_d && D->rows > 1u) ? D->row_stride : 0u;

  // Single-batch fast path: delegate straight to Mat2 GEMM.
  if (batch == 1) {
    Mat2 cs = sliceMat3(C, 0);
    Mat2 as = sliceMat3(A, 0);
    Mat2 bs = sliceMat3(B, 0);
    Mat2 ds = has_d ? sliceMat3(D, 0) : cs;
    gemmMat2(&cs, &as, &bs, alpha, has_d ? &ds : NULL, beta);
    return;
  }

  const Mat2GemmArch arch = mat2GemmSelectArch();

  // Mode 1: B broadcasts across batches -> pack B once and share across all
  // (batch, row_strip) tasks.
  if (B->batch == 1) {
    gemm_mat3_broadcast_b(C, A, B, alpha, D, beta, has_d, d_rs, &arch);
    return;
  }

  const uint64_t slice_work = (uint64_t)M * N * K;
  const uint64_t total_work = (uint64_t)batch * slice_work;
  const uint32_t threads = mat2ActiveThreads();

  // Mode 3: Large slices (e.g. >= 512^3) or few batches of medium/large slices
  // -> put all cores on each slice to keep the L2/SLC working set bounded and
  // prevent coarse-grained E-core tail stragglers.
  int slice_saturates =
      (slice_work >= MAT3_INTRA_SLICE_MIN_WORK && M >= arch.mr * 4u);
  int few_large_batches =
      (batch < threads && slice_work >= (uint64_t)MATMUL_THREAD_MIN_WORK * 4u &&
       M >= arch.mr * 2u);
  if (slice_saturates || few_large_batches) {
    for (uint32_t b = 0; b < batch; ++b) {
      Mat2 cs = sliceMat3(C, b);
      Mat2 as = sliceMat3(A, A->batch == 1 ? 0 : b);
      Mat2 bs = sliceMat3(B, b);
      Mat2 ds = has_d ? sliceMat3(D, D->batch == 1 ? 0 : b) : cs;
      gemmMat2(&cs, &as, &bs, alpha, has_d ? &ds : NULL, beta);
    }
    return;
  }

  // Mode 2: Smaller slices with multiple batches -> parallelize across batches
  // with zero intra-slice synchronization.
  BatchGemmCtx ctx = {C, A, B, D, d_rs, alpha, beta, has_d, arch};
  const uint64_t batch_min_work = (M == 1u || N == 1u)
                                      ? (uint64_t)MATMUL_GEMV_THREAD_MIN_WORK
                                      : (uint64_t)MATMUL_THREAD_MIN_WORK;
  mat2ParallelRowsChunked(batch, 1, total_work, batch_min_work,
                          batch_gemm_range, &ctx);
}

void mulMat3(Mat3 *C, const Mat3 *A, const Mat3 *B) {
  gemmMat3(C, A, B, 1.0f, NULL, 0.0f);
}
