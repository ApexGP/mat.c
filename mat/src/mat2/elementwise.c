#include "elementwise.h"
#include "kernels/ew_kernel.h"
#include "runtime/parallel.h"
#include <assert.h>
#include <stddef.h>

// =============================== C = A + B ==================================

typedef struct {
  Mat2 *C;
  const Mat2 *A;
  const Mat2 *B;
  uint32_t N;
  int use_nt;
} AddContext;

static void addRows(void *context, uint32_t m0, uint32_t m1) {
  const AddContext *ctx = (const AddContext *)context;
  if (ctx->C->col_stride == 1 && ctx->A->col_stride == 1 &&
      ctx->B->col_stride == 1) {
    mat2EwAddContiguous(ctx->C->data, ctx->A->data, ctx->B->data, ctx->N, m0,
                        m1, ctx->C->row_stride, ctx->A->row_stride,
                        ctx->B->row_stride, ctx->use_nt);
  } else {
    mat2EwAddStrided(ctx->C->data, ctx->A->data, ctx->B->data, ctx->N, m0, m1,
                     ctx->C->row_stride, ctx->C->col_stride, ctx->A->row_stride,
                     ctx->A->col_stride, ctx->B->row_stride,
                     ctx->B->col_stride);
  }
}

void addMat2(Mat2 *C, const Mat2 *A, const Mat2 *B) {
  assert(C != NULL && A != NULL && B != NULL);
  assert(A->rows == C->rows && A->cols == C->cols);
  assert(B->rows == C->rows && B->cols == C->cols);
  if (C->rows == 0 || C->cols == 0)
    return;
  const uint64_t total_work = (uint64_t)C->rows * (uint64_t)C->cols;
  const int use_nt = mat2EwShouldUseNt(total_work, MAT2_EW_NT_MIN_WORK);
  const uint32_t min_chunk = C->cols >= 128u ? 1u : 16u;
  AddContext ctx = {C, A, B, C->cols, use_nt};
  mat2ParallelRowsChunked(C->rows, min_chunk, total_work,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, addRows, &ctx);
}

// ================================ A += B ====================================

typedef struct {
  Mat2 *A;
  const Mat2 *B;
  uint32_t N;
} AddInPlaceContext;

static void addInPlaceRows(void *context, uint32_t m0, uint32_t m1) {
  const AddInPlaceContext *ctx = (const AddInPlaceContext *)context;
  if (ctx->A->col_stride == 1 && ctx->B->col_stride == 1) {
    mat2EwAddInPlaceContiguous(ctx->A->data, ctx->B->data, ctx->N, m0, m1,
                               ctx->A->row_stride, ctx->B->row_stride);
  } else {
    mat2EwAddInPlaceStrided(ctx->A->data, ctx->B->data, ctx->N, m0, m1,
                            ctx->A->row_stride, ctx->A->col_stride,
                            ctx->B->row_stride, ctx->B->col_stride);
  }
}

void addMat2InPlace(Mat2 *A, const Mat2 *B) {
  assert(A != NULL && B != NULL);
  assert(A->rows == B->rows && A->cols == B->cols);
  if (A->rows == 0 || A->cols == 0)
    return;
  const uint32_t min_chunk = A->cols >= 128u ? 1u : 16u;
  AddInPlaceContext ctx = {A, B, A->cols};
  mat2ParallelRowsChunked(A->rows, min_chunk, (uint64_t)A->rows * A->cols,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, addInPlaceRows,
                          &ctx);
}

// =============================== C = A - B ==================================

static void subRows(void *context, uint32_t m0, uint32_t m1) {
  const AddContext *ctx = (const AddContext *)context;
  if (ctx->C->col_stride == 1 && ctx->A->col_stride == 1 &&
      ctx->B->col_stride == 1) {
    mat2EwSubContiguous(ctx->C->data, ctx->A->data, ctx->B->data, ctx->N, m0,
                        m1, ctx->C->row_stride, ctx->A->row_stride,
                        ctx->B->row_stride, ctx->use_nt);
  } else {
    mat2EwSubStrided(ctx->C->data, ctx->A->data, ctx->B->data, ctx->N, m0, m1,
                     ctx->C->row_stride, ctx->C->col_stride, ctx->A->row_stride,
                     ctx->A->col_stride, ctx->B->row_stride,
                     ctx->B->col_stride);
  }
}

void subtractMat2(Mat2 *C, const Mat2 *A, const Mat2 *B) {
  assert(C != NULL && A != NULL && B != NULL);
  assert(A->rows == C->rows && A->cols == C->cols);
  assert(B->rows == C->rows && B->cols == C->cols);
  if (C->rows == 0 || C->cols == 0)
    return;
  const uint64_t total_work = (uint64_t)C->rows * (uint64_t)C->cols;
  const int use_nt = mat2EwShouldUseNt(total_work, MAT2_EW_NT_MIN_WORK);
  const uint32_t min_chunk = C->cols >= 128u ? 1u : 16u;
  AddContext ctx = {C, A, B, C->cols, use_nt};
  mat2ParallelRowsChunked(C->rows, min_chunk, total_work,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, subRows, &ctx);
}

// ================================ A -= B ====================================

static void subInPlaceRows(void *context, uint32_t m0, uint32_t m1) {
  const AddInPlaceContext *ctx = (const AddInPlaceContext *)context;
  if (ctx->A->col_stride == 1 && ctx->B->col_stride == 1) {
    mat2EwSubInPlaceContiguous(ctx->A->data, ctx->B->data, ctx->N, m0, m1,
                               ctx->A->row_stride, ctx->B->row_stride);
  } else {
    mat2EwSubInPlaceStrided(ctx->A->data, ctx->B->data, ctx->N, m0, m1,
                            ctx->A->row_stride, ctx->A->col_stride,
                            ctx->B->row_stride, ctx->B->col_stride);
  }
}

void subtractMat2InPlace(Mat2 *A, const Mat2 *B) {
  assert(A != NULL && B != NULL);
  assert(A->rows == B->rows && A->cols == B->cols);
  if (A->rows == 0 || A->cols == 0)
    return;
  const uint32_t min_chunk = A->cols >= 128u ? 1u : 16u;
  AddInPlaceContext ctx = {A, B, A->cols};
  mat2ParallelRowsChunked(A->rows, min_chunk, (uint64_t)A->rows * A->cols,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, subInPlaceRows,
                          &ctx);
}

// =============================== C = A * B ==================================

static void mulElemRows(void *context, uint32_t m0, uint32_t m1) {
  const AddContext *ctx = (const AddContext *)context;
  if (ctx->C->col_stride == 1 && ctx->A->col_stride == 1 &&
      ctx->B->col_stride == 1) {
    mat2EwMulContiguous(ctx->C->data, ctx->A->data, ctx->B->data, ctx->N, m0,
                        m1, ctx->C->row_stride, ctx->A->row_stride,
                        ctx->B->row_stride, ctx->use_nt);
  } else {
    mat2EwMulStrided(ctx->C->data, ctx->A->data, ctx->B->data, ctx->N, m0, m1,
                     ctx->C->row_stride, ctx->C->col_stride, ctx->A->row_stride,
                     ctx->A->col_stride, ctx->B->row_stride,
                     ctx->B->col_stride);
  }
}

void mulElemMat2(Mat2 *C, const Mat2 *A, const Mat2 *B) {
  assert(C != NULL && A != NULL && B != NULL);
  assert(A->rows == C->rows && A->cols == C->cols);
  assert(B->rows == C->rows && B->cols == C->cols);
  if (C->rows == 0 || C->cols == 0)
    return;
  const uint64_t total_work = (uint64_t)C->rows * (uint64_t)C->cols;
  const int use_nt = mat2EwShouldUseNt(total_work, MAT2_EW_NT_MIN_WORK);
  const uint32_t min_chunk = C->cols >= 128u ? 1u : 16u;
  AddContext ctx = {C, A, B, C->cols, use_nt};
  mat2ParallelRowsChunked(C->rows, min_chunk, total_work,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, mulElemRows, &ctx);
}

// ================================ A *= B ====================================

static void mulElemInPlaceRows(void *context, uint32_t m0, uint32_t m1) {
  const AddInPlaceContext *ctx = (const AddInPlaceContext *)context;
  if (ctx->A->col_stride == 1 && ctx->B->col_stride == 1) {
    mat2EwMulInPlaceContiguous(ctx->A->data, ctx->B->data, ctx->N, m0, m1,
                               ctx->A->row_stride, ctx->B->row_stride);
  } else {
    mat2EwMulInPlaceStrided(ctx->A->data, ctx->B->data, ctx->N, m0, m1,
                            ctx->A->row_stride, ctx->A->col_stride,
                            ctx->B->row_stride, ctx->B->col_stride);
  }
}

void mulElemMat2InPlace(Mat2 *A, const Mat2 *B) {
  assert(A != NULL && B != NULL);
  assert(A->rows == B->rows && A->cols == B->cols);
  if (A->rows == 0 || A->cols == 0)
    return;
  const uint32_t min_chunk = A->cols >= 128u ? 1u : 16u;
  AddInPlaceContext ctx = {A, B, A->cols};
  mat2ParallelRowsChunked(A->rows, min_chunk, (uint64_t)A->rows * A->cols,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, mulElemInPlaceRows,
                          &ctx);
}

// ============================= Y += alpha * X ===============================

typedef struct {
  Mat2 *Y;
  const Mat2 *X;
  float alpha;
  uint32_t N;
} AxpyContext;

static void axpyRows(void *context, uint32_t m0, uint32_t m1) {
  const AxpyContext *ctx = (const AxpyContext *)context;
  if (ctx->Y->col_stride == 1 && ctx->X->col_stride == 1) {
    mat2EwAxpyContiguous(ctx->Y->data, ctx->X->data, ctx->alpha, ctx->N, m0, m1,
                         ctx->Y->row_stride, ctx->X->row_stride);
  } else {
    mat2EwAxpyStrided(ctx->Y->data, ctx->X->data, ctx->alpha, ctx->N, m0, m1,
                      ctx->Y->row_stride, ctx->Y->col_stride,
                      ctx->X->row_stride, ctx->X->col_stride);
  }
}

void axpyMat2(Mat2 *Y, float alpha, const Mat2 *X) {
  assert(Y != NULL && X != NULL);
  assert(Y->rows == X->rows && Y->cols == X->cols);
  if (Y->rows == 0 || Y->cols == 0)
    return;
  const uint32_t min_chunk = Y->cols >= 128u ? 1u : 16u;
  AxpyContext ctx = {Y, X, alpha, Y->cols};
  mat2ParallelRowsChunked(Y->rows, min_chunk, (uint64_t)Y->rows * Y->cols,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, axpyRows, &ctx);
}

// =========================== dst = fn(src, ctx) =============================

typedef struct {
  Mat2 *dst;
  const Mat2 *src;
  MatMapFn fn;
  void *ctx;
} MapMat2Context;

static void mapMat2Rows(void *context, uint32_t m0, uint32_t m1) {
  const MapMat2Context *c = (const MapMat2Context *)context;
  const Mat2 *dst = c->dst;
  const Mat2 *src = c->src;
  const MatMapFn fn = c->fn;
  void *user_ctx = c->ctx;
  const uint32_t cols = dst->cols;
  if (dst->col_stride == 1 && src->col_stride == 1) {
    for (uint32_t i = m0; i < m1; ++i) {
      float *dr = dst->data + (size_t)i * dst->row_stride;
      const float *sr = src->data + (size_t)i * src->row_stride;
      for (uint32_t j = 0; j < cols; ++j)
        dr[j] = fn(sr[j], user_ctx);
    }
  } else {
    const uint32_t dst_cs = dst->col_stride;
    const uint32_t src_cs = src->col_stride;
    for (uint32_t i = m0; i < m1; ++i) {
      float *dr = dst->data + (size_t)i * dst->row_stride;
      const float *sr = src->data + (size_t)i * src->row_stride;
      for (uint32_t j = 0; j < cols; ++j)
        dr[(size_t)j * dst_cs] = fn(sr[(size_t)j * src_cs], user_ctx);
    }
  }
}

void mapMat2(Mat2 *dst, const Mat2 *src, MatMapFn fn, void *ctx) {
  assert(dst != NULL && src != NULL && fn != NULL);
  assert(src->rows == dst->rows && src->cols == dst->cols);
  if (dst->rows == 0 || dst->cols == 0)
    return;
  MapMat2Context mc = {dst, src, fn, ctx};
  mapMat2Rows(&mc, 0, dst->rows);
}

void mapMat2Parallel(Mat2 *dst, const Mat2 *src, MatMapFn fn, void *ctx) {
  assert(dst != NULL && src != NULL && fn != NULL);
  assert(src->rows == dst->rows && src->cols == dst->cols);
  if (dst->rows == 0 || dst->cols == 0)
    return;
  MapMat2Context mc = {dst, src, fn, ctx};
  uint32_t min_chunk = dst->cols >= 128u ? 1u : 16u;
  mat2ParallelRowsChunked(dst->rows, min_chunk, (uint64_t)dst->rows * dst->cols,
                          MAT2_MAP_THREAD_MIN_WORK, mapMat2Rows, &mc);
}
