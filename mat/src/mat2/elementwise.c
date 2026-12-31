#include "elementwise.h"
#include "kernels/ew_kernel.h"
#include "runtime/parallel.h"
#include <assert.h>
#include <stddef.h>

static inline uint32_t mat2EffRowStride(const Mat2 *x, uint32_t M) {
  return (x->rows == 1u && M > 1u) ? 0u : x->row_stride;
}

static inline uint32_t mat2EffColStride(const Mat2 *x, uint32_t M, uint32_t N) {
  return (x->cols == 1u && (N > 1u || (x->rows == 1u && M > 1u)))
             ? 0u
             : x->col_stride;
}

static inline int mat2IsPacked(const Mat2 *x, uint32_t M, uint32_t N) {
  return x->rows == M && x->cols == N && x->col_stride == 1u &&
         (M == 1u || x->row_stride == N);
}

static inline int mat2IsScalar(const Mat2 *x) {
  return x->rows == 1u && x->cols == 1u;
}

// =============================== C = A + B ==================================

typedef struct {
  float *c;
  const float *a;
  const float *b;
  uint32_t N;
  uint32_t c_rs, c_cs;
  uint32_t a_rs, a_cs;
  uint32_t b_rs, b_cs;
  int use_nt;
} BinaryMat2Context;

static void addRows(void *context, uint32_t m0, uint32_t m1) {
  const BinaryMat2Context *ctx = (const BinaryMat2Context *)context;
  if (ctx->c_cs == 1u) {
    if (ctx->a_cs == 1u && ctx->b_cs == 1u) {
      mat2EwAddContiguous(ctx->c, ctx->a, ctx->b, ctx->N, m0, m1, ctx->c_rs,
                          ctx->a_rs, ctx->b_rs, ctx->use_nt);
      return;
    }
    if (ctx->a_cs == 1u && ctx->b_cs == 0u) {
      mat2EwAddColContiguous(ctx->c, ctx->a, ctx->b, ctx->N, m0, m1, ctx->c_rs,
                             ctx->a_rs, ctx->b_rs, ctx->use_nt);
      return;
    }
    if (ctx->a_cs == 0u && ctx->b_cs == 1u) {
      mat2EwAddColContiguous(ctx->c, ctx->b, ctx->a, ctx->N, m0, m1, ctx->c_rs,
                             ctx->b_rs, ctx->a_rs, ctx->use_nt);
      return;
    }
    if (ctx->a_cs == 0u && ctx->b_cs == 0u) {
      mat2EwBinaryColColContiguous(ctx->c, ctx->a, ctx->b, ctx->N, m0, m1,
                                   ctx->c_rs, ctx->a_rs, ctx->b_rs, 0,
                                   ctx->use_nt);
      return;
    }
  }
  mat2EwAddStrided(ctx->c, ctx->a, ctx->b, ctx->N, m0, m1, ctx->c_rs, ctx->c_cs,
                   ctx->a_rs, ctx->a_cs, ctx->b_rs, ctx->b_cs);
}

void addMat2(Mat2 *C, const Mat2 *A, const Mat2 *B) {
  assert(C != NULL && A != NULL && B != NULL);
  assert(A->rows == C->rows || A->rows == 1u);
  assert(A->cols == C->cols || A->cols == 1u);
  assert(B->rows == C->rows || B->rows == 1u);
  assert(B->cols == C->cols || B->cols == 1u);
  if (C->rows == 0 || C->cols == 0)
    return;
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const uint64_t total_work = (uint64_t)M * (uint64_t)N;
  const int use_nt = mat2EwShouldUseNt(total_work, MAT2_EW_NT_MIN_WORK);
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  BinaryMat2Context ctx = {C->data,
                           A->data,
                           B->data,
                           N,
                           C->row_stride,
                           C->col_stride,
                           mat2EffRowStride(A, M),
                           mat2EffColStride(A, M, N),
                           mat2EffRowStride(B, M),
                           mat2EffColStride(B, M, N),
                           use_nt};
  mat2ParallelRowsChunked(M, min_chunk, total_work,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, addRows, &ctx);
}

// ================================ A += B ====================================

typedef struct {
  float *a;
  const float *b;
  uint32_t N;
  uint32_t a_rs, a_cs;
  uint32_t b_rs, b_cs;
} InPlaceMat2Context;

static void addInPlaceRows(void *context, uint32_t m0, uint32_t m1) {
  const InPlaceMat2Context *ctx = (const InPlaceMat2Context *)context;
  if (ctx->a_cs == 1u) {
    if (ctx->b_cs == 1u) {
      mat2EwAddInPlaceContiguous(ctx->a, ctx->b, ctx->N, m0, m1, ctx->a_rs,
                                 ctx->b_rs);
      return;
    }
    if (ctx->b_cs == 0u) {
      mat2EwAddInPlaceColContiguous(ctx->a, ctx->b, ctx->N, m0, m1, ctx->a_rs,
                                    ctx->b_rs);
      return;
    }
  }
  mat2EwAddInPlaceStrided(ctx->a, ctx->b, ctx->N, m0, m1, ctx->a_rs, ctx->a_cs,
                          ctx->b_rs, ctx->b_cs);
}

void addMat2InPlace(Mat2 *A, const Mat2 *B) {
  assert(A != NULL && B != NULL);
  assert(B->rows == A->rows || B->rows == 1u);
  assert(B->cols == A->cols || B->cols == 1u);
  if (A->rows == 0 || A->cols == 0)
    return;
  const uint32_t M = A->rows;
  const uint32_t N = A->cols;
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  InPlaceMat2Context ctx = {A->data,
                            B->data,
                            N,
                            A->row_stride,
                            A->col_stride,
                            mat2EffRowStride(B, M),
                            mat2EffColStride(B, M, N)};
  mat2ParallelRowsChunked(M, min_chunk, (uint64_t)M * (uint64_t)N,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, addInPlaceRows,
                          &ctx);
}

// =============================== C = A - B ==================================

static void subRows(void *context, uint32_t m0, uint32_t m1) {
  const BinaryMat2Context *ctx = (const BinaryMat2Context *)context;
  if (ctx->c_cs == 1u) {
    if (ctx->a_cs == 1u && ctx->b_cs == 1u) {
      mat2EwSubContiguous(ctx->c, ctx->a, ctx->b, ctx->N, m0, m1, ctx->c_rs,
                          ctx->a_rs, ctx->b_rs, ctx->use_nt);
      return;
    }
    if (ctx->a_cs == 1u && ctx->b_cs == 0u) {
      mat2EwSubColContiguous(ctx->c, ctx->a, ctx->b, ctx->N, m0, m1, ctx->c_rs,
                             ctx->a_rs, ctx->b_rs, 0, ctx->use_nt);
      return;
    }
    if (ctx->a_cs == 0u && ctx->b_cs == 1u) {
      mat2EwSubColContiguous(ctx->c, ctx->b, ctx->a, ctx->N, m0, m1, ctx->c_rs,
                             ctx->b_rs, ctx->a_rs, 1, ctx->use_nt);
      return;
    }
    if (ctx->a_cs == 0u && ctx->b_cs == 0u) {
      mat2EwBinaryColColContiguous(ctx->c, ctx->a, ctx->b, ctx->N, m0, m1,
                                   ctx->c_rs, ctx->a_rs, ctx->b_rs, 1,
                                   ctx->use_nt);
      return;
    }
  }
  mat2EwSubStrided(ctx->c, ctx->a, ctx->b, ctx->N, m0, m1, ctx->c_rs, ctx->c_cs,
                   ctx->a_rs, ctx->a_cs, ctx->b_rs, ctx->b_cs);
}

void subtractMat2(Mat2 *C, const Mat2 *A, const Mat2 *B) {
  assert(C != NULL && A != NULL && B != NULL);
  assert(A->rows == C->rows || A->rows == 1u);
  assert(A->cols == C->cols || A->cols == 1u);
  assert(B->rows == C->rows || B->rows == 1u);
  assert(B->cols == C->cols || B->cols == 1u);
  if (C->rows == 0 || C->cols == 0)
    return;
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const uint64_t total_work = (uint64_t)M * (uint64_t)N;
  const int use_nt = mat2EwShouldUseNt(total_work, MAT2_EW_NT_MIN_WORK);
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  BinaryMat2Context ctx = {C->data,
                           A->data,
                           B->data,
                           N,
                           C->row_stride,
                           C->col_stride,
                           mat2EffRowStride(A, M),
                           mat2EffColStride(A, M, N),
                           mat2EffRowStride(B, M),
                           mat2EffColStride(B, M, N),
                           use_nt};
  mat2ParallelRowsChunked(M, min_chunk, total_work,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, subRows, &ctx);
}

// ================================ A -= B ====================================

static void subInPlaceRows(void *context, uint32_t m0, uint32_t m1) {
  const InPlaceMat2Context *ctx = (const InPlaceMat2Context *)context;
  if (ctx->a_cs == 1u) {
    if (ctx->b_cs == 1u) {
      mat2EwSubInPlaceContiguous(ctx->a, ctx->b, ctx->N, m0, m1, ctx->a_rs,
                                 ctx->b_rs);
      return;
    }
    if (ctx->b_cs == 0u) {
      mat2EwSubInPlaceColContiguous(ctx->a, ctx->b, ctx->N, m0, m1, ctx->a_rs,
                                    ctx->b_rs);
      return;
    }
  }
  mat2EwSubInPlaceStrided(ctx->a, ctx->b, ctx->N, m0, m1, ctx->a_rs, ctx->a_cs,
                          ctx->b_rs, ctx->b_cs);
}

void subtractMat2InPlace(Mat2 *A, const Mat2 *B) {
  assert(A != NULL && B != NULL);
  assert(B->rows == A->rows || B->rows == 1u);
  assert(B->cols == A->cols || B->cols == 1u);
  if (A->rows == 0 || A->cols == 0)
    return;
  const uint32_t M = A->rows;
  const uint32_t N = A->cols;
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  InPlaceMat2Context ctx = {A->data,
                            B->data,
                            N,
                            A->row_stride,
                            A->col_stride,
                            mat2EffRowStride(B, M),
                            mat2EffColStride(B, M, N)};
  mat2ParallelRowsChunked(M, min_chunk, (uint64_t)M * (uint64_t)N,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, subInPlaceRows,
                          &ctx);
}

// =============================== C = A * B ==================================

static void mulElemRows(void *context, uint32_t m0, uint32_t m1) {
  const BinaryMat2Context *ctx = (const BinaryMat2Context *)context;
  if (ctx->c_cs == 1u) {
    if (ctx->a_cs == 1u && ctx->b_cs == 1u) {
      mat2EwMulContiguous(ctx->c, ctx->a, ctx->b, ctx->N, m0, m1, ctx->c_rs,
                          ctx->a_rs, ctx->b_rs, ctx->use_nt);
      return;
    }
    if (ctx->a_cs == 1u && ctx->b_cs == 0u) {
      mat2EwMulColContiguous(ctx->c, ctx->a, ctx->b, ctx->N, m0, m1, ctx->c_rs,
                             ctx->a_rs, ctx->b_rs, ctx->use_nt);
      return;
    }
    if (ctx->a_cs == 0u && ctx->b_cs == 1u) {
      mat2EwMulColContiguous(ctx->c, ctx->b, ctx->a, ctx->N, m0, m1, ctx->c_rs,
                             ctx->b_rs, ctx->a_rs, ctx->use_nt);
      return;
    }
    if (ctx->a_cs == 0u && ctx->b_cs == 0u) {
      mat2EwBinaryColColContiguous(ctx->c, ctx->a, ctx->b, ctx->N, m0, m1,
                                   ctx->c_rs, ctx->a_rs, ctx->b_rs, 2,
                                   ctx->use_nt);
      return;
    }
  }
  mat2EwMulStrided(ctx->c, ctx->a, ctx->b, ctx->N, m0, m1, ctx->c_rs, ctx->c_cs,
                   ctx->a_rs, ctx->a_cs, ctx->b_rs, ctx->b_cs);
}

void mulElemMat2(Mat2 *C, const Mat2 *A, const Mat2 *B) {
  assert(C != NULL && A != NULL && B != NULL);
  assert(A->rows == C->rows || A->rows == 1u);
  assert(A->cols == C->cols || A->cols == 1u);
  assert(B->rows == C->rows || B->rows == 1u);
  assert(B->cols == C->cols || B->cols == 1u);
  if (C->rows == 0 || C->cols == 0)
    return;
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const uint64_t total_work = (uint64_t)M * (uint64_t)N;
  const int use_nt = mat2EwShouldUseNt(total_work, MAT2_EW_NT_MIN_WORK);
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  BinaryMat2Context ctx = {C->data,
                           A->data,
                           B->data,
                           N,
                           C->row_stride,
                           C->col_stride,
                           mat2EffRowStride(A, M),
                           mat2EffColStride(A, M, N),
                           mat2EffRowStride(B, M),
                           mat2EffColStride(B, M, N),
                           use_nt};
  mat2ParallelRowsChunked(M, min_chunk, total_work,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, mulElemRows, &ctx);
}

// ================================ A *= B ====================================

static void mulElemInPlaceRows(void *context, uint32_t m0, uint32_t m1) {
  const InPlaceMat2Context *ctx = (const InPlaceMat2Context *)context;
  if (ctx->a_cs == 1u) {
    if (ctx->b_cs == 1u) {
      mat2EwMulInPlaceContiguous(ctx->a, ctx->b, ctx->N, m0, m1, ctx->a_rs,
                                 ctx->b_rs);
      return;
    }
    if (ctx->b_cs == 0u) {
      mat2EwMulInPlaceColContiguous(ctx->a, ctx->b, ctx->N, m0, m1, ctx->a_rs,
                                    ctx->b_rs);
      return;
    }
  }
  mat2EwMulInPlaceStrided(ctx->a, ctx->b, ctx->N, m0, m1, ctx->a_rs, ctx->a_cs,
                          ctx->b_rs, ctx->b_cs);
}

void mulElemMat2InPlace(Mat2 *A, const Mat2 *B) {
  assert(A != NULL && B != NULL);
  assert(B->rows == A->rows || B->rows == 1u);
  assert(B->cols == A->cols || B->cols == 1u);
  if (A->rows == 0 || A->cols == 0)
    return;
  const uint32_t M = A->rows;
  const uint32_t N = A->cols;
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  InPlaceMat2Context ctx = {A->data,
                            B->data,
                            N,
                            A->row_stride,
                            A->col_stride,
                            mat2EffRowStride(B, M),
                            mat2EffColStride(B, M, N)};
  mat2ParallelRowsChunked(M, min_chunk, (uint64_t)M * (uint64_t)N,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, mulElemInPlaceRows,
                          &ctx);
}

// ============================= Y += alpha * X ===============================

typedef struct {
  float *y;
  const float *x;
  float alpha;
  uint32_t N;
  uint32_t y_rs, y_cs;
  uint32_t x_rs, x_cs;
} AxpyContext;

static void axpyRows(void *context, uint32_t m0, uint32_t m1) {
  const AxpyContext *ctx = (const AxpyContext *)context;
  if (ctx->y_cs == 1u) {
    if (ctx->x_cs == 1u) {
      mat2EwAxpyContiguous(ctx->y, ctx->x, ctx->alpha, ctx->N, m0, m1,
                           ctx->y_rs, ctx->x_rs);
      return;
    }
    if (ctx->x_cs == 0u) {
      mat2EwAxpyColContiguous(ctx->y, ctx->x, ctx->alpha, ctx->N, m0, m1,
                              ctx->y_rs, ctx->x_rs);
      return;
    }
  }
  mat2EwAxpyStrided(ctx->y, ctx->x, ctx->alpha, ctx->N, m0, m1, ctx->y_rs,
                    ctx->y_cs, ctx->x_rs, ctx->x_cs);
}

void axpyMat2(Mat2 *Y, float alpha, const Mat2 *X) {
  assert(Y != NULL && X != NULL);
  assert(X->rows == Y->rows || X->rows == 1u);
  assert(X->cols == Y->cols || X->cols == 1u);
  if (Y->rows == 0 || Y->cols == 0)
    return;
  const uint32_t M = Y->rows;
  const uint32_t N = Y->cols;
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  AxpyContext ctx = {Y->data,
                     X->data,
                     alpha,
                     N,
                     Y->row_stride,
                     Y->col_stride,
                     mat2EffRowStride(X, M),
                     mat2EffColStride(X, M, N)};
  mat2ParallelRowsChunked(M, min_chunk, (uint64_t)M * (uint64_t)N,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, axpyRows, &ctx);
}

// =========================== dst = fn(src, ctx) =============================

typedef struct {
  float *dst;
  const float *src;
  MatMapFn fn;
  void *ctx;
  uint32_t N;
  uint32_t d_rs, d_cs;
  uint32_t s_rs, s_cs;
} MapMat2Context;

static void mapMat2Rows(void *context, uint32_t m0, uint32_t m1) {
  const MapMat2Context *c = (const MapMat2Context *)context;
  const MatMapFn fn = c->fn;
  void *user_ctx = c->ctx;
  const uint32_t cols = c->N;
  const uint32_t d_rs = c->d_rs;
  const uint32_t s_rs = c->s_rs;
  if (c->d_cs == 1u && c->s_cs == 1u) {
    for (uint32_t i = m0; i < m1; ++i) {
      float *dr = c->dst + (size_t)i * d_rs;
      const float *sr = c->src + (size_t)i * s_rs;
      for (uint32_t j = 0; j < cols; ++j)
        dr[j] = fn(sr[j], user_ctx);
    }
  } else if (c->d_cs == 1u && c->s_cs == 0u) {
    for (uint32_t i = m0; i < m1; ++i) {
      float *dr = c->dst + (size_t)i * d_rs;
      const float x = c->src[(size_t)i * s_rs];
      for (uint32_t j = 0; j < cols; ++j)
        dr[j] = fn(x, user_ctx);
    }
  } else {
    const uint32_t dst_cs = c->d_cs;
    const uint32_t src_cs = c->s_cs;
    for (uint32_t i = m0; i < m1; ++i) {
      float *dr = c->dst + (size_t)i * d_rs;
      const float *sr = c->src + (size_t)i * s_rs;
      for (uint32_t j = 0; j < cols; ++j)
        dr[(size_t)j * dst_cs] = fn(sr[(size_t)j * src_cs], user_ctx);
    }
  }
}

void mapMat2(Mat2 *dst, const Mat2 *src, MatMapFn fn, void *ctx) {
  assert(dst != NULL && src != NULL && fn != NULL);
  assert(src->rows == dst->rows || src->rows == 1u);
  assert(src->cols == dst->cols || src->cols == 1u);
  if (dst->rows == 0 || dst->cols == 0)
    return;
  const uint32_t M = dst->rows;
  const uint32_t N = dst->cols;
  MapMat2Context mc = {dst->data,
                       src->data,
                       fn,
                       ctx,
                       N,
                       dst->row_stride,
                       dst->col_stride,
                       mat2EffRowStride(src, M),
                       mat2EffColStride(src, M, N)};
  mapMat2Rows(&mc, 0, M);
}

void mapMat2Parallel(Mat2 *dst, const Mat2 *src, MatMapFn fn, void *ctx) {
  assert(dst != NULL && src != NULL && fn != NULL);
  assert(src->rows == dst->rows || src->rows == 1u);
  assert(src->cols == dst->cols || src->cols == 1u);
  if (dst->rows == 0 || dst->cols == 0)
    return;
  const uint32_t M = dst->rows;
  const uint32_t N = dst->cols;
  MapMat2Context mc = {dst->data,
                       src->data,
                       fn,
                       ctx,
                       N,
                       dst->row_stride,
                       dst->col_stride,
                       mat2EffRowStride(src, M),
                       mat2EffColStride(src, M, N)};
  uint32_t min_chunk = N >= 128u ? 1u : 16u;
  mat2ParallelRowsChunked(M, min_chunk, (uint64_t)M * (uint64_t)N,
                          MAT2_MAP_THREAD_MIN_WORK, mapMat2Rows, &mc);
}

// ======================= Block Map (Unary & Binary) =========================

typedef struct {
  float *dst;
  const float *src;
  MatBlockFn fn;
  void *ctx;
  uint64_t total_elems;
  int scalar_src;
} MapBlock1DContext;

static void mapBlock1DWorker(void *context, uint32_t u0, uint32_t u1) {
  const MapBlock1DContext *c = (const MapBlock1DContext *)context;
  const uint64_t start = (uint64_t)u0 * (uint64_t)MAT2_MAP_BLOCK_PAR_ALIGN;
  uint64_t end = (uint64_t)u1 * (uint64_t)MAT2_MAP_BLOCK_PAR_ALIGN;
  if (end > c->total_elems)
    end = c->total_elems;
  if (start >= end)
    return;
  const size_t len = (size_t)(end - start);
  if (c->scalar_src) {
    mat2EwCallBlockScalar1D(c->fn, c->dst + (size_t)start, c->src[0], len,
                            c->ctx);
  } else {
    mat2EwCallBlockChunked(c->fn, c->dst + (size_t)start,
                           c->src + (size_t)start, len, c->ctx);
  }
}

typedef struct {
  float *dst;
  const float *src;
  MatBlockFn fn;
  void *ctx;
  uint32_t N;
  uint32_t d_rs, d_cs;
  uint32_t s_rs, s_cs;
} MapBlockMat2Context;

static void mapBlockMat2RowsWorker(void *context, uint32_t m0, uint32_t m1) {
  const MapBlockMat2Context *c = (const MapBlockMat2Context *)context;
  mat2EwMapBlockRows(c->dst, c->src, c->fn, c->ctx, c->N, m0, m1, c->d_rs,
                     c->d_cs, c->s_rs, c->s_cs);
}

void mapBlockMat2(Mat2 *dst, const Mat2 *src, MatBlockFn fn, void *ctx) {
  assert(dst != NULL && src != NULL && fn != NULL);
  assert(src->rows == dst->rows || src->rows == 1u);
  assert(src->cols == dst->cols || src->cols == 1u);
  if (dst->rows == 0 || dst->cols == 0)
    return;
  const uint32_t M = dst->rows;
  const uint32_t N = dst->cols;
  if (mat2IsPacked(dst, M, N)) {
    const uint64_t total_elems = (uint64_t)M * (uint64_t)N;
    if (mat2IsPacked(src, M, N)) {
      mat2EwCallBlockChunked(fn, dst->data, src->data, (size_t)total_elems,
                             ctx);
      return;
    }
    if (mat2IsScalar(src)) {
      mat2EwCallBlockScalar1D(fn, dst->data, src->data[0], (size_t)total_elems,
                              ctx);
      return;
    }
  }
  mat2EwMapBlockRows(dst->data, src->data, fn, ctx, N, 0u, M, dst->row_stride,
                     dst->col_stride, mat2EffRowStride(src, M),
                     mat2EffColStride(src, M, N));
}

void mapBlockMat2Parallel(Mat2 *dst, const Mat2 *src, MatBlockFn fn,
                          void *ctx) {
  assert(dst != NULL && src != NULL && fn != NULL);
  assert(src->rows == dst->rows || src->rows == 1u);
  assert(src->cols == dst->cols || src->cols == 1u);
  if (dst->rows == 0 || dst->cols == 0)
    return;
  const uint32_t M = dst->rows;
  const uint32_t N = dst->cols;
  const uint64_t total_elems = (uint64_t)M * (uint64_t)N;
  if (mat2IsPacked(dst, M, N)) {
    const int src_packed = mat2IsPacked(src, M, N);
    const int src_scalar = !src_packed && mat2IsScalar(src);
    if (src_packed || src_scalar) {
      if (total_elems < MAT2_MAP_BLOCK_THREAD_MIN_WORK) {
        if (src_scalar) {
          mat2EwCallBlockScalar1D(fn, dst->data, src->data[0],
                                  (size_t)total_elems, ctx);
        } else {
          mat2EwCallBlockChunked(fn, dst->data, src->data, (size_t)total_elems,
                                 ctx);
        }
        return;
      }
      const uint64_t num_units =
          (total_elems + (MAT2_MAP_BLOCK_PAR_ALIGN - 1u)) /
          MAT2_MAP_BLOCK_PAR_ALIGN;
      if (num_units <= (uint64_t)UINT32_MAX) {
        MapBlock1DContext bc = {dst->data, src->data,   fn,
                                ctx,       total_elems, src_scalar};
        mat2ParallelRowsChunked((uint32_t)num_units, 16u, total_elems,
                                MAT2_MAP_BLOCK_THREAD_MIN_WORK,
                                mapBlock1DWorker, &bc);
        return;
      }
    }
  }
  MapBlockMat2Context mc = {dst->data,
                            src->data,
                            fn,
                            ctx,
                            N,
                            dst->row_stride,
                            dst->col_stride,
                            mat2EffRowStride(src, M),
                            mat2EffColStride(src, M, N)};
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  mat2ParallelRowsChunked(M, min_chunk, total_elems,
                          MAT2_MAP_BLOCK_THREAD_MIN_WORK,
                          mapBlockMat2RowsWorker, &mc);
}

typedef enum {
  MAT2_BLOCK2_1D_PACKED = 0,
  MAT2_BLOCK2_1D_A_SCALAR_B = 1,
  MAT2_BLOCK2_1D_SCALAR_A_B = 2,
  MAT2_BLOCK2_1D_SCALAR_AB = 3
} Mat2Block2FlatKind;

typedef struct {
  float *dst;
  const float *a;
  const float *b;
  MatBlock2Fn fn;
  void *ctx;
  uint64_t total_elems;
  Mat2Block2FlatKind kind;
} MapBlock21DContext;

static void mapBlock21DWorker(void *context, uint32_t u0, uint32_t u1) {
  const MapBlock21DContext *c = (const MapBlock21DContext *)context;
  const uint64_t start = (uint64_t)u0 * (uint64_t)MAT2_MAP_BLOCK_PAR_ALIGN;
  uint64_t end = (uint64_t)u1 * (uint64_t)MAT2_MAP_BLOCK_PAR_ALIGN;
  if (end > c->total_elems)
    end = c->total_elems;
  if (start >= end)
    return;
  const size_t off = (size_t)start;
  const size_t len = (size_t)(end - start);
  switch (c->kind) {
  case MAT2_BLOCK2_1D_PACKED:
    mat2EwCallBlock2Chunked(c->fn, c->dst + off, c->a + off, c->b + off, len,
                            c->ctx);
    break;
  case MAT2_BLOCK2_1D_A_SCALAR_B:
    mat2EwCallBlock2Scalar1D(c->fn, c->dst + off, c->a + off, c->b[0], 0, len,
                             c->ctx);
    break;
  case MAT2_BLOCK2_1D_SCALAR_A_B:
    mat2EwCallBlock2Scalar1D(c->fn, c->dst + off, c->b + off, c->a[0], 1, len,
                             c->ctx);
    break;
  case MAT2_BLOCK2_1D_SCALAR_AB:
    mat2EwCallBlock2ScalarScalar1D(c->fn, c->dst + off, c->a[0], c->b[0], len,
                                   c->ctx);
    break;
  }
}

typedef struct {
  float *dst;
  const float *a;
  const float *b;
  MatBlock2Fn fn;
  void *ctx;
  uint32_t N;
  uint32_t d_rs, d_cs;
  uint32_t a_rs, a_cs;
  uint32_t b_rs, b_cs;
} MapBlock2Mat2Context;

static void mapBlock2Mat2RowsWorker(void *context, uint32_t m0, uint32_t m1) {
  const MapBlock2Mat2Context *c = (const MapBlock2Mat2Context *)context;
  mat2EwMapBlock2Rows(c->dst, c->a, c->b, c->fn, c->ctx, c->N, m0, m1, c->d_rs,
                      c->d_cs, c->a_rs, c->a_cs, c->b_rs, c->b_cs);
}

void mapBlock2Mat2(Mat2 *dst, const Mat2 *a, const Mat2 *b, MatBlock2Fn fn,
                   void *ctx) {
  assert(dst != NULL && a != NULL && b != NULL && fn != NULL);
  assert(a->rows == dst->rows || a->rows == 1u);
  assert(a->cols == dst->cols || a->cols == 1u);
  assert(b->rows == dst->rows || b->rows == 1u);
  assert(b->cols == dst->cols || b->cols == 1u);
  if (dst->rows == 0 || dst->cols == 0)
    return;
  const uint32_t M = dst->rows;
  const uint32_t N = dst->cols;
  if (mat2IsPacked(dst, M, N)) {
    const uint64_t total_elems = (uint64_t)M * (uint64_t)N;
    const int a_packed = mat2IsPacked(a, M, N);
    const int b_packed = mat2IsPacked(b, M, N);
    const int a_scalar = !a_packed && mat2IsScalar(a);
    const int b_scalar = !b_packed && mat2IsScalar(b);
    if (a_packed && b_packed) {
      mat2EwCallBlock2Chunked(fn, dst->data, a->data, b->data,
                              (size_t)total_elems, ctx);
      return;
    }
    if (a_packed && b_scalar) {
      mat2EwCallBlock2Scalar1D(fn, dst->data, a->data, b->data[0], 0,
                               (size_t)total_elems, ctx);
      return;
    }
    if (a_scalar && b_packed) {
      mat2EwCallBlock2Scalar1D(fn, dst->data, b->data, a->data[0], 1,
                               (size_t)total_elems, ctx);
      return;
    }
    if (a_scalar && b_scalar) {
      mat2EwCallBlock2ScalarScalar1D(fn, dst->data, a->data[0], b->data[0],
                                     (size_t)total_elems, ctx);
      return;
    }
  }
  mat2EwMapBlock2Rows(dst->data, a->data, b->data, fn, ctx, N, 0u, M,
                      dst->row_stride, dst->col_stride, mat2EffRowStride(a, M),
                      mat2EffColStride(a, M, N), mat2EffRowStride(b, M),
                      mat2EffColStride(b, M, N));
}

void mapBlock2Mat2Parallel(Mat2 *dst, const Mat2 *a, const Mat2 *b,
                           MatBlock2Fn fn, void *ctx) {
  assert(dst != NULL && a != NULL && b != NULL && fn != NULL);
  assert(a->rows == dst->rows || a->rows == 1u);
  assert(a->cols == dst->cols || a->cols == 1u);
  assert(b->rows == dst->rows || b->rows == 1u);
  assert(b->cols == dst->cols || b->cols == 1u);
  if (dst->rows == 0 || dst->cols == 0)
    return;
  const uint32_t M = dst->rows;
  const uint32_t N = dst->cols;
  const uint64_t total_elems = (uint64_t)M * (uint64_t)N;
  if (mat2IsPacked(dst, M, N)) {
    const int a_packed = mat2IsPacked(a, M, N);
    const int b_packed = mat2IsPacked(b, M, N);
    const int a_scalar = !a_packed && mat2IsScalar(a);
    const int b_scalar = !b_packed && mat2IsScalar(b);
    if ((a_packed || a_scalar) && (b_packed || b_scalar)) {
      Mat2Block2FlatKind kind =
          a_packed
              ? (b_packed ? MAT2_BLOCK2_1D_PACKED : MAT2_BLOCK2_1D_A_SCALAR_B)
              : (b_packed ? MAT2_BLOCK2_1D_SCALAR_A_B
                          : MAT2_BLOCK2_1D_SCALAR_AB);
      if (total_elems < MAT2_MAP_BLOCK_THREAD_MIN_WORK) {
        switch (kind) {
        case MAT2_BLOCK2_1D_PACKED:
          mat2EwCallBlock2Chunked(fn, dst->data, a->data, b->data,
                                  (size_t)total_elems, ctx);
          break;
        case MAT2_BLOCK2_1D_A_SCALAR_B:
          mat2EwCallBlock2Scalar1D(fn, dst->data, a->data, b->data[0], 0,
                                   (size_t)total_elems, ctx);
          break;
        case MAT2_BLOCK2_1D_SCALAR_A_B:
          mat2EwCallBlock2Scalar1D(fn, dst->data, b->data, a->data[0], 1,
                                   (size_t)total_elems, ctx);
          break;
        case MAT2_BLOCK2_1D_SCALAR_AB:
          mat2EwCallBlock2ScalarScalar1D(fn, dst->data, a->data[0], b->data[0],
                                         (size_t)total_elems, ctx);
          break;
        }
        return;
      }
      const uint64_t num_units =
          (total_elems + (MAT2_MAP_BLOCK_PAR_ALIGN - 1u)) /
          MAT2_MAP_BLOCK_PAR_ALIGN;
      if (num_units <= (uint64_t)UINT32_MAX) {
        MapBlock21DContext bc = {dst->data, a->data,     b->data, fn,
                                 ctx,       total_elems, kind};
        mat2ParallelRowsChunked((uint32_t)num_units, 16u, total_elems,
                                MAT2_MAP_BLOCK_THREAD_MIN_WORK,
                                mapBlock21DWorker, &bc);
        return;
      }
    }
  }
  MapBlock2Mat2Context mc = {dst->data,
                             a->data,
                             b->data,
                             fn,
                             ctx,
                             N,
                             dst->row_stride,
                             dst->col_stride,
                             mat2EffRowStride(a, M),
                             mat2EffColStride(a, M, N),
                             mat2EffRowStride(b, M),
                             mat2EffColStride(b, M, N)};
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  mat2ParallelRowsChunked(M, min_chunk, total_elems,
                          MAT2_MAP_BLOCK_THREAD_MIN_WORK,
                          mapBlock2Mat2RowsWorker, &mc);
}
