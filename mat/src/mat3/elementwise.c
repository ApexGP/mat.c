#include "elementwise.h"
#include "kernels/ew_kernel.h"
#include "runtime/parallel.h"
#include <assert.h>
#include <stddef.h>

static inline int mat3IsPacked(const Mat3 *x, uint32_t B, uint32_t M,
                               uint32_t N) {
  return x->batch == B && x->col_stride == 1u &&
         (M == 1u || x->row_stride == N) &&
         (B == 1u || x->batch_stride == (uint64_t)M * (uint64_t)N);
}

// =============================== C = A + B ==================================

typedef struct {
  Mat3 *C;
  const Mat3 *A;
  const Mat3 *B;
  uint32_t M;
  uint32_t N;
  int packed;
  int use_nt;
} Add3Context;

static void add3FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const Add3Context *ctx = (const Add3Context *)context;
  const Mat3 *C = ctx->C;
  const Mat3 *A = ctx->A;
  const Mat3 *B = ctx->B;
  const uint32_t M = ctx->M;
  const uint32_t N = ctx->N;

  if (ctx->packed) {
    mat2EwAddContiguous(C->data, A->data, B->data, N, r0, r1, N, N, N,
                        ctx->use_nt);
    return;
  }

  const int contig =
      (C->col_stride == 1 && A->col_stride == 1 && B->col_stride == 1);

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t i1 = i0 + (r1 - r);
    if (i1 > M)
      i1 = M;

    float *c_base = C->data + (size_t)b * C->batch_stride;
    const float *a_base =
        A->data + (A->batch == 1 ? 0 : (size_t)b * A->batch_stride);
    const float *b_base =
        B->data + (B->batch == 1 ? 0 : (size_t)b * B->batch_stride);

    if (contig) {
      mat2EwAddContiguous(c_base, a_base, b_base, N, i0, i1, C->row_stride,
                          A->row_stride, B->row_stride, ctx->use_nt);
    } else {
      mat2EwAddStrided(c_base, a_base, b_base, N, i0, i1, C->row_stride,
                       C->col_stride, A->row_stride, A->col_stride,
                       B->row_stride, B->col_stride);
    }
    r += (i1 - i0);
  }
}

void addMat3(Mat3 *C, const Mat3 *A, const Mat3 *B) {
  assert(C != NULL && A != NULL && B != NULL);
  assert(A->rows == C->rows && A->cols == C->cols);
  assert(B->rows == C->rows && B->cols == C->cols);
  assert(A->batch == C->batch || A->batch == 1u);
  assert(B->batch == C->batch || B->batch == 1u);
  if (C->batch == 0 || C->rows == 0 || C->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)C->batch * C->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < C->batch; ++b) {
      Mat2 cs = sliceMat3(C, b);
      Mat2 as = sliceMat3(A, A->batch == 1 ? 0 : b);
      Mat2 bs = sliceMat3(B, B->batch == 1 ? 0 : b);
      addMat2(&cs, &as, &bs);
    }
    return;
  }
  const uint32_t batch = C->batch;
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const int packed = mat3IsPacked(C, batch, M, N) &&
                     mat3IsPacked(A, batch, M, N) &&
                     mat3IsPacked(B, batch, M, N);
  const uint64_t total_work = total_rows * (uint64_t)N;
  const uint64_t slice_elems = (uint64_t)M * (uint64_t)N;
  const int use_nt = (packed || slice_elems >= MAT2_EW_SLICE_NT_MIN_ELEMS)
                         ? mat2EwShouldUseNt(total_work, MAT2_EW_NT_MIN_WORK)
                         : 0;
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  Add3Context ctx = {C, A, B, M, N, packed, use_nt};
  mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_work,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, add3FlatRows, &ctx);
}

// ================================ A += B ====================================

typedef struct {
  Mat3 *A;
  const Mat3 *B;
  uint32_t M;
  uint32_t N;
  int packed;
} Add3InPlaceContext;

static void add3InPlaceFlatRows(void *context, uint32_t r0, uint32_t r1) {
  const Add3InPlaceContext *ctx = (const Add3InPlaceContext *)context;
  const Mat3 *A = ctx->A;
  const Mat3 *B = ctx->B;
  const uint32_t M = ctx->M;
  const uint32_t N = ctx->N;

  if (ctx->packed) {
    mat2EwAddInPlaceContiguous(A->data, B->data, N, r0, r1, N, N);
    return;
  }

  const int contig = (A->col_stride == 1 && B->col_stride == 1);

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t i1 = i0 + (r1 - r);
    if (i1 > M)
      i1 = M;

    float *a_base = A->data + (size_t)b * A->batch_stride;
    const float *b_base =
        B->data + (B->batch == 1 ? 0 : (size_t)b * B->batch_stride);

    if (contig) {
      mat2EwAddInPlaceContiguous(a_base, b_base, N, i0, i1, A->row_stride,
                                 B->row_stride);
    } else {
      mat2EwAddInPlaceStrided(a_base, b_base, N, i0, i1, A->row_stride,
                              A->col_stride, B->row_stride, B->col_stride);
    }
    r += (i1 - i0);
  }
}

void addMat3InPlace(Mat3 *A, const Mat3 *B) {
  assert(A != NULL && B != NULL);
  assert(A->rows == B->rows && A->cols == B->cols);
  assert(B->batch == A->batch || B->batch == 1u);
  if (A->batch == 0 || A->rows == 0 || A->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)A->batch * A->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < A->batch; ++b) {
      Mat2 as = sliceMat3(A, b);
      Mat2 bs = sliceMat3(B, B->batch == 1 ? 0 : b);
      addMat2InPlace(&as, &bs);
    }
    return;
  }
  const uint32_t batch = A->batch;
  const uint32_t M = A->rows;
  const uint32_t N = A->cols;
  const int packed =
      mat3IsPacked(A, batch, M, N) && mat3IsPacked(B, batch, M, N);
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  Add3InPlaceContext ctx = {A, B, M, N, packed};
  mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_rows * N,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, add3InPlaceFlatRows,
                          &ctx);
}

// =============================== C = A - B ==================================

static void sub3FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const Add3Context *ctx = (const Add3Context *)context;
  const Mat3 *C = ctx->C;
  const Mat3 *A = ctx->A;
  const Mat3 *B = ctx->B;
  const uint32_t M = ctx->M;
  const uint32_t N = ctx->N;

  if (ctx->packed) {
    mat2EwSubContiguous(C->data, A->data, B->data, N, r0, r1, N, N, N,
                        ctx->use_nt);
    return;
  }

  const int contig =
      (C->col_stride == 1 && A->col_stride == 1 && B->col_stride == 1);

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t i1 = i0 + (r1 - r);
    if (i1 > M)
      i1 = M;

    float *c_base = C->data + (size_t)b * C->batch_stride;
    const float *a_base =
        A->data + (A->batch == 1 ? 0 : (size_t)b * A->batch_stride);
    const float *b_base =
        B->data + (B->batch == 1 ? 0 : (size_t)b * B->batch_stride);

    if (contig) {
      mat2EwSubContiguous(c_base, a_base, b_base, N, i0, i1, C->row_stride,
                          A->row_stride, B->row_stride, ctx->use_nt);
    } else {
      mat2EwSubStrided(c_base, a_base, b_base, N, i0, i1, C->row_stride,
                       C->col_stride, A->row_stride, A->col_stride,
                       B->row_stride, B->col_stride);
    }
    r += (i1 - i0);
  }
}

void subtractMat3(Mat3 *C, const Mat3 *A, const Mat3 *B) {
  assert(C != NULL && A != NULL && B != NULL);
  assert(A->rows == C->rows && A->cols == C->cols);
  assert(B->rows == C->rows && B->cols == C->cols);
  assert(A->batch == C->batch || A->batch == 1u);
  assert(B->batch == C->batch || B->batch == 1u);
  if (C->batch == 0 || C->rows == 0 || C->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)C->batch * C->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < C->batch; ++b) {
      Mat2 cs = sliceMat3(C, b);
      Mat2 as = sliceMat3(A, A->batch == 1 ? 0 : b);
      Mat2 bs = sliceMat3(B, B->batch == 1 ? 0 : b);
      subtractMat2(&cs, &as, &bs);
    }
    return;
  }
  const uint32_t batch = C->batch;
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const int packed = mat3IsPacked(C, batch, M, N) &&
                     mat3IsPacked(A, batch, M, N) &&
                     mat3IsPacked(B, batch, M, N);
  const uint64_t total_work = total_rows * (uint64_t)N;
  const uint64_t slice_elems = (uint64_t)M * (uint64_t)N;
  const int use_nt = (packed || slice_elems >= MAT2_EW_SLICE_NT_MIN_ELEMS)
                         ? mat2EwShouldUseNt(total_work, MAT2_EW_NT_MIN_WORK)
                         : 0;
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  Add3Context ctx = {C, A, B, M, N, packed, use_nt};
  mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_work,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, sub3FlatRows, &ctx);
}

// ================================ A -= B ====================================

static void sub3InPlaceFlatRows(void *context, uint32_t r0, uint32_t r1) {
  const Add3InPlaceContext *ctx = (const Add3InPlaceContext *)context;
  const Mat3 *A = ctx->A;
  const Mat3 *B = ctx->B;
  const uint32_t M = ctx->M;
  const uint32_t N = ctx->N;

  if (ctx->packed) {
    mat2EwSubInPlaceContiguous(A->data, B->data, N, r0, r1, N, N);
    return;
  }

  const int contig = (A->col_stride == 1 && B->col_stride == 1);

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t i1 = i0 + (r1 - r);
    if (i1 > M)
      i1 = M;

    float *a_base = A->data + (size_t)b * A->batch_stride;
    const float *b_base =
        B->data + (B->batch == 1 ? 0 : (size_t)b * B->batch_stride);

    if (contig) {
      mat2EwSubInPlaceContiguous(a_base, b_base, N, i0, i1, A->row_stride,
                                 B->row_stride);
    } else {
      mat2EwSubInPlaceStrided(a_base, b_base, N, i0, i1, A->row_stride,
                              A->col_stride, B->row_stride, B->col_stride);
    }
    r += (i1 - i0);
  }
}

void subtractMat3InPlace(Mat3 *A, const Mat3 *B) {
  assert(A != NULL && B != NULL);
  assert(A->rows == B->rows && A->cols == B->cols);
  assert(B->batch == A->batch || B->batch == 1u);
  if (A->batch == 0 || A->rows == 0 || A->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)A->batch * A->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < A->batch; ++b) {
      Mat2 as = sliceMat3(A, b);
      Mat2 bs = sliceMat3(B, B->batch == 1 ? 0 : b);
      subtractMat2InPlace(&as, &bs);
    }
    return;
  }
  const uint32_t batch = A->batch;
  const uint32_t M = A->rows;
  const uint32_t N = A->cols;
  const int packed =
      mat3IsPacked(A, batch, M, N) && mat3IsPacked(B, batch, M, N);
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  Add3InPlaceContext ctx = {A, B, M, N, packed};
  mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_rows * N,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, sub3InPlaceFlatRows,
                          &ctx);
}

// =============================== C = A * B ==================================

static void mulElem3FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const Add3Context *ctx = (const Add3Context *)context;
  const Mat3 *C = ctx->C;
  const Mat3 *A = ctx->A;
  const Mat3 *B = ctx->B;
  const uint32_t M = ctx->M;
  const uint32_t N = ctx->N;

  if (ctx->packed) {
    mat2EwMulContiguous(C->data, A->data, B->data, N, r0, r1, N, N, N,
                        ctx->use_nt);
    return;
  }

  const int contig =
      (C->col_stride == 1 && A->col_stride == 1 && B->col_stride == 1);

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t i1 = i0 + (r1 - r);
    if (i1 > M)
      i1 = M;

    float *c_base = C->data + (size_t)b * C->batch_stride;
    const float *a_base =
        A->data + (A->batch == 1 ? 0 : (size_t)b * A->batch_stride);
    const float *b_base =
        B->data + (B->batch == 1 ? 0 : (size_t)b * B->batch_stride);

    if (contig) {
      mat2EwMulContiguous(c_base, a_base, b_base, N, i0, i1, C->row_stride,
                          A->row_stride, B->row_stride, ctx->use_nt);
    } else {
      mat2EwMulStrided(c_base, a_base, b_base, N, i0, i1, C->row_stride,
                       C->col_stride, A->row_stride, A->col_stride,
                       B->row_stride, B->col_stride);
    }
    r += (i1 - i0);
  }
}

void mulElemMat3(Mat3 *C, const Mat3 *A, const Mat3 *B) {
  assert(C != NULL && A != NULL && B != NULL);
  assert(A->rows == C->rows && A->cols == C->cols);
  assert(B->rows == C->rows && B->cols == C->cols);
  assert(A->batch == C->batch || A->batch == 1u);
  assert(B->batch == C->batch || B->batch == 1u);
  if (C->batch == 0 || C->rows == 0 || C->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)C->batch * C->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < C->batch; ++b) {
      Mat2 cs = sliceMat3(C, b);
      Mat2 as = sliceMat3(A, A->batch == 1 ? 0 : b);
      Mat2 bs = sliceMat3(B, B->batch == 1 ? 0 : b);
      mulElemMat2(&cs, &as, &bs);
    }
    return;
  }
  const uint32_t batch = C->batch;
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const int packed = mat3IsPacked(C, batch, M, N) &&
                     mat3IsPacked(A, batch, M, N) &&
                     mat3IsPacked(B, batch, M, N);
  const uint64_t total_work = total_rows * (uint64_t)N;
  const uint64_t slice_elems = (uint64_t)M * (uint64_t)N;
  const int use_nt = (packed || slice_elems >= MAT2_EW_SLICE_NT_MIN_ELEMS)
                         ? mat2EwShouldUseNt(total_work, MAT2_EW_NT_MIN_WORK)
                         : 0;
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  Add3Context ctx = {C, A, B, M, N, packed, use_nt};
  mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_work,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, mulElem3FlatRows,
                          &ctx);
}

// ================================ A *= B ====================================

static void mulElem3InPlaceFlatRows(void *context, uint32_t r0, uint32_t r1) {
  const Add3InPlaceContext *ctx = (const Add3InPlaceContext *)context;
  const Mat3 *A = ctx->A;
  const Mat3 *B = ctx->B;
  const uint32_t M = ctx->M;
  const uint32_t N = ctx->N;

  if (ctx->packed) {
    mat2EwMulInPlaceContiguous(A->data, B->data, N, r0, r1, N, N);
    return;
  }

  const int contig = (A->col_stride == 1 && B->col_stride == 1);

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t i1 = i0 + (r1 - r);
    if (i1 > M)
      i1 = M;

    float *a_base = A->data + (size_t)b * A->batch_stride;
    const float *b_base =
        B->data + (B->batch == 1 ? 0 : (size_t)b * B->batch_stride);

    if (contig) {
      mat2EwMulInPlaceContiguous(a_base, b_base, N, i0, i1, A->row_stride,
                                 B->row_stride);
    } else {
      mat2EwMulInPlaceStrided(a_base, b_base, N, i0, i1, A->row_stride,
                              A->col_stride, B->row_stride, B->col_stride);
    }
    r += (i1 - i0);
  }
}

void mulElemMat3InPlace(Mat3 *A, const Mat3 *B) {
  assert(A != NULL && B != NULL);
  assert(A->rows == B->rows && A->cols == B->cols);
  assert(B->batch == A->batch || B->batch == 1u);
  if (A->batch == 0 || A->rows == 0 || A->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)A->batch * A->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < A->batch; ++b) {
      Mat2 as = sliceMat3(A, b);
      Mat2 bs = sliceMat3(B, B->batch == 1 ? 0 : b);
      mulElemMat2InPlace(&as, &bs);
    }
    return;
  }
  const uint32_t batch = A->batch;
  const uint32_t M = A->rows;
  const uint32_t N = A->cols;
  const int packed =
      mat3IsPacked(A, batch, M, N) && mat3IsPacked(B, batch, M, N);
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  Add3InPlaceContext ctx = {A, B, M, N, packed};
  mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_rows * N,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                          mulElem3InPlaceFlatRows, &ctx);
}

// ============================= Y += alpha * X ===============================

typedef struct {
  Mat3 *Y;
  const Mat3 *X;
  float alpha;
  uint32_t M;
  uint32_t N;
  int packed;
} Axpy3Context;

static void axpy3FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const Axpy3Context *ctx = (const Axpy3Context *)context;
  const Mat3 *Y = ctx->Y;
  const Mat3 *X = ctx->X;
  const uint32_t M = ctx->M;
  const uint32_t N = ctx->N;

  if (ctx->packed) {
    mat2EwAxpyContiguous(Y->data, X->data, ctx->alpha, N, r0, r1, N, N);
    return;
  }

  const int contig = (Y->col_stride == 1 && X->col_stride == 1);

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t i1 = i0 + (r1 - r);
    if (i1 > M)
      i1 = M;

    float *y_base = Y->data + (size_t)b * Y->batch_stride;
    const float *x_base =
        X->data + (X->batch == 1 ? 0 : (size_t)b * X->batch_stride);

    if (contig) {
      mat2EwAxpyContiguous(y_base, x_base, ctx->alpha, N, i0, i1, Y->row_stride,
                           X->row_stride);
    } else {
      mat2EwAxpyStrided(y_base, x_base, ctx->alpha, N, i0, i1, Y->row_stride,
                        Y->col_stride, X->row_stride, X->col_stride);
    }
    r += (i1 - i0);
  }
}

void axpyMat3(Mat3 *Y, float alpha, const Mat3 *X) {
  assert(Y != NULL && X != NULL);
  assert(Y->rows == X->rows && Y->cols == X->cols);
  assert(X->batch == Y->batch || X->batch == 1u);
  if (Y->batch == 0 || Y->rows == 0 || Y->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)Y->batch * Y->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < Y->batch; ++b) {
      Mat2 ys = sliceMat3(Y, b);
      Mat2 xs = sliceMat3(X, X->batch == 1 ? 0 : b);
      axpyMat2(&ys, alpha, &xs);
    }
    return;
  }
  const uint32_t batch = Y->batch;
  const uint32_t M = Y->rows;
  const uint32_t N = Y->cols;
  const int packed =
      mat3IsPacked(Y, batch, M, N) && mat3IsPacked(X, batch, M, N);
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  Axpy3Context ctx = {Y, X, alpha, M, N, packed};
  mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_rows * N,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, axpy3FlatRows,
                          &ctx);
}

// =========================== dst = fn(src, ctx) =============================

static inline void mapMat3BatchRows(const Mat3 *dst, const Mat3 *src,
                                    MatMapFn fn, void *user_ctx, uint32_t b,
                                    uint32_t i0, uint32_t i1) {
  float *d_base = dst->data + (size_t)b * dst->batch_stride;
  const float *s_base =
      src->data + (src->batch == 1 ? 0 : (size_t)b * src->batch_stride);
  const uint32_t cols = dst->cols;
  if (dst->col_stride == 1 && src->col_stride == 1) {
    for (uint32_t i = i0; i < i1; ++i) {
      float *dr = d_base + (size_t)i * dst->row_stride;
      const float *sr = s_base + (size_t)i * src->row_stride;
      for (uint32_t j = 0; j < cols; ++j)
        dr[j] = fn(sr[j], user_ctx);
    }
  } else {
    const uint32_t dst_cs = dst->col_stride;
    const uint32_t src_cs = src->col_stride;
    for (uint32_t i = i0; i < i1; ++i) {
      float *dr = d_base + (size_t)i * dst->row_stride;
      const float *sr = s_base + (size_t)i * src->row_stride;
      for (uint32_t j = 0; j < cols; ++j)
        dr[(size_t)j * dst_cs] = fn(sr[(size_t)j * src_cs], user_ctx);
    }
  }
}

void mapMat3(Mat3 *dst, const Mat3 *src, MatMapFn fn, void *ctx) {
  assert(dst != NULL && src != NULL && fn != NULL);
  assert(src->rows == dst->rows && src->cols == dst->cols);
  assert(src->batch == dst->batch || src->batch == 1u);
  if (dst->batch == 0 || dst->rows == 0 || dst->cols == 0)
    return;
  for (uint32_t b = 0; b < dst->batch; ++b)
    mapMat3BatchRows(dst, src, fn, ctx, b, 0, dst->rows);
}

typedef struct {
  Mat3 *dst;
  const Mat3 *src;
  MatMapFn fn;
  void *ctx;
  uint32_t M;
} MapMat3Context;

static void mapMat3FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const MapMat3Context *c = (const MapMat3Context *)context;
  const Mat3 *dst = c->dst;
  const Mat3 *src = c->src;
  const uint32_t M = c->M;

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t rem = r1 - r;
    uint32_t step = rem < (M - i0) ? rem : (M - i0);
    uint32_t i1 = i0 + step;
    mapMat3BatchRows(dst, src, c->fn, c->ctx, b, i0, i1);
    r += step;
  }
}

void mapMat3Parallel(Mat3 *dst, const Mat3 *src, MatMapFn fn, void *ctx) {
  assert(dst != NULL && src != NULL && fn != NULL);
  assert(src->rows == dst->rows && src->cols == dst->cols);
  assert(src->batch == dst->batch || src->batch == 1u);
  if (dst->batch == 0 || dst->rows == 0 || dst->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)dst->batch * dst->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < dst->batch; ++b) {
      Mat2 ds = sliceMat3(dst, b);
      Mat2 ss = sliceMat3(src, src->batch == 1 ? 0 : b);
      mapMat2Parallel(&ds, &ss, fn, ctx);
    }
    return;
  }
  uint32_t min_chunk = dst->cols >= 128u ? 1u : 16u;
  MapMat3Context mc = {dst, src, fn, ctx, dst->rows};
  mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk,
                          total_rows * dst->cols, MAT2_MAP_THREAD_MIN_WORK,
                          mapMat3FlatRows, &mc);
}
