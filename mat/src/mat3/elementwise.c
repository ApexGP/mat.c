#include "elementwise.h"
#include "kernels/ew_kernel.h"
#include "runtime/parallel.h"
#include <assert.h>
#include <stddef.h>

static inline int mat3IsPacked(const Mat3 *x, uint32_t B, uint32_t M,
                               uint32_t N) {
  return x->batch == B && x->rows == M && x->cols == N && x->col_stride == 1u &&
         (M == 1u || x->row_stride == N) &&
         (B == 1u || x->batch_stride == (uint64_t)M * (uint64_t)N);
}

static inline int mat3IsScalar(const Mat3 *x) {
  return x->batch == 1u && x->rows == 1u && x->cols == 1u;
}

static inline uint32_t mat3EffRowStride(const Mat3 *x, uint32_t M) {
  return (x->rows == 1u && M > 1u) ? 0u : x->row_stride;
}

static inline uint32_t mat3EffColStride(const Mat3 *x, uint32_t M, uint32_t N) {
  return (x->cols == 1u && (N > 1u || (x->rows == 1u && M > 1u)))
             ? 0u
             : x->col_stride;
}

typedef enum {
  MAT3_BIN_FLAT_NONE = 0,
  MAT3_BIN_FLAT_ALL = 1,
  MAT3_BIN_FLAT_A_SCALAR_B = 2,
  MAT3_BIN_FLAT_SCALAR_A_B = 3,
  MAT3_BIN_FLAT_SCALAR_AB = 4
} Mat3BinFlatMode;

static inline Mat3BinFlatMode mat3BinFlatMode(const Mat3 *C, const Mat3 *A,
                                              const Mat3 *B, uint32_t batch,
                                              uint32_t M, uint32_t N) {
  if (!mat3IsPacked(C, batch, M, N))
    return MAT3_BIN_FLAT_NONE;
  const int a_packed = mat3IsPacked(A, batch, M, N);
  const int b_packed = mat3IsPacked(B, batch, M, N);
  if (a_packed && b_packed)
    return MAT3_BIN_FLAT_ALL;
  if (a_packed && mat3IsScalar(B))
    return MAT3_BIN_FLAT_A_SCALAR_B;
  if (b_packed && mat3IsScalar(A))
    return MAT3_BIN_FLAT_SCALAR_A_B;
  if (mat3IsScalar(A) && mat3IsScalar(B))
    return MAT3_BIN_FLAT_SCALAR_AB;
  return MAT3_BIN_FLAT_NONE;
}

typedef enum {
  MAT3_IP_FLAT_NONE = 0,
  MAT3_IP_FLAT_ALL = 1,
  MAT3_IP_FLAT_SCALAR_RHS = 2
} Mat3IpFlatMode;

static inline Mat3IpFlatMode mat3IpFlatMode(const Mat3 *dst, const Mat3 *rhs,
                                            uint32_t batch, uint32_t M,
                                            uint32_t N) {
  if (!mat3IsPacked(dst, batch, M, N))
    return MAT3_IP_FLAT_NONE;
  if (mat3IsPacked(rhs, batch, M, N))
    return MAT3_IP_FLAT_ALL;
  if (mat3IsScalar(rhs))
    return MAT3_IP_FLAT_SCALAR_RHS;
  return MAT3_IP_FLAT_NONE;
}

// =============================== C = A + B ==================================

typedef struct {
  Mat3 *C;
  const Mat3 *A;
  const Mat3 *B;
  uint32_t M;
  uint32_t N;
  uint32_t a_rs, a_cs;
  uint32_t b_rs, b_cs;
  Mat3BinFlatMode flat_mode;
  int use_nt;
} Binary3Context;

static void add3FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const Binary3Context *ctx = (const Binary3Context *)context;
  const Mat3 *C = ctx->C;
  const Mat3 *A = ctx->A;
  const Mat3 *B = ctx->B;
  const uint32_t M = ctx->M;
  const uint32_t N = ctx->N;

  switch (ctx->flat_mode) {
  case MAT3_BIN_FLAT_ALL:
    mat2EwAddContiguous(C->data, A->data, B->data, N, r0, r1, N, N, N,
                        ctx->use_nt);
    return;
  case MAT3_BIN_FLAT_A_SCALAR_B:
    mat2EwAddColContiguous(C->data, A->data, B->data, N, r0, r1, N, N, 0u,
                           ctx->use_nt);
    return;
  case MAT3_BIN_FLAT_SCALAR_A_B:
    mat2EwAddColContiguous(C->data, B->data, A->data, N, r0, r1, N, N, 0u,
                           ctx->use_nt);
    return;
  case MAT3_BIN_FLAT_SCALAR_AB:
    mat2EwBinaryColColContiguous(C->data, A->data, B->data, N, r0, r1, N, 0u,
                                 0u, 0, ctx->use_nt);
    return;
  case MAT3_BIN_FLAT_NONE:
    break;
  }

  const uint32_t c_rs = C->row_stride;
  const uint32_t c_cs = C->col_stride;
  const uint32_t a_rs = ctx->a_rs;
  const uint32_t a_cs = ctx->a_cs;
  const uint32_t b_rs = ctx->b_rs;
  const uint32_t b_cs = ctx->b_cs;

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t i1 = i0 + (r1 - r);
    if (i1 > M)
      i1 = M;

    float *c_base = C->data + (size_t)b * C->batch_stride;
    const float *a_base =
        A->data + (A->batch == 1u ? 0u : (size_t)b * A->batch_stride);
    const float *b_base =
        B->data + (B->batch == 1u ? 0u : (size_t)b * B->batch_stride);

    if (c_cs == 1u) {
      if (a_cs == 1u && b_cs == 1u) {
        mat2EwAddContiguous(c_base, a_base, b_base, N, i0, i1, c_rs, a_rs, b_rs,
                            ctx->use_nt);
      } else if (a_cs == 1u && b_cs == 0u) {
        mat2EwAddColContiguous(c_base, a_base, b_base, N, i0, i1, c_rs, a_rs,
                               b_rs, ctx->use_nt);
      } else if (a_cs == 0u && b_cs == 1u) {
        mat2EwAddColContiguous(c_base, b_base, a_base, N, i0, i1, c_rs, b_rs,
                               a_rs, ctx->use_nt);
      } else if (a_cs == 0u && b_cs == 0u) {
        mat2EwBinaryColColContiguous(c_base, a_base, b_base, N, i0, i1, c_rs,
                                     a_rs, b_rs, 0, ctx->use_nt);
      } else {
        mat2EwAddStrided(c_base, a_base, b_base, N, i0, i1, c_rs, c_cs, a_rs,
                         a_cs, b_rs, b_cs);
      }
    } else {
      mat2EwAddStrided(c_base, a_base, b_base, N, i0, i1, c_rs, c_cs, a_rs,
                       a_cs, b_rs, b_cs);
    }
    r += (i1 - i0);
  }
}

void addMat3(Mat3 *C, const Mat3 *A, const Mat3 *B) {
  assert(C != NULL && A != NULL && B != NULL);
  assert(A->batch == C->batch || A->batch == 1u);
  assert(A->rows == C->rows || A->rows == 1u);
  assert(A->cols == C->cols || A->cols == 1u);
  assert(B->batch == C->batch || B->batch == 1u);
  assert(B->rows == C->rows || B->rows == 1u);
  assert(B->cols == C->cols || B->cols == 1u);
  if (C->batch == 0 || C->rows == 0 || C->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)C->batch * C->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < C->batch; ++b) {
      Mat2 cs = sliceMat3(C, b);
      Mat2 as = sliceMat3(A, A->batch == 1u ? 0u : b);
      Mat2 bs = sliceMat3(B, B->batch == 1u ? 0u : b);
      addMat2(&cs, &as, &bs);
    }
    return;
  }
  const uint32_t batch = C->batch;
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const Mat3BinFlatMode flat_mode = mat3BinFlatMode(C, A, B, batch, M, N);
  const uint64_t total_work = total_rows * (uint64_t)N;
  const uint64_t slice_elems = (uint64_t)M * (uint64_t)N;
  const int use_nt = (flat_mode != MAT3_BIN_FLAT_NONE ||
                      slice_elems >= MAT2_EW_SLICE_NT_MIN_ELEMS)
                         ? mat2EwShouldUseNt(total_work, MAT2_EW_NT_MIN_WORK)
                         : 0;
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  Binary3Context ctx = {C,
                        A,
                        B,
                        M,
                        N,
                        mat3EffRowStride(A, M),
                        mat3EffColStride(A, M, N),
                        mat3EffRowStride(B, M),
                        mat3EffColStride(B, M, N),
                        flat_mode,
                        use_nt};
  mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_work,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, add3FlatRows, &ctx);
}

// ================================ A += B ====================================

typedef struct {
  Mat3 *A;
  const Mat3 *B;
  uint32_t M;
  uint32_t N;
  uint32_t b_rs, b_cs;
  Mat3IpFlatMode flat_mode;
} InPlace3Context;

static void add3InPlaceFlatRows(void *context, uint32_t r0, uint32_t r1) {
  const InPlace3Context *ctx = (const InPlace3Context *)context;
  const Mat3 *A = ctx->A;
  const Mat3 *B = ctx->B;
  const uint32_t M = ctx->M;
  const uint32_t N = ctx->N;

  if (ctx->flat_mode == MAT3_IP_FLAT_ALL) {
    mat2EwAddInPlaceContiguous(A->data, B->data, N, r0, r1, N, N);
    return;
  }
  if (ctx->flat_mode == MAT3_IP_FLAT_SCALAR_RHS) {
    mat2EwAddInPlaceColContiguous(A->data, B->data, N, r0, r1, N, 0u);
    return;
  }

  const uint32_t a_rs = A->row_stride;
  const uint32_t a_cs = A->col_stride;
  const uint32_t b_rs = ctx->b_rs;
  const uint32_t b_cs = ctx->b_cs;

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t i1 = i0 + (r1 - r);
    if (i1 > M)
      i1 = M;

    float *a_base = A->data + (size_t)b * A->batch_stride;
    const float *b_base =
        B->data + (B->batch == 1u ? 0u : (size_t)b * B->batch_stride);

    if (a_cs == 1u && b_cs == 1u) {
      mat2EwAddInPlaceContiguous(a_base, b_base, N, i0, i1, a_rs, b_rs);
    } else if (a_cs == 1u && b_cs == 0u) {
      mat2EwAddInPlaceColContiguous(a_base, b_base, N, i0, i1, a_rs, b_rs);
    } else {
      mat2EwAddInPlaceStrided(a_base, b_base, N, i0, i1, a_rs, a_cs, b_rs,
                              b_cs);
    }
    r += (i1 - i0);
  }
}

void addMat3InPlace(Mat3 *A, const Mat3 *B) {
  assert(A != NULL && B != NULL);
  assert(B->batch == A->batch || B->batch == 1u);
  assert(B->rows == A->rows || B->rows == 1u);
  assert(B->cols == A->cols || B->cols == 1u);
  if (A->batch == 0 || A->rows == 0 || A->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)A->batch * A->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < A->batch; ++b) {
      Mat2 as = sliceMat3(A, b);
      Mat2 bs = sliceMat3(B, B->batch == 1u ? 0u : b);
      addMat2InPlace(&as, &bs);
    }
    return;
  }
  const uint32_t batch = A->batch;
  const uint32_t M = A->rows;
  const uint32_t N = A->cols;
  const Mat3IpFlatMode flat_mode = mat3IpFlatMode(A, B, batch, M, N);
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  InPlace3Context ctx = {
      A, B, M, N, mat3EffRowStride(B, M), mat3EffColStride(B, M, N), flat_mode};
  mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_rows * N,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, add3InPlaceFlatRows,
                          &ctx);
}

// =============================== C = A - B ==================================

static void sub3FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const Binary3Context *ctx = (const Binary3Context *)context;
  const Mat3 *C = ctx->C;
  const Mat3 *A = ctx->A;
  const Mat3 *B = ctx->B;
  const uint32_t M = ctx->M;
  const uint32_t N = ctx->N;

  switch (ctx->flat_mode) {
  case MAT3_BIN_FLAT_ALL:
    mat2EwSubContiguous(C->data, A->data, B->data, N, r0, r1, N, N, N,
                        ctx->use_nt);
    return;
  case MAT3_BIN_FLAT_A_SCALAR_B:
    mat2EwSubColContiguous(C->data, A->data, B->data, N, r0, r1, N, N, 0u, 0,
                           ctx->use_nt);
    return;
  case MAT3_BIN_FLAT_SCALAR_A_B:
    mat2EwSubColContiguous(C->data, B->data, A->data, N, r0, r1, N, N, 0u, 1,
                           ctx->use_nt);
    return;
  case MAT3_BIN_FLAT_SCALAR_AB:
    mat2EwBinaryColColContiguous(C->data, A->data, B->data, N, r0, r1, N, 0u,
                                 0u, 1, ctx->use_nt);
    return;
  case MAT3_BIN_FLAT_NONE:
    break;
  }

  const uint32_t c_rs = C->row_stride;
  const uint32_t c_cs = C->col_stride;
  const uint32_t a_rs = ctx->a_rs;
  const uint32_t a_cs = ctx->a_cs;
  const uint32_t b_rs = ctx->b_rs;
  const uint32_t b_cs = ctx->b_cs;

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t i1 = i0 + (r1 - r);
    if (i1 > M)
      i1 = M;

    float *c_base = C->data + (size_t)b * C->batch_stride;
    const float *a_base =
        A->data + (A->batch == 1u ? 0u : (size_t)b * A->batch_stride);
    const float *b_base =
        B->data + (B->batch == 1u ? 0u : (size_t)b * B->batch_stride);

    if (c_cs == 1u) {
      if (a_cs == 1u && b_cs == 1u) {
        mat2EwSubContiguous(c_base, a_base, b_base, N, i0, i1, c_rs, a_rs, b_rs,
                            ctx->use_nt);
      } else if (a_cs == 1u && b_cs == 0u) {
        mat2EwSubColContiguous(c_base, a_base, b_base, N, i0, i1, c_rs, a_rs,
                               b_rs, 0, ctx->use_nt);
      } else if (a_cs == 0u && b_cs == 1u) {
        mat2EwSubColContiguous(c_base, b_base, a_base, N, i0, i1, c_rs, b_rs,
                               a_rs, 1, ctx->use_nt);
      } else if (a_cs == 0u && b_cs == 0u) {
        mat2EwBinaryColColContiguous(c_base, a_base, b_base, N, i0, i1, c_rs,
                                     a_rs, b_rs, 1, ctx->use_nt);
      } else {
        mat2EwSubStrided(c_base, a_base, b_base, N, i0, i1, c_rs, c_cs, a_rs,
                         a_cs, b_rs, b_cs);
      }
    } else {
      mat2EwSubStrided(c_base, a_base, b_base, N, i0, i1, c_rs, c_cs, a_rs,
                       a_cs, b_rs, b_cs);
    }
    r += (i1 - i0);
  }
}

void subtractMat3(Mat3 *C, const Mat3 *A, const Mat3 *B) {
  assert(C != NULL && A != NULL && B != NULL);
  assert(A->batch == C->batch || A->batch == 1u);
  assert(A->rows == C->rows || A->rows == 1u);
  assert(A->cols == C->cols || A->cols == 1u);
  assert(B->batch == C->batch || B->batch == 1u);
  assert(B->rows == C->rows || B->rows == 1u);
  assert(B->cols == C->cols || B->cols == 1u);
  if (C->batch == 0 || C->rows == 0 || C->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)C->batch * C->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < C->batch; ++b) {
      Mat2 cs = sliceMat3(C, b);
      Mat2 as = sliceMat3(A, A->batch == 1u ? 0u : b);
      Mat2 bs = sliceMat3(B, B->batch == 1u ? 0u : b);
      subtractMat2(&cs, &as, &bs);
    }
    return;
  }
  const uint32_t batch = C->batch;
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const Mat3BinFlatMode flat_mode = mat3BinFlatMode(C, A, B, batch, M, N);
  const uint64_t total_work = total_rows * (uint64_t)N;
  const uint64_t slice_elems = (uint64_t)M * (uint64_t)N;
  const int use_nt = (flat_mode != MAT3_BIN_FLAT_NONE ||
                      slice_elems >= MAT2_EW_SLICE_NT_MIN_ELEMS)
                         ? mat2EwShouldUseNt(total_work, MAT2_EW_NT_MIN_WORK)
                         : 0;
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  Binary3Context ctx = {C,
                        A,
                        B,
                        M,
                        N,
                        mat3EffRowStride(A, M),
                        mat3EffColStride(A, M, N),
                        mat3EffRowStride(B, M),
                        mat3EffColStride(B, M, N),
                        flat_mode,
                        use_nt};
  mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_work,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, sub3FlatRows, &ctx);
}

// ================================ A -= B ====================================

static void sub3InPlaceFlatRows(void *context, uint32_t r0, uint32_t r1) {
  const InPlace3Context *ctx = (const InPlace3Context *)context;
  const Mat3 *A = ctx->A;
  const Mat3 *B = ctx->B;
  const uint32_t M = ctx->M;
  const uint32_t N = ctx->N;

  if (ctx->flat_mode == MAT3_IP_FLAT_ALL) {
    mat2EwSubInPlaceContiguous(A->data, B->data, N, r0, r1, N, N);
    return;
  }
  if (ctx->flat_mode == MAT3_IP_FLAT_SCALAR_RHS) {
    mat2EwSubInPlaceColContiguous(A->data, B->data, N, r0, r1, N, 0u);
    return;
  }

  const uint32_t a_rs = A->row_stride;
  const uint32_t a_cs = A->col_stride;
  const uint32_t b_rs = ctx->b_rs;
  const uint32_t b_cs = ctx->b_cs;

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t i1 = i0 + (r1 - r);
    if (i1 > M)
      i1 = M;

    float *a_base = A->data + (size_t)b * A->batch_stride;
    const float *b_base =
        B->data + (B->batch == 1u ? 0u : (size_t)b * B->batch_stride);

    if (a_cs == 1u && b_cs == 1u) {
      mat2EwSubInPlaceContiguous(a_base, b_base, N, i0, i1, a_rs, b_rs);
    } else if (a_cs == 1u && b_cs == 0u) {
      mat2EwSubInPlaceColContiguous(a_base, b_base, N, i0, i1, a_rs, b_rs);
    } else {
      mat2EwSubInPlaceStrided(a_base, b_base, N, i0, i1, a_rs, a_cs, b_rs,
                              b_cs);
    }
    r += (i1 - i0);
  }
}

void subtractMat3InPlace(Mat3 *A, const Mat3 *B) {
  assert(A != NULL && B != NULL);
  assert(B->batch == A->batch || B->batch == 1u);
  assert(B->rows == A->rows || B->rows == 1u);
  assert(B->cols == A->cols || B->cols == 1u);
  if (A->batch == 0 || A->rows == 0 || A->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)A->batch * A->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < A->batch; ++b) {
      Mat2 as = sliceMat3(A, b);
      Mat2 bs = sliceMat3(B, B->batch == 1u ? 0u : b);
      subtractMat2InPlace(&as, &bs);
    }
    return;
  }
  const uint32_t batch = A->batch;
  const uint32_t M = A->rows;
  const uint32_t N = A->cols;
  const Mat3IpFlatMode flat_mode = mat3IpFlatMode(A, B, batch, M, N);
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  InPlace3Context ctx = {
      A, B, M, N, mat3EffRowStride(B, M), mat3EffColStride(B, M, N), flat_mode};
  mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_rows * N,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, sub3InPlaceFlatRows,
                          &ctx);
}

// =============================== C = A * B ==================================

static void mulElem3FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const Binary3Context *ctx = (const Binary3Context *)context;
  const Mat3 *C = ctx->C;
  const Mat3 *A = ctx->A;
  const Mat3 *B = ctx->B;
  const uint32_t M = ctx->M;
  const uint32_t N = ctx->N;

  switch (ctx->flat_mode) {
  case MAT3_BIN_FLAT_ALL:
    mat2EwMulContiguous(C->data, A->data, B->data, N, r0, r1, N, N, N,
                        ctx->use_nt);
    return;
  case MAT3_BIN_FLAT_A_SCALAR_B:
    mat2EwMulColContiguous(C->data, A->data, B->data, N, r0, r1, N, N, 0u,
                           ctx->use_nt);
    return;
  case MAT3_BIN_FLAT_SCALAR_A_B:
    mat2EwMulColContiguous(C->data, B->data, A->data, N, r0, r1, N, N, 0u,
                           ctx->use_nt);
    return;
  case MAT3_BIN_FLAT_SCALAR_AB:
    mat2EwBinaryColColContiguous(C->data, A->data, B->data, N, r0, r1, N, 0u,
                                 0u, 2, ctx->use_nt);
    return;
  case MAT3_BIN_FLAT_NONE:
    break;
  }

  const uint32_t c_rs = C->row_stride;
  const uint32_t c_cs = C->col_stride;
  const uint32_t a_rs = ctx->a_rs;
  const uint32_t a_cs = ctx->a_cs;
  const uint32_t b_rs = ctx->b_rs;
  const uint32_t b_cs = ctx->b_cs;

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t i1 = i0 + (r1 - r);
    if (i1 > M)
      i1 = M;

    float *c_base = C->data + (size_t)b * C->batch_stride;
    const float *a_base =
        A->data + (A->batch == 1u ? 0u : (size_t)b * A->batch_stride);
    const float *b_base =
        B->data + (B->batch == 1u ? 0u : (size_t)b * B->batch_stride);

    if (c_cs == 1u) {
      if (a_cs == 1u && b_cs == 1u) {
        mat2EwMulContiguous(c_base, a_base, b_base, N, i0, i1, c_rs, a_rs, b_rs,
                            ctx->use_nt);
      } else if (a_cs == 1u && b_cs == 0u) {
        mat2EwMulColContiguous(c_base, a_base, b_base, N, i0, i1, c_rs, a_rs,
                               b_rs, ctx->use_nt);
      } else if (a_cs == 0u && b_cs == 1u) {
        mat2EwMulColContiguous(c_base, b_base, a_base, N, i0, i1, c_rs, b_rs,
                               a_rs, ctx->use_nt);
      } else if (a_cs == 0u && b_cs == 0u) {
        mat2EwBinaryColColContiguous(c_base, a_base, b_base, N, i0, i1, c_rs,
                                     a_rs, b_rs, 2, ctx->use_nt);
      } else {
        mat2EwMulStrided(c_base, a_base, b_base, N, i0, i1, c_rs, c_cs, a_rs,
                         a_cs, b_rs, b_cs);
      }
    } else {
      mat2EwMulStrided(c_base, a_base, b_base, N, i0, i1, c_rs, c_cs, a_rs,
                       a_cs, b_rs, b_cs);
    }
    r += (i1 - i0);
  }
}

void mulElemMat3(Mat3 *C, const Mat3 *A, const Mat3 *B) {
  assert(C != NULL && A != NULL && B != NULL);
  assert(A->batch == C->batch || A->batch == 1u);
  assert(A->rows == C->rows || A->rows == 1u);
  assert(A->cols == C->cols || A->cols == 1u);
  assert(B->batch == C->batch || B->batch == 1u);
  assert(B->rows == C->rows || B->rows == 1u);
  assert(B->cols == C->cols || B->cols == 1u);
  if (C->batch == 0 || C->rows == 0 || C->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)C->batch * C->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < C->batch; ++b) {
      Mat2 cs = sliceMat3(C, b);
      Mat2 as = sliceMat3(A, A->batch == 1u ? 0u : b);
      Mat2 bs = sliceMat3(B, B->batch == 1u ? 0u : b);
      mulElemMat2(&cs, &as, &bs);
    }
    return;
  }
  const uint32_t batch = C->batch;
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const Mat3BinFlatMode flat_mode = mat3BinFlatMode(C, A, B, batch, M, N);
  const uint64_t total_work = total_rows * (uint64_t)N;
  const uint64_t slice_elems = (uint64_t)M * (uint64_t)N;
  const int use_nt = (flat_mode != MAT3_BIN_FLAT_NONE ||
                      slice_elems >= MAT2_EW_SLICE_NT_MIN_ELEMS)
                         ? mat2EwShouldUseNt(total_work, MAT2_EW_NT_MIN_WORK)
                         : 0;
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  Binary3Context ctx = {C,
                        A,
                        B,
                        M,
                        N,
                        mat3EffRowStride(A, M),
                        mat3EffColStride(A, M, N),
                        mat3EffRowStride(B, M),
                        mat3EffColStride(B, M, N),
                        flat_mode,
                        use_nt};
  mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_work,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, mulElem3FlatRows,
                          &ctx);
}

// ================================ A *= B ====================================

static void mulElem3InPlaceFlatRows(void *context, uint32_t r0, uint32_t r1) {
  const InPlace3Context *ctx = (const InPlace3Context *)context;
  const Mat3 *A = ctx->A;
  const Mat3 *B = ctx->B;
  const uint32_t M = ctx->M;
  const uint32_t N = ctx->N;

  if (ctx->flat_mode == MAT3_IP_FLAT_ALL) {
    mat2EwMulInPlaceContiguous(A->data, B->data, N, r0, r1, N, N);
    return;
  }
  if (ctx->flat_mode == MAT3_IP_FLAT_SCALAR_RHS) {
    mat2EwMulInPlaceColContiguous(A->data, B->data, N, r0, r1, N, 0u);
    return;
  }

  const uint32_t a_rs = A->row_stride;
  const uint32_t a_cs = A->col_stride;
  const uint32_t b_rs = ctx->b_rs;
  const uint32_t b_cs = ctx->b_cs;

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t i1 = i0 + (r1 - r);
    if (i1 > M)
      i1 = M;

    float *a_base = A->data + (size_t)b * A->batch_stride;
    const float *b_base =
        B->data + (B->batch == 1u ? 0u : (size_t)b * B->batch_stride);

    if (a_cs == 1u && b_cs == 1u) {
      mat2EwMulInPlaceContiguous(a_base, b_base, N, i0, i1, a_rs, b_rs);
    } else if (a_cs == 1u && b_cs == 0u) {
      mat2EwMulInPlaceColContiguous(a_base, b_base, N, i0, i1, a_rs, b_rs);
    } else {
      mat2EwMulInPlaceStrided(a_base, b_base, N, i0, i1, a_rs, a_cs, b_rs,
                              b_cs);
    }
    r += (i1 - i0);
  }
}

void mulElemMat3InPlace(Mat3 *A, const Mat3 *B) {
  assert(A != NULL && B != NULL);
  assert(B->batch == A->batch || B->batch == 1u);
  assert(B->rows == A->rows || B->rows == 1u);
  assert(B->cols == A->cols || B->cols == 1u);
  if (A->batch == 0 || A->rows == 0 || A->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)A->batch * A->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < A->batch; ++b) {
      Mat2 as = sliceMat3(A, b);
      Mat2 bs = sliceMat3(B, B->batch == 1u ? 0u : b);
      mulElemMat2InPlace(&as, &bs);
    }
    return;
  }
  const uint32_t batch = A->batch;
  const uint32_t M = A->rows;
  const uint32_t N = A->cols;
  const Mat3IpFlatMode flat_mode = mat3IpFlatMode(A, B, batch, M, N);
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  InPlace3Context ctx = {
      A, B, M, N, mat3EffRowStride(B, M), mat3EffColStride(B, M, N), flat_mode};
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
  uint32_t x_rs, x_cs;
  Mat3IpFlatMode flat_mode;
} Axpy3Context;

static void axpy3FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const Axpy3Context *ctx = (const Axpy3Context *)context;
  const Mat3 *Y = ctx->Y;
  const Mat3 *X = ctx->X;
  const uint32_t M = ctx->M;
  const uint32_t N = ctx->N;

  if (ctx->flat_mode == MAT3_IP_FLAT_ALL) {
    mat2EwAxpyContiguous(Y->data, X->data, ctx->alpha, N, r0, r1, N, N);
    return;
  }
  if (ctx->flat_mode == MAT3_IP_FLAT_SCALAR_RHS) {
    mat2EwAxpyColContiguous(Y->data, X->data, ctx->alpha, N, r0, r1, N, 0u);
    return;
  }

  const uint32_t y_rs = Y->row_stride;
  const uint32_t y_cs = Y->col_stride;
  const uint32_t x_rs = ctx->x_rs;
  const uint32_t x_cs = ctx->x_cs;

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t i1 = i0 + (r1 - r);
    if (i1 > M)
      i1 = M;

    float *y_base = Y->data + (size_t)b * Y->batch_stride;
    const float *x_base =
        X->data + (X->batch == 1u ? 0u : (size_t)b * X->batch_stride);

    if (y_cs == 1u && x_cs == 1u) {
      mat2EwAxpyContiguous(y_base, x_base, ctx->alpha, N, i0, i1, y_rs, x_rs);
    } else if (y_cs == 1u && x_cs == 0u) {
      mat2EwAxpyColContiguous(y_base, x_base, ctx->alpha, N, i0, i1, y_rs,
                              x_rs);
    } else {
      mat2EwAxpyStrided(y_base, x_base, ctx->alpha, N, i0, i1, y_rs, y_cs, x_rs,
                        x_cs);
    }
    r += (i1 - i0);
  }
}

void axpyMat3(Mat3 *Y, float alpha, const Mat3 *X) {
  assert(Y != NULL && X != NULL);
  assert(X->batch == Y->batch || X->batch == 1u);
  assert(X->rows == Y->rows || X->rows == 1u);
  assert(X->cols == Y->cols || X->cols == 1u);
  if (Y->batch == 0 || Y->rows == 0 || Y->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)Y->batch * Y->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < Y->batch; ++b) {
      Mat2 ys = sliceMat3(Y, b);
      Mat2 xs = sliceMat3(X, X->batch == 1u ? 0u : b);
      axpyMat2(&ys, alpha, &xs);
    }
    return;
  }
  const uint32_t batch = Y->batch;
  const uint32_t M = Y->rows;
  const uint32_t N = Y->cols;
  const Mat3IpFlatMode flat_mode = mat3IpFlatMode(Y, X, batch, M, N);
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  Axpy3Context ctx = {Y,
                      X,
                      alpha,
                      M,
                      N,
                      mat3EffRowStride(X, M),
                      mat3EffColStride(X, M, N),
                      flat_mode};
  mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_rows * N,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, axpy3FlatRows,
                          &ctx);
}

// =========================== dst = fn(src, ctx) =============================

static inline void mapMat3BatchRows(const Mat3 *dst, const Mat3 *src,
                                    MatMapFn fn, void *user_ctx, uint32_t s_rs,
                                    uint32_t s_cs, uint32_t b, uint32_t i0,
                                    uint32_t i1) {
  float *d_base = dst->data + (size_t)b * dst->batch_stride;
  const float *s_base =
      src->data + (src->batch == 1u ? 0u : (size_t)b * src->batch_stride);
  const uint32_t cols = dst->cols;
  const uint32_t d_rs = dst->row_stride;
  const uint32_t d_cs = dst->col_stride;
  if (d_cs == 1u && s_cs == 1u) {
    for (uint32_t i = i0; i < i1; ++i) {
      float *dr = d_base + (size_t)i * d_rs;
      const float *sr = s_base + (size_t)i * s_rs;
      for (uint32_t j = 0; j < cols; ++j)
        dr[j] = fn(sr[j], user_ctx);
    }
  } else if (d_cs == 1u && s_cs == 0u) {
    for (uint32_t i = i0; i < i1; ++i) {
      float *dr = d_base + (size_t)i * d_rs;
      const float x = s_base[(size_t)i * s_rs];
      for (uint32_t j = 0; j < cols; ++j)
        dr[j] = fn(x, user_ctx);
    }
  } else {
    for (uint32_t i = i0; i < i1; ++i) {
      float *dr = d_base + (size_t)i * d_rs;
      const float *sr = s_base + (size_t)i * s_rs;
      for (uint32_t j = 0; j < cols; ++j)
        dr[(size_t)j * d_cs] = fn(sr[(size_t)j * s_cs], user_ctx);
    }
  }
}

void mapMat3(Mat3 *dst, const Mat3 *src, MatMapFn fn, void *ctx) {
  assert(dst != NULL && src != NULL && fn != NULL);
  assert(src->batch == dst->batch || src->batch == 1u);
  assert(src->rows == dst->rows || src->rows == 1u);
  assert(src->cols == dst->cols || src->cols == 1u);
  if (dst->batch == 0 || dst->rows == 0 || dst->cols == 0)
    return;
  const uint32_t s_rs = mat3EffRowStride(src, dst->rows);
  const uint32_t s_cs = mat3EffColStride(src, dst->rows, dst->cols);
  for (uint32_t b = 0; b < dst->batch; ++b)
    mapMat3BatchRows(dst, src, fn, ctx, s_rs, s_cs, b, 0, dst->rows);
}

typedef struct {
  Mat3 *dst;
  const Mat3 *src;
  MatMapFn fn;
  void *ctx;
  uint32_t M;
  uint32_t s_rs, s_cs;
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
    mapMat3BatchRows(dst, src, c->fn, c->ctx, c->s_rs, c->s_cs, b, i0, i1);
    r += step;
  }
}

void mapMat3Parallel(Mat3 *dst, const Mat3 *src, MatMapFn fn, void *ctx) {
  assert(dst != NULL && src != NULL && fn != NULL);
  assert(src->batch == dst->batch || src->batch == 1u);
  assert(src->rows == dst->rows || src->rows == 1u);
  assert(src->cols == dst->cols || src->cols == 1u);
  if (dst->batch == 0 || dst->rows == 0 || dst->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)dst->batch * dst->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < dst->batch; ++b) {
      Mat2 ds = sliceMat3(dst, b);
      Mat2 ss = sliceMat3(src, src->batch == 1u ? 0u : b);
      mapMat2Parallel(&ds, &ss, fn, ctx);
    }
    return;
  }
  uint32_t min_chunk = dst->cols >= 128u ? 1u : 16u;
  MapMat3Context mc = {dst,
                       src,
                       fn,
                       ctx,
                       dst->rows,
                       mat3EffRowStride(src, dst->rows),
                       mat3EffColStride(src, dst->rows, dst->cols)};
  mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk,
                          total_rows * dst->cols, MAT2_MAP_THREAD_MIN_WORK,
                          mapMat3FlatRows, &mc);
}

// ======================= Block Map (Unary & Binary) =========================

typedef struct {
  float *dst;
  const float *src;
  MatBlockFn fn;
  void *ctx;
  uint64_t total_elems;
  int scalar_src;
} MapBlock31DContext;

static void mapBlock31DWorker(void *context, uint32_t u0, uint32_t u1) {
  const MapBlock31DContext *c = (const MapBlock31DContext *)context;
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
  Mat3 *dst;
  const Mat3 *src;
  MatBlockFn fn;
  void *ctx;
  uint32_t M;
  uint32_t N;
  uint32_t s_rs, s_cs;
} MapBlockMat3Context;

static void mapBlockMat3FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const MapBlockMat3Context *c = (const MapBlockMat3Context *)context;
  const Mat3 *dst = c->dst;
  const Mat3 *src = c->src;
  const uint32_t M = c->M;
  const uint32_t N = c->N;

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t rem = r1 - r;
    uint32_t step = rem < (M - i0) ? rem : (M - i0);
    uint32_t i1 = i0 + step;
    float *d_base = dst->data + (size_t)b * dst->batch_stride;
    const float *s_base =
        src->data + (src->batch == 1u ? 0u : (size_t)b * src->batch_stride);
    mat2EwMapBlockRows(d_base, s_base, c->fn, c->ctx, N, i0, i1,
                       dst->row_stride, dst->col_stride, c->s_rs, c->s_cs);
    r += step;
  }
}

void mapBlockMat3(Mat3 *dst, const Mat3 *src, MatBlockFn fn, void *ctx) {
  assert(dst != NULL && src != NULL && fn != NULL);
  assert(src->batch == dst->batch || src->batch == 1u);
  assert(src->rows == dst->rows || src->rows == 1u);
  assert(src->cols == dst->cols || src->cols == 1u);
  if (dst->batch == 0 || dst->rows == 0 || dst->cols == 0)
    return;
  const uint32_t B = dst->batch;
  const uint32_t M = dst->rows;
  const uint32_t N = dst->cols;
  if (mat3IsPacked(dst, B, M, N)) {
    const uint64_t total_elems = (uint64_t)B * (uint64_t)M * (uint64_t)N;
    if (mat3IsPacked(src, B, M, N)) {
      mat2EwCallBlockChunked(fn, dst->data, src->data, (size_t)total_elems,
                             ctx);
      return;
    }
    if (mat3IsScalar(src)) {
      mat2EwCallBlockScalar1D(fn, dst->data, src->data[0], (size_t)total_elems,
                              ctx);
      return;
    }
  }
  const uint32_t s_rs = mat3EffRowStride(src, M);
  const uint32_t s_cs = mat3EffColStride(src, M, N);
  for (uint32_t b = 0; b < B; ++b) {
    float *d_base = dst->data + (size_t)b * dst->batch_stride;
    const float *s_base =
        src->data + (src->batch == 1u ? 0u : (size_t)b * src->batch_stride);
    mat2EwMapBlockRows(d_base, s_base, fn, ctx, N, 0u, M, dst->row_stride,
                       dst->col_stride, s_rs, s_cs);
  }
}

void mapBlockMat3Parallel(Mat3 *dst, const Mat3 *src, MatBlockFn fn,
                          void *ctx) {
  assert(dst != NULL && src != NULL && fn != NULL);
  assert(src->batch == dst->batch || src->batch == 1u);
  assert(src->rows == dst->rows || src->rows == 1u);
  assert(src->cols == dst->cols || src->cols == 1u);
  if (dst->batch == 0 || dst->rows == 0 || dst->cols == 0)
    return;
  const uint32_t B = dst->batch;
  const uint32_t M = dst->rows;
  const uint32_t N = dst->cols;
  if (mat3IsPacked(dst, B, M, N)) {
    const int src_packed = mat3IsPacked(src, B, M, N);
    const int src_scalar = !src_packed && mat3IsScalar(src);
    if (src_packed || src_scalar) {
      const uint64_t total_elems = (uint64_t)B * (uint64_t)M * (uint64_t)N;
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
        MapBlock31DContext bc = {dst->data, src->data,   fn,
                                 ctx,       total_elems, src_scalar};
        mat2ParallelRowsChunked((uint32_t)num_units, 16u, total_elems,
                                MAT2_MAP_BLOCK_THREAD_MIN_WORK,
                                mapBlock31DWorker, &bc);
        return;
      }
    }
  }
  uint64_t total_rows = (uint64_t)B * (uint64_t)M;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < B; ++b) {
      Mat2 ds = sliceMat3(dst, b);
      Mat2 ss = sliceMat3(src, src->batch == 1u ? 0u : b);
      mapBlockMat2Parallel(&ds, &ss, fn, ctx);
    }
    return;
  }
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  MapBlockMat3Context mc = {dst,
                            src,
                            fn,
                            ctx,
                            M,
                            N,
                            mat3EffRowStride(src, M),
                            mat3EffColStride(src, M, N)};
  mat2ParallelRowsChunked(
      (uint32_t)total_rows, min_chunk, total_rows * (uint64_t)N,
      MAT2_MAP_BLOCK_THREAD_MIN_WORK, mapBlockMat3FlatRows, &mc);
}

typedef struct {
  float *dst;
  const float *a;
  const float *b;
  MatBlock2Fn fn;
  void *ctx;
  uint64_t total_elems;
  Mat3BinFlatMode flat_mode;
} MapBlock231DContext;

static void mapBlock231DWorker(void *context, uint32_t u0, uint32_t u1) {
  const MapBlock231DContext *c = (const MapBlock231DContext *)context;
  const uint64_t start = (uint64_t)u0 * (uint64_t)MAT2_MAP_BLOCK_PAR_ALIGN;
  uint64_t end = (uint64_t)u1 * (uint64_t)MAT2_MAP_BLOCK_PAR_ALIGN;
  if (end > c->total_elems)
    end = c->total_elems;
  if (start >= end)
    return;
  const size_t off = (size_t)start;
  const size_t len = (size_t)(end - start);
  switch (c->flat_mode) {
  case MAT3_BIN_FLAT_ALL:
    mat2EwCallBlock2Chunked(c->fn, c->dst + off, c->a + off, c->b + off, len,
                            c->ctx);
    break;
  case MAT3_BIN_FLAT_A_SCALAR_B:
    mat2EwCallBlock2Scalar1D(c->fn, c->dst + off, c->a + off, c->b[0], 0, len,
                             c->ctx);
    break;
  case MAT3_BIN_FLAT_SCALAR_A_B:
    mat2EwCallBlock2Scalar1D(c->fn, c->dst + off, c->b + off, c->a[0], 1, len,
                             c->ctx);
    break;
  case MAT3_BIN_FLAT_SCALAR_AB:
    mat2EwCallBlock2ScalarScalar1D(c->fn, c->dst + off, c->a[0], c->b[0], len,
                                   c->ctx);
    break;
  case MAT3_BIN_FLAT_NONE:
    break;
  }
}

typedef struct {
  Mat3 *dst;
  const Mat3 *a;
  const Mat3 *b;
  MatBlock2Fn fn;
  void *ctx;
  uint32_t M;
  uint32_t N;
  uint32_t a_rs, a_cs;
  uint32_t b_rs, b_cs;
} MapBlock2Mat3Context;

static void mapBlock2Mat3FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const MapBlock2Mat3Context *c = (const MapBlock2Mat3Context *)context;
  const Mat3 *dst = c->dst;
  const Mat3 *a = c->a;
  const Mat3 *b = c->b;
  const uint32_t M = c->M;
  const uint32_t N = c->N;

  uint32_t r = r0;
  while (r < r1) {
    uint32_t bi = r / M;
    uint32_t i0 = r % M;
    uint32_t rem = r1 - r;
    uint32_t step = rem < (M - i0) ? rem : (M - i0);
    uint32_t i1 = i0 + step;
    float *d_base = dst->data + (size_t)bi * dst->batch_stride;
    const float *a_base =
        a->data + (a->batch == 1u ? 0u : (size_t)bi * a->batch_stride);
    const float *b_base =
        b->data + (b->batch == 1u ? 0u : (size_t)bi * b->batch_stride);
    mat2EwMapBlock2Rows(d_base, a_base, b_base, c->fn, c->ctx, N, i0, i1,
                        dst->row_stride, dst->col_stride, c->a_rs, c->a_cs,
                        c->b_rs, c->b_cs);
    r += step;
  }
}

void mapBlock2Mat3(Mat3 *dst, const Mat3 *a, const Mat3 *b, MatBlock2Fn fn,
                   void *ctx) {
  assert(dst != NULL && a != NULL && b != NULL && fn != NULL);
  assert(a->batch == dst->batch || a->batch == 1u);
  assert(a->rows == dst->rows || a->rows == 1u);
  assert(a->cols == dst->cols || a->cols == 1u);
  assert(b->batch == dst->batch || b->batch == 1u);
  assert(b->rows == dst->rows || b->rows == 1u);
  assert(b->cols == dst->cols || b->cols == 1u);
  if (dst->batch == 0 || dst->rows == 0 || dst->cols == 0)
    return;
  const uint32_t B = dst->batch;
  const uint32_t M = dst->rows;
  const uint32_t N = dst->cols;
  const Mat3BinFlatMode flat_mode = mat3BinFlatMode(dst, a, b, B, M, N);
  if (flat_mode != MAT3_BIN_FLAT_NONE) {
    const uint64_t total_elems = (uint64_t)B * (uint64_t)M * (uint64_t)N;
    switch (flat_mode) {
    case MAT3_BIN_FLAT_ALL:
      mat2EwCallBlock2Chunked(fn, dst->data, a->data, b->data,
                              (size_t)total_elems, ctx);
      return;
    case MAT3_BIN_FLAT_A_SCALAR_B:
      mat2EwCallBlock2Scalar1D(fn, dst->data, a->data, b->data[0], 0,
                               (size_t)total_elems, ctx);
      return;
    case MAT3_BIN_FLAT_SCALAR_A_B:
      mat2EwCallBlock2Scalar1D(fn, dst->data, b->data, a->data[0], 1,
                               (size_t)total_elems, ctx);
      return;
    case MAT3_BIN_FLAT_SCALAR_AB:
      mat2EwCallBlock2ScalarScalar1D(fn, dst->data, a->data[0], b->data[0],
                                     (size_t)total_elems, ctx);
      return;
    case MAT3_BIN_FLAT_NONE:
      break;
    }
  }
  const uint32_t a_rs = mat3EffRowStride(a, M);
  const uint32_t a_cs = mat3EffColStride(a, M, N);
  const uint32_t b_rs = mat3EffRowStride(b, M);
  const uint32_t b_cs = mat3EffColStride(b, M, N);
  for (uint32_t bi = 0; bi < B; ++bi) {
    float *d_base = dst->data + (size_t)bi * dst->batch_stride;
    const float *a_base =
        a->data + (a->batch == 1u ? 0u : (size_t)bi * a->batch_stride);
    const float *b_base =
        b->data + (b->batch == 1u ? 0u : (size_t)bi * b->batch_stride);
    mat2EwMapBlock2Rows(d_base, a_base, b_base, fn, ctx, N, 0u, M,
                        dst->row_stride, dst->col_stride, a_rs, a_cs, b_rs,
                        b_cs);
  }
}

void mapBlock2Mat3Parallel(Mat3 *dst, const Mat3 *a, const Mat3 *b,
                           MatBlock2Fn fn, void *ctx) {
  assert(dst != NULL && a != NULL && b != NULL && fn != NULL);
  assert(a->batch == dst->batch || a->batch == 1u);
  assert(a->rows == dst->rows || a->rows == 1u);
  assert(a->cols == dst->cols || a->cols == 1u);
  assert(b->batch == dst->batch || b->batch == 1u);
  assert(b->rows == dst->rows || b->rows == 1u);
  assert(b->cols == dst->cols || b->cols == 1u);
  if (dst->batch == 0 || dst->rows == 0 || dst->cols == 0)
    return;
  const uint32_t B = dst->batch;
  const uint32_t M = dst->rows;
  const uint32_t N = dst->cols;
  const Mat3BinFlatMode flat_mode = mat3BinFlatMode(dst, a, b, B, M, N);
  if (flat_mode != MAT3_BIN_FLAT_NONE) {
    const uint64_t total_elems = (uint64_t)B * (uint64_t)M * (uint64_t)N;
    if (total_elems < MAT2_MAP_BLOCK_THREAD_MIN_WORK) {
      switch (flat_mode) {
      case MAT3_BIN_FLAT_ALL:
        mat2EwCallBlock2Chunked(fn, dst->data, a->data, b->data,
                                (size_t)total_elems, ctx);
        break;
      case MAT3_BIN_FLAT_A_SCALAR_B:
        mat2EwCallBlock2Scalar1D(fn, dst->data, a->data, b->data[0], 0,
                                 (size_t)total_elems, ctx);
        break;
      case MAT3_BIN_FLAT_SCALAR_A_B:
        mat2EwCallBlock2Scalar1D(fn, dst->data, b->data, a->data[0], 1,
                                 (size_t)total_elems, ctx);
        break;
      case MAT3_BIN_FLAT_SCALAR_AB:
        mat2EwCallBlock2ScalarScalar1D(fn, dst->data, a->data[0], b->data[0],
                                       (size_t)total_elems, ctx);
        break;
      case MAT3_BIN_FLAT_NONE:
        break;
      }
      return;
    }
    const uint64_t num_units = (total_elems + (MAT2_MAP_BLOCK_PAR_ALIGN - 1u)) /
                               MAT2_MAP_BLOCK_PAR_ALIGN;
    if (num_units <= (uint64_t)UINT32_MAX) {
      MapBlock231DContext bc = {dst->data, a->data,     b->data,  fn,
                                ctx,       total_elems, flat_mode};
      mat2ParallelRowsChunked((uint32_t)num_units, 16u, total_elems,
                              MAT2_MAP_BLOCK_THREAD_MIN_WORK,
                              mapBlock231DWorker, &bc);
      return;
    }
  }
  uint64_t total_rows = (uint64_t)B * (uint64_t)M;
  if (total_rows > UINT32_MAX) {
    for (uint32_t bi = 0; bi < B; ++bi) {
      Mat2 ds = sliceMat3(dst, bi);
      Mat2 as = sliceMat3(a, a->batch == 1u ? 0u : bi);
      Mat2 bs = sliceMat3(b, b->batch == 1u ? 0u : bi);
      mapBlock2Mat2Parallel(&ds, &as, &bs, fn, ctx);
    }
    return;
  }
  const uint32_t min_chunk = N >= 128u ? 1u : 16u;
  MapBlock2Mat3Context mc = {dst,
                             a,
                             b,
                             fn,
                             ctx,
                             M,
                             N,
                             mat3EffRowStride(a, M),
                             mat3EffColStride(a, M, N),
                             mat3EffRowStride(b, M),
                             mat3EffColStride(b, M, N)};
  mat2ParallelRowsChunked(
      (uint32_t)total_rows, min_chunk, total_rows * (uint64_t)N,
      MAT2_MAP_BLOCK_THREAD_MIN_WORK, mapBlock2Mat3FlatRows, &mc);
}
