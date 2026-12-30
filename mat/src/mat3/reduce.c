#include "reduce.h"
#include "kernels/ew_kernel.h"
#include "runtime/parallel.h"
#include <assert.h>
#include <stddef.h>

static inline int mat3IsPackedForReduce(const Mat3 *m) {
  return (m->cols == 1u || m->col_stride == 1u) &&
         (m->rows == 1u || m->row_stride == m->cols) &&
         (m->batch == 1u ||
          (uint64_t)m->batch_stride == (uint64_t)m->rows * (uint64_t)m->cols);
}

static inline uint64_t mat3SafeElems(uint32_t B, uint32_t M, uint32_t N) {
  if (B == 0u || M == 0u || N == 0u)
    return 0u;
  uint64_t bm = (uint64_t)B * (uint64_t)M;
  if (bm > UINT64_MAX / (uint64_t)N)
    return UINT64_MAX;
  return bm * (uint64_t)N;
}

static inline uint32_t reduce3ChooseSlots(uint64_t total_units,
                                          uint64_t total_work) {
  if (total_work < MAT2_ELEMENTWISE_THREAD_MIN_WORK ||
      mat2ActiveThreads() <= 1u || total_units <= 1u) {
    return 1u;
  }
  uint64_t by_work = total_work / 8192u;
  uint64_t slots = total_units < by_work ? total_units : by_work;
  if (slots > MAT2_REDUCE_MAX_SLOTS)
    slots = MAT2_REDUCE_MAX_SLOTS;
  return slots < 2u ? 1u : (uint32_t)slots;
}

// Compute `(slot * total) / num_slots` without 64-bit multiplication overflow
// even when `total` is near `UINT64_MAX`.
static inline uint64_t reduce3SlotBound(uint32_t slot, uint64_t total,
                                        uint32_t num_slots) {
  uint64_t q = total / num_slots;
  uint64_t r = total % num_slots;
  return (uint64_t)slot * q + ((uint64_t)slot * r) / num_slots;
}

// ============================= Full Sum / Mean ==============================

typedef struct {
  const float *data;
  uint64_t total_elems;
  uint32_t num_slots;
  double *partials;
} Sum3PackedSlotsCtx;

static void sum3PackedSlotsWorker(void *context, uint32_t s0, uint32_t s1) {
  const Sum3PackedSlotsCtx *ctx = (const Sum3PackedSlotsCtx *)context;
  const uint64_t n = ctx->total_elems;
  const uint32_t ns = ctx->num_slots;
  for (uint32_t s = s0; s < s1; ++s) {
    uint64_t u0 = reduce3SlotBound(s, n, ns);
    uint64_t u1 = reduce3SlotBound(s + 1u, n, ns);
    ctx->partials[s] = mat2EwSum1D(ctx->data + (size_t)u0, (size_t)(u1 - u0));
  }
}

typedef struct {
  const Mat3 *m;
  uint64_t total_rows;
  uint32_t num_slots;
  double *partials;
} Sum3FlatSlotsCtx;

static void sum3FlatSlotsWorker(void *context, uint32_t s0, uint32_t s1) {
  const Sum3FlatSlotsCtx *ctx = (const Sum3FlatSlotsCtx *)context;
  const Mat3 *m = ctx->m;
  const uint32_t M = m->rows;
  const uint32_t N = m->cols;
  const uint64_t tr = ctx->total_rows;
  const uint32_t ns = ctx->num_slots;
  for (uint32_t s = s0; s < s1; ++s) {
    uint64_t r0 = reduce3SlotBound(s, tr, ns);
    uint64_t r1 = reduce3SlotBound(s + 1u, tr, ns);
    double acc = 0.0;
    uint64_t r = r0;
    while (r < r1) {
      uint32_t b = (uint32_t)(r / M);
      uint32_t i0 = (uint32_t)(r % M);
      uint64_t rem = r1 - r;
      uint32_t step = rem < (uint64_t)(M - i0) ? (uint32_t)rem : (M - i0);
      uint32_t i1 = i0 + step;
      const float *base = m->data + (size_t)b * m->batch_stride;
      if (m->col_stride == 1u) {
        if (m->row_stride == N) {
          acc += mat2EwSum1D(base + (size_t)i0 * N, (size_t)step * (size_t)N);
        } else {
          for (uint32_t i = i0; i < i1; ++i)
            acc += mat2EwSum1D(base + (size_t)i * m->row_stride, N);
        }
      } else {
        for (uint32_t i = i0; i < i1; ++i) {
          acc += mat2EwSum1DStrided(base + (size_t)i * m->row_stride, N,
                                    m->col_stride);
        }
      }
      r += step;
    }
    ctx->partials[s] = acc;
  }
}

static double sumMat3Double(const Mat3 *m) {
  if (m->batch == 0u || m->rows == 0u || m->cols == 0u)
    return 0.0;
  if (m->col_stride != 1u) {
    if (m->row_stride == 1u && m->rows > 1u) {
      Mat3 t = transposeMat3(m);
      return sumMat3Double(&t);
    }
    if (m->batch_stride == 1u && m->batch > 1u) {
      Mat3 p = permuteMat3(m, 1u, 2u, 0u);
      return sumMat3Double(&p);
    }
  }
  const uint64_t total_work = mat3SafeElems(m->batch, m->rows, m->cols);
  if (mat3IsPackedForReduce(m) && total_work != UINT64_MAX &&
      total_work <= (uint64_t)SIZE_MAX) {
    uint32_t num_slots = reduce3ChooseSlots(total_work, total_work);
    if (num_slots == 1u)
      return mat2EwSum1D(m->data, (size_t)total_work);
    double partials[MAT2_REDUCE_MAX_SLOTS];
    Sum3PackedSlotsCtx ctx = {m->data, total_work, num_slots, partials};
    mat2ParallelRowsChunked(num_slots, 1u, total_work,
                            MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                            sum3PackedSlotsWorker, &ctx);
    double total = 0.0;
    for (uint32_t s = 0u; s < num_slots; ++s)
      total += partials[s];
    return total;
  }
  const uint64_t total_rows = (uint64_t)m->batch * (uint64_t)m->rows;
  uint32_t num_slots = reduce3ChooseSlots(total_rows, total_work);
  if (num_slots == 1u) {
    double partials[1] = {0.0};
    Sum3FlatSlotsCtx ctx = {m, total_rows, 1u, partials};
    sum3FlatSlotsWorker(&ctx, 0u, 1u);
    return partials[0];
  }
  double partials[MAT2_REDUCE_MAX_SLOTS];
  Sum3FlatSlotsCtx ctx = {m, total_rows, num_slots, partials};
  mat2ParallelRowsChunked(num_slots, 1u, total_work,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, sum3FlatSlotsWorker,
                          &ctx);
  double total = 0.0;
  for (uint32_t s = 0u; s < num_slots; ++s)
    total += partials[s];
  return total;
}

float sumMat3(const Mat3 *m) {
  assert(m != NULL);
  return (float)sumMat3Double(m);
}

float meanMat3(const Mat3 *m) {
  assert(m != NULL);
  if (m->batch == 0u || m->rows == 0u || m->cols == 0u)
    return 0.0f;
  double total = sumMat3Double(m);
  return (float)(total /
                 ((double)m->batch * (double)m->rows * (double)m->cols));
}

// ================================ Full Max ==================================

typedef struct {
  const float *data;
  uint64_t total_elems;
  uint32_t num_slots;
  float *partials;
} Max3PackedSlotsCtx;

static void max3PackedSlotsWorker(void *context, uint32_t s0, uint32_t s1) {
  const Max3PackedSlotsCtx *ctx = (const Max3PackedSlotsCtx *)context;
  const uint64_t n = ctx->total_elems;
  const uint32_t ns = ctx->num_slots;
  for (uint32_t s = s0; s < s1; ++s) {
    uint64_t u0 = reduce3SlotBound(s, n, ns);
    uint64_t u1 = reduce3SlotBound(s + 1u, n, ns);
    ctx->partials[s] = mat2EwMax1D(ctx->data + (size_t)u0, (size_t)(u1 - u0));
  }
}

typedef struct {
  const Mat3 *m;
  uint64_t total_rows;
  uint32_t num_slots;
  float *partials;
} Max3FlatSlotsCtx;

static void max3FlatSlotsWorker(void *context, uint32_t s0, uint32_t s1) {
  const Max3FlatSlotsCtx *ctx = (const Max3FlatSlotsCtx *)context;
  const Mat3 *m = ctx->m;
  const uint32_t M = m->rows;
  const uint32_t N = m->cols;
  const uint64_t tr = ctx->total_rows;
  const uint32_t ns = ctx->num_slots;
  for (uint32_t s = s0; s < s1; ++s) {
    uint64_t r0 = reduce3SlotBound(s, tr, ns);
    uint64_t r1 = reduce3SlotBound(s + 1u, tr, ns);
    int have_best = 0;
    float best = 0.0f;
    uint64_t r = r0;
    while (r < r1) {
      uint32_t b = (uint32_t)(r / M);
      uint32_t i0 = (uint32_t)(r % M);
      uint64_t rem = r1 - r;
      uint32_t step = rem < (uint64_t)(M - i0) ? (uint32_t)rem : (M - i0);
      uint32_t i1 = i0 + step;
      const float *base = m->data + (size_t)b * m->batch_stride;
      if (m->col_stride == 1u && m->row_stride == N) {
        float v = mat2EwMax1D(base + (size_t)i0 * N, (size_t)step * (size_t)N);
        if (!have_best) {
          best = v;
          have_best = 1;
        } else if (best == best && (v > best || v != v)) {
          best = v;
        }
      } else {
        for (uint32_t i = i0; i < i1; ++i) {
          float v = (m->col_stride == 1u)
                        ? mat2EwMax1D(base + (size_t)i * m->row_stride, N)
                        : mat2EwMax1DStrided(base + (size_t)i * m->row_stride,
                                             N, m->col_stride);
          if (!have_best) {
            best = v;
            have_best = 1;
          } else if (best == best && (v > best || v != v)) {
            best = v;
          }
        }
      }
      r += step;
    }
    ctx->partials[s] = best;
  }
}

float maxMat3(const Mat3 *m) {
  assert(m != NULL);
  assert(m->batch > 0u && m->rows > 0u && m->cols > 0u);
  if (m->col_stride != 1u) {
    if (m->row_stride == 1u && m->rows > 1u) {
      Mat3 t = transposeMat3(m);
      return maxMat3(&t);
    }
    if (m->batch_stride == 1u && m->batch > 1u) {
      Mat3 p = permuteMat3(m, 1u, 2u, 0u);
      return maxMat3(&p);
    }
  }
  const uint64_t total_work = mat3SafeElems(m->batch, m->rows, m->cols);
  if (mat3IsPackedForReduce(m) && total_work != UINT64_MAX &&
      total_work <= (uint64_t)SIZE_MAX) {
    uint32_t num_slots = reduce3ChooseSlots(total_work, total_work);
    if (num_slots == 1u)
      return mat2EwMax1D(m->data, (size_t)total_work);
    float partials[MAT2_REDUCE_MAX_SLOTS];
    Max3PackedSlotsCtx ctx = {m->data, total_work, num_slots, partials};
    mat2ParallelRowsChunked(num_slots, 1u, total_work,
                            MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                            max3PackedSlotsWorker, &ctx);
    float best = partials[0];
    for (uint32_t s = 1u; s < num_slots; ++s) {
      float v = partials[s];
      if (best == best && (v > best || v != v))
        best = v;
    }
    return best;
  }
  const uint64_t total_rows = (uint64_t)m->batch * (uint64_t)m->rows;
  uint32_t num_slots = reduce3ChooseSlots(total_rows, total_work);
  if (num_slots == 1u) {
    float partials[1] = {0.0f};
    Max3FlatSlotsCtx ctx = {m, total_rows, 1u, partials};
    max3FlatSlotsWorker(&ctx, 0u, 1u);
    return partials[0];
  }
  float partials[MAT2_REDUCE_MAX_SLOTS];
  Max3FlatSlotsCtx ctx = {m, total_rows, num_slots, partials};
  mat2ParallelRowsChunked(num_slots, 1u, total_work,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, max3FlatSlotsWorker,
                          &ctx);
  float best = partials[0];
  for (uint32_t s = 1u; s < num_slots; ++s) {
    float v = partials[s];
    if (best == best && (v > best || v != v))
      best = v;
  }
  return best;
}

// ============================ Axis Sum / Mean ===============================

typedef struct {
  Mat3 *dst;
  const Mat3 *src;
  int is_mean;
} Reduce3SumCtx;

static void reduceSum3Axis0Rows(void *context, uint32_t i0, uint32_t i1) {
  const Reduce3SumCtx *ctx = (const Reduce3SumCtx *)context;
  const Mat3 *src = ctx->src;
  Mat3 *dst = ctx->dst;
  const uint32_t B = src->batch;
  const uint32_t N = src->cols;
  for (uint32_t i = i0; i < i1; ++i) {
    mat2EwReduceColsSumRange(dst->data + (size_t)i * dst->row_stride,
                             dst->col_stride,
                             src->data + (size_t)i * src->row_stride, B, 0u, N,
                             src->batch_stride, src->col_stride, ctx->is_mean);
  }
}

static void reduceSum3Axis1Batches(void *context, uint32_t b0, uint32_t b1) {
  const Reduce3SumCtx *ctx = (const Reduce3SumCtx *)context;
  const Mat3 *src = ctx->src;
  Mat3 *dst = ctx->dst;
  const uint32_t M = src->rows;
  const uint32_t N = src->cols;
  for (uint32_t b = b0; b < b1; ++b) {
    mat2EwReduceColsSumRange(dst->data + (size_t)b * dst->batch_stride,
                             dst->col_stride,
                             src->data + (size_t)b * src->batch_stride, M, 0u,
                             N, src->row_stride, src->col_stride, ctx->is_mean);
  }
}

static void reduceSum3Axis2FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const Reduce3SumCtx *ctx = (const Reduce3SumCtx *)context;
  const Mat3 *src = ctx->src;
  Mat3 *dst = ctx->dst;
  const uint32_t M = src->rows;
  const uint32_t N = src->cols;
  const double denom = (double)N;
  const int is_mean = ctx->is_mean;
  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t rem = r1 - r;
    uint32_t step = rem < (M - i0) ? rem : (M - i0);
    uint32_t i1 = i0 + step;
    const float *s_base = src->data + (size_t)b * src->batch_stride;
    float *d_base = dst->data + (size_t)b * dst->batch_stride;
    if (src->col_stride == 1u) {
      for (uint32_t i = i0; i < i1; ++i) {
        double s = mat2EwSum1D(s_base + (size_t)i * src->row_stride, N);
        d_base[(size_t)i * dst->row_stride] =
            is_mean ? (float)(s / denom) : (float)s;
      }
    } else {
      for (uint32_t i = i0; i < i1; ++i) {
        double s = mat2EwSum1DStrided(s_base + (size_t)i * src->row_stride, N,
                                      src->col_stride);
        d_base[(size_t)i * dst->row_stride] =
            is_mean ? (float)(s / denom) : (float)s;
      }
    }
    r += step;
  }
}

static void reduceSumOrMeanMat3Impl(Mat3 *dst, const Mat3 *src, uint32_t axis,
                                    int is_mean) {
  assert(dst != NULL && src != NULL);
  assert(axis <= 2u);
  const uint32_t B = src->batch;
  const uint32_t M = src->rows;
  const uint32_t N = src->cols;
  if (axis == 0u) {
    assert(dst->batch == 1u && dst->rows == M && dst->cols == N);
    if (M == 0u || N == 0u)
      return;
    if (B == 0u) {
      fillMat3(dst, 0.0f);
      return;
    }
    const uint64_t mn = (uint64_t)M * (uint64_t)N;
    if (mn <= UINT32_MAX && (N == 1u || src->col_stride == 1u) &&
        (M == 1u || src->row_stride == N) &&
        (N == 1u || dst->col_stride == 1u) &&
        (M == 1u || dst->row_stride == N)) {
      Mat2 src_bn = {B, (uint32_t)mn, src->batch_stride, 1u, src->data};
      Mat2 dst_1mn = {1u, (uint32_t)mn, (uint32_t)mn, 1u, dst->data};
      if (is_mean)
        reduceMeanMat2(&dst_1mn, &src_bn, 0u);
      else
        reduceSumMat2(&dst_1mn, &src_bn, 0u);
      return;
    }
    const uint64_t total_work = mat3SafeElems(B, M, N);
    if (M >= mat2ActiveThreads() &&
        total_work >= MAT2_ELEMENTWISE_THREAD_MIN_WORK) {
      Reduce3SumCtx ctx = {dst, src, is_mean};
      mat2ParallelRowsChunked(M, 1u, total_work,
                              MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                              reduceSum3Axis0Rows, &ctx);
      return;
    }
    for (uint32_t i = 0u; i < M; ++i) {
      Mat2 src_bn = {B, N, src->batch_stride, src->col_stride,
                     src->data + (size_t)i * src->row_stride};
      Mat2 dst_1n = {1u, N, dst->row_stride, dst->col_stride,
                     dst->data + (size_t)i * dst->row_stride};
      if (is_mean)
        reduceMeanMat2(&dst_1n, &src_bn, 0u);
      else
        reduceSumMat2(&dst_1n, &src_bn, 0u);
    }
  } else if (axis == 1u) {
    assert(dst->batch == B && dst->rows == 1u && dst->cols == N);
    if (B == 0u || N == 0u)
      return;
    if (M == 0u) {
      fillMat3(dst, 0.0f);
      return;
    }
    const uint64_t total_work = mat3SafeElems(B, M, N);
    if (B >= mat2ActiveThreads() &&
        total_work >= MAT2_ELEMENTWISE_THREAD_MIN_WORK) {
      Reduce3SumCtx ctx = {dst, src, is_mean};
      mat2ParallelRowsChunked(B, 1u, total_work,
                              MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                              reduceSum3Axis1Batches, &ctx);
      return;
    }
    for (uint32_t b = 0u; b < B; ++b) {
      Mat2 ss = sliceMat3(src, b);
      Mat2 ds = sliceMat3(dst, b);
      if (is_mean)
        reduceMeanMat2(&ds, &ss, 0u);
      else
        reduceSumMat2(&ds, &ss, 0u);
    }
  } else {
    assert(dst->batch == B && dst->rows == M && dst->cols == 1u);
    if (B == 0u || M == 0u)
      return;
    if (N == 0u) {
      fillMat3(dst, 0.0f);
      return;
    }
    const uint64_t total_rows = (uint64_t)B * (uint64_t)M;
    if (total_rows > UINT32_MAX) {
      for (uint32_t b = 0u; b < B; ++b) {
        Mat2 ss = sliceMat3(src, b);
        Mat2 ds = sliceMat3(dst, b);
        if (is_mean)
          reduceMeanMat2(&ds, &ss, 1u);
        else
          reduceSumMat2(&ds, &ss, 1u);
      }
      return;
    }
    const uint64_t total_work = mat3SafeElems(B, M, N);
    const uint32_t min_chunk = N >= 128u ? 1u : 16u;
    Reduce3SumCtx ctx = {dst, src, is_mean};
    mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_work,
                            MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                            reduceSum3Axis2FlatRows, &ctx);
  }
}

void reduceSumMat3(Mat3 *dst, const Mat3 *src, uint32_t axis) {
  reduceSumOrMeanMat3Impl(dst, src, axis, 0);
}

void reduceMeanMat3(Mat3 *dst, const Mat3 *src, uint32_t axis) {
  reduceSumOrMeanMat3Impl(dst, src, axis, 1);
}

// ================================ Axis Max ==================================

typedef struct {
  Mat3 *dst;
  const Mat3 *src;
} Reduce3MaxCtx;

static void reduceMax3Axis0Rows(void *context, uint32_t i0, uint32_t i1) {
  const Reduce3MaxCtx *ctx = (const Reduce3MaxCtx *)context;
  const Mat3 *src = ctx->src;
  Mat3 *dst = ctx->dst;
  const uint32_t B = src->batch;
  const uint32_t N = src->cols;
  for (uint32_t i = i0; i < i1; ++i) {
    mat2EwReduceColsMaxRange(dst->data + (size_t)i * dst->row_stride,
                             dst->col_stride,
                             src->data + (size_t)i * src->row_stride, B, 0u, N,
                             src->batch_stride, src->col_stride);
  }
}

static void reduceMax3Axis1Batches(void *context, uint32_t b0, uint32_t b1) {
  const Reduce3MaxCtx *ctx = (const Reduce3MaxCtx *)context;
  const Mat3 *src = ctx->src;
  Mat3 *dst = ctx->dst;
  const uint32_t M = src->rows;
  const uint32_t N = src->cols;
  for (uint32_t b = b0; b < b1; ++b) {
    mat2EwReduceColsMaxRange(dst->data + (size_t)b * dst->batch_stride,
                             dst->col_stride,
                             src->data + (size_t)b * src->batch_stride, M, 0u,
                             N, src->row_stride, src->col_stride);
  }
}

static void reduceMax3Axis2FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const Reduce3MaxCtx *ctx = (const Reduce3MaxCtx *)context;
  const Mat3 *src = ctx->src;
  Mat3 *dst = ctx->dst;
  const uint32_t M = src->rows;
  const uint32_t N = src->cols;
  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t rem = r1 - r;
    uint32_t step = rem < (M - i0) ? rem : (M - i0);
    uint32_t i1 = i0 + step;
    const float *s_base = src->data + (size_t)b * src->batch_stride;
    float *d_base = dst->data + (size_t)b * dst->batch_stride;
    if (src->col_stride == 1u) {
      for (uint32_t i = i0; i < i1; ++i) {
        d_base[(size_t)i * dst->row_stride] =
            mat2EwMax1D(s_base + (size_t)i * src->row_stride, N);
      }
    } else {
      for (uint32_t i = i0; i < i1; ++i) {
        d_base[(size_t)i * dst->row_stride] = mat2EwMax1DStrided(
            s_base + (size_t)i * src->row_stride, N, src->col_stride);
      }
    }
    r += step;
  }
}

void reduceMaxMat3(Mat3 *dst, const Mat3 *src, uint32_t axis) {
  assert(dst != NULL && src != NULL);
  assert(axis <= 2u);
  const uint32_t B = src->batch;
  const uint32_t M = src->rows;
  const uint32_t N = src->cols;
  if (axis == 0u) {
    assert(B > 0u);
    assert(dst->batch == 1u && dst->rows == M && dst->cols == N);
    if (M == 0u || N == 0u)
      return;
    const uint64_t mn = (uint64_t)M * (uint64_t)N;
    if (mn <= UINT32_MAX && (N == 1u || src->col_stride == 1u) &&
        (M == 1u || src->row_stride == N) &&
        (N == 1u || dst->col_stride == 1u) &&
        (M == 1u || dst->row_stride == N)) {
      Mat2 src_bn = {B, (uint32_t)mn, src->batch_stride, 1u, src->data};
      Mat2 dst_1mn = {1u, (uint32_t)mn, (uint32_t)mn, 1u, dst->data};
      reduceMaxMat2(&dst_1mn, &src_bn, 0u);
      return;
    }
    const uint64_t total_work = mat3SafeElems(B, M, N);
    if (M >= mat2ActiveThreads() &&
        total_work >= MAT2_ELEMENTWISE_THREAD_MIN_WORK) {
      Reduce3MaxCtx ctx = {dst, src};
      mat2ParallelRowsChunked(M, 1u, total_work,
                              MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                              reduceMax3Axis0Rows, &ctx);
      return;
    }
    for (uint32_t i = 0u; i < M; ++i) {
      Mat2 src_bn = {B, N, src->batch_stride, src->col_stride,
                     src->data + (size_t)i * src->row_stride};
      Mat2 dst_1n = {1u, N, dst->row_stride, dst->col_stride,
                     dst->data + (size_t)i * dst->row_stride};
      reduceMaxMat2(&dst_1n, &src_bn, 0u);
    }
  } else if (axis == 1u) {
    assert(M > 0u);
    assert(dst->batch == B && dst->rows == 1u && dst->cols == N);
    if (B == 0u || N == 0u)
      return;
    const uint64_t total_work = mat3SafeElems(B, M, N);
    if (B >= mat2ActiveThreads() &&
        total_work >= MAT2_ELEMENTWISE_THREAD_MIN_WORK) {
      Reduce3MaxCtx ctx = {dst, src};
      mat2ParallelRowsChunked(B, 1u, total_work,
                              MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                              reduceMax3Axis1Batches, &ctx);
      return;
    }
    for (uint32_t b = 0u; b < B; ++b) {
      Mat2 ss = sliceMat3(src, b);
      Mat2 ds = sliceMat3(dst, b);
      reduceMaxMat2(&ds, &ss, 0u);
    }
  } else {
    assert(N > 0u);
    assert(dst->batch == B && dst->rows == M && dst->cols == 1u);
    if (B == 0u || M == 0u)
      return;
    const uint64_t total_rows = (uint64_t)B * (uint64_t)M;
    if (total_rows > UINT32_MAX) {
      for (uint32_t b = 0u; b < B; ++b) {
        Mat2 ss = sliceMat3(src, b);
        Mat2 ds = sliceMat3(dst, b);
        reduceMaxMat2(&ds, &ss, 1u);
      }
      return;
    }
    const uint64_t total_work = mat3SafeElems(B, M, N);
    const uint32_t min_chunk = N >= 128u ? 1u : 16u;
    Reduce3MaxCtx ctx = {dst, src};
    mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_work,
                            MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                            reduceMax3Axis2FlatRows, &ctx);
  }
}

// =============================== Axis Argmax ================================

typedef struct {
  uint32_t *dst_indices;
  const Mat3 *src;
} Argmax3Ctx;

static void argmax3Axis0Rows(void *context, uint32_t i0, uint32_t i1) {
  const Argmax3Ctx *ctx = (const Argmax3Ctx *)context;
  const Mat3 *src = ctx->src;
  const uint32_t B = src->batch;
  const uint32_t N = src->cols;
  for (uint32_t i = i0; i < i1; ++i) {
    mat2EwReduceColsArgmaxRange(ctx->dst_indices + (size_t)i * N,
                                src->data + (size_t)i * src->row_stride, B, 0u,
                                N, src->batch_stride, src->col_stride);
  }
}

static void argmax3Axis1Batches(void *context, uint32_t b0, uint32_t b1) {
  const Argmax3Ctx *ctx = (const Argmax3Ctx *)context;
  const Mat3 *src = ctx->src;
  const uint32_t M = src->rows;
  const uint32_t N = src->cols;
  for (uint32_t b = b0; b < b1; ++b) {
    mat2EwReduceColsArgmaxRange(ctx->dst_indices + (size_t)b * N,
                                src->data + (size_t)b * src->batch_stride, M,
                                0u, N, src->row_stride, src->col_stride);
  }
}

static void argmax3Axis2FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const Argmax3Ctx *ctx = (const Argmax3Ctx *)context;
  const Mat3 *src = ctx->src;
  uint32_t *dst = ctx->dst_indices;
  const uint32_t M = src->rows;
  const uint32_t N = src->cols;
  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t rem = r1 - r;
    uint32_t step = rem < (M - i0) ? rem : (M - i0);
    uint32_t i1 = i0 + step;
    const float *s_base = src->data + (size_t)b * src->batch_stride;
    uint32_t *d_base = dst + (size_t)b * M;
    if (src->col_stride == 1u) {
      for (uint32_t i = i0; i < i1; ++i)
        d_base[i] = mat2EwArgmax1D(s_base + (size_t)i * src->row_stride, N);
    } else {
      for (uint32_t i = i0; i < i1; ++i) {
        d_base[i] = mat2EwArgmax1DStrided(s_base + (size_t)i * src->row_stride,
                                          N, src->col_stride);
      }
    }
    r += step;
  }
}

void argmaxMat3(uint32_t *dst_indices, const Mat3 *src, uint32_t axis) {
  assert(src != NULL);
  assert(axis <= 2u);
  const uint32_t B = src->batch;
  const uint32_t M = src->rows;
  const uint32_t N = src->cols;
  if (axis == 0u) {
    assert(B > 0u);
    if (M == 0u || N == 0u)
      return;
    assert(dst_indices != NULL);
    const uint64_t mn = (uint64_t)M * (uint64_t)N;
    if (mn <= UINT32_MAX && (N == 1u || src->col_stride == 1u) &&
        (M == 1u || src->row_stride == N)) {
      Mat2 src_bn = {B, (uint32_t)mn, src->batch_stride, 1u, src->data};
      argmaxMat2(dst_indices, &src_bn, 0u);
      return;
    }
    const uint64_t total_work = mat3SafeElems(B, M, N);
    if (M >= mat2ActiveThreads() &&
        total_work >= MAT2_ELEMENTWISE_THREAD_MIN_WORK) {
      Argmax3Ctx ctx = {dst_indices, src};
      mat2ParallelRowsChunked(M, 1u, total_work,
                              MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                              argmax3Axis0Rows, &ctx);
      return;
    }
    for (uint32_t i = 0u; i < M; ++i) {
      Mat2 src_bn = {B, N, src->batch_stride, src->col_stride,
                     src->data + (size_t)i * src->row_stride};
      argmaxMat2(dst_indices + (size_t)i * N, &src_bn, 0u);
    }
  } else if (axis == 1u) {
    assert(M > 0u);
    if (B == 0u || N == 0u)
      return;
    assert(dst_indices != NULL);
    const uint64_t total_work = mat3SafeElems(B, M, N);
    if (B >= mat2ActiveThreads() &&
        total_work >= MAT2_ELEMENTWISE_THREAD_MIN_WORK) {
      Argmax3Ctx ctx = {dst_indices, src};
      mat2ParallelRowsChunked(B, 1u, total_work,
                              MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                              argmax3Axis1Batches, &ctx);
      return;
    }
    for (uint32_t b = 0u; b < B; ++b) {
      Mat2 ss = sliceMat3(src, b);
      argmaxMat2(dst_indices + (size_t)b * N, &ss, 0u);
    }
  } else {
    assert(N > 0u);
    if (B == 0u || M == 0u)
      return;
    assert(dst_indices != NULL);
    const uint64_t total_rows = (uint64_t)B * (uint64_t)M;
    if (total_rows > UINT32_MAX) {
      for (uint32_t b = 0u; b < B; ++b) {
        Mat2 ss = sliceMat3(src, b);
        argmaxMat2(dst_indices + (size_t)b * M, &ss, 1u);
      }
      return;
    }
    const uint64_t total_work = mat3SafeElems(B, M, N);
    const uint32_t min_chunk = N >= 128u ? 1u : 16u;
    Argmax3Ctx ctx = {dst_indices, src};
    mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_work,
                            MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                            argmax3Axis2FlatRows, &ctx);
  }
}
