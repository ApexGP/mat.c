#include "reduce.h"
#include "kernels/ew_kernel.h"
#include "runtime/parallel.h"
#include <assert.h>
#include <stddef.h>
#include <string.h>

#define MAT2_REDUCE_TALL_MAX_COLS 64u
#define MAT2_REDUCE_TALL_MAX_SLOTS 32u

static inline int mat2IsPacked(const Mat2 *m) {
  return (m->cols == 1u || m->col_stride == 1u) &&
         (m->rows == 1u || m->row_stride == m->cols);
}

static inline uint32_t reduceChooseSlots(uint64_t total_units,
                                         uint64_t total_work,
                                         uint32_t max_slots) {
  if (total_work < MAT2_ELEMENTWISE_THREAD_MIN_WORK ||
      mat2ActiveThreads() <= 1u || total_units <= 1u) {
    return 1u;
  }
  uint64_t by_work = total_work / 8192u;
  uint64_t slots = total_units < by_work ? total_units : by_work;
  if (slots > max_slots)
    slots = max_slots;
  return slots < 2u ? 1u : (uint32_t)slots;
}

// ============================= Full Sum / Mean ==============================

typedef struct {
  const float *data;
  uint64_t total_elems;
  uint32_t num_slots;
  double *partials;
} Sum1DSlotsCtx;

static inline uint64_t reduce2SlotBound(uint32_t s, uint64_t n, uint32_t ns) {
  uint64_t q = n / ns;
  uint64_t r = n % ns;
  return q * (uint64_t)s + (r * (uint64_t)s) / ns;
}

static void sum1DSlotsWorker(void *context, uint32_t s0, uint32_t s1) {
  const Sum1DSlotsCtx *ctx = (const Sum1DSlotsCtx *)context;
  const uint64_t n = ctx->total_elems;
  const uint32_t ns = ctx->num_slots;
  for (uint32_t s = s0; s < s1; ++s) {
    uint64_t u0 = reduce2SlotBound(s, n, ns);
    uint64_t u1 = reduce2SlotBound(s + 1u, n, ns);
    ctx->partials[s] = mat2EwSum1D(ctx->data + (size_t)u0, (size_t)(u1 - u0));
  }
}

typedef struct {
  const Mat2 *m;
  uint32_t num_slots;
  double *partials;
} Sum2DSlotsCtx;

static void sum2DSlotsWorker(void *context, uint32_t s0, uint32_t s1) {
  const Sum2DSlotsCtx *ctx = (const Sum2DSlotsCtx *)context;
  const Mat2 *m = ctx->m;
  const uint32_t M = m->rows;
  const uint32_t N = m->cols;
  const uint32_t ns = ctx->num_slots;
  for (uint32_t s = s0; s < s1; ++s) {
    uint32_t r0 = (uint32_t)(((uint64_t)s * M) / ns);
    uint32_t r1 = (uint32_t)(((uint64_t)(s + 1u) * M) / ns);
    double acc = 0.0;
    if (m->col_stride == 1u) {
      for (uint32_t i = r0; i < r1; ++i)
        acc += mat2EwSum1D(m->data + (size_t)i * m->row_stride, (size_t)N);
    } else {
      for (uint32_t i = r0; i < r1; ++i) {
        acc += mat2EwSum1DStrided(m->data + (size_t)i * m->row_stride,
                                  (size_t)N, m->col_stride);
      }
    }
    ctx->partials[s] = acc;
  }
}

static double sumMat2Double(const Mat2 *m) {
  if (m->rows == 0u || m->cols == 0u)
    return 0.0;
  if (m->col_stride != 1u && m->row_stride == 1u && m->rows > 1u) {
    Mat2 t = transposeMat2(m);
    return sumMat2Double(&t);
  }
  const uint64_t total_work = (uint64_t)m->rows * (uint64_t)m->cols;
  if (mat2IsPacked(m) && total_work <= (uint64_t)SIZE_MAX) {
    uint32_t num_slots =
        reduceChooseSlots(total_work, total_work, MAT2_REDUCE_MAX_SLOTS);
    if (num_slots == 1u)
      return mat2EwSum1D(m->data, (size_t)total_work);
    double partials[MAT2_REDUCE_MAX_SLOTS];
    Sum1DSlotsCtx ctx = {m->data, total_work, num_slots, partials};
    mat2ParallelRowsChunked(num_slots, 1u, total_work,
                            MAT2_ELEMENTWISE_THREAD_MIN_WORK, sum1DSlotsWorker,
                            &ctx);
    double total = 0.0;
    for (uint32_t s = 0u; s < num_slots; ++s)
      total += partials[s];
    return total;
  }
  uint32_t num_slots =
      reduceChooseSlots(m->rows, total_work, MAT2_REDUCE_MAX_SLOTS);
  if (num_slots == 1u) {
    double total = 0.0;
    if (m->col_stride == 1u) {
      for (uint32_t i = 0u; i < m->rows; ++i)
        total += mat2EwSum1D(m->data + (size_t)i * m->row_stride, m->cols);
    } else {
      for (uint32_t i = 0u; i < m->rows; ++i) {
        total += mat2EwSum1DStrided(m->data + (size_t)i * m->row_stride,
                                    m->cols, m->col_stride);
      }
    }
    return total;
  }
  double partials[MAT2_REDUCE_MAX_SLOTS];
  Sum2DSlotsCtx ctx = {m, num_slots, partials};
  mat2ParallelRowsChunked(num_slots, 1u, total_work,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, sum2DSlotsWorker,
                          &ctx);
  double total = 0.0;
  for (uint32_t s = 0u; s < num_slots; ++s)
    total += partials[s];
  return total;
}

float sumMat2(const Mat2 *m) {
  assert(m != NULL);
  return (float)sumMat2Double(m);
}

float meanMat2(const Mat2 *m) {
  assert(m != NULL);
  if (m->rows == 0u || m->cols == 0u)
    return 0.0f;
  double total = sumMat2Double(m);
  return (float)(total / ((double)m->rows * (double)m->cols));
}

// ================================ Full Max ==================================

typedef struct {
  const float *data;
  uint64_t total_elems;
  uint32_t num_slots;
  float *partials;
} Max1DSlotsCtx;

static void max1DSlotsWorker(void *context, uint32_t s0, uint32_t s1) {
  const Max1DSlotsCtx *ctx = (const Max1DSlotsCtx *)context;
  const uint64_t n = ctx->total_elems;
  const uint32_t ns = ctx->num_slots;
  for (uint32_t s = s0; s < s1; ++s) {
    uint64_t u0 = reduce2SlotBound(s, n, ns);
    uint64_t u1 = reduce2SlotBound(s + 1u, n, ns);
    ctx->partials[s] = mat2EwMax1D(ctx->data + (size_t)u0, (size_t)(u1 - u0));
  }
}

typedef struct {
  const Mat2 *m;
  uint32_t num_slots;
  float *partials;
} Max2DSlotsCtx;

static void max2DSlotsWorker(void *context, uint32_t s0, uint32_t s1) {
  const Max2DSlotsCtx *ctx = (const Max2DSlotsCtx *)context;
  const Mat2 *m = ctx->m;
  const uint32_t M = m->rows;
  const uint32_t N = m->cols;
  const uint32_t ns = ctx->num_slots;
  for (uint32_t s = s0; s < s1; ++s) {
    uint32_t r0 = (uint32_t)(((uint64_t)s * M) / ns);
    uint32_t r1 = (uint32_t)(((uint64_t)(s + 1u) * M) / ns);
    float best = (m->col_stride == 1u)
                     ? mat2EwMax1D(m->data + (size_t)r0 * m->row_stride, N)
                     : mat2EwMax1DStrided(m->data + (size_t)r0 * m->row_stride,
                                          N, m->col_stride);
    for (uint32_t i = r0 + 1u; i < r1; ++i) {
      float v = (m->col_stride == 1u)
                    ? mat2EwMax1D(m->data + (size_t)i * m->row_stride, N)
                    : mat2EwMax1DStrided(m->data + (size_t)i * m->row_stride, N,
                                         m->col_stride);
      if (best == best && (v > best || v != v))
        best = v;
    }
    ctx->partials[s] = best;
  }
}

float maxMat2(const Mat2 *m) {
  assert(m != NULL);
  assert(m->rows > 0u && m->cols > 0u);
  if (m->col_stride != 1u && m->row_stride == 1u && m->rows > 1u) {
    Mat2 t = transposeMat2(m);
    return maxMat2(&t);
  }
  const uint64_t total_work = (uint64_t)m->rows * (uint64_t)m->cols;
  if (mat2IsPacked(m) && total_work <= (uint64_t)SIZE_MAX) {
    uint32_t num_slots =
        reduceChooseSlots(total_work, total_work, MAT2_REDUCE_MAX_SLOTS);
    if (num_slots == 1u)
      return mat2EwMax1D(m->data, (size_t)total_work);
    float partials[MAT2_REDUCE_MAX_SLOTS];
    Max1DSlotsCtx ctx = {m->data, total_work, num_slots, partials};
    mat2ParallelRowsChunked(num_slots, 1u, total_work,
                            MAT2_ELEMENTWISE_THREAD_MIN_WORK, max1DSlotsWorker,
                            &ctx);
    float best = partials[0];
    for (uint32_t s = 1u; s < num_slots; ++s) {
      float v = partials[s];
      if (best == best && (v > best || v != v))
        best = v;
    }
    return best;
  }
  uint32_t num_slots =
      reduceChooseSlots(m->rows, total_work, MAT2_REDUCE_MAX_SLOTS);
  if (num_slots == 1u) {
    float best = (m->col_stride == 1u)
                     ? mat2EwMax1D(m->data, m->cols)
                     : mat2EwMax1DStrided(m->data, m->cols, m->col_stride);
    for (uint32_t i = 1u; i < m->rows; ++i) {
      float v = (m->col_stride == 1u)
                    ? mat2EwMax1D(m->data + (size_t)i * m->row_stride, m->cols)
                    : mat2EwMax1DStrided(m->data + (size_t)i * m->row_stride,
                                         m->cols, m->col_stride);
      if (best == best && (v > best || v != v))
        best = v;
    }
    return best;
  }
  float partials[MAT2_REDUCE_MAX_SLOTS];
  Max2DSlotsCtx ctx = {m, num_slots, partials};
  mat2ParallelRowsChunked(num_slots, 1u, total_work,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, max2DSlotsWorker,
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
  Mat2 *dst;
  const Mat2 *src;
  int is_mean;
} ReduceAxisSumCtx;

static void reduceSumAxis1Rows(void *context, uint32_t m0, uint32_t m1) {
  const ReduceAxisSumCtx *ctx = (const ReduceAxisSumCtx *)context;
  const Mat2 *src = ctx->src;
  Mat2 *dst = ctx->dst;
  const uint32_t N = src->cols;
  const double denom = (double)N;
  const int is_mean = ctx->is_mean;
  if (src->col_stride == 1u) {
    for (uint32_t i = m0; i < m1; ++i) {
      double s = mat2EwSum1D(src->data + (size_t)i * src->row_stride, N);
      dst->data[(size_t)i * dst->row_stride] =
          is_mean ? (float)(s / denom) : (float)s;
    }
  } else {
    for (uint32_t i = m0; i < m1; ++i) {
      double s = mat2EwSum1DStrided(src->data + (size_t)i * src->row_stride, N,
                                    src->col_stride);
      dst->data[(size_t)i * dst->row_stride] =
          is_mean ? (float)(s / denom) : (float)s;
    }
  }
}

static void reduceSumAxis0Cols(void *context, uint32_t c0, uint32_t c1) {
  const ReduceAxisSumCtx *ctx = (const ReduceAxisSumCtx *)context;
  const Mat2 *src = ctx->src;
  Mat2 *dst = ctx->dst;
  mat2EwReduceColsSumRange(dst->data, dst->col_stride, src->data, src->rows, c0,
                           c1, src->row_stride, src->col_stride, ctx->is_mean);
}

typedef struct {
  const Mat2 *src;
  uint32_t num_slots;
  double (*partials)[MAT2_REDUCE_TALL_MAX_COLS];
} TallSumAxis0Ctx;

static void reduceSumAxis0TallSlots(void *context, uint32_t s0, uint32_t s1) {
  const TallSumAxis0Ctx *ctx = (const TallSumAxis0Ctx *)context;
  const Mat2 *src = ctx->src;
  const uint32_t M = src->rows;
  const uint32_t N = src->cols;
  const uint32_t ns = ctx->num_slots;
  for (uint32_t s = s0; s < s1; ++s) {
    uint32_t r0 = (uint32_t)(((uint64_t)s * M) / ns);
    uint32_t r1 = (uint32_t)(((uint64_t)(s + 1u) * M) / ns);
    double *acc = ctx->partials[s];
    if (src->row_stride == 1u) {
      for (uint32_t j = 0u; j < N; ++j) {
        acc[j] = mat2EwSum1D(src->data + (size_t)j * src->col_stride + r0,
                             (size_t)(r1 - r0));
      }
      continue;
    }
    for (uint32_t j = 0u; j < N; ++j)
      acc[j] = 0.0;
    if (src->col_stride == 1u) {
      mat2EwColSumContiguous(acc, src->data, N, r0, r1, src->row_stride);
    } else {
      mat2EwColSumStrided(acc, src->data, N, r0, r1, src->row_stride,
                          src->col_stride);
    }
  }
}

static void reduceSumOrMeanMat2Impl(Mat2 *dst, const Mat2 *src, uint32_t axis,
                                    int is_mean) {
  assert(dst != NULL && src != NULL);
  assert(axis <= 1u);
  if (axis == 0u) {
    assert(dst->rows == 1u && dst->cols == src->cols);
    if (src->cols == 0u)
      return;
    if (src->rows == 0u) {
      fillMat2(dst, 0.0f);
      return;
    }
    const uint32_t M = src->rows;
    const uint32_t N = src->cols;
    const uint64_t total_work = (uint64_t)M * (uint64_t)N;
    if (N < MAT2_REDUCE_TALL_MAX_COLS &&
        (src->row_stride != 1u || N < mat2ActiveThreads())) {
      uint32_t num_slots =
          reduceChooseSlots(M, total_work, MAT2_REDUCE_TALL_MAX_SLOTS);
      if (num_slots > 1u) {
        double partials[MAT2_REDUCE_TALL_MAX_SLOTS][MAT2_REDUCE_TALL_MAX_COLS];
        TallSumAxis0Ctx tctx = {src, num_slots, partials};
        mat2ParallelRowsChunked(num_slots, 1u, total_work,
                                MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                                reduceSumAxis0TallSlots, &tctx);
        const double denom = (double)M;
        for (uint32_t j = 0u; j < N; ++j) {
          double total = 0.0;
          for (uint32_t s = 0u; s < num_slots; ++s)
            total += partials[s][j];
          dst->data[(size_t)j * dst->col_stride] =
              is_mean ? (float)(total / denom) : (float)total;
        }
        return;
      }
    }
    ReduceAxisSumCtx ctx = {dst, src, is_mean};
    const uint32_t min_chunk = (src->row_stride == 1u)
                                   ? (M >= 128u ? 1u : 16u)
                                   : (N >= 512u ? 64u : 16u);
    mat2ParallelRowsChunked(N, min_chunk, total_work,
                            MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                            reduceSumAxis0Cols, &ctx);
  } else {
    assert(dst->rows == src->rows && dst->cols == 1u);
    if (src->rows == 0u)
      return;
    if (src->cols == 0u) {
      fillMat2(dst, 0.0f);
      return;
    }
    const uint64_t total_work = (uint64_t)src->rows * (uint64_t)src->cols;
    const uint32_t min_chunk = src->cols >= 128u ? 1u : 16u;
    ReduceAxisSumCtx ctx = {dst, src, is_mean};
    mat2ParallelRowsChunked(src->rows, min_chunk, total_work,
                            MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                            reduceSumAxis1Rows, &ctx);
  }
}

void reduceSumMat2(Mat2 *dst, const Mat2 *src, uint32_t axis) {
  reduceSumOrMeanMat2Impl(dst, src, axis, 0);
}

void reduceMeanMat2(Mat2 *dst, const Mat2 *src, uint32_t axis) {
  reduceSumOrMeanMat2Impl(dst, src, axis, 1);
}

// ================================ Axis Max ==================================

typedef struct {
  Mat2 *dst;
  const Mat2 *src;
} ReduceAxisMaxCtx;

static void reduceMaxAxis1Rows(void *context, uint32_t m0, uint32_t m1) {
  const ReduceAxisMaxCtx *ctx = (const ReduceAxisMaxCtx *)context;
  const Mat2 *src = ctx->src;
  Mat2 *dst = ctx->dst;
  const uint32_t N = src->cols;
  if (src->col_stride == 1u) {
    for (uint32_t i = m0; i < m1; ++i) {
      dst->data[(size_t)i * dst->row_stride] =
          mat2EwMax1D(src->data + (size_t)i * src->row_stride, N);
    }
  } else {
    for (uint32_t i = m0; i < m1; ++i) {
      dst->data[(size_t)i * dst->row_stride] = mat2EwMax1DStrided(
          src->data + (size_t)i * src->row_stride, N, src->col_stride);
    }
  }
}

static void reduceMaxAxis0Cols(void *context, uint32_t c0, uint32_t c1) {
  const ReduceAxisMaxCtx *ctx = (const ReduceAxisMaxCtx *)context;
  const Mat2 *src = ctx->src;
  Mat2 *dst = ctx->dst;
  mat2EwReduceColsMaxRange(dst->data, dst->col_stride, src->data, src->rows, c0,
                           c1, src->row_stride, src->col_stride);
}

typedef struct {
  const Mat2 *src;
  uint32_t num_slots;
  float (*partials)[MAT2_REDUCE_TALL_MAX_COLS];
} TallMaxAxis0Ctx;

static void reduceMaxAxis0TallSlots(void *context, uint32_t s0, uint32_t s1) {
  const TallMaxAxis0Ctx *ctx = (const TallMaxAxis0Ctx *)context;
  const Mat2 *src = ctx->src;
  const uint32_t M = src->rows;
  const uint32_t N = src->cols;
  const uint32_t ns = ctx->num_slots;
  for (uint32_t s = s0; s < s1; ++s) {
    uint32_t r0 = (uint32_t)(((uint64_t)s * M) / ns);
    uint32_t r1 = (uint32_t)(((uint64_t)(s + 1u) * M) / ns);
    float *best = ctx->partials[s];
    if (src->row_stride == 1u) {
      for (uint32_t j = 0u; j < N; ++j) {
        best[j] = mat2EwMax1D(src->data + (size_t)j * src->col_stride + r0,
                              (size_t)(r1 - r0));
      }
      continue;
    }
    const float *first = src->data + (size_t)r0 * src->row_stride;
    if (src->col_stride == 1u) {
      memcpy(best, first, (size_t)N * sizeof(float));
      if (r0 + 1u < r1) {
        mat2EwColMaxContiguous(best, src->data, N, r0 + 1u, r1,
                               src->row_stride);
      }
    } else {
      for (uint32_t j = 0u; j < N; ++j)
        best[j] = first[(size_t)j * src->col_stride];
      if (r0 + 1u < r1) {
        mat2EwColMaxStrided(best, src->data, N, r0 + 1u, r1, src->row_stride,
                            src->col_stride);
      }
    }
  }
}

void reduceMaxMat2(Mat2 *dst, const Mat2 *src, uint32_t axis) {
  assert(dst != NULL && src != NULL);
  assert(axis <= 1u);
  if (axis == 0u) {
    assert(src->rows > 0u);
    assert(dst->rows == 1u && dst->cols == src->cols);
    if (src->cols == 0u)
      return;
    const uint32_t M = src->rows;
    const uint32_t N = src->cols;
    const uint64_t total_work = (uint64_t)M * (uint64_t)N;
    if (N < MAT2_REDUCE_TALL_MAX_COLS &&
        (src->row_stride != 1u || N < mat2ActiveThreads())) {
      uint32_t num_slots =
          reduceChooseSlots(M, total_work, MAT2_REDUCE_TALL_MAX_SLOTS);
      if (num_slots > 1u) {
        float partials[MAT2_REDUCE_TALL_MAX_SLOTS][MAT2_REDUCE_TALL_MAX_COLS];
        TallMaxAxis0Ctx tctx = {src, num_slots, partials};
        mat2ParallelRowsChunked(num_slots, 1u, total_work,
                                MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                                reduceMaxAxis0TallSlots, &tctx);
        for (uint32_t j = 0u; j < N; ++j) {
          float best = partials[0][j];
          for (uint32_t s = 1u; s < num_slots; ++s) {
            float v = partials[s][j];
            if (best == best && (v > best || v != v))
              best = v;
          }
          dst->data[(size_t)j * dst->col_stride] = best;
        }
        return;
      }
    }
    ReduceAxisMaxCtx ctx = {dst, src};
    const uint32_t min_chunk = (src->row_stride == 1u)
                                   ? (M >= 128u ? 1u : 16u)
                                   : (N >= 512u ? 64u : 16u);
    mat2ParallelRowsChunked(N, min_chunk, total_work,
                            MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                            reduceMaxAxis0Cols, &ctx);
  } else {
    assert(src->cols > 0u);
    assert(dst->rows == src->rows && dst->cols == 1u);
    if (src->rows == 0u)
      return;
    const uint64_t total_work = (uint64_t)src->rows * (uint64_t)src->cols;
    const uint32_t min_chunk = src->cols >= 128u ? 1u : 16u;
    ReduceAxisMaxCtx ctx = {dst, src};
    mat2ParallelRowsChunked(src->rows, min_chunk, total_work,
                            MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                            reduceMaxAxis1Rows, &ctx);
  }
}

// =============================== Axis Argmax ================================

typedef struct {
  uint32_t *dst_indices;
  const Mat2 *src;
} ArgmaxAxisCtx;

static void argmaxAxis1Rows(void *context, uint32_t m0, uint32_t m1) {
  const ArgmaxAxisCtx *ctx = (const ArgmaxAxisCtx *)context;
  const Mat2 *src = ctx->src;
  uint32_t *dst = ctx->dst_indices;
  const uint32_t N = src->cols;
  if (src->col_stride == 1u) {
    for (uint32_t i = m0; i < m1; ++i)
      dst[i] = mat2EwArgmax1D(src->data + (size_t)i * src->row_stride, N);
  } else {
    for (uint32_t i = m0; i < m1; ++i) {
      dst[i] = mat2EwArgmax1DStrided(src->data + (size_t)i * src->row_stride, N,
                                     src->col_stride);
    }
  }
}

static void argmaxAxis0Cols(void *context, uint32_t c0, uint32_t c1) {
  const ArgmaxAxisCtx *ctx = (const ArgmaxAxisCtx *)context;
  const Mat2 *src = ctx->src;
  mat2EwReduceColsArgmaxRange(ctx->dst_indices, src->data, src->rows, c0, c1,
                              src->row_stride, src->col_stride);
}

typedef struct {
  const Mat2 *src;
  uint32_t num_slots;
  float (*best_partials)[MAT2_REDUCE_TALL_MAX_COLS];
  uint32_t (*idx_partials)[MAT2_REDUCE_TALL_MAX_COLS];
} TallArgmaxAxis0Ctx;

static void argmaxAxis0TallSlots(void *context, uint32_t s0, uint32_t s1) {
  const TallArgmaxAxis0Ctx *ctx = (const TallArgmaxAxis0Ctx *)context;
  const Mat2 *src = ctx->src;
  const uint32_t M = src->rows;
  const uint32_t N = src->cols;
  const uint32_t ns = ctx->num_slots;
  for (uint32_t s = s0; s < s1; ++s) {
    uint32_t r0 = (uint32_t)(((uint64_t)s * M) / ns);
    uint32_t r1 = (uint32_t)(((uint64_t)(s + 1u) * M) / ns);
    float *best = ctx->best_partials[s];
    uint32_t *idx = ctx->idx_partials[s];
    if (src->row_stride == 1u) {
      for (uint32_t j = 0u; j < N; ++j) {
        const float *col = src->data + (size_t)j * src->col_stride + r0;
        uint32_t local_idx = mat2EwArgmax1D(col, r1 - r0);
        best[j] = col[local_idx];
        idx[j] = r0 + local_idx;
      }
      continue;
    }
    const float *first = src->data + (size_t)r0 * src->row_stride;
    for (uint32_t j = 0u; j < N; ++j)
      idx[j] = r0;
    if (src->col_stride == 1u) {
      memcpy(best, first, (size_t)N * sizeof(float));
      if (r0 + 1u < r1) {
        mat2EwColArgmaxContiguous(best, idx, src->data, N, r0 + 1u, r1,
                                  src->row_stride);
      }
    } else {
      for (uint32_t j = 0u; j < N; ++j)
        best[j] = first[(size_t)j * src->col_stride];
      if (r0 + 1u < r1) {
        mat2EwColArgmaxStrided(best, idx, src->data, N, r0 + 1u, r1,
                               src->row_stride, src->col_stride);
      }
    }
  }
}

void argmaxMat2(uint32_t *dst_indices, const Mat2 *src, uint32_t axis) {
  assert(src != NULL);
  assert(axis <= 1u);
  if (axis == 0u) {
    assert(src->rows > 0u);
    if (src->cols == 0u)
      return;
    assert(dst_indices != NULL);
    const uint32_t M = src->rows;
    const uint32_t N = src->cols;
    const uint64_t total_work = (uint64_t)M * (uint64_t)N;
    if (N < MAT2_REDUCE_TALL_MAX_COLS &&
        (src->row_stride != 1u || N < mat2ActiveThreads())) {
      uint32_t num_slots =
          reduceChooseSlots(M, total_work, MAT2_REDUCE_TALL_MAX_SLOTS);
      if (num_slots > 1u) {
        float best_p[MAT2_REDUCE_TALL_MAX_SLOTS][MAT2_REDUCE_TALL_MAX_COLS];
        uint32_t idx_p[MAT2_REDUCE_TALL_MAX_SLOTS][MAT2_REDUCE_TALL_MAX_COLS];
        TallArgmaxAxis0Ctx tctx = {src, num_slots, best_p, idx_p};
        mat2ParallelRowsChunked(num_slots, 1u, total_work,
                                MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                                argmaxAxis0TallSlots, &tctx);
        for (uint32_t j = 0u; j < N; ++j) {
          float best = best_p[0][j];
          uint32_t idx = idx_p[0][j];
          for (uint32_t s = 1u; s < num_slots; ++s) {
            float v = best_p[s][j];
            if (best == best && (v > best || v != v)) {
              best = v;
              idx = idx_p[s][j];
            }
          }
          dst_indices[j] = idx;
        }
        return;
      }
    }
    ArgmaxAxisCtx ctx = {dst_indices, src};
    const uint32_t min_chunk = (src->row_stride == 1u)
                                   ? (M >= 128u ? 1u : 16u)
                                   : (N >= 512u ? 64u : 16u);
    mat2ParallelRowsChunked(N, min_chunk, total_work,
                            MAT2_ELEMENTWISE_THREAD_MIN_WORK, argmaxAxis0Cols,
                            &ctx);
  } else {
    assert(src->cols > 0u);
    if (src->rows == 0u)
      return;
    assert(dst_indices != NULL);
    const uint64_t total_work = (uint64_t)src->rows * (uint64_t)src->cols;
    const uint32_t min_chunk = src->cols >= 128u ? 1u : 16u;
    ArgmaxAxisCtx ctx = {dst_indices, src};
    mat2ParallelRowsChunked(src->rows, min_chunk, total_work,
                            MAT2_ELEMENTWISE_THREAD_MIN_WORK, argmaxAxis1Rows,
                            &ctx);
  }
}
