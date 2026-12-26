#include "utils.h"
#include "kernels/ew_kernel.h"
#include "runtime/parallel.h"
#include <assert.h>
#include <stddef.h>
#include <stdio.h>

void printMat3(const Mat3 *m) {
  for (uint32_t b = 0; b < m->batch; ++b) {
    printf("[batch %u]\n", b);
    Mat2 slice = sliceMat3(m, b);
    printMat2(&slice);
  }
}

Mat2 sliceMat3(const Mat3 *m, uint32_t b) {
  assert(m != NULL && b < m->batch);
  Mat2 s = {
      .rows = m->rows,
      .cols = m->cols,
      .row_stride = m->row_stride,
      .col_stride = m->col_stride,
      .data = m->data + (size_t)b * m->batch_stride,
  };
  return s;
}

Mat3 transposeMat3(const Mat3 *m) {
  assert(m != NULL);
  Mat3 t = {
      .batch = m->batch,
      .rows = m->cols,
      .cols = m->rows,
      .batch_stride = m->batch_stride,
      .row_stride = m->col_stride,
      .col_stride = m->row_stride,
      .data = m->data,
  };
  return t;
}

Mat3 permuteMat3(const Mat3 *m, uint32_t d0, uint32_t d1, uint32_t d2) {
  assert(m != NULL);
  assert(d0 < 3u && d1 < 3u && d2 < 3u);
  assert(d0 != d1 && d0 != d2 && d1 != d2);
  if (d0 >= 3u || d1 >= 3u || d2 >= 3u || d0 == d1 || d0 == d2 || d1 == d2)
    return *m;
  const uint32_t dims[3] = {m->batch, m->rows, m->cols};
  const uint32_t strides[3] = {m->batch_stride, m->row_stride, m->col_stride};
  Mat3 p = {
      .batch = dims[d0],
      .rows = dims[d1],
      .cols = dims[d2],
      .batch_stride = strides[d0],
      .row_stride = strides[d1],
      .col_stride = strides[d2],
      .data = m->data,
  };
  return p;
}

typedef struct {
  Mat3 *m;
  float value;
  uint32_t M;
  uint32_t N;
} FillMat3Context;

static void fillMat3FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const FillMat3Context *c = (const FillMat3Context *)context;
  const Mat3 *m = c->m;
  const uint32_t M = c->M;
  const uint32_t N = c->N;
  const int contig = (m->col_stride == 1);

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t rem = r1 - r;
    uint32_t step = rem < (M - i0) ? rem : (M - i0);
    uint32_t i1 = i0 + step;

    float *base = m->data + (size_t)b * m->batch_stride;
    if (contig) {
      mat2EwFillContiguous(base, c->value, N, i0, i1, m->row_stride);
    } else {
      mat2EwFillStrided(base, c->value, N, i0, i1, m->row_stride,
                        m->col_stride);
    }
    r += step;
  }
}

void fillMat3(Mat3 *m, float value) {
  assert(m != NULL);
  if (m->batch == 0 || m->rows == 0 || m->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)m->batch * m->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < m->batch; ++b) {
      Mat2 s = sliceMat3(m, b);
      fillMat2(&s, value);
    }
    return;
  }
  FillMat3Context fc = {m, value, m->rows, m->cols};
  uint32_t min_chunk = m->cols >= 128u ? 1u : 16u;
  mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_rows * m->cols,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, fillMat3FlatRows,
                          &fc);
}

static inline void initMat3BatchRows(const Mat3 *m, Mat3InitFn fn,
                                     void *user_ctx, uint32_t b, uint32_t i0,
                                     uint32_t i1) {
  float *batch_base = m->data + (size_t)b * m->batch_stride;
  const uint32_t N = m->cols;
  if (m->col_stride == 1) {
    for (uint32_t i = i0; i < i1; ++i) {
      float *row = batch_base + (size_t)i * m->row_stride;
      for (uint32_t j = 0; j < N; ++j)
        row[j] = fn(b, i, j, user_ctx);
    }
  } else {
    const uint32_t col_stride = m->col_stride;
    for (uint32_t i = i0; i < i1; ++i) {
      float *row = batch_base + (size_t)i * m->row_stride;
      for (uint32_t j = 0; j < N; ++j)
        row[(size_t)j * col_stride] = fn(b, i, j, user_ctx);
    }
  }
}

void initMat3(Mat3 *m, Mat3InitFn fn, void *ctx) {
  assert(m != NULL && fn != NULL);
  if (m->batch == 0 || m->rows == 0 || m->cols == 0)
    return;
  for (uint32_t b = 0; b < m->batch; ++b)
    initMat3BatchRows(m, fn, ctx, b, 0, m->rows);
}

typedef struct {
  Mat3 *m;
  Mat3InitFn fn;
  void *ctx;
  uint32_t M;
} InitMat3Context;

static void initMat3FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const InitMat3Context *c = (const InitMat3Context *)context;
  const Mat3 *m = c->m;
  const uint32_t M = c->M;

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t rem = r1 - r;
    uint32_t step = rem < (M - i0) ? rem : (M - i0);
    uint32_t i1 = i0 + step;
    initMat3BatchRows(m, c->fn, c->ctx, b, i0, i1);
    r += step;
  }
}

typedef struct {
  Mat3 *m;
  Mat3InitFn fn;
  void *ctx;
  uint32_t batch_idx;
} InitMat3SliceContext;

static void initMat3SliceRows(void *context, uint32_t i0, uint32_t i1) {
  const InitMat3SliceContext *c = (const InitMat3SliceContext *)context;
  initMat3BatchRows(c->m, c->fn, c->ctx, c->batch_idx, i0, i1);
}

void initMat3Parallel(Mat3 *m, Mat3InitFn fn, void *ctx) {
  assert(m != NULL && fn != NULL);
  if (m->batch == 0 || m->rows == 0 || m->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)m->batch * m->rows;
  uint32_t min_chunk = m->cols >= 128u ? 1u : 16u;
  if (total_rows > UINT32_MAX) {
    const uint64_t slice_work = (uint64_t)m->rows * m->cols;
    for (uint32_t b = 0; b < m->batch; ++b) {
      InitMat3SliceContext sc = {m, fn, ctx, b};
      mat2ParallelRowsChunked(m->rows, min_chunk, slice_work,
                              MAT2_INIT_THREAD_MIN_WORK, initMat3SliceRows,
                              &sc);
    }
    return;
  }
  InitMat3Context ic = {m, fn, ctx, m->rows};
  mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_rows * m->cols,
                          MAT2_INIT_THREAD_MIN_WORK, initMat3FlatRows, &ic);
}
