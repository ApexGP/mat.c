#include "utils.h"
#include "kernels/ew_kernel.h"
#include "runtime/parallel.h"
#include <assert.h>
#include <stddef.h>
#include <stdio.h>

void printMat2(const Mat2 *m) {
  for (uint32_t i = 0; i < m->rows; ++i) {
    const float *row = m->data + (size_t)i * m->row_stride;
    for (uint32_t j = 0; j < m->cols; ++j) {
      printf(" %6.4f", row[(size_t)j * m->col_stride]);
    }
    printf("\n");
  }
}

Mat2 transposeMat2(const Mat2 *m) {
  Mat2 t = {
      .rows = m->cols,
      .cols = m->rows,
      .row_stride = m->col_stride,
      .col_stride = m->row_stride,
      .data = m->data,
  };
  return t;
}

typedef struct {
  Mat2 *m;
  float value;
} FillMat2Context;

static void fillMat2Rows(void *context, uint32_t m0, uint32_t m1) {
  const FillMat2Context *c = (const FillMat2Context *)context;
  const Mat2 *m = c->m;
  if (m->col_stride == 1) {
    mat2EwFillContiguous(m->data, c->value, m->cols, m0, m1, m->row_stride);
  } else {
    mat2EwFillStrided(m->data, c->value, m->cols, m0, m1, m->row_stride,
                      m->col_stride);
  }
}

void fillMat2(Mat2 *m, float value) {
  assert(m != NULL);
  if (m->rows == 0 || m->cols == 0)
    return;
  FillMat2Context fc = {m, value};
  uint32_t min_chunk = m->cols >= 128u ? 1u : 16u;
  mat2ParallelRowsChunked(m->rows, min_chunk, (uint64_t)m->rows * m->cols,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, fillMat2Rows, &fc);
}

typedef struct {
  Mat2 *m;
  Mat2InitFn fn;
  void *ctx;
} InitMat2Context;

static void initMat2Rows(void *context, uint32_t m0, uint32_t m1) {
  const InitMat2Context *c = (const InitMat2Context *)context;
  const Mat2 *m = c->m;
  const Mat2InitFn fn = c->fn;
  void *user_ctx = c->ctx;
  const uint32_t cols = m->cols;
  if (m->col_stride == 1) {
    for (uint32_t i = m0; i < m1; ++i) {
      float *row = m->data + (size_t)i * m->row_stride;
      for (uint32_t j = 0; j < cols; ++j)
        row[j] = fn(i, j, user_ctx);
    }
  } else {
    const uint32_t col_stride = m->col_stride;
    for (uint32_t i = m0; i < m1; ++i) {
      float *row = m->data + (size_t)i * m->row_stride;
      for (uint32_t j = 0; j < cols; ++j)
        row[(size_t)j * col_stride] = fn(i, j, user_ctx);
    }
  }
}

void initMat2(Mat2 *m, Mat2InitFn fn, void *ctx) {
  assert(m != NULL && fn != NULL);
  if (m->rows == 0 || m->cols == 0)
    return;
  InitMat2Context ic = {m, fn, ctx};
  initMat2Rows(&ic, 0, m->rows);
}

void initMat2Parallel(Mat2 *m, Mat2InitFn fn, void *ctx) {
  assert(m != NULL && fn != NULL);
  if (m->rows == 0 || m->cols == 0)
    return;
  InitMat2Context ic = {m, fn, ctx};
  uint32_t min_chunk = m->cols >= 128u ? 1u : 16u;
  mat2ParallelRowsChunked(m->rows, min_chunk, (uint64_t)m->rows * m->cols,
                          MAT2_INIT_THREAD_MIN_WORK, initMat2Rows, &ic);
}
