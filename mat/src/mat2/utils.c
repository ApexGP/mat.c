#include "utils.h"
#include "kernels/ew_kernel.h"
#include "runtime/parallel.h"
#include <assert.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

Mat2 subMat2(const Mat2 *m, uint32_t row_off, uint32_t col_off, uint32_t rows,
             uint32_t cols) {
  assert(m != NULL);
  if (m == NULL) {
    Mat2 empty = {0, 0, 0, 0, NULL};
    return empty;
  }
  assert(row_off <= m->rows && rows <= m->rows - row_off);
  assert(col_off <= m->cols && cols <= m->cols - col_off);
  if (row_off > m->rows || rows > m->rows - row_off || col_off > m->cols ||
      cols > m->cols - col_off) {
    Mat2 empty = {0, 0, m->row_stride, m->col_stride, NULL};
    return empty;
  }
  float *data = m->data;
  if (rows > 0 && cols > 0) {
    size_t offset =
        (size_t)row_off * m->row_stride + (size_t)col_off * m->col_stride;
    if (offset > 0)
      data += offset;
  }
  Mat2 sub = {
      .rows = rows,
      .cols = cols,
      .row_stride = m->row_stride,
      .col_stride = m->col_stride,
      .data = data,
  };
  return sub;
}

typedef enum {
  COPY_MAT2_CONTIGUOUS,
  COPY_MAT2_TRANSPOSED,
  COPY_MAT2_STRIDED,
} CopyMat2Kind;

typedef struct {
  float *dst;
  const float *src;
  uint32_t N;
  uint32_t dst_row_stride;
  uint32_t dst_col_stride;
  uint32_t src_row_stride;
  uint32_t src_col_stride;
  CopyMat2Kind kind;
} CopyMat2Context;

static void copyMat2Rows(void *context, uint32_t m0, uint32_t m1) {
  const CopyMat2Context *c = (const CopyMat2Context *)context;
  switch (c->kind) {
  case COPY_MAT2_CONTIGUOUS:
    mat2EwCopyContiguous(c->dst, c->src, c->N, m0, m1, c->dst_row_stride,
                         c->src_row_stride);
    break;
  case COPY_MAT2_TRANSPOSED:
    mat2EwCopyTransposed(c->dst, c->src, c->N, m0, m1, c->dst_row_stride,
                         c->dst_col_stride, c->src_row_stride,
                         c->src_col_stride);
    break;
  case COPY_MAT2_STRIDED:
    mat2EwCopyStrided(c->dst, c->src, c->N, m0, m1, c->dst_row_stride,
                      c->dst_col_stride, c->src_row_stride, c->src_col_stride);
    break;
  }
}

static void copyMat2ColMajorCols(void *context, uint32_t j0, uint32_t j1) {
  const CopyMat2Context *c = (const CopyMat2Context *)context;
  const uint32_t M = c->N; // stores row count M for column-parallel dispatch
  if (j0 >= j1 || M == 0)
    return;
  if (c->dst_col_stride == M && c->src_col_stride == M) {
    size_t count = (size_t)(j1 - j0) * (size_t)M;
    memcpy(c->dst + (size_t)j0 * M, c->src + (size_t)j0 * M,
           count * sizeof(*c->dst));
    return;
  }
  const size_t col_bytes = (size_t)M * sizeof(*c->dst);
  for (uint32_t j = j0; j < j1; ++j) {
    memcpy(c->dst + (size_t)j * c->dst_col_stride,
           c->src + (size_t)j * c->src_col_stride, col_bytes);
  }
}

static void copyMat2Disjoint(Mat2 *dst, const Mat2 *src) {
  const uint32_t M = src->rows;
  const uint32_t N = src->cols;
  if (dst->row_stride == 1 && src->row_stride == 1 &&
      !(dst->col_stride == 1 && src->col_stride == 1)) {
    CopyMat2Context cc = {
        .dst = dst->data,
        .src = src->data,
        .N = M,
        .dst_row_stride = 1,
        .dst_col_stride = dst->col_stride,
        .src_row_stride = 1,
        .src_col_stride = src->col_stride,
        .kind = COPY_MAT2_CONTIGUOUS,
    };
    uint32_t min_chunk = M >= 128u ? 1u : 16u;
    mat2ParallelRowsChunked(N, min_chunk, (uint64_t)M * N,
                            MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                            copyMat2ColMajorCols, &cc);
    return;
  }
  CopyMat2Kind kind;
  uint32_t min_chunk;
  if (dst->col_stride == 1 && src->col_stride == 1) {
    kind = COPY_MAT2_CONTIGUOUS;
    min_chunk = N >= 128u ? 1u : 16u;
  } else if ((dst->col_stride == 1 && src->row_stride == 1) ||
             (dst->row_stride == 1 && src->col_stride == 1)) {
    kind = COPY_MAT2_TRANSPOSED;
    min_chunk = 32u;
  } else {
    kind = COPY_MAT2_STRIDED;
    min_chunk = N >= 128u ? 1u : 16u;
  }
  CopyMat2Context cc = {
      .dst = dst->data,
      .src = src->data,
      .N = N,
      .dst_row_stride = dst->row_stride,
      .dst_col_stride = dst->col_stride,
      .src_row_stride = src->row_stride,
      .src_col_stride = src->col_stride,
      .kind = kind,
  };
  mat2ParallelRowsChunked(M, min_chunk, (uint64_t)M * N,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, copyMat2Rows, &cc);
}

static void copyMat2InPlaceSquareTranspose(float *p, uint32_t N, uint32_t rs,
                                           uint32_t cs) {
  if (rs == 1 && cs != 1) {
    uint32_t t = rs;
    rs = cs;
    cs = t;
  }
  if (cs == 1) {
    float tile_a[32][33];
    float tile_b[32][33];
    for (uint32_t ib = 0; ib < N;) {
      const uint32_t bi = (N - ib) < 32u ? (N - ib) : 32u;
      for (uint32_t ii = 0; ii < bi; ++ii) {
        float *row_i = p + (size_t)(ib + ii) * rs;
        for (uint32_t jj = ii + 1u; jj < bi; ++jj) {
          float *row_j = p + (size_t)(ib + jj) * rs;
          float tmp = row_i[ib + jj];
          row_i[ib + jj] = row_j[ib + ii];
          row_j[ib + ii] = tmp;
        }
      }
      for (uint32_t jb = ib + bi; jb < N;) {
        const uint32_t bj = (N - jb) < 32u ? (N - jb) : 32u;
        for (uint32_t ii = 0; ii < bi; ++ii) {
          const float *src_a = p + (size_t)(ib + ii) * rs + jb;
          for (uint32_t jj = 0; jj < bj; ++jj)
            tile_a[ii][jj] = src_a[jj];
        }
        for (uint32_t jj = 0; jj < bj; ++jj) {
          const float *src_b = p + (size_t)(jb + jj) * rs + ib;
          for (uint32_t ii = 0; ii < bi; ++ii)
            tile_b[jj][ii] = src_b[ii];
        }
        for (uint32_t ii = 0; ii < bi; ++ii) {
          float *dst_a = p + (size_t)(ib + ii) * rs + jb;
          for (uint32_t jj = 0; jj < bj; ++jj)
            dst_a[jj] = tile_b[jj][ii];
        }
        for (uint32_t jj = 0; jj < bj; ++jj) {
          float *dst_b = p + (size_t)(jb + jj) * rs + ib;
          for (uint32_t ii = 0; ii < bi; ++ii)
            dst_b[ii] = tile_a[ii][jj];
        }
        jb += bj;
      }
      ib += bi;
    }
    return;
  }

  for (uint32_t ib = 0; ib < N;) {
    const uint32_t bi = (N - ib) < 32u ? (N - ib) : 32u;
    for (uint32_t ii = 0; ii < bi; ++ii) {
      const uint32_t i = ib + ii;
      for (uint32_t jj = ii + 1u; jj < bi; ++jj) {
        const uint32_t j = ib + jj;
        float *a = p + (size_t)i * rs + (size_t)j * cs;
        float *b = p + (size_t)j * rs + (size_t)i * cs;
        float tmp = *a;
        *a = *b;
        *b = tmp;
      }
    }
    for (uint32_t jb = ib + bi; jb < N;) {
      const uint32_t bj = (N - jb) < 32u ? (N - jb) : 32u;
      for (uint32_t ii = 0; ii < bi; ++ii) {
        const uint32_t i = ib + ii;
        for (uint32_t jj = 0; jj < bj; ++jj) {
          const uint32_t j = jb + jj;
          float *a = p + (size_t)i * rs + (size_t)j * cs;
          float *b = p + (size_t)j * rs + (size_t)i * cs;
          float tmp = *a;
          *a = *b;
          *b = tmp;
        }
      }
      jb += bj;
    }
    ib += bi;
  }
}

void copyMat2(Mat2 *dst, const Mat2 *src) {
  assert(dst != NULL && src != NULL);
  if (dst == NULL || src == NULL)
    return;
  assert(src->rows <= dst->rows && src->cols <= dst->cols);
  if (src->rows > dst->rows || src->cols > dst->cols)
    return;

  const uint32_t M = src->rows;
  const uint32_t N = src->cols;
  if (M == 0 || N == 0)
    return;

  assert(dst->data != NULL && src->data != NULL);
  if (dst->data == NULL || src->data == NULL)
    return;

  // Exact self-copy fast no-op.
  if (dst->data == src->data &&
      (M == 1 || dst->row_stride == src->row_stride) &&
      (N == 1 || dst->col_stride == src->col_stride)) {
    return;
  }

  // Span both views over `M x N` (the actually accessed top-left region) so a
  // smaller copy into a sub-region of the same parent buffer is recognized as
  // disjoint when `dst`'s unused tail overlaps `src`.
  uint64_t dst_max_off = 0;
  uint64_t src_max_off = 0;
  int dst_off_ok =
      mat2_add_u64_checked((uint64_t)(M - 1u) * dst->row_stride,
                           (uint64_t)(N - 1u) * dst->col_stride, &dst_max_off);
  int src_off_ok =
      mat2_add_u64_checked((uint64_t)(M - 1u) * src->row_stride,
                           (uint64_t)(N - 1u) * src->col_stride, &src_max_off);
  uintptr_t dst_lo = 0, dst_hi = 0, src_lo = 0, src_hi = 0;
  int disjoint = dst_off_ok && src_off_ok &&
                 mat2_byte_span(dst->data, dst_max_off, &dst_lo, &dst_hi) &&
                 mat2_byte_span(src->data, src_max_off, &src_lo, &src_hi) &&
                 (dst_hi <= src_lo || src_hi <= dst_lo);

  if (disjoint) {
    copyMat2Disjoint(dst, src);
    return;
  }

  // Overlapping path 1: square in-place transpose (zero heap allocation).
  if (M == N && dst->data == src->data && dst->row_stride == src->col_stride &&
      dst->col_stride == src->row_stride) {
    copyMat2InPlaceSquareTranspose(dst->data, N, dst->row_stride,
                                   dst->col_stride);
    return;
  }

  // Overlapping path 2a: same-stride contiguous-row shift (zero allocation).
  if (dst->col_stride == 1 && src->col_stride == 1 &&
      (M == 1 ||
       (dst->row_stride == src->row_stride && N <= src->row_stride))) {
    if (M == 1 || (dst->row_stride == N && src->row_stride == N)) {
      memmove(dst->data, src->data, (size_t)M * (size_t)N * sizeof(float));
      return;
    }
    const uint32_t rs = src->row_stride;
    const size_t row_bytes = (size_t)N * sizeof(float);
    if ((uintptr_t)dst->data < (uintptr_t)src->data) {
      for (uint32_t i = 0; i < M; ++i)
        memmove(dst->data + (size_t)i * rs, src->data + (size_t)i * rs,
                row_bytes);
    } else {
      for (uint32_t i = M; i-- > 0;)
        memmove(dst->data + (size_t)i * rs, src->data + (size_t)i * rs,
                row_bytes);
    }
    return;
  }

  // Overlapping path 2b: same-stride col-major shift (zero allocation).
  if (dst->row_stride == 1 && src->row_stride == 1 &&
      (N == 1 ||
       (dst->col_stride == src->col_stride && M <= src->col_stride))) {
    if (N == 1 || (dst->col_stride == M && src->col_stride == M)) {
      memmove(dst->data, src->data, (size_t)M * (size_t)N * sizeof(float));
      return;
    }
    const uint32_t cs = src->col_stride;
    const size_t col_bytes = (size_t)M * sizeof(float);
    if ((uintptr_t)dst->data < (uintptr_t)src->data) {
      for (uint32_t j = 0; j < N; ++j)
        memmove(dst->data + (size_t)j * cs, src->data + (size_t)j * cs,
                col_bytes);
    } else {
      for (uint32_t j = N; j-- > 0;)
        memmove(dst->data + (size_t)j * cs, src->data + (size_t)j * cs,
                col_bytes);
    }
    return;
  }

  // Overlapping path 3: general complex overlap -> snapshot into temp buffer.
  const uint64_t total_elems = (uint64_t)M * (uint64_t)N;
  float stack_tmp[1024];
  float *tmp = stack_tmp;
  int heap_alloc = 0;
  if (total_elems > 1024u) {
    if (total_elems > (uint64_t)(SIZE_MAX / sizeof(float))) {
      assert(total_elems <= (uint64_t)(SIZE_MAX / sizeof(float)));
      return;
    }
    tmp = (float *)malloc((size_t)total_elems * sizeof(float));
    assert(tmp != NULL);
    if (tmp == NULL)
      return;
    heap_alloc = 1;
  }
  Mat2 tmp_view = {
      .rows = M,
      .cols = N,
      .row_stride = N,
      .col_stride = 1,
      .data = tmp,
  };
  copyMat2Disjoint(&tmp_view, src);
  copyMat2Disjoint(dst, &tmp_view);
  if (heap_alloc)
    free(tmp);
}

void copySubMat2(Mat2 *dst, uint32_t dst_row, uint32_t dst_col, const Mat2 *src,
                 uint32_t src_row, uint32_t src_col, uint32_t rows,
                 uint32_t cols) {
  assert(dst != NULL && src != NULL);
  if (dst == NULL || src == NULL)
    return;
  assert(dst_row <= dst->rows && rows <= dst->rows - dst_row);
  assert(dst_col <= dst->cols && cols <= dst->cols - dst_col);
  assert(src_row <= src->rows && rows <= src->rows - src_row);
  assert(src_col <= src->cols && cols <= src->cols - src_col);
  if (dst_row > dst->rows || rows > dst->rows - dst_row ||
      dst_col > dst->cols || cols > dst->cols - dst_col ||
      src_row > src->rows || rows > src->rows - src_row ||
      src_col > src->cols || cols > src->cols - src_col) {
    return;
  }
  if (rows == 0 || cols == 0)
    return;
  Mat2 s = subMat2(src, src_row, src_col, rows, cols);
  Mat2 d = subMat2(dst, dst_row, dst_col, rows, cols);
  copyMat2(&d, &s);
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
