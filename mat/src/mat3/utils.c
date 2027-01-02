#include "utils.h"
#include "internal.h"
#include "kernels/ew_kernel.h"
#include "runtime/parallel.h"
#include <assert.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void printMat3(const Mat3 *m) {
  if (m == NULL)
    return;
  if (m->batch > 0u && m->rows > 0u && m->cols > 0u) {
    assert(m->data != NULL);
    if (m->data == NULL)
      return;
  }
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
      .data = m->data,
  };
  // Empty views (and NULL-backed views under -DNDEBUG) must not perform
  // pointer arithmetic, including NULL + 0 (Clang UBSan pointer-overflow).
  if (s.data != NULL && s.rows > 0u && s.cols > 0u && b > 0u) {
    s.data += (size_t)b * m->batch_stride;
  }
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

Mat3 subMat3(const Mat3 *m, uint32_t batch_off, uint32_t row_off,
             uint32_t col_off, uint32_t batch, uint32_t rows, uint32_t cols) {
  assert(m != NULL);
  if (m == NULL) {
    Mat3 empty = {0, 0, 0, 0, 0, 0, NULL};
    return empty;
  }
  assert(batch_off <= m->batch && batch <= m->batch - batch_off);
  assert(row_off <= m->rows && rows <= m->rows - row_off);
  assert(col_off <= m->cols && cols <= m->cols - col_off);
  if (batch_off > m->batch || batch > m->batch - batch_off ||
      row_off > m->rows || rows > m->rows - row_off || col_off > m->cols ||
      cols > m->cols - col_off) {
    Mat3 empty = {0, 0, 0, m->batch_stride, m->row_stride, m->col_stride, NULL};
    return empty;
  }
  float *data = m->data;
  if (batch > 0u && rows > 0u && cols > 0u) {
    assert(m->data != NULL);
    if (m->data == NULL) {
      Mat3 empty = {0, 0, 0, 1, 1, 1, NULL};
      return empty;
    }
    size_t offset = (size_t)batch_off * m->batch_stride +
                    (size_t)row_off * m->row_stride +
                    (size_t)col_off * m->col_stride;
    if (offset > 0u)
      data += offset;
  }
  Mat3 sub = {
      .batch = batch,
      .rows = rows,
      .cols = cols,
      .batch_stride = m->batch_stride,
      .row_stride = m->row_stride,
      .col_stride = m->col_stride,
      .data = data,
  };
  return sub;
}

typedef enum {
  COPY_MAT3_PACKED,
  COPY_MAT3_CONTIGUOUS,
  COPY_MAT3_COL_MAJOR,
  COPY_MAT3_TRANSPOSED,
  COPY_MAT3_STRIDED,
} CopyMat3Kind;

typedef struct {
  float *dst;
  const float *src;
  uint32_t M;
  uint32_t N;
  uint32_t dst_batch_stride;
  uint32_t dst_row_stride;
  uint32_t dst_col_stride;
  uint32_t src_batch_stride;
  uint32_t src_row_stride;
  uint32_t src_col_stride;
  CopyMat3Kind kind;
  int use_nt;
} CopyMat3Context;

static void copyMat3TransposedBatches(void *context, uint32_t b0, uint32_t b1) {
  const CopyMat3Context *c = (const CopyMat3Context *)context;
  for (uint32_t b = b0; b < b1; ++b) {
    float *db = c->dst + (size_t)b * c->dst_batch_stride;
    const float *sb = c->src + (size_t)b * c->src_batch_stride;
    mat2EwCopyTransposed(db, sb, c->N, 0u, c->M, c->dst_row_stride,
                         c->dst_col_stride, c->src_row_stride,
                         c->src_col_stride, c->use_nt);
  }
}

static void copyMat3FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const CopyMat3Context *c = (const CopyMat3Context *)context;
  const uint32_t M = c->M;
  const uint32_t N = c->N;

  if (c->kind == COPY_MAT3_PACKED) {
    mat2EwCopyContiguous(c->dst, c->src, N, r0, r1, N, N, c->use_nt);
    return;
  }

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t rem = r1 - r;
    uint32_t step = rem < (M - i0) ? rem : (M - i0);
    uint32_t i1 = i0 + step;

    float *db = c->dst + (size_t)b * c->dst_batch_stride;
    const float *sb = c->src + (size_t)b * c->src_batch_stride;
    switch (c->kind) {
    case COPY_MAT3_CONTIGUOUS:
      mat2EwCopyContiguous(db, sb, N, i0, i1, c->dst_row_stride,
                           c->src_row_stride, c->use_nt);
      break;
    case COPY_MAT3_COL_MAJOR:
      mat2EwCopyColMajor(db, sb, N, i0, i1, c->dst_col_stride,
                         c->src_col_stride);
      break;
    case COPY_MAT3_TRANSPOSED:
      mat2EwCopyTransposed(db, sb, N, i0, i1, c->dst_row_stride,
                           c->dst_col_stride, c->src_row_stride,
                           c->src_col_stride, c->use_nt);
      break;
    case COPY_MAT3_STRIDED:
      mat2EwCopyStrided(db, sb, N, i0, i1, c->dst_row_stride, c->dst_col_stride,
                        c->src_row_stride, c->src_col_stride);
      break;
    case COPY_MAT3_PACKED:
      break;
    }
    r += step;
  }
}

static void copyMat3Disjoint(Mat3 *dst, const Mat3 *src) {
  const uint32_t B = src->batch;
  const uint32_t M = src->rows;
  const uint32_t N = src->cols;
  const uint64_t total_rows = (uint64_t)B * M;

  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < B; ++b) {
      Mat2 ds = sliceMat3(dst, b);
      Mat2 ss = sliceMat3(src, b);
      copyMat2(&ds, &ss);
    }
    return;
  }

  CopyMat3Kind kind;
  uint32_t min_chunk;
  if (dst->col_stride == 1 && src->col_stride == 1) {
    if ((M == 1 || (dst->row_stride == N && src->row_stride == N)) &&
        (B == 1 || (dst->batch_stride == (uint64_t)M * N &&
                    src->batch_stride == (uint64_t)M * N))) {
      kind = COPY_MAT3_PACKED;
    } else {
      kind = COPY_MAT3_CONTIGUOUS;
    }
    min_chunk = N >= 128u ? 1u : 16u;
  } else if (dst->row_stride == 1 && src->row_stride == 1) {
    kind = COPY_MAT3_COL_MAJOR;
    min_chunk = 32u;
  } else if ((dst->col_stride == 1 && src->row_stride == 1) ||
             (dst->row_stride == 1 && src->col_stride == 1)) {
    kind = COPY_MAT3_TRANSPOSED;
    min_chunk = 32u;
  } else {
    kind = COPY_MAT3_STRIDED;
    min_chunk = N >= 128u ? 1u : 16u;
  }

  const uint64_t total_work =
      total_rows <= UINT64_MAX / N ? total_rows * N : UINT64_MAX;
  int use_nt = 0;
  if (kind == COPY_MAT3_TRANSPOSED) {
    use_nt = (total_work >= MAT2_TRANSPOSE_NT_MIN_WORK);
  } else if (kind == COPY_MAT3_PACKED ||
             (kind == COPY_MAT3_CONTIGUOUS &&
              (uint64_t)M * (uint64_t)N >= MAT2_EW_SLICE_NT_MIN_ELEMS)) {
    use_nt = mat2EwShouldUseNt(total_work, MAT2_EW_COPY_NT_MIN_WORK);
  }
  CopyMat3Context cc = {
      .dst = dst->data,
      .src = src->data,
      .M = M,
      .N = N,
      .dst_batch_stride = dst->batch_stride,
      .dst_row_stride = dst->row_stride,
      .dst_col_stride = dst->col_stride,
      .src_batch_stride = src->batch_stride,
      .src_row_stride = src->row_stride,
      .src_col_stride = src->col_stride,
      .kind = kind,
      .use_nt = use_nt,
  };
  if (kind == COPY_MAT3_TRANSPOSED && B >= mat2ActiveThreads()) {
    mat2ParallelRowsChunked(B, 1u, total_work, MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                            copyMat3TransposedBatches, &cc);
    return;
  }
  mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_work,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, copyMat3FlatRows,
                          &cc);
}

typedef struct {
  Mat3 *dst;
  const Mat3 *src;
  float *scratch;
  uint32_t slots;
} CopyMat3SlicesContext;

static void copyMat3DisjointSlices(void *context, uint32_t b0, uint32_t b1) {
  const CopyMat3SlicesContext *c = (const CopyMat3SlicesContext *)context;
  for (uint32_t b = b0; b < b1; ++b) {
    Mat2 ds = sliceMat3(c->dst, b);
    Mat2 ss = sliceMat3(c->src, b);
    copyMat2(&ds, &ss);
  }
}

// Each task owns one packed slice for its entire batch range. No worker
// needs to allocate after another worker has begun writing the destination.
static void copyMat3SnapshotSlices(void *context, uint32_t s0, uint32_t s1) {
  const CopyMat3SlicesContext *c = (const CopyMat3SlicesContext *)context;
  const uint32_t B = c->src->batch, M = c->src->rows, N = c->src->cols;
  const size_t slice_elems = (size_t)M * (size_t)N;
  for (uint32_t slot = s0; slot < s1; ++slot) {
    Mat2 tmp = {M, N, N, 1, c->scratch + (size_t)slot * slice_elems};
    uint32_t b0 = (uint32_t)((uint64_t)slot * B / c->slots);
    uint32_t b1 = (uint32_t)((uint64_t)(slot + 1u) * B / c->slots);
    for (uint32_t b = b0; b < b1; ++b) {
      Mat2 ds = sliceMat3(c->dst, b);
      Mat2 ss = sliceMat3(c->src, b);
      copyMat2(&tmp, &ss);
      copyMat2(&ds, &tmp);
    }
  }
}

void copyMat3(Mat3 *dst, const Mat3 *src) {
  mat3CopyWithAllocator(dst, src, malloc);
}

void mat3CopyWithAllocator(Mat3 *dst, const Mat3 *src,
                           void *(*allocate)(size_t)) {
  assert(dst != NULL && src != NULL);
  if (dst == NULL || src == NULL)
    return;
  assert(src->batch <= dst->batch && src->rows <= dst->rows &&
         src->cols <= dst->cols);
  if (src->batch > dst->batch || src->rows > dst->rows || src->cols > dst->cols)
    return;

  const uint32_t B = src->batch;
  const uint32_t M = src->rows;
  const uint32_t N = src->cols;
  if (B == 0 || M == 0 || N == 0)
    return;

  assert(dst->data != NULL && src->data != NULL);
  if (dst->data == NULL || src->data == NULL)
    return;

  // Exact self-copy fast no-op.
  if (dst->data == src->data &&
      (B == 1 || dst->batch_stride == src->batch_stride) &&
      (M == 1 || dst->row_stride == src->row_stride) &&
      (N == 1 || dst->col_stride == src->col_stride)) {
    return;
  }

  // Span both views over `B x M x N` (the accessed leading sub-region).
  uint64_t dst_rc_off = 0, dst_max_off = 0;
  uint64_t src_rc_off = 0, src_max_off = 0;
  int dst_off_ok =
      mat2_add_u64_checked((uint64_t)(M - 1u) * dst->row_stride,
                           (uint64_t)(N - 1u) * dst->col_stride, &dst_rc_off) &&
      mat2_add_u64_checked(dst_rc_off, (uint64_t)(B - 1u) * dst->batch_stride,
                           &dst_max_off);
  int src_off_ok =
      mat2_add_u64_checked((uint64_t)(M - 1u) * src->row_stride,
                           (uint64_t)(N - 1u) * src->col_stride, &src_rc_off) &&
      mat2_add_u64_checked(src_rc_off, (uint64_t)(B - 1u) * src->batch_stride,
                           &src_max_off);

  uintptr_t dst_lo = 0, dst_hi = 0, src_lo = 0, src_hi = 0;
  int disjoint = dst_off_ok && src_off_ok &&
                 mat2_byte_span(dst->data, dst_max_off, &dst_lo, &dst_hi) &&
                 mat2_byte_span(src->data, src_max_off, &src_lo, &src_hi) &&
                 (dst_hi <= src_lo || src_hi <= dst_lo);

  if (disjoint) {
    copyMat3Disjoint(dst, src);
    return;
  }

  // Single-batch overlapping view reduces directly to 2-D
  // `mat2CopyWithAllocator`.
  if (B == 1u) {
    Mat2 ds = sliceMat3(dst, 0u);
    Mat2 ss = sliceMat3(src, 0u);
    mat2CopyWithAllocator(&ds, &ss, allocate);
    return;
  }

  // Overlapping path 1: same-stride contiguous-row 3-D shift (zero allocation).
  if (dst->col_stride == 1 && src->col_stride == 1 &&
      dst->batch_stride == src->batch_stride &&
      (M == 1 ? (N <= src->batch_stride)
              : (dst->row_stride == src->row_stride && N <= src->row_stride &&
                 (uint64_t)M * src->row_stride <= src->batch_stride))) {
    const uint32_t bs = src->batch_stride;
    const uint32_t rs = src->row_stride;
    if ((M == 1 || rs == N) && (uint64_t)M * N == bs) {
      const uint64_t bm = (uint64_t)B * M;
      if (bm <= (uint64_t)(SIZE_MAX / sizeof(float)) / N) {
        memmove(dst->data, src->data, (size_t)(bm * N) * sizeof(float));
        return;
      }
    }
    const size_t row_bytes = (size_t)N * sizeof(float);
    if ((uintptr_t)dst->data < (uintptr_t)src->data) {
      for (uint32_t b = 0; b < B; ++b) {
        float *db = dst->data + (size_t)b * bs;
        const float *sb = src->data + (size_t)b * bs;
        for (uint32_t i = 0; i < M; ++i)
          memmove(db + (size_t)i * rs, sb + (size_t)i * rs, row_bytes);
      }
    } else {
      for (uint32_t b = B; b-- > 0;) {
        float *db = dst->data + (size_t)b * bs;
        const float *sb = src->data + (size_t)b * bs;
        for (uint32_t i = M; i-- > 0;)
          memmove(db + (size_t)i * rs, sb + (size_t)i * rs, row_bytes);
      }
    }
    return;
  }

  // Overlapping path 2: disjoint-slice same-base views (e.g. batched in-place
  // square transpose). Each slice stays within [b * bs, (b + 1) * bs), so
  // delegating slice-by-slice to `copyMat2` is exact and avoids a full 3-D
  // temp buffer. Parallelize across batches when enough slices exist or when
  // individual slices are too small to saturate the pool; otherwise let each
  // large slice parallelize internally inside `copyMat2`.
  if (dst->data == src->data && dst->batch_stride == src->batch_stride &&
      dst_off_ok && src_off_ok && dst_rc_off < dst->batch_stride &&
      src_rc_off < src->batch_stride) {
    const uint64_t slice_work = (uint64_t)M * (uint64_t)N;
    const uint64_t total_work =
        slice_work <= UINT64_MAX / B ? slice_work * B : UINT64_MAX;
    const int transpose = M == N && dst->row_stride == src->col_stride &&
                          dst->col_stride == src->row_stride;
    CopyMat3SlicesContext sc = {dst, src, NULL, 1u};
    if (!transpose && slice_work > MAT_COPY_STACK_FLOATS) {
      // Independent per-slice allocations could leave earlier batches
      // modified on OOM. Reserve all concurrent scratch before the first write.
      if (total_work >= MAT2_ELEMENTWISE_THREAD_MIN_WORK) {
        const uint32_t threads = mat2ActiveThreads();
        if (threads > 1u &&
            (slice_work < MAT2_ELEMENTWISE_THREAD_MIN_WORK || B >= threads))
          sc.slots = B < threads ? B : threads;
      }
      if (slice_work > (uint64_t)(SIZE_MAX / sizeof(float)) / sc.slots)
        return;
      sc.scratch = allocate != NULL
                       ? (float *)allocate((size_t)slice_work *
                                           (size_t)sc.slots * sizeof(float))
                       : NULL;
      if (sc.scratch == NULL)
        return;
      mat2ParallelRowsChunked(sc.slots, 1u, total_work,
                              MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                              copyMat3SnapshotSlices, &sc);
      free(sc.scratch);
    } else if (slice_work < MAT2_ELEMENTWISE_THREAD_MIN_WORK ||
               B >= mat2ActiveThreads()) {
      mat2ParallelRowsChunked(B, 1u, total_work,
                              MAT2_ELEMENTWISE_THREAD_MIN_WORK,
                              copyMat3DisjointSlices, &sc);
    } else {
      copyMat3DisjointSlices(&sc, 0u, B);
    }
    return;
  }

  // Overlapping path 3: general complex 3-D overlap -> snapshot via temp
  // buffer.
  const uint64_t bm = (uint64_t)B * (uint64_t)M;
  if (bm > (uint64_t)(SIZE_MAX / sizeof(float)) / (uint64_t)N) {
    assert(bm <= (uint64_t)(SIZE_MAX / sizeof(float)) / (uint64_t)N);
    return;
  }
  const size_t total_elems = (size_t)(bm * (uint64_t)N);
  float stack_tmp[MAT_COPY_STACK_FLOATS];
  float *tmp = stack_tmp;
  int heap_alloc = 0;
  if (total_elems > MAT_COPY_STACK_FLOATS) {
    tmp = allocate != NULL ? (float *)allocate(total_elems * sizeof(float))
                           : NULL;
    if (tmp == NULL)
      return;
    heap_alloc = 1;
  }

  const uint64_t slice_elems = (uint64_t)M * (uint64_t)N;
  if (slice_elems <= UINT32_MAX) {
    Mat3 tmp_view = {
        .batch = B,
        .rows = M,
        .cols = N,
        .batch_stride = (uint32_t)slice_elems,
        .row_stride = N,
        .col_stride = 1,
        .data = tmp,
    };
    copyMat3Disjoint(&tmp_view, src);
    copyMat3Disjoint(dst, &tmp_view);
  } else {
    for (uint32_t b = 0; b < B; ++b) {
      Mat2 ss = sliceMat3(src, b);
      Mat2 ts = {M, N, N, 1, tmp + (size_t)b * (size_t)slice_elems};
      copyMat2(&ts, &ss);
    }
    for (uint32_t b = 0; b < B; ++b) {
      Mat2 ds = sliceMat3(dst, b);
      Mat2 ts = {M, N, N, 1, tmp + (size_t)b * (size_t)slice_elems};
      copyMat2(&ds, &ts);
    }
  }
  if (heap_alloc)
    free(tmp);
}

void copySubMat3(Mat3 *dst, uint32_t dst_batch, uint32_t dst_row,
                 uint32_t dst_col, const Mat3 *src, uint32_t src_batch,
                 uint32_t src_row, uint32_t src_col, uint32_t batch,
                 uint32_t rows, uint32_t cols) {
  assert(dst != NULL && src != NULL);
  if (dst == NULL || src == NULL)
    return;
  assert(dst_batch <= dst->batch && batch <= dst->batch - dst_batch);
  assert(dst_row <= dst->rows && rows <= dst->rows - dst_row);
  assert(dst_col <= dst->cols && cols <= dst->cols - dst_col);
  assert(src_batch <= src->batch && batch <= src->batch - src_batch);
  assert(src_row <= src->rows && rows <= src->rows - src_row);
  assert(src_col <= src->cols && cols <= src->cols - src_col);
  if (dst_batch > dst->batch || batch > dst->batch - dst_batch ||
      dst_row > dst->rows || rows > dst->rows - dst_row ||
      dst_col > dst->cols || cols > dst->cols - dst_col ||
      src_batch > src->batch || batch > src->batch - src_batch ||
      src_row > src->rows || rows > src->rows - src_row ||
      src_col > src->cols || cols > src->cols - src_col) {
    return;
  }
  if (batch == 0 || rows == 0 || cols == 0)
    return;
  assert(dst->data != NULL && src->data != NULL);
  if (dst->data == NULL || src->data == NULL) {
    return;
  }
  Mat3 s = subMat3(src, src_batch, src_row, src_col, batch, rows, cols);
  Mat3 d = subMat3(dst, dst_batch, dst_row, dst_col, batch, rows, cols);
  copyMat3(&d, &s);
}

typedef struct {
  Mat3 *m;
  float value;
  uint32_t M;
  uint32_t N;
  int packed;
  int use_nt;
} FillMat3Context;

static void fillMat3FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const FillMat3Context *c = (const FillMat3Context *)context;
  const Mat3 *m = c->m;
  const uint32_t M = c->M;
  const uint32_t N = c->N;

  if (c->packed) {
    mat2EwFillContiguous(m->data, c->value, N, r0, r1, N, c->use_nt);
    return;
  }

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
      mat2EwFillContiguous(base, c->value, N, i0, i1, m->row_stride, c->use_nt);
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
  const uint32_t B = m->batch;
  const uint32_t M = m->rows;
  const uint32_t N = m->cols;
  const int packed = m->col_stride == 1u && (M == 1u || m->row_stride == N) &&
                     (B == 1u || m->batch_stride == (uint64_t)M * (uint64_t)N);
  const uint64_t total_work = total_rows * (uint64_t)N;
  const uint64_t slice_elems = (uint64_t)M * (uint64_t)N;
  const int use_nt = (packed || slice_elems >= MAT2_EW_SLICE_NT_MIN_ELEMS)
                         ? mat2EwShouldUseNt(total_work, MAT2_EW_NT_MIN_WORK)
                         : 0;
  FillMat3Context fc = {m, value, M, N, packed, use_nt};
  uint32_t min_chunk = N >= 128u ? 1u : 16u;
  mat2ParallelRowsChunked((uint32_t)total_rows, min_chunk, total_work,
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
