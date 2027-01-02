#include "internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static size_t g_allocations;
static size_t g_requested;

static void *fail_snapshot(size_t bytes) {
  ++g_allocations;
  g_requested = bytes;
  return NULL;
}

static int check_disjoint_slices(uint32_t batches, uint32_t rows, uint32_t cols,
                                 int transpose) {
  const uint32_t stride = rows * (cols + 1u);
  const size_t elements = (size_t)batches * stride;
  const size_t bytes = elements * sizeof(float);
  float *data = (float *)malloc(bytes);
  float *expected = (float *)malloc(bytes);
  int ok = 0;
  if (!data || !expected)
    goto done;
  for (size_t i = 0; i < elements; ++i)
    data[i] = (float)i;
  memcpy(expected, data, bytes);

  Mat3 src = {batches, rows, cols, stride, cols, 1, data};
  Mat3 dst = {batches, rows, cols, stride, cols + 1u, 1, data};
  if (transpose)
    dst = transposeMat3(&src);
  g_allocations = g_requested = 0;
  if (!transpose && (uint64_t)rows * cols > MAT_COPY_STACK_FLOATS) {
    // All slices share one reservation before any destination writes.
    const size_t slice_bytes = (size_t)rows * cols * sizeof(float);
    mat3CopyWithAllocator(&dst, &src, fail_snapshot);
    if (g_allocations != 1 || memcmp(data, expected, bytes) != 0 ||
        g_requested < slice_bytes ||
        g_requested > (size_t)mat2GetNumThreads() * slice_bytes)
      goto done;
  }

  for (uint32_t b = 0; b < batches; ++b) {
    size_t base = (size_t)b * stride;
    for (uint32_t i = 0; i < rows; ++i)
      for (uint32_t j = 0; j < cols; ++j)
        expected[base + (size_t)i * dst.row_stride +
                 (size_t)j * dst.col_stride] =
            data[base + (size_t)i * cols + j];
  }
  if (g_allocations != 0) {
    copyMat3(&dst, &src);
  } else {
    // Small slices and in-place square transposes need no allocation.
    mat3CopyWithAllocator(&dst, &src, fail_snapshot);
    if (g_allocations != 0)
      goto done;
  }
  ok = memcmp(data, expected, bytes) == 0;
done:
  free(expected);
  free(data);
  if (!ok)
    fprintf(stderr, "FAIL [copy snapshot] [%u,%u,%u] transpose=%d\n", batches,
            rows, cols, transpose);
  return ok;
}

static int check_cross_batch_shift(uint32_t batches, uint32_t rows,
                                   uint32_t cols) {
  const uint32_t src_bs = rows * cols;
  const uint32_t dst_rs = cols + 1u;
  const uint32_t dst_bs = rows * dst_rs;
  const size_t elements = (size_t)batches * dst_bs + 1u;
  const size_t bytes = elements * sizeof(float);
  const size_t total_elems = (size_t)batches * rows * cols;
  float *data = (float *)malloc(bytes);
  float *expected = (float *)malloc(bytes);
  int ok = 0;
  if (!data || !expected)
    goto done;
  for (size_t i = 0; i < elements; ++i)
    data[i] = (float)i;
  memcpy(expected, data, bytes);

  Mat3 src = {batches, rows, cols, src_bs, cols, 1, data};
  Mat3 dst = {batches, rows, cols, dst_bs, dst_rs, 1, data + 1};
  g_allocations = g_requested = 0;
  if (total_elems > MAT_COPY_STACK_FLOATS) {
    mat3CopyWithAllocator(&dst, &src, fail_snapshot);
    if (g_allocations != 1 || g_requested != total_elems * sizeof(float) ||
        memcmp(data, expected, bytes) != 0)
      goto done;
  }

  for (uint32_t b = 0; b < batches; ++b)
    for (uint32_t i = 0; i < rows; ++i)
      for (uint32_t j = 0; j < cols; ++j)
        expected[1u + (size_t)b * dst.batch_stride +
                 (size_t)i * dst.row_stride + j] =
            data[(size_t)b * src.batch_stride + (size_t)i * src.row_stride + j];

  if (total_elems > MAT_COPY_STACK_FLOATS) {
    copyMat3(&dst, &src);
  } else {
    mat3CopyWithAllocator(&dst, &src, fail_snapshot);
    if (g_allocations != 0)
      goto done;
  }
  ok = memcmp(data, expected, bytes) == 0;
done:
  free(expected);
  free(data);
  if (!ok)
    fprintf(stderr, "FAIL [copy cross-batch shift] [%u,%u,%u]\n", batches, rows,
            cols);
  return ok;
}

static int check_cross_batch_permute(uint32_t dim, uint32_t cols) {
  const size_t total_elems = (size_t)dim * dim * cols;
  const size_t bytes = total_elems * sizeof(float);
  float *data = (float *)malloc(bytes);
  float *expected = (float *)malloc(bytes);
  int ok = 0;
  if (!data || !expected)
    goto done;
  for (size_t i = 0; i < total_elems; ++i)
    data[i] = (float)i;
  memcpy(expected, data, bytes);

  Mat3 src = {dim, dim, cols, dim * cols, cols, 1, data};
  Mat3 dst = permuteMat3(&src, 1u, 0u, 2u);
  g_allocations = g_requested = 0;
  if (total_elems > MAT_COPY_STACK_FLOATS) {
    mat3CopyWithAllocator(&dst, &src, fail_snapshot);
    if (g_allocations != 1 || g_requested != bytes ||
        memcmp(data, expected, bytes) != 0)
      goto done;
  }

  for (uint32_t b = 0; b < dim; ++b)
    for (uint32_t i = 0; i < dim; ++i)
      for (uint32_t j = 0; j < cols; ++j)
        expected[(size_t)b * dst.batch_stride + (size_t)i * dst.row_stride +
                 (size_t)j * dst.col_stride] =
            data[(size_t)b * src.batch_stride + (size_t)i * src.row_stride +
                 (size_t)j * src.col_stride];

  if (total_elems > MAT_COPY_STACK_FLOATS) {
    copyMat3(&dst, &src);
  } else {
    mat3CopyWithAllocator(&dst, &src, fail_snapshot);
    if (g_allocations != 0)
      goto done;
  }
  ok = memcmp(data, expected, bytes) == 0;
done:
  free(expected);
  free(data);
  if (!ok)
    fprintf(stderr, "FAIL [copy cross-batch permute] [%u,%u,%u]\n", dim, dim,
            cols);
  return ok;
}

static int check_single_batch_overlap(uint32_t rows, uint32_t cols,
                                      int col_major_dst) {
  const uint32_t dst_rs = col_major_dst ? 1u : cols + 1u;
  const uint32_t dst_cs = col_major_dst ? rows : 1u;
  const uint32_t stride = col_major_dst ? rows * cols : rows * (cols + 1u);
  const size_t elements = stride;
  const size_t bytes = elements * sizeof(float);
  const size_t total_elems = (size_t)rows * cols;
  float *data = (float *)malloc(bytes);
  float *expected = (float *)malloc(bytes);
  int ok = 0;
  if (!data || !expected)
    goto done;
  for (size_t i = 0; i < elements; ++i)
    data[i] = (float)i;
  memcpy(expected, data, bytes);

  Mat3 src = {1u, rows, cols, stride, cols, 1u, data};
  Mat3 dst = {1u, rows, cols, stride, dst_rs, dst_cs, data};
  g_allocations = g_requested = 0;
  if (total_elems > MAT_COPY_STACK_FLOATS) {
    mat3CopyWithAllocator(&dst, &src, fail_snapshot);
    if (g_allocations != 1 || g_requested != total_elems * sizeof(float) ||
        memcmp(data, expected, bytes) != 0)
      goto done;
  }

  for (uint32_t i = 0; i < rows; ++i)
    for (uint32_t j = 0; j < cols; ++j)
      expected[(size_t)i * dst.row_stride + (size_t)j * dst.col_stride] =
          data[(size_t)i * src.row_stride + (size_t)j * src.col_stride];

  if (total_elems > MAT_COPY_STACK_FLOATS) {
    copyMat3(&dst, &src);
  } else {
    mat3CopyWithAllocator(&dst, &src, fail_snapshot);
    if (g_allocations != 0)
      goto done;
  }
  ok = memcmp(data, expected, bytes) == 0;
done:
  free(expected);
  free(data);
  if (!ok)
    fprintf(stderr, "FAIL [copy single-batch] [1,%u,%u] col_major=%d\n", rows,
            cols, col_major_dst);
  return ok;
}

static int check_mat2_overlap(uint32_t rows, uint32_t cols, int col_major_dst) {
  const uint32_t dst_rs = col_major_dst ? 1u : cols + 1u;
  const uint32_t dst_cs = col_major_dst ? rows : 1u;
  const size_t elements =
      col_major_dst ? (size_t)rows * cols : (size_t)rows * (cols + 1u);
  const size_t bytes = elements * sizeof(float);
  const size_t total_elems = (size_t)rows * cols;
  float *data = (float *)malloc(bytes);
  float *expected = (float *)malloc(bytes);
  int ok = 0;
  if (!data || !expected)
    goto done;
  for (size_t i = 0; i < elements; ++i)
    data[i] = (float)i;
  memcpy(expected, data, bytes);

  Mat2 src = {rows, cols, cols, 1u, data};
  Mat2 dst = {rows, cols, dst_rs, dst_cs, data};
  g_allocations = g_requested = 0;
  if (total_elems > MAT_COPY_STACK_FLOATS) {
    mat2CopyWithAllocator(&dst, &src, fail_snapshot);
    if (g_allocations != 1 || g_requested != total_elems * sizeof(float) ||
        memcmp(data, expected, bytes) != 0)
      goto done;
  }

  for (uint32_t i = 0; i < rows; ++i)
    for (uint32_t j = 0; j < cols; ++j)
      expected[(size_t)i * dst.row_stride + (size_t)j * dst.col_stride] =
          data[(size_t)i * src.row_stride + (size_t)j * src.col_stride];

  if (total_elems > MAT_COPY_STACK_FLOATS) {
    copyMat2(&dst, &src);
  } else {
    mat2CopyWithAllocator(&dst, &src, fail_snapshot);
    if (g_allocations != 0)
      goto done;
  }
  ok = memcmp(data, expected, bytes) == 0;
done:
  free(expected);
  free(data);
  if (!ok)
    fprintf(stderr, "FAIL [copy mat2] [%u,%u] col_major=%d\n", rows, cols,
            col_major_dst);
  return ok;
}

int main(void) {
  mat2SetNumThreads(2);
  if (!check_disjoint_slices(2, 33, 32, 0) ||
      !check_disjoint_slices(513, 33, 32, 0) ||
      !check_disjoint_slices(2, 32, 32, 0) ||
      !check_disjoint_slices(2, 33, 33, 1) ||
      !check_cross_batch_shift(4, 17, 17) ||
      !check_cross_batch_shift(2, 16, 16) ||
      !check_cross_batch_permute(8, 17) || !check_cross_batch_permute(8, 8) ||
      !check_single_batch_overlap(33, 32, 1) ||
      !check_single_batch_overlap(33, 32, 0) ||
      !check_single_batch_overlap(32, 32, 0) ||
      !check_mat2_overlap(33, 32, 1) || !check_mat2_overlap(33, 32, 0) ||
      !check_mat2_overlap(32, 32, 0))
    return 1;
  puts("ALL COPY SNAPSHOT TESTS PASSED");
  return 0;
}
