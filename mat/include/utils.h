#ifndef MAT2_UTILS_H
#define MAT2_UTILS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// =================================== Mat2 ===================================

// 2-D matrix view (no memory ownership).
// Element (i, j) is at data[i * row_stride + j * col_stride].
// Arbitrary positive strides are supported (including slices of permuted Mat3
// views); unit col_stride (row-major) and unit row_stride (transposed) take
// vectorized fast paths. Output views must not have overlapping elements.
typedef struct {
  uint32_t rows, cols;
  uint32_t row_stride; // row stride in elements
  uint32_t col_stride; // column stride in elements; 1 for a contiguous
                       // row-major matrix
  float *data;
} Mat2;

void printMat2(const Mat2 *m);

// Transposed view: shares `data` with m (no copy); swaps dims and both strides.
Mat2 transposeMat2(const Mat2 *m);

// Zero-copy sub-matrix view of `rows x cols` starting at `(row_off, col_off)`.
// Requires row_off <= m->rows, rows <= m->rows - row_off, col_off <= m->cols,
// and cols <= m->cols - col_off. Non-empty views require non-NULL `m->data`
// (guarded defensively under `-DNDEBUG`).
Mat2 subMat2(const Mat2 *m, uint32_t row_off, uint32_t col_off, uint32_t rows,
             uint32_t cols);

// Copy `src` into the top-left `src->rows x src->cols` region of `dst`.
// Requires src->rows <= dst->rows and src->cols <= dst->cols.
// Supports arbitrary positive strides (including padded, transposed, and
// sub-matrix views) and handles overlapping `dst`/`src` buffers safely
// (disjoint views use tiled/bulk fast paths and the shared thread pool;
// same-stride shifts use zero-allocation directional memmove; square in-place
// transpose uses blocked swaps; general overlaps snapshot via a temp buffer).
// Output view `dst` must not have self-overlapping elements.
void copyMat2(Mat2 *dst, const Mat2 *src);

// Copy a `rows x cols` sub-matrix from `src` at `(src_row, src_col)` into
// `dst` at `(dst_row, dst_col)`. Requires both sub-regions to lie within their
// respective matrices (so copied sub-matrix size <= dst size). Non-empty views
// require non-NULL `data` (guarded defensively under `-DNDEBUG`).
void copySubMat2(Mat2 *dst, uint32_t dst_row, uint32_t dst_col, const Mat2 *src,
                 uint32_t src_row, uint32_t src_col, uint32_t rows,
                 uint32_t cols);

// Elementwise initializer callback for Mat2.
typedef float (*Mat2InitFn)(uint32_t row, uint32_t col, void *ctx);

// Fill every element of `m` with constant `value` (supports arbitrary positive
// strides; uses SIMD and the shared thread pool for large views). Output view
// `m` must not have overlapping elements.
void fillMat2(Mat2 *m, float value);

// Initialize every element of `m` sequentially in row-major order
// (row 0..rows-1, col 0..cols-1) via `fn(row, col, ctx)`. Safe for stateful
// callbacks (e.g. an RNG passed through `ctx`). Output view `m` must not have
// overlapping elements.
void initMat2(Mat2 *m, Mat2InitFn fn, void *ctx);

// Parallel counterpart of initMat2 over disjoint row chunks on the shared
// thread pool (falls back inline for small views). `fn` must be thread-safe
// with respect to `ctx` (e.g. stateless coordinate formula or read-only `ctx`).
// Output view `m` must not have overlapping elements.
void initMat2Parallel(Mat2 *m, Mat2InitFn fn, void *ctx);

// =================================== Mat3 ===================================

// 3-D view (rank-3 tensor / batched 2-D matrix).
// Element (b, i, j) is at:
//   data[b * batch_stride + i * row_stride + j * col_stride].
// Supports contiguous, padded, sliced, transposed, and arbitrarily permuted
// views (no memory ownership). Output views must not have overlapping elements.
typedef struct {
  uint32_t batch, rows, cols;
  uint32_t batch_stride; // batch stride in elements
  uint32_t row_stride;   // row stride in elements
  uint32_t col_stride;   // column stride in elements; 1 for row-major
  float *data;
} Mat3;

void printMat3(const Mat3 *m);

// Zero-copy 2-D slice at batch index `b` (0 <= b < m->batch).
// Empty slices retain the original data pointer, which may be NULL.
Mat2 sliceMat3(const Mat3 *m, uint32_t b);

// Zero-copy transpose of the last two dimensions (rows <-> cols).
// Equivalent to permuteMat3(m, 0, 2, 1).
Mat3 transposeMat3(const Mat3 *m);

// Zero-copy axis permutation. (d0, d1, d2) must be a permutation of {0, 1, 2},
// where 0 = batch, 1 = rows, 2 = cols.
Mat3 permuteMat3(const Mat3 *m, uint32_t d0, uint32_t d1, uint32_t d2);

// Zero-copy 3-D sub-view of `batch x rows x cols` starting at
// `(batch_off, row_off, col_off)`. Requires all sub-ranges to stay in bounds.
// Non-empty views require non-NULL `m->data` (guarded defensively under
// `-DNDEBUG`).
Mat3 subMat3(const Mat3 *m, uint32_t batch_off, uint32_t row_off,
             uint32_t col_off, uint32_t batch, uint32_t rows, uint32_t cols);

// Copy `src` into the leading `src->batch x src->rows x src->cols` region of
// `dst`. Requires src->batch <= dst->batch, src->rows <= dst->rows, and
// src->cols <= dst->cols. Supports arbitrary positive strides and handles
// overlapping `dst`/`src` buffers safely. Output view `dst` must not have
// self-overlapping elements.
void copyMat3(Mat3 *dst, const Mat3 *src);

// Copy a `batch x rows x cols` sub-tensor from `src` at
// `(src_batch, src_row, src_col)` into `dst` at
// `(dst_batch, dst_row, dst_col)`. Requires both sub-regions to lie in bounds.
// Non-empty views require non-NULL `data` (guarded defensively under
// `-DNDEBUG`).
void copySubMat3(Mat3 *dst, uint32_t dst_batch, uint32_t dst_row,
                 uint32_t dst_col, const Mat3 *src, uint32_t src_batch,
                 uint32_t src_row, uint32_t src_col, uint32_t batch,
                 uint32_t rows, uint32_t cols);

// Elementwise initializer callback for Mat3.
typedef float (*Mat3InitFn)(uint32_t batch, uint32_t row, uint32_t col,
                            void *ctx);

// Fill every element of `m` with constant `value` (supports arbitrary positive
// strides; uses SIMD and the shared thread pool for large views). Output view
// `m` must not have overlapping elements.
void fillMat3(Mat3 *m, float value);

// Initialize every element of `m` sequentially in (batch, row, col) order via
// `fn(batch, row, col, ctx)`. Safe for stateful callbacks (e.g. an RNG passed
// through `ctx`). Output view `m` must not have overlapping elements.
void initMat3(Mat3 *m, Mat3InitFn fn, void *ctx);

// Parallel counterpart of initMat3 over disjoint (batch, row) chunks on the
// shared thread pool. `fn` must be thread-safe with respect to `ctx`.
// Output view `m` must not have overlapping elements.
void initMat3Parallel(Mat3 *m, Mat3InitFn fn, void *ctx);

// ================================= Runtime ==================================

// Configure or query the maximum thread count used by the shared thread pool
// (including the calling thread). Passing 0 resets to the platform default
// (MAT2_NUM_THREADS env var if set, otherwise detected CPU cores — physical
// cores on Windows 7+ when available — capped by MAT2_MAX_THREADS). Must not
// be called concurrently with matrix operations.
void mat2SetNumThreads(uint32_t num_threads);
uint32_t mat2GetNumThreads(void);

#ifdef __cplusplus
}
#endif

#endif // MAT2_UTILS_H
