#ifndef MAT2_REDUCE_H
#define MAT2_REDUCE_H

#include "utils.h"

#ifdef __cplusplus
extern "C" {
#endif

// Precision contract for sum/mean reductions:
// Contiguous SIMD reductions accumulate 256-float blocks (<= 16 FP32 adds/lane
// on NEON, <= 8 on AVX2) before widening to `double`, with automatic exact
// `double` fallback on intermediate non-finite blocks. Scalar/strided paths
// and row-major `axis == 0` column sums accumulate directly in `double`.

// =================================== Mat2 ===================================

// Full-matrix reductions. Arbitrary positive strides are supported.
// Multi-threaded paths accumulate into fixed ordered slots for deterministic
// reduction order and zero data races.

// Sum of all elements (blocked 256-float FP32-to-double SIMD accumulation on
// contiguous views with automatic exact double fallback on non-finite blocks;
// direct double on scalar/strided paths). Empty views return 0.0f.
float sumMat2(const Mat2 *m);

// Arithmetic mean of all elements (same precision contract as `sumMat2`,
// divided in double). Empty views return 0.0f.
float meanMat2(const Mat2 *m);

// Maximum element of `m`. Requires m->rows > 0 && m->cols > 0. Propagates NaN
// (returns NaN if any element is NaN).
float maxMat2(const Mat2 *m);

// Axis reductions for Mat2 with strict `keepdim` output shapes.
//   - axis == 0 (reduce along rows): dst must have shape 1 x src->cols.
//   - axis == 1 (reduce along cols): dst must have shape src->rows x 1.
// `dst` must not overlap `src`, and output views must not have self-overlapping
// elements. Arbitrary positive strides are supported.

// Sum along `axis` (see precision contract above: contiguous SIMD paths
// accumulate 256-float blocks in FP32 before widening to double with automatic
// exact double fallback on non-finite blocks; scalar/strided and row-major
// `axis == 0` column sums accumulate directly in double). When the reduced
// dimension is 0 and the non-reduced dimension is > 0, fills `dst` with 0.0f.
void reduceSumMat2(Mat2 *dst, const Mat2 *src, uint32_t axis);

// Mean along `axis` (same precision contract as `reduceSumMat2`, divided in
// double). When the reduced dimension is 0 and the non-reduced dimension is
// > 0, fills `dst` with 0.0f.
void reduceMeanMat2(Mat2 *dst, const Mat2 *src, uint32_t axis);

// Maximum along `axis`. Requires the reduced dimension to be > 0. Propagates
// NaN along each reduced slice.
void reduceMaxMat2(Mat2 *dst, const Mat2 *src, uint32_t axis);

// Index of the maximum element along `axis`. Requires the reduced dimension to
// be > 0.
//   - axis == 0: writes `src->cols` indices into `dst_indices`.
//   - axis == 1: writes `src->rows` indices into `dst_indices`.
// Ties return the smallest index; if any element along the reduced slice is
// NaN, returns the index of the first NaN.
void argmaxMat2(uint32_t *dst_indices, const Mat2 *src, uint32_t axis);

// =================================== Mat3 ===================================

// Full-tensor reductions. Arbitrary positive strides are supported.

// Sum of all elements (blocked 256-float FP32-to-double SIMD accumulation on
// contiguous views with automatic exact double fallback on non-finite blocks;
// direct double on scalar/strided paths). Empty views return 0.0f.
float sumMat3(const Mat3 *m);

// Arithmetic mean of all elements (same precision contract as `sumMat3`,
// divided in double). Empty views return 0.0f.
float meanMat3(const Mat3 *m);

// Maximum element of `m`. Requires m->batch > 0 && m->rows > 0 && m->cols > 0.
// Propagates NaN (returns NaN if any element is NaN).
float maxMat3(const Mat3 *m);

// Axis reductions for Mat3 with strict `keepdim` output shapes.
//   - axis == 0 (reduce along batch): dst must have shape 1 x M x N.
//   - axis == 1 (reduce along rows):  dst must have shape B x 1 x N.
//   - axis == 2 (reduce along cols):  dst must have shape B x M x 1.
// `dst` must not overlap `src`, and output views must not have self-overlapping
// elements. Arbitrary positive strides are supported.

// Sum along `axis` (see precision contract above: contiguous SIMD paths
// accumulate 256-float blocks in FP32 before widening to double with automatic
// exact double fallback on non-finite blocks; scalar/strided and row-major
// column-sum paths accumulate directly in double). When the reduced dimension
// is 0 and non-reduced dimensions are > 0, fills `dst` with 0.0f.
void reduceSumMat3(Mat3 *dst, const Mat3 *src, uint32_t axis);

// Mean along `axis` (same precision contract as `reduceSumMat3`, divided in
// double). When the reduced dimension is 0 and non-reduced dimensions are > 0,
// fills `dst` with 0.0f.
void reduceMeanMat3(Mat3 *dst, const Mat3 *src, uint32_t axis);

// Maximum along `axis`. Requires the reduced dimension to be > 0. Propagates
// NaN along each reduced slice.
void reduceMaxMat3(Mat3 *dst, const Mat3 *src, uint32_t axis);

// Index of the maximum element along `axis`, written in row-major order over
// the remaining two dimensions:
//   - axis == 0: writes M * N indices (`dst_indices[i * N + j]`).
//   - axis == 1: writes B * N indices (`dst_indices[b * N + j]`).
//   - axis == 2: writes B * M indices (`dst_indices[b * M + i]`).
// Requires the reduced dimension to be > 0. Ties return the smallest index; if
// any element along the reduced slice is NaN, returns the index of the first
// NaN.
void argmaxMat3(uint32_t *dst_indices, const Mat3 *src, uint32_t axis);

#ifdef __cplusplus
}
#endif

#endif // MAT2_REDUCE_H
