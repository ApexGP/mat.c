#ifndef MAT2_ELEMENTWISE_H
#define MAT2_ELEMENTWISE_H

#include "utils.h"

#ifdef __cplusplus
extern "C" {
#endif

// Unary elementwise transform callback shared by Mat2 and Mat3 (e.g.
// z = sigmoid(x), relu, clamp). `ctx` carries optional user parameters or state
// (pass NULL when unused).
typedef float (*MatMapFn)(float x, void *ctx);

// =================================== Mat2 ===================================

// 2-D elementwise operations. Operands must have identical shapes.
// Arbitrary positive strides are supported (col_stride == 1 takes the SIMD
// fast path). Output views must not have overlapping elements.

// C = A + B. C must not overlap A or B.
void addMat2(Mat2 *C, const Mat2 *A, const Mat2 *B);

// A += B. A must not overlap B.
void addMat2InPlace(Mat2 *A, const Mat2 *B);

// C = A - B. C must not overlap A or B.
void subtractMat2(Mat2 *C, const Mat2 *A, const Mat2 *B);

// A -= B. A must not overlap B.
void subtractMat2InPlace(Mat2 *A, const Mat2 *B);

// C = A * B (Hadamard / elementwise product). C must not overlap A or B.
void mulElemMat2(Mat2 *C, const Mat2 *A, const Mat2 *B);

// A *= B (Hadamard / elementwise product). A must not overlap B.
void mulElemMat2InPlace(Mat2 *A, const Mat2 *B);

// Y += alpha * X. Y must not overlap X.
void axpyMat2(Mat2 *Y, float alpha, const Mat2 *X);

// dst[i,j] = fn(src[i,j], ctx), evaluated sequentially in row-major order
// (row 0..rows-1, col 0..cols-1). Safe for stateful callbacks. `src` is never
// modified unless `dst` is the exact same view as `src` (in-place transform).
// Partial overlap between `dst` and `src` is undefined behavior.
void mapMat2(Mat2 *dst, const Mat2 *src, MatMapFn fn, void *ctx);

// Parallel counterpart of mapMat2 over disjoint row chunks on the shared
// thread pool (falls back inline for small views). `fn` must be thread-safe
// with respect to `ctx` (e.g. pure math function or read-only `ctx`). `dst`
// may be disjoint from `src` or the exact same view as `src`; partial overlap
// is undefined behavior.
void mapMat2Parallel(Mat2 *dst, const Mat2 *src, MatMapFn fn, void *ctx);

// =================================== Mat3 ===================================

// 3-D elementwise operations. rows and cols must match across operands;
// input batch may equal output batch or 1 (batch=1 broadcasts across output).
// Arbitrary positive strides are supported; output views must not self-overlap.

// C = A + B. C must not overlap A or B.
void addMat3(Mat3 *C, const Mat3 *A, const Mat3 *B);

// A += B. A must not overlap B.
void addMat3InPlace(Mat3 *A, const Mat3 *B);

// C = A - B. C must not overlap A or B.
void subtractMat3(Mat3 *C, const Mat3 *A, const Mat3 *B);

// A -= B. A must not overlap B.
void subtractMat3InPlace(Mat3 *A, const Mat3 *B);

// C = A * B (Hadamard / elementwise product). C must not overlap A or B.
void mulElemMat3(Mat3 *C, const Mat3 *A, const Mat3 *B);

// A *= B (Hadamard / elementwise product). A must not overlap B.
void mulElemMat3InPlace(Mat3 *A, const Mat3 *B);

// Y += alpha * X. Y must not overlap X.
void axpyMat3(Mat3 *Y, float alpha, const Mat3 *X);

// dst[b,i,j] = fn(src[b,i,j], ctx), evaluated sequentially in (batch, row, col)
// order. Supports src->batch == 1 broadcast across dst->batch. Safe for
// stateful callbacks. `src` is never modified unless `dst` is the exact same
// view as `src` (only valid when src->batch == dst->batch). Partial overlap or
// broadcast `src` aliasing `dst` is undefined behavior.
void mapMat3(Mat3 *dst, const Mat3 *src, MatMapFn fn, void *ctx);

// Parallel counterpart of mapMat3 over disjoint (batch, row) chunks on the
// shared thread pool. Supports src->batch == 1 broadcast. `fn` must be
// thread-safe with respect to `ctx`. Same aliasing contract as mapMat3.
void mapMat3Parallel(Mat3 *dst, const Mat3 *src, MatMapFn fn, void *ctx);

#ifdef __cplusplus
}
#endif

#endif // MAT2_ELEMENTWISE_H
