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

// Unary block-level transform callback shared by Mat2 and Mat3. Processes a
// contiguous vector of `n` (`n > 0`) floats from `src` into `dst`, enabling
// caller-supplied SIMD / vectorized kernels (e.g. exp, GELU, SiLU). `ctx`
// carries optional user parameters or state (pass NULL when unused).
typedef void (*MatBlockFn)(float *dst, const float *src, uint32_t n, void *ctx);

// Binary block-level transform callback shared by Mat2 and Mat3. Processes
// contiguous vectors `a` and `b` of `n` (`n > 0`) floats into `dst`. `ctx`
// carries optional user parameters or state (pass NULL when unused).
typedef void (*MatBlock2Fn)(float *dst, const float *a, const float *b,
                            uint32_t n, void *ctx);

// =================================== Mat2 ===================================

// 2-D elementwise operations with NumPy-style broadcasting on inputs:
// each input independently supports `rows == dst->rows || rows == 1` and
// `cols == dst->cols || cols == 1` (covering `[M,N]`, `[1,N]`, `[M,1]`, `[1,1]`
// and outer combinations such as `[M,1] op [1,N]`).
// Arbitrary positive strides are supported (`col_stride == 1` takes SIMD fast
// paths). Output views must not have self-overlapping elements; broadcast
// inputs must never alias the output, and binary/axpy outputs must not overlap
// any input.

// C = A + B. A and B each support rows in {C->rows, 1} and cols in {C->cols,
// 1}. C must not overlap A or B.
void addMat2(Mat2 *C, const Mat2 *A, const Mat2 *B);

// A += B. B supports rows in {A->rows, 1} and cols in {A->cols, 1}.
// A must not overlap B.
void addMat2InPlace(Mat2 *A, const Mat2 *B);

// C = A - B. A and B each support rows in {C->rows, 1} and cols in {C->cols,
// 1}. C must not overlap A or B.
void subtractMat2(Mat2 *C, const Mat2 *A, const Mat2 *B);

// A -= B. B supports rows in {A->rows, 1} and cols in {A->cols, 1}.
// A must not overlap B.
void subtractMat2InPlace(Mat2 *A, const Mat2 *B);

// C = A * B (Hadamard / elementwise product). A and B each support rows in
// {C->rows, 1} and cols in {C->cols, 1}. C must not overlap A or B.
void mulElemMat2(Mat2 *C, const Mat2 *A, const Mat2 *B);

// A *= B (Hadamard / elementwise product). B supports rows in {A->rows, 1} and
// cols in {A->cols, 1}. A must not overlap B.
void mulElemMat2InPlace(Mat2 *A, const Mat2 *B);

// Y += alpha * X. X supports rows in {Y->rows, 1} and cols in {Y->cols, 1}.
// Y must not overlap X.
void axpyMat2(Mat2 *Y, float alpha, const Mat2 *X);

// dst[i,j] = fn(src[i,j], ctx), evaluated sequentially in row-major order
// (row 0..rows-1, col 0..cols-1). `src` supports rows in {dst->rows, 1} and
// cols in {dst->cols, 1} broadcasting. Safe for stateful callbacks. `src` is
// never modified unless `dst` is the exact same non-broadcast view as `src`
// (in-place transform). Partial overlap or broadcast `src` aliasing `dst` is
// undefined behavior.
void mapMat2(Mat2 *dst, const Mat2 *src, MatMapFn fn, void *ctx);

// Parallel counterpart of mapMat2 over disjoint row chunks on the shared
// thread pool (falls back inline for small views). Supports `src` row/col
// broadcasting. `fn` must be thread-safe with respect to `ctx` (e.g. pure math
// function or read-only `ctx`). `dst` may be disjoint from `src` or the exact
// same non-broadcast view as `src`; partial overlap or broadcast `src` aliasing
// `dst` is undefined behavior.
void mapMat2Parallel(Mat2 *dst, const Mat2 *src, MatMapFn fn, void *ctx);

// Block-level unary transform: invokes `fn` on contiguous `float` slices of
// length `n` (`n > 0`), traversing strictly in row-major `(row, col)` order
// (safe for stateful `ctx`). Supports `src` row/col broadcasting (`[1,N]`,
// `[M,1]`, `[1,1]`) and arbitrary positive strides. `dst` may be disjoint from
// `src` (in which case disjoint pointers are guaranteed to `fn`), or the exact
// same non-broadcast view as `src` (in which case `fn` must tolerate
// `dst == src`). Partial overlap or broadcast `src` aliasing `dst` is undefined
// behavior.
void mapBlockMat2(Mat2 *dst, const Mat2 *src, MatBlockFn fn, void *ctx);

// Parallel counterpart of mapBlockMat2 partitioning disjoint ranges across the
// shared thread pool (falls back inline for small views). Supports `src`
// row/col broadcasting. `fn` and `ctx` must be thread-safe. Same aliasing
// contract as mapBlockMat2.
void mapBlockMat2Parallel(Mat2 *dst, const Mat2 *src, MatBlockFn fn, void *ctx);

// Block-level binary transform: invokes `fn` on contiguous `float` slices of
// length `n` (`n > 0`), traversing strictly in row-major `(row, col)` order
// (safe for stateful `ctx`). `a` and `b` each independently support row/col
// broadcasting (`[1,N]`, `[M,1]`, `[1,1]`) and arbitrary positive strides.
// `dst` may be disjoint from inputs (in which case disjoint pointers are
// guaranteed to `fn`), or the exact same non-broadcast view as `a` and/or `b`
// (in which case `fn` must tolerate `dst == a` / `dst == b`). Partial overlap
// or any broadcast input aliasing `dst` is undefined behavior.
void mapBlock2Mat2(Mat2 *dst, const Mat2 *a, const Mat2 *b, MatBlock2Fn fn,
                   void *ctx);

// Parallel counterpart of mapBlock2Mat2 partitioning disjoint ranges across the
// shared thread pool (falls back inline for small views). Supports independent
// row/col broadcasting on `a` and `b`. `fn` and `ctx` must be thread-safe. Same
// aliasing contract as mapBlock2Mat2.
void mapBlock2Mat2Parallel(Mat2 *dst, const Mat2 *a, const Mat2 *b,
                           MatBlock2Fn fn, void *ctx);

// =================================== Mat3 ===================================

// 3-D elementwise operations with independent broadcasting on all 3 axes:
// each input supports `batch in {dst->batch, 1}`, `rows in {dst->rows, 1}`,
// and `cols in {dst->cols, 1}` (row/col broadcasting is orthogonal to batch=1
// broadcasting). Arbitrary positive strides are supported; output views must
// not self-overlap, broadcast inputs must never alias the output, and
// binary/axpy outputs must not overlap any input.

// C = A + B. A and B each support batch/row/col broadcasting.
// C must not overlap A or B.
void addMat3(Mat3 *C, const Mat3 *A, const Mat3 *B);

// A += B. B supports batch/row/col broadcasting. A must not overlap B.
void addMat3InPlace(Mat3 *A, const Mat3 *B);

// C = A - B. A and B each support batch/row/col broadcasting.
// C must not overlap A or B.
void subtractMat3(Mat3 *C, const Mat3 *A, const Mat3 *B);

// A -= B. B supports batch/row/col broadcasting. A must not overlap B.
void subtractMat3InPlace(Mat3 *A, const Mat3 *B);

// C = A * B (Hadamard / elementwise product). A and B each support
// batch/row/col broadcasting. C must not overlap A or B.
void mulElemMat3(Mat3 *C, const Mat3 *A, const Mat3 *B);

// A *= B (Hadamard / elementwise product). B supports batch/row/col
// broadcasting. A must not overlap B.
void mulElemMat3InPlace(Mat3 *A, const Mat3 *B);

// Y += alpha * X. X supports batch/row/col broadcasting. Y must not overlap X.
void axpyMat3(Mat3 *Y, float alpha, const Mat3 *X);

// dst[b,i,j] = fn(src[b,i,j], ctx), evaluated sequentially in (batch, row, col)
// order. Supports independent batch/row/col broadcasting on `src`. Safe for
// stateful callbacks. `src` is never modified unless `dst` is the exact same
// non-broadcast view as `src`. Partial overlap or broadcast `src` aliasing
// `dst` is undefined behavior.
void mapMat3(Mat3 *dst, const Mat3 *src, MatMapFn fn, void *ctx);

// Parallel counterpart of mapMat3 over disjoint (batch, row) chunks on the
// shared thread pool. Supports independent batch/row/col broadcasting on `src`.
// `fn` must be thread-safe with respect to `ctx`. Same aliasing contract as
// mapMat3.
void mapMat3Parallel(Mat3 *dst, const Mat3 *src, MatMapFn fn, void *ctx);

// Block-level unary transform over Mat3: invokes `fn` on contiguous `float`
// slices of length `n` (`n > 0`), traversing strictly in (batch, row, col)
// order (safe for stateful `ctx`). Supports independent batch/row/col
// broadcasting on `src` and arbitrary positive strides. `dst` may be disjoint
// from `src` (disjoint pointers guaranteed to `fn`), or the exact same
// non-broadcast view as `src` (`fn` must tolerate `dst == src`). Partial
// overlap or broadcast `src` aliasing `dst` is undefined behavior.
void mapBlockMat3(Mat3 *dst, const Mat3 *src, MatBlockFn fn, void *ctx);

// Parallel counterpart of mapBlockMat3 partitioning disjoint ranges across the
// shared thread pool. Supports independent batch/row/col broadcasting on `src`.
// `fn` and `ctx` must be thread-safe. Same aliasing contract as mapBlockMat3.
void mapBlockMat3Parallel(Mat3 *dst, const Mat3 *src, MatBlockFn fn, void *ctx);

// Block-level binary transform over Mat3: invokes `fn` on contiguous `float`
// slices of length `n` (`n > 0`), traversing strictly in (batch, row, col)
// order (safe for stateful `ctx`). `a` and `b` each independently support
// batch/row/col broadcasting and arbitrary positive strides. `dst` may be
// disjoint from inputs (disjoint pointers guaranteed to `fn`), or the exact
// same non-broadcast view as `a` and/or `b` (`fn` must tolerate `dst == a` /
// `dst == b`). Partial overlap or any broadcast input aliasing `dst` is
// undefined behavior.
void mapBlock2Mat3(Mat3 *dst, const Mat3 *a, const Mat3 *b, MatBlock2Fn fn,
                   void *ctx);

// Parallel counterpart of mapBlock2Mat3 partitioning disjoint ranges across the
// shared thread pool. Supports independent batch/row/col broadcasting on `a`
// and `b`. `fn` and `ctx` must be thread-safe. Same aliasing contract as
// mapBlock2Mat3.
void mapBlock2Mat3Parallel(Mat3 *dst, const Mat3 *a, const Mat3 *b,
                           MatBlock2Fn fn, void *ctx);

#ifdef __cplusplus
}
#endif

#endif // MAT2_ELEMENTWISE_H
