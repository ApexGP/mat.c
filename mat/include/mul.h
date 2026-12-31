#ifndef MAT2_MUL_H
#define MAT2_MUL_H

#include "utils.h"

#ifdef __cplusplus
extern "C" {
#endif

// =================================== Mat2 ===================================

// Matrix API contract
// -------------------
// Arbitrary positive strides are supported (unit col_stride / row_stride take
// fast paths); output view C must not have overlapping elements.
// Shapes: A is M x K, B is K x N, C is M x N.
//
// mulMat2: C = A * B
//   - C must not overlap A or B.
//   - Every element of C is overwritten.
//   - Results may differ from a naive triple loop in the last bits: FMA,
//     blocked accumulation order, and multithreading can change rounding.
//
// gemmMat2: C = alpha * A * B + beta * D
//   - alpha == 0 returns C = beta * D without reading A or B.
//   - beta == 0 or D == NULL drops the D term; C is zero-initialized.
//   - When D != NULL && beta != 0, D may have shape M x N (exact) or 1 x N
//     (row-bias broadcast: row 0 of D is broadcast across all M rows of C,
//     fused directly into the microkernel epilogue write-back).
//   - D may alias C as the exact same view (in-place accumulate:
//     C = alpha * A * B + beta * C) ONLY when D->rows == C->rows
//     (non-broadcast). Partial overlap between C and D, or a broadcast D
//     (D->rows == 1 && C->rows > 1) overlapping C, is undefined behavior.
//   - C and D must not overlap A or B.
//   - Same last-bit rounding caveat as mulMat2.
void mulMat2(Mat2 *C, const Mat2 *A, const Mat2 *B);
void gemmMat2(Mat2 *C, const Mat2 *A, const Mat2 *B, float alpha, const Mat2 *D,
              float beta);

// =================================== Mat3 ===================================

// Batched 3-D matrix multiplication (rank-3 views)
// ------------------------------------------------
// Shapes: C is [B, M, N], A is [Ba, M, K], B is [Bb, K, N], optional D is
// [Bd, Md, N]. Each of Ba, Bb, Bd must equal B or 1 (batch=1 broadcasts across
// all B output slices), and Md must equal M or 1 (rows=1 broadcasts row 0
// across all M rows, covering [B, M, N], [1, M, N], [B, 1, N], and [1, 1, N]).
// Arbitrary strided / permuted views are supported.
//
// mulMat3: C[b] = A[b] * B[b]
//   - C must not overlap A or B.
//   - Every element of C is overwritten.
//
// gemmMat3: C[b] = alpha * A[b] * B[b] + beta * D[b]
//   - alpha == 0 returns C = beta * D without reading A or B.
//   - beta == 0 or D == NULL drops the D term; C is zero-initialized.
//   - When D != NULL && beta != 0, D must satisfy (D->batch == B ||
//     D->batch == 1), (D->rows == M || D->rows == 1), and D->cols == N.
//     Row-bias broadcast is fused directly into the microkernel epilogue.
//   - D may alias C as the exact same view (in-place accumulate) ONLY when
//     non-broadcast (D->batch == C->batch && D->rows == C->rows). Partial
//     overlap between C and D, or any broadcast D (D->batch == 1 &&
//     C->batch > 1, or D->rows == 1 && C->rows > 1) overlapping C, is
//     undefined behavior.
//   - C and D must not overlap A or B.
void mulMat3(Mat3 *C, const Mat3 *A, const Mat3 *B);
void gemmMat3(Mat3 *C, const Mat3 *A, const Mat3 *B, float alpha, const Mat3 *D,
              float beta);

#ifdef __cplusplus
}
#endif

#endif // MAT2_MUL_H
