# API Reference

Authoritative reference for all public types, functions, runtime controls, optional vendor utilities, and compile-time configuration macros in **mat.c** (`libmat.a`).

## Contents

1. [Overview & General Contracts](#1-overview--general-contracts)
2. [Quick-Lookup API Summary](#2-quick-lookup-api-summary)
3. [Header: `mat/include/utils.h`](#3-header-matincludeutilsh)
4. [Header: `mat/include/mul.h`](#4-header-matincludemulh)
5. [Header: `mat/include/elementwise.h`](#5-header-matincludeelementwiseh)
6. [Header: `mat/include/reduce.h`](#6-header-matincludereduceh)
7. [Optional Vendor Utilities (`vendor/`)](#7-optional-vendor-utilities-vendor)
8. [Compile-Time Configuration Macros](#8-compile-time-configuration-macros)

---

## 1. Overview & General Contracts

### 1.1 Non-Owning Views, Memory Management, and Language Compatibility

- **Non-owning views**: `Mat2` and `Mat3` are lightweight descriptors containing dimensions, element strides, and a raw `float *data` pointer. The library never allocates or frees backing matrix buffers; callers own all memory lifetime, alignment, and initialization.
- **Standard & C++ compatibility**: The library is written in ISO **C11** (`-std=c11`). All four public headers (`mat/include/utils.h`, `mat/include/mul.h`, `mat/include/elementwise.h`, `mat/include/reduce.h`) — exposing **64** public functions in `libmat.a` (`20` in `utils.h`, `4` in `mul.h`, `26` in `elementwise.h`, `14` in `reduce.h`) and **7** public typedefs (`Mat2`, `Mat3`, `Mat2InitFn`, `Mat3InitFn`, `MatMapFn`, `MatBlockFn`, `MatBlock2Fn`) — and `vendor/rng/rng.h` wrap declarations in `#ifdef __cplusplus extern "C" { ... } #endif`, so they can be included directly from C++ translation units. `vendor/timer/timer.h` provides a header-only `static inline` function compatible with both C11 and C++.
- **Header dependencies**: `mul.h`, `elementwise.h`, and `reduce.h` all `#include "utils.h"`. Public headers never include private headers under `mat/src/`, and `libmat.a` has zero `<math.h>` (`-lm`) dependency.
- **View interoperability**: Zero-copy view constructors (`transposeMat2`, `subMat2`, `sliceMat3`, `transposeMat3`, `permuteMat3`, `subMat3`) return plain `Mat2` or `Mat3` structs that are first-class inputs and outputs for **every** library function.

### 1.2 Stride Addressing Formulas & Fast Paths

All indices and strides are unsigned 32-bit element counts (`uint32_t`). Internal index arithmetic widens to `size_t` before multiplication to prevent 32-bit overflow on 64-bit platforms.

- **`Mat2`** (rank 2, shape `rows × cols`):
  ```c
  // Element (i, j) for 0 <= i < m->rows, 0 <= j < m->cols
  m->data[(size_t)i * m->row_stride + (size_t)j * m->col_stride]
  ```
  - Contiguous row-major: `row_stride = cols`, `col_stride = 1`.
  - Padded row-major: `row_stride >= cols`, `col_stride = 1`.
  - Column-major / transposed: `row_stride = 1`, `col_stride >= rows`.

- **`Mat3`** (rank 3, shape `batch × rows × cols`):
  ```c
  // Element (b, i, j) for 0 <= b < m->batch, 0 <= i < m->rows, 0 <= j < m->cols
  m->data[(size_t)b * m->batch_stride + (size_t)i * m->row_stride + (size_t)j * m->col_stride]
  ```
  - Contiguous row-major: `col_stride = 1`, `row_stride = cols`, `batch_stride = rows * cols`.

- **Arbitrary strides & fast paths**: Every operation supports arbitrary positive strides (including padded matrices, sub-matrix views, transposed views, and arbitrarily permuted `Mat3` views and their `sliceMat3` 2-D slices).
  - Unit `col_stride == 1` activates hand-written SIMD fast paths (ARM64 NEON / x86-64 AVX2+FMA / auto-vectorized scalar) in elementwise ops, reductions, `fillMat*`, GEMM epilogues, and bulk `memcpy` / non-temporal copies in `copyMat*`.
  - Unit `row_stride == 1` (transposed / column-major) takes vectorized packing and pack-free GEMV paths in GEMM, 1-D SIMD reduction paths along rows/columns, and cache-blocked 32×32 tiled transpose or column-`memcpy` paths in `copyMat*`.

### 1.3 Output Non-Self-Overlapping Rule

Every writable output view (`dst`, `m`, `C`, in-place `A`, in-place `Y`) **must map every distinct logical coordinate to a distinct memory address** (no internal self-aliasing, e.g., a stride of `0` along an axis with extent `> 1`, or overlapping row/batch strides where two logical coordinates resolve to the same `float`). Violating this rule is **undefined behavior** (producing corrupted results sequentially and data races under multithreading).

### 1.4 Zero-Dimension Behavior

Any view with at least one zero extent (`rows == 0 || cols == 0` for `Mat2`; `batch == 0 || rows == 0 || cols == 0` for `Mat3`) represents an empty matrix/tensor:

- Data operations (`copyMat*`, `copySubMat*`, `fillMat*`, `initMat*`, `addMat*`, `subtractMat*`, `mulElemMat*`, `axpyMat*`, `mapMat*`, `mapBlockMat*`, `mapBlock2Mat*`, and `mulMat*`/`gemmMat*` when output `C` has a zero extent) return immediately as a **safe no-op** without dereferencing `data` (`data == NULL` is safe).
- Callbacks (`Mat2InitFn`, `Mat3InitFn`, `MatMapFn`, `MatBlockFn`, `MatBlock2Fn`) are invoked **0 times**.
- `subMat2` / `subMat3` skip pointer arithmetic whenever any requested output extent is `0`, preserving `m->data` verbatim (safe even when `m->data == NULL` or offsets equal parent bounds).
- In `mulMat*` / `gemmMat*`, if output `C` is non-empty (`M > 0 && N > 0`, and `batch > 0` for `Mat3`) while the inner dimension `K == 0`, the call follows the `alpha == 0.0f` path: `A` and `B` are not read, and `C` is set to `beta * D` (or `+0.0f` if `beta == 0.0f || D == NULL`).
- In `reduce.h`:
  - Full reductions `sumMat*` and `meanMat*` return `0.0f` on any empty view without dereferencing `data`.
  - Axis reductions `reduceSumMat*` and `reduceMeanMat*`: when any non-reduced extent is `0` (`dst` is empty), they return as a safe no-op; when the reduced extent is `0` and all non-reduced extents are `> 0`, they zero-fill `dst` with `0.0f`.
  - `maxMat*` requires every extent to be `> 0`. `reduceMaxMat*` and `argmaxMat*` require the reduced extent to be `> 0` (when the reduced extent is `> 0` and a non-reduced extent is `0`, they return as a safe no-op without writing `dst` or `dst_indices`).
- `printMat2` prints nothing if `rows == 0` (and prints `rows` empty lines if `rows > 0 && cols == 0`); `printMat3` prints nothing if `batch == 0`.

### 1.5 Debug `assert` vs Release (`-DNDEBUG`) Behavior

All preconditions (non-`NULL` struct/callback pointers, matching shapes, valid broadcast dimensions, in-bounds sub-view coordinates, valid axis permutations, valid reduction `axis` and non-empty reduced extents for `max`/`argmax`) are enforced via standard `<assert.h>` in debug builds (when `NDEBUG` is not defined).

When compiled with `-DNDEBUG`, assertions are stripped. Functions fall into two categories:

| Category | Functions | Release (`-DNDEBUG`) Behavior on Invalid Input |
|---|---|---|
| **Defensively guarded** | `subMat2`, `subMat3` | Returns an empty zero-dimension view with `data == NULL` (`0` strides if `m == NULL`; preserves `m`'s strides if out-of-bounds; unit `1` strides if a non-empty sub-view is requested on `m->data == NULL`). |
| **Defensively guarded** | `copyMat2`, `copyMat3`, `copySubMat2`, `copySubMat3` | Returns immediately without writing if pointers are `NULL`, ranges/shapes are out-of-bounds, non-empty `data == NULL`, or upfront scratch/snapshot allocation fails / overflows `size_t` (atomic OOM: zero partial writes). |
| **Defensively guarded** | `printMat2`, `printMat3` | Returns immediately without printing if `m == NULL` or if a non-empty view has `m->data == NULL`. |
| **Defensively guarded** | `permuteMat3` | Returns `*m` unchanged if `(d0, d1, d2)` is not a valid permutation of `{0, 1, 2}` (`m` must still be non-`NULL`). |
| **Precondition-unchecked** | `transposeMat*`, `sliceMat3`, `fillMat*`, `initMat*`, `mulMat*`, `gemmMat*`, `addMat*`, `subtractMat*`, `mulElemMat*`, `axpyMat*`, `mapMat*`, `mapBlockMat*`, `mapBlock2Mat*`, `sumMat*`, `meanMat*`, `maxMat*`, `reduceSumMat*`, `reduceMeanMat*`, `reduceMaxMat*`, `argmaxMat*` | Relies on caller-upheld preconditions; violating them under `-DNDEBUG` is undefined behavior. |

### 1.6 IEEE-754 Floating-Point Notes

- **Element type**: All data elements are IEEE-754 single-precision `float` (binary32).
- **Rounding & FMA (`mulMat*`, `gemmMat*`, `axpyMat*`)**:
  - `mulMat2`, `gemmMat2`, `mulMat3`, and `gemmMat3` may differ from a naive scalar triple loop in the last ULP(s) due to hardware fused multiply-add (FMA), blocked `K`-dimension accumulation order (`MATMUL_KC` / `MATMUL_SKINNY_KC` / `MAT3_BATCH_KC`), and multithreading.
  - `axpyMat2` and `axpyMat3` use hardware FMA (`vfmaq_f32` on NEON, `_mm256_fmadd_ps` on AVX2) on contiguous (`col_stride == 1`) fast paths and standard `y += alpha * x` on strided/scalar paths.
- **Exact bit preservation (`fillMat*`, `copyMat*`, `copySubMat*`)**:
  - Constant fills and copies transfer raw `float` values (`vst1q_f32` / `_mm256_storeu_ps` / scalar assignment / `memcpy` / `memmove`) with no arithmetic, preserving exact bit patterns including `-0.0f`, subnormals, `±Inf`, and `NaN` payloads.
- **NaN & Inf protection in GEMM (`mulMat*`, `gemmMat*`)**:
  - When `beta == 0.0f` or `D == NULL`, neither `D` nor pre-existing contents of `C` are read; pre-existing `NaN`/`Inf` values in `C` cannot poison the output.
  - When `alpha == 0.0f` or `K == 0`, neither `A` nor `B` is read; `NaN`/`Inf` in `A` or `B` cannot poison `C`.
  - When `alpha == 0.0f` (or `K == 0`), `D` is the exact same non-broadcast view as `C`, and `beta == 1.0f`, `gemmMat*` returns immediately without modifying `C`.
- **Reductions (`sumMat*`, `meanMat*`, `maxMat*`, `reduce*`, `argmax*`)**:
  - `sumMat*`, `meanMat*`, `reduceSumMat*`, and `reduceMeanMat*` accumulate in IEEE-754 `double` precision and divide/narrow once to `float`: strided, scalar, and row-streaming column paths widen every element to `double`, while contiguous 1-D SIMD paths accumulate 256-float blocks in FP32 vector lanes (`<= 16` adds/lane on NEON, `<= 8` adds/lane on AVX2) before widening and folding each chunk into `double` (automatically re-summing any non-finite block element-by-element in `double`, and accumulating vector/scalar tails directly in `double`). Multi-threaded reductions accumulate into fixed ordered slots and merge sequentially for deterministic, scheduling-independent results.
  - `maxMat*`, `reduceMaxMat*`, and `argmaxMat*` seed running maxima from the slice's first element rather than a finite sentinel (`-FLT_MAX`), so IEEE-754 `-INFINITY` values are handled accurately.
  - `maxMat*` and `reduceMaxMat*` propagate `NaN` (returning `NaN` if any element in the reduced slice is `NaN`). `argmaxMat*` breaks equal-value ties in favor of the smallest index and, if any element in the reduced slice is `NaN`, returns the index of the **first** `NaN`. All `NaN` handling uses pure IEEE-754 comparisons (`x != x` / SIMD unordered predicates) with zero `<math.h>` dependency.

---

## 2. Quick-Lookup API Summary

> **Legend**: **Pool** = shared thread pool (`mat2SetNumThreads` / `MAT2_NUM_THREADS`). **Disjoint** = output must not overlap inputs. **Same-view** = exact identical view (`data`, dims, and all strides equal) allowed; partial overlap is UB. **Self-overlap** = output view itself must never self-overlap.

| Function | Header | Rank | Broadcast | Aliasing / Overlap | Parallelism |
|---|---|---|---|---|---|
| `printMat2` | `utils.h` | 2 | N/A | Read-only | Sequential |
| `transposeMat2` | `utils.h` | 2 | N/A | Zero-copy shared `data` | O(1) view |
| `subMat2` | `utils.h` | 2 | N/A | Zero-copy shared `data` | O(1) view |
| `copyMat2` | `utils.h` | 2 | N/A | Any `dst`/`src` overlap safe | Pool at `>= 512K` elems for disjoint, snapshot, & unit-stride square in-place transpose; seq on non-unit-stride square & `memmove` shifts |
| `copySubMat2` | `utils.h` | 2 | N/A | Any `dst`/`src` overlap safe | Delegates to `copyMat2` |
| `fillMat2` | `utils.h` | 2 | N/A | Single output view | Pool (`>= 512K` elems) + SIMD (`col_stride == 1`) |
| `initMat2` | `utils.h` | 2 | N/A | Single output view | Sequential (row-major) |
| `initMat2Parallel` | `utils.h` | 2 | N/A | Single output view | Pool (`>= 64K` elems) |
| `printMat3` | `utils.h` | 3 | N/A | Read-only | Sequential |
| `sliceMat3` | `utils.h` | 3→2 | N/A | Zero-copy shared `data` | O(1) view |
| `transposeMat3` | `utils.h` | 3 | N/A | Zero-copy shared `data` | O(1) view |
| `permuteMat3` | `utils.h` | 3 | N/A | Zero-copy shared `data` | O(1) view |
| `subMat3` | `utils.h` | 3 | N/A | Zero-copy shared `data` | O(1) view |
| `copyMat3` | `utils.h` | 3 | N/A | Any `dst`/`src` overlap safe | Pool at `>= 512K` elems for disjoint, snapshot, & disjoint-slice same-base overlap (batches or `copyMat2` square transpose); seq on `memmove` shifts |
| `copySubMat3` | `utils.h` | 3 | N/A | Any `dst`/`src` overlap safe | Delegates to `copyMat3` |
| `fillMat3` | `utils.h` | 3 | N/A | Single output view | Pool (`>= 512K` elems) + SIMD (`col_stride == 1`) |
| `initMat3` | `utils.h` | 3 | N/A | Single output view | Sequential (`batch→row→col`) |
| `initMat3Parallel` | `utils.h` | 3 | N/A | Single output view | Pool (`>= 64K` elems) |
| `mat2SetNumThreads` | `utils.h` | Runtime | N/A | Not concurrent with matrix ops | Reconfigures shared pool |
| `mat2GetNumThreads` | `utils.h` | Runtime | N/A | Thread-safe query | Queries pool / target count |
| `mulMat2` | `mul.h` | 2 | N/A | `C` disjoint from `A`, `B`; `A`/`B` may alias | Pool (`>= 512K` MACs; `packB >= 64K`) + SIMD; pack-free GEMV/Tiny & Skinny N-parallel paths |
| `gemmMat2` | `mul.h` | 2 | `D` (`[1,N]`) | `C`,`D` disjoint from `A`,`B`; `D == C` same-view OK only if `D->rows == C->rows`; broadcast `D` aliasing `C` UB | Pool (`>= 512K` MACs; `packB >= 64K`; epilogue `>= 512K`) + SIMD; pack-free GEMV/Tiny & Skinny N-parallel paths |
| `mulMat3` | `mul.h` | 3 | `A`, `B` (`batch=1`) | `C` disjoint from `A`, `B`; `A`/`B` may alias | Pool (broadcast-B / batch / intra-slice auto-dispatch) + SIMD; pack-free GEMV/Tiny & Skinny N-parallel paths |
| `gemmMat3` | `mul.h` | 3 | `A`, `B` (`batch=1`); `D` (`[B\|1,M\|1,N]`) | `C`,`D` disjoint from `A`,`B`; `D == C` same-view OK only if non-broadcast (`batch`/`rows` match); broadcast `D` aliasing `C` UB | Pool (broadcast-B / batch / intra-slice auto-dispatch) + SIMD; pack-free GEMV/Tiny & Skinny N-parallel paths |
| `addMat2` | `elementwise.h` | 2 | `A`, `B` (`[M\|1,N\|1]`) | `C` disjoint from `A`, `B`; `A`/`B` may alias | Pool (`>= 512K` elems) + SIMD (`col_stride == 1`) |
| `addMat2InPlace` | `elementwise.h` | 2 | `B` (`[M\|1,N\|1]`) | `A` disjoint from `B` | Pool (`>= 512K` elems) + SIMD (`col_stride == 1`) |
| `subtractMat2` | `elementwise.h` | 2 | `A`, `B` (`[M\|1,N\|1]`) | `C` disjoint from `A`, `B`; `A`/`B` may alias | Pool (`>= 512K` elems) + SIMD (`col_stride == 1`) |
| `subtractMat2InPlace` | `elementwise.h` | 2 | `B` (`[M\|1,N\|1]`) | `A` disjoint from `B` | Pool (`>= 512K` elems) + SIMD (`col_stride == 1`) |
| `mulElemMat2` | `elementwise.h` | 2 | `A`, `B` (`[M\|1,N\|1]`) | `C` disjoint from `A`, `B`; `A`/`B` may alias | Pool (`>= 512K` elems) + SIMD (`col_stride == 1`) |
| `mulElemMat2InPlace` | `elementwise.h` | 2 | `B` (`[M\|1,N\|1]`) | `A` disjoint from `B` | Pool (`>= 512K` elems) + SIMD (`col_stride == 1`) |
| `axpyMat2` | `elementwise.h` | 2 | `X` (`[M\|1,N\|1]`) | `Y` disjoint from `X` | Pool (`>= 512K` elems) + SIMD FMA (`col_stride == 1`) |
| `mapMat2` | `elementwise.h` | 2 | `src` (`[M\|1,N\|1]`) | Disjoint or exact non-broadcast `dst == src`; broadcast `src` aliasing `dst` UB | Sequential (row-major) |
| `mapMat2Parallel` | `elementwise.h` | 2 | `src` (`[M\|1,N\|1]`) | Disjoint or exact non-broadcast `dst == src`; broadcast `src` aliasing `dst` UB | Pool (`>= 64K` elems) |
| `mapBlockMat2` | `elementwise.h` | 2 | `src` (`[M\|1,N\|1]`) | Disjoint (disjoint ptrs guaranteed) or exact non-broadcast `dst == src`; broadcast `src` aliasing `dst` UB | Sequential (row-major; staged for strided/col-bcast) |
| `mapBlockMat2Parallel` | `elementwise.h` | 2 | `src` (`[M\|1,N\|1]`) | Same as `mapBlockMat2` | Pool (`>= 64K` elems; 64-float units if packed 1-D, else row chunks) |
| `mapBlock2Mat2` | `elementwise.h` | 2 | `a`, `b` (`[M\|1,N\|1]`) | Disjoint (disjoint ptrs guaranteed) or exact non-broadcast `dst == a`/`b`; `a`/`b` may alias; broadcast input aliasing `dst` UB | Sequential (row-major; staged for strided/col-bcast) |
| `mapBlock2Mat2Parallel` | `elementwise.h` | 2 | `a`, `b` (`[M\|1,N\|1]`) | Same as `mapBlock2Mat2` | Pool (`>= 64K` elems; 64-float units if packed 1-D, else row chunks) |
| `addMat3` | `elementwise.h` | 3 | `A`, `B` (`[B\|1,M\|1,N\|1]`) | `C` disjoint from `A`, `B`; `A`/`B` may alias | Pool (`>= 512K` elems) + SIMD (`col_stride == 1`) |
| `addMat3InPlace` | `elementwise.h` | 3 | `B` (`[B\|1,M\|1,N\|1]`) | `A` disjoint from `B` | Pool (`>= 512K` elems) + SIMD (`col_stride == 1`) |
| `subtractMat3` | `elementwise.h` | 3 | `A`, `B` (`[B\|1,M\|1,N\|1]`) | `C` disjoint from `A`, `B`; `A`/`B` may alias | Pool (`>= 512K` elems) + SIMD (`col_stride == 1`) |
| `subtractMat3InPlace` | `elementwise.h` | 3 | `B` (`[B\|1,M\|1,N\|1]`) | `A` disjoint from `B` | Pool (`>= 512K` elems) + SIMD (`col_stride == 1`) |
| `mulElemMat3` | `elementwise.h` | 3 | `A`, `B` (`[B\|1,M\|1,N\|1]`) | `C` disjoint from `A`, `B`; `A`/`B` may alias | Pool (`>= 512K` elems) + SIMD (`col_stride == 1`) |
| `mulElemMat3InPlace` | `elementwise.h` | 3 | `B` (`[B\|1,M\|1,N\|1]`) | `A` disjoint from `B` | Pool (`>= 512K` elems) + SIMD (`col_stride == 1`) |
| `axpyMat3` | `elementwise.h` | 3 | `X` (`[B\|1,M\|1,N\|1]`) | `Y` disjoint from `X` | Pool (`>= 512K` elems) + SIMD FMA (`col_stride == 1`) |
| `mapMat3` | `elementwise.h` | 3 | `src` (`[B\|1,M\|1,N\|1]`) | Disjoint or exact non-broadcast `dst == src`; broadcast `src` aliasing `dst` UB | Sequential (`batch→row→col`) |
| `mapMat3Parallel` | `elementwise.h` | 3 | `src` (`[B\|1,M\|1,N\|1]`) | Disjoint or exact non-broadcast `dst == src`; broadcast `src` aliasing `dst` UB | Pool (`>= 64K` elems) |
| `mapBlockMat3` | `elementwise.h` | 3 | `src` (`[B\|1,M\|1,N\|1]`) | Disjoint (disjoint ptrs guaranteed) or exact non-broadcast `dst == src`; broadcast `src` aliasing `dst` UB | Sequential (`batch→row→col`; staged for strided/col-bcast) |
| `mapBlockMat3Parallel` | `elementwise.h` | 3 | `src` (`[B\|1,M\|1,N\|1]`) | Same as `mapBlockMat3` | Pool (`>= 64K` elems; 64-float units if packed 1-D, else flattened `(batch, row)`) |
| `mapBlock2Mat3` | `elementwise.h` | 3 | `a`, `b` (`[B\|1,M\|1,N\|1]`) | Disjoint (disjoint ptrs guaranteed) or exact non-broadcast `dst == a`/`b`; `a`/`b` may alias; broadcast input aliasing `dst` UB | Sequential (`batch→row→col`; staged for strided/col-bcast) |
| `mapBlock2Mat3Parallel` | `elementwise.h` | 3 | `a`, `b` (`[B\|1,M\|1,N\|1]`) | Same as `mapBlock2Mat3` | Pool (`>= 64K` elems; 64-float units if packed 1-D, else flattened `(batch, row)`) |
| `sumMat2` | `reduce.h` | 2→scalar | N/A | Read-only | Pool (`>= 512K` elems, fixed slots) + SIMD (`double` acc) |
| `meanMat2` | `reduce.h` | 2→scalar | N/A | Read-only | Pool (`>= 512K` elems, fixed slots) + SIMD (`double` acc) |
| `maxMat2` | `reduce.h` | 2→scalar | N/A | Read-only | Pool (`>= 512K` elems, fixed slots) + SIMD (NaN-propagating) |
| `reduceSumMat2` | `reduce.h` | 2 (`keepdim`) | N/A | `dst` disjoint from `src` | Pool (`>= 512K` elems) + SIMD (`double` acc) |
| `reduceMeanMat2` | `reduce.h` | 2 (`keepdim`) | N/A | `dst` disjoint from `src` | Pool (`>= 512K` elems) + SIMD (`double` acc) |
| `reduceMaxMat2` | `reduce.h` | 2 (`keepdim`) | N/A | `dst` disjoint from `src` | Pool (`>= 512K` elems) + SIMD (NaN-propagating) |
| `argmaxMat2` | `reduce.h` | 2→`uint32_t[]` | N/A | `dst_indices` disjoint from `src` | Pool (`>= 512K` elems) + SIMD (smallest-idx / first-NaN) |
| `sumMat3` | `reduce.h` | 3→scalar | N/A | Read-only | Pool (`>= 512K` elems, fixed slots) + SIMD (`double` acc) |
| `meanMat3` | `reduce.h` | 3→scalar | N/A | Read-only | Pool (`>= 512K` elems, fixed slots) + SIMD (`double` acc) |
| `maxMat3` | `reduce.h` | 3→scalar | N/A | Read-only | Pool (`>= 512K` elems, fixed slots) + SIMD (NaN-propagating) |
| `reduceSumMat3` | `reduce.h` | 3 (`keepdim`) | N/A | `dst` disjoint from `src` | Pool (`>= 512K` elems) + SIMD (`double` acc) |
| `reduceMeanMat3` | `reduce.h` | 3 (`keepdim`) | N/A | `dst` disjoint from `src` | Pool (`>= 512K` elems) + SIMD (`double` acc) |
| `reduceMaxMat3` | `reduce.h` | 3 (`keepdim`) | N/A | `dst` disjoint from `src` | Pool (`>= 512K` elems) + SIMD (NaN-propagating) |
| `argmaxMat3` | `reduce.h` | 3→`uint32_t[]` | N/A | `dst_indices` disjoint from `src` | Pool (`>= 512K` elems) + SIMD (smallest-idx / first-NaN) |

---

## 3. Header: `mat/include/utils.h`

Defines the `Mat2` and `Mat3` view descriptors, initializer callbacks, zero-copy view transforms, strided/overlapping copy helpers, constant fills, sequential/parallel initializers, and thread-pool configuration.

### 3.1 View Structs

#### `Mat2`

```c
typedef struct {
  uint32_t rows, cols;
  uint32_t row_stride; // row stride in elements
  uint32_t col_stride; // column stride in elements; 1 for a contiguous row-major matrix
  float *data;
} Mat2;
```

- **Fields**:
  - `rows`, `cols`: Matrix dimensions (`M × N`).
  - `row_stride`: Offset in `float` elements between adjacent rows `(i, j)` and `(i + 1, j)`.
  - `col_stride`: Offset in `float` elements between adjacent columns `(i, j)` and `(i, j + 1)`. Set to `1` for row-major layouts.
  - `data`: Non-owning pointer to element `(0, 0)`. May be `NULL` only when `rows == 0 || cols == 0`.
- **Addressing**: `data[(size_t)i * row_stride + (size_t)j * col_stride]`.

#### `Mat3`

```c
typedef struct {
  uint32_t batch, rows, cols;
  uint32_t batch_stride; // batch stride in elements
  uint32_t row_stride;   // row stride in elements
  uint32_t col_stride;   // column stride in elements; 1 for row-major
  float *data;
} Mat3;
```

- **Fields**:
  - `batch`, `rows`, `cols`: Tensor dimensions (`B × M × N`).
  - `batch_stride`: Offset in `float` elements between consecutive batch slices `(b, i, j)` and `(b + 1, i, j)`.
  - `row_stride`: Offset in `float` elements between adjacent rows.
  - `col_stride`: Offset in `float` elements between adjacent columns (`1` for row-major slices).
  - `data`: Non-owning pointer to element `(0, 0, 0)`. May be `NULL` only when `batch == 0 || rows == 0 || cols == 0`.
- **Addressing**: `data[(size_t)b * batch_stride + (size_t)i * row_stride + (size_t)j * col_stride]`.

### 3.2 Initializer Callbacks

```c
typedef float (*Mat2InitFn)(uint32_t row, uint32_t col, void *ctx);
typedef float (*Mat3InitFn)(uint32_t batch, uint32_t row, uint32_t col, void *ctx);
```

- Invoked by `initMat2`/`initMat2Parallel` and `initMat3`/`initMat3Parallel` to compute each element's value from its logical coordinates and caller-provided `ctx` pointer (`NULL` allowed when unused).

---

### 3.3 `Mat2` Functions

#### `printMat2`

```c
void printMat2(const Mat2 *m);
```

- **Parameters**: `m` — input 2-D view to print to `stdout`.
- **Preconditions**: `m != NULL`. When `m->rows > 0 && m->cols > 0`, `m->data` must point to readable memory covering `m`.
- **Behavior**: Prints `m->rows` lines, each element formatted as `" %6.4f"`, ending each row with `'\n'`. If `m->rows == 0`, prints nothing.
- **Aliasing**: Read-only.
- **Parallelism**: Sequential.
- **Usage note**: Diagnostic helper; works on padded, transposed, and sub-matrix views.

#### `transposeMat2`

```c
Mat2 transposeMat2(const Mat2 *m);
```

- **Parameters**: `m` — source 2-D view.
- **Returns**: A `Mat2` with `rows = m->cols`, `cols = m->rows`, `row_stride = m->col_stride`, `col_stride = m->row_stride`, and `data = m->data`.
- **Preconditions**: `m != NULL`.
- **Aliasing**: Zero-copy view sharing `m->data`. Mutations through the returned view modify `m`'s backing buffer.
- **Parallelism**: None (O(1) struct construction).
- **Usage note**: Returns a plain `Mat2` view usable directly with **all** library functions (e.g., `mulMat2(&C, &A, &Bt)` avoids an explicit transpose copy; `copyMat2(&A, &At)` performs an in-place square transpose when `A` is square).

#### `subMat2`

```c
Mat2 subMat2(const Mat2 *m, uint32_t row_off, uint32_t col_off,
             uint32_t rows, uint32_t cols);
```

- **Parameters**:
  - `m` — parent 2-D view.
  - `row_off`, `col_off` — top-left starting coordinates in `m`.
  - `rows`, `cols` — dimensions of the sub-matrix view.
- **Returns**: Zero-copy `rows × cols` sub-view with the same `row_stride` and `col_stride` as `m`.
- **Preconditions**: `m != NULL`, `row_off <= m->rows`, `rows <= m->rows - row_off`, `col_off <= m->cols`, `cols <= m->cols - col_off`, and `m->data != NULL` when `rows > 0 && cols > 0`.
- **Defensive release & zero-dim `NULL` safety**:
  - Under `-DNDEBUG`, returns `{0, 0, 0, 0, NULL}` if `m == NULL`, `{0, 0, m->row_stride, m->col_stride, NULL}` if out-of-bounds, or `{0, 0, 1, 1, NULL}` if a non-empty sub-view (`rows > 0 && cols > 0`) is requested when `m->data == NULL` (preventing `NULL + offset` pointer arithmetic).
  - Whenever `rows == 0 || cols == 0`, `data` is copied from `m->data` without pointer addition (safe even if `m->data == NULL` or `row_off == m->rows` / `col_off == m->cols`). When non-empty, `data` is advanced only if the computed byte offset is non-zero.
- **Aliasing**: Shares `m->data`.
- **Parallelism**: None (O(1)).
- **Usage note**: Returns a plain `Mat2` view usable with **all** library functions and composable with `transposeMat2` and nested `subMat2` calls.

#### `copyMat2`

```c
void copyMat2(Mat2 *dst, const Mat2 *src);
```

- **Parameters**:
  - `dst` — destination view (at least `src->rows × src->cols`).
  - `src` — source view copied into the top-left `src->rows × src->cols` region of `dst`.
- **Preconditions**: `dst != NULL`, `src != NULL`, `src->rows <= dst->rows`, `src->cols <= dst->cols`. When `src->rows > 0 && src->cols > 0`, `dst->data != NULL && src->data != NULL`. `dst` must not self-overlap.
- **Defensive release behavior**: Returns without writing if pointers are `NULL`, `src` exceeds `dst`, dimensions are zero, non-empty `data` is `NULL`, or upfront snapshot allocation overflows/fails (atomic OOM: zero partial writes to `dst`).
- **Aliasing & overlap guarantees**: Safely handles **all** overlapping and disjoint `dst`/`src` buffer relationships (exact bit patterns preserved):
  1. **Exact self-copy**: `dst->data == src->data` with matching active strides → immediate no-op.
  2. **Disjoint accessed spans** (determined via overflow-checked `uintptr_t` byte intervals over the accessed `src->rows × src->cols` region — so disjoint sub-regions of the same allocation take the fast path):
     - Both `col_stride == 1`: bulk or per-row `memcpy`.
     - Both `row_stride == 1`: bulk or per-column `memcpy`.
     - Transposed pair (`dst->col_stride == 1 && src->row_stride == 1` or vice versa): cache-blocked 32×32 padded-tile transpose.
     - General strides: elementwise strided copy.
  3. **Overlapping square in-place transpose** (`M == N`, `dst->data == src->data`, `dst->row_stride == src->col_stride`, `dst->col_stride == src->row_stride`): zero-allocation 32×32 blocked in-place swap (parallelized across symmetric block-row pairs when `col_stride == 1` or `row_stride == 1`).
  4. **Overlapping same-stride shift** (both contiguous row-major with equal `row_stride >= N` or `M == 1`; or both column-major with equal `col_stride >= M` or `N == 1`): zero-allocation `memmove` (single `memmove` when densely packed; directional forward/backward row or column `memmove` otherwise).
  5. **General complex overlap** (e.g., rectangular in-place transpose or cross-strided overlap): snapshots `src` into a contiguous temporary buffer (1024-float stack buffer for `M * N <= 1024`, otherwise one upfront `malloc` before any writes to `dst` so allocation failure leaves `dst` untouched), then copies into `dst`.
- **Parallelism**: Disjoint path, both halves of the snapshot path, and unit-stride (`col_stride == 1` or `row_stride == 1`) square in-place transpose use the shared thread pool when `(uint64_t)src->rows * src->cols >= MAT2_ELEMENTWISE_THREAD_MIN_WORK` (default `524,288` elements). Only non-unit-stride square in-place transpose and `memmove` shifts (path 4) execute sequentially.
- **Usage note**: Elements of `dst` outside `[0, src->rows) × [0, src->cols)` are untouched. Ideal for materializing transposed/strided views into contiguous buffers or safely shifting sub-regions within one matrix.

#### `copySubMat2`

```c
void copySubMat2(Mat2 *dst, uint32_t dst_row, uint32_t dst_col,
                 const Mat2 *src, uint32_t src_row, uint32_t src_col,
                 uint32_t rows, uint32_t cols);
```

- **Parameters**:
  - `dst`, `dst_row`, `dst_col` — destination matrix and top-left target offset.
  - `src`, `src_row`, `src_col` — source matrix and top-left source offset.
  - `rows`, `cols` — dimensions of the sub-region to copy.
- **Preconditions**: `dst != NULL && src != NULL`; both `[dst_row, dst_row + rows) × [dst_col, dst_col + cols)` and `[src_row, src_row + rows) × [src_col, src_col + cols)` must lie within `dst` and `src` respectively. `dst` must not self-overlap.
- **Defensive release behavior**: Returns without writing if pointers are `NULL`, either sub-range is out-of-bounds, `rows == 0 || cols == 0`, non-empty `dst->data == NULL || src->data == NULL` (guarded before sub-view pointer arithmetic), or upfront snapshot allocation fails.
- **Aliasing & Parallelism**: Equivalent to constructing `subMat2` views and calling `copyMat2`, inheriting all overlap-safe and parallel fast paths (`MAT2_ELEMENTWISE_THREAD_MIN_WORK`).
- **Usage note**: Convenience shorthand for block copies and in-matrix block shifts.

#### `fillMat2`

```c
void fillMat2(Mat2 *m, float value);
```

- **Parameters**: `m` — target 2-D view; `value` — constant `float` written to every element.
- **Preconditions**: `m != NULL`; `m->data != NULL` if `m->rows > 0 && m->cols > 0`; `m` must not self-overlap.
- **Aliasing**: Writes only elements inside `m` (preserves padding and surrounding buffer memory). Preserves exact bit patterns (`-0.0f`, `NaN`, etc.).
- **Parallelism**: SIMD fast path when `col_stride == 1`, scalar otherwise. Dispatches onto the shared thread pool when `(uint64_t)m->rows * m->cols >= MAT2_ELEMENTWISE_THREAD_MIN_WORK` (default `524,288` elements; `min_chunk = cols >= 128 ? 1 : 16`).
- **Usage note**: Prefer `fillMat2` over `initMat2` for constant fills to get SIMD throughput and zero callback overhead.

#### `initMat2`

```c
void initMat2(Mat2 *m, Mat2InitFn fn, void *ctx);
```

- **Parameters**:
  - `m` — target 2-D view.
  - `fn` — callback `float fn(uint32_t row, uint32_t col, void *ctx)`.
  - `ctx` — opaque user pointer forwarded to `fn` (may be `NULL`).
- **Preconditions**: `m != NULL && fn != NULL`; `m->data != NULL` if non-empty; `m` must not self-overlap.
- **Aliasing**: Single output view. If `m->rows == 0 || m->cols == 0`, returns immediately without calling `fn`.
- **Parallelism**: Strictly sequential in deterministic row-major order (`row = 0..rows-1`, `col = 0..cols-1`).
- **Usage note**: Safe for stateful callbacks (e.g., passing an `Rng *` in `ctx` for reproducible random initialization).

#### `initMat2Parallel`

```c
void initMat2Parallel(Mat2 *m, Mat2InitFn fn, void *ctx);
```

- **Parameters**: Same as `initMat2`.
- **Preconditions**: Same as `initMat2`, plus `fn` **must be thread-safe** with respect to `ctx` (e.g., stateless coordinate formula or read-only `ctx`).
- **Aliasing**: Single output view; disjoint row chunks are written concurrently by worker threads. Invokes `fn` 0 times when `rows == 0 || cols == 0`.
- **Parallelism**: Shared thread pool when `(uint64_t)m->rows * m->cols >= MAT2_INIT_THREAD_MIN_WORK` (default `65,536` elements; `min_chunk = cols >= 128 ? 1 : 16`). Falls back inline for smaller views or `rows < 2`.
- **Usage note**: Do not pass an unsynchronized mutable `Rng *` as `ctx`; use `initMat2` or a deterministic coordinate hash instead.

---

### 3.4 `Mat3` Functions

#### `printMat3`

```c
void printMat3(const Mat3 *m);
```

- **Parameters**: `m` — input 3-D view to print to `stdout`.
- **Preconditions**: `m != NULL`; valid readable `data` when non-empty.
- **Behavior**: For each `b` in `0..m->batch-1`, prints `"[batch %u]\n"` followed by `printMat2` on `sliceMat3(m, b)`. Prints nothing if `m->batch == 0`.
- **Aliasing**: Read-only.
- **Parallelism**: Sequential.

#### `sliceMat3`

```c
Mat2 sliceMat3(const Mat3 *m, uint32_t b);
```

- **Parameters**: `m` — parent 3-D view; `b` — batch index (`0 <= b < m->batch`).
- **Returns**: Zero-copy `Mat2` view with `rows = m->rows`, `cols = m->cols`, `row_stride = m->row_stride`, `col_stride = m->col_stride`, and `data = m->data + (size_t)b * m->batch_stride` for non-empty slices with `m->data != NULL` (when the offset is non-zero). Empty slices (`rows == 0 || cols == 0`) preserve `m->data` verbatim, including `NULL`, without pointer arithmetic.
- **Preconditions**: `m != NULL && b < m->batch` (and `m->data != NULL` when `m->rows > 0 && m->cols > 0`; no release bounds check — relies on `assert`, though `m->data == NULL` is preserved without `NULL + offset` pointer arithmetic under `-DNDEBUG`).
- **Aliasing**: Shares `m->data`.
- **Parallelism**: None (O(1)).
- **Usage note**: Returns a plain `Mat2` view usable with **all** `Mat2` library functions, even when `m` was produced by `permuteMat3` or `subMat3`.

#### `transposeMat3`

```c
Mat3 transposeMat3(const Mat3 *m);
```

- **Parameters**: `m` — source 3-D view.
- **Returns**: Zero-copy `Mat3` view with the last two dimensions (`rows`/`cols`) and strides (`row_stride`/`col_stride`) swapped; `batch` and `batch_stride` are unchanged. Equivalent to `permuteMat3(m, 0, 2, 1)`.
- **Preconditions**: `m != NULL`.
- **Aliasing**: Shares `m->data`.
- **Parallelism**: None (O(1)).
- **Usage note**: Returns a plain `Mat3` view usable with **all** `Mat3` library functions (e.g., `Q * K^T` in batched attention without copying `K`).

#### `permuteMat3`

```c
Mat3 permuteMat3(const Mat3 *m, uint32_t d0, uint32_t d1, uint32_t d2);
```

- **Parameters**:
  - `m` — source 3-D view.
  - `d0`, `d1`, `d2` — target axis ordering from `{0, 1, 2}`, where `0 = batch`, `1 = rows`, `2 = cols`.
- **Returns**: Zero-copy `Mat3` view whose `(batch, rows, cols)` and `(batch_stride, row_stride, col_stride)` are drawn from original axes `(d0, d1, d2)`.
- **Preconditions**: `m != NULL`, `d0, d1, d2 < 3`, and `d0`, `d1`, `d2` pairwise distinct.
- **Defensive release behavior**: Returns `*m` unchanged if `(d0, d1, d2)` is not a valid permutation of `{0, 1, 2}`.
- **Aliasing**: Shares `m->data`.
- **Parallelism**: None (O(1)).
- **Usage note**: Returns a plain `Mat3` view usable with **all** `Mat3` library functions (and `sliceMat3` yields a valid arbitrarily-strided `Mat2` view).

#### `subMat3`

```c
Mat3 subMat3(const Mat3 *m, uint32_t batch_off, uint32_t row_off,
             uint32_t col_off, uint32_t batch, uint32_t rows, uint32_t cols);
```

- **Parameters**:
  - `m` — parent 3-D view.
  - `batch_off`, `row_off`, `col_off` — starting coordinates in `m`.
  - `batch`, `rows`, `cols` — extents of the 3-D sub-view.
- **Returns**: Zero-copy `batch × rows × cols` sub-view preserving all three strides of `m`.
- **Preconditions**: `m != NULL`, `batch_off <= m->batch && batch <= m->batch - batch_off`, `row_off <= m->rows && rows <= m->rows - row_off`, `col_off <= m->cols && cols <= m->cols - col_off`, and `m->data != NULL` when `batch > 0 && rows > 0 && cols > 0`.
- **Defensive release & zero-dim `NULL` safety**:
  - Under `-DNDEBUG`, returns `{0, 0, 0, 0, 0, 0, NULL}` if `m == NULL`, `{0, 0, 0, m->batch_stride, m->row_stride, m->col_stride, NULL}` if out-of-bounds, or `{0, 0, 0, 1, 1, 1, NULL}` if a non-empty sub-view (`batch > 0 && rows > 0 && cols > 0`) is requested when `m->data == NULL` (preventing `NULL + offset` pointer arithmetic).
  - Whenever `batch == 0 || rows == 0 || cols == 0`, keeps `data = m->data` without pointer arithmetic (safe even when `m->data == NULL` or offsets equal parent dimensions).
- **Aliasing**: Shares `m->data`.
- **Parallelism**: None (O(1)).
- **Usage note**: Returns a plain `Mat3` view usable with **all** `Mat3` library functions.

#### `copyMat3`

```c
void copyMat3(Mat3 *dst, const Mat3 *src);
```

- **Parameters**:
  - `dst` — destination 3-D view (at least `src->batch × src->rows × src->cols`).
  - `src` — source 3-D view copied into the leading `src->batch × src->rows × src->cols` region of `dst`.
- **Preconditions**: `dst != NULL && src != NULL`, `src->batch <= dst->batch`, `src->rows <= dst->rows`, `src->cols <= dst->cols`. Valid `data` when non-empty. `dst` must not self-overlap.
- **Defensive release behavior**: Returns without writing on `NULL` pointers, shape mismatch, zero extents, non-empty `NULL` data, size overflow, or upfront scratch/snapshot allocation failure (atomic OOM: zero partial writes across all batches).
- **Aliasing & overlap guarantees**: Safely handles **all** disjoint and overlapping `dst`/`src` layouts (exact float bits preserved):
  1. **Exact self-copy**: matching `data` and active strides → immediate no-op.
  2. **Disjoint accessed spans** (checked over accessed `B × M × N` byte spans): flattened `(batch, row)` parallel dispatch across packed bulk `memcpy`, contiguous row `memcpy`, column-major `memcpy`, 32×32 tiled transpose, or generic strided copy. (Falls back to per-slice `copyMat2` if `(uint64_t)B * M > UINT32_MAX`.)
  3. **Single-batch overlap (`B == 1`)**: delegates directly to `copyMat2` (preserving upfront atomic OOM handling).
  4. **Overlapping same-stride contiguous-row 3-D shift**: both `col_stride == 1`, equal `batch_stride`, and non-overlapping row/batch packing → zero-allocation bulk `memmove` (when densely packed) or directional slice/row `memmove`.
  5. **Overlapping disjoint-slice same-base views** (`dst->data == src->data`, equal `batch_stride`, and each slice's accessed offset span `< batch_stride`, e.g., batched in-place square transpose): square transposes and slices up to 1024 elements need no heap storage; larger non-transpose slices reserve a single scratch buffer of one packed slice per concurrent task (up to `min(B, active_threads)` slices) upfront before any writes, so allocation failure leaves every batch unchanged.
  6. **General complex 3-D overlap** (e.g., cross-batch permutation copy in-place): reserves one contiguous temporary buffer upfront before any writes (1024-float stack buffer or `malloc`; allocation failure leaves `dst` untouched), snapshots `src`, and writes back via disjoint paths.
- **Parallelism**: Disjoint path and snapshot passes flatten `B * M` logical rows onto the shared thread pool when `(uint64_t)B * M * N >= MAT2_ELEMENTWISE_THREAD_MIN_WORK` (default `524,288` elements). Disjoint-slice same-base overlap (path 5) is also parallelized at `>= MAT2_ELEMENTWISE_THREAD_MIN_WORK` — across batches/task slots when `slice_work < threshold` or `B >= active_threads`, or internally inside `copyMat2` (e.g., unit-stride square in-place transpose) for few large slices. Single-batch overlap (path 3) inherits `copyMat2`'s parallelism. Only `memmove` shifts (path 4) and non-unit-stride square transposes execute strictly sequentially.
- **Usage note**: Ideal for materializing `permuteMat3` views into contiguous memory or safely shifting/transposing batched tensors in place.

#### `copySubMat3`

```c
void copySubMat3(Mat3 *dst, uint32_t dst_batch, uint32_t dst_row,
                 uint32_t dst_col, const Mat3 *src, uint32_t src_batch,
                 uint32_t src_row, uint32_t src_col, uint32_t batch,
                 uint32_t rows, uint32_t cols);
```

- **Parameters**: Destination view & `(dst_batch, dst_row, dst_col)` offset; source view & `(src_batch, src_row, src_col)` offset; `(batch, rows, cols)` copy extents.
- **Preconditions**: `dst != NULL && src != NULL`; both 3-D sub-regions must fit within their respective tensors; `dst` must not self-overlap.
- **Defensive release behavior**: Returns without writing if pointers are `NULL`, either range is out-of-bounds, any extent is `0`, non-empty `dst->data == NULL || src->data == NULL` (guarded before sub-view pointer arithmetic), or upfront scratch/snapshot allocation fails.
- **Aliasing & Parallelism**: Constructs `subMat3` views and delegates to `copyMat3`.

#### `fillMat3`

```c
void fillMat3(Mat3 *m, float value);
```

- **Parameters**: `m` — target 3-D view; `value` — constant `float` written to every element.
- **Preconditions**: `m != NULL`; valid `data` when non-empty; `m` must not self-overlap.
- **Aliasing**: Single output view; preserves exact float bit patterns and leaves out-of-view padding untouched.
- **Parallelism**: SIMD when `col_stride == 1`, scalar otherwise. Flattens `batch * rows` onto the shared thread pool when `(uint64_t)batch * rows * cols >= MAT2_ELEMENTWISE_THREAD_MIN_WORK` (default `524,288` elements; falls back to per-slice `fillMat2` if `batch * rows > UINT32_MAX`).

#### `initMat3`

```c
void initMat3(Mat3 *m, Mat3InitFn fn, void *ctx);
```

- **Parameters**: `m` — target 3-D view; `fn` — `Mat3InitFn` callback; `ctx` — opaque user pointer (`NULL` allowed).
- **Preconditions**: `m != NULL && fn != NULL`; valid `data` when non-empty; `m` must not self-overlap.
- **Aliasing**: Single output view. Invokes `fn` 0 times if any extent is `0`.
- **Parallelism**: Strictly sequential in deterministic `(batch, row, col)` order; safe for stateful callbacks.

#### `initMat3Parallel`

```c
void initMat3Parallel(Mat3 *m, Mat3InitFn fn, void *ctx);
```

- **Parameters**: Same as `initMat3`.
- **Preconditions**: Same as `initMat3`, plus `fn` **must be thread-safe** with respect to `ctx`.
- **Aliasing**: Single output view; disjoint `(batch, row)` chunks are written concurrently. Invokes `fn` 0 times if any extent is `0`.
- **Parallelism**: Shared thread pool over flattened `batch * rows` chunks (or per-slice `rows` if `batch * rows > UINT32_MAX`) when `(uint64_t)batch * rows * cols >= MAT2_INIT_THREAD_MIN_WORK` (default `65,536` elements; `min_chunk = cols >= 128 ? 1 : 16`).

---

### 3.5 Runtime Thread-Pool Configuration

#### `mat2SetNumThreads` / `mat2GetNumThreads`

```c
void mat2SetNumThreads(uint32_t num_threads);
uint32_t mat2GetNumThreads(void);
```

- **Semantics**: Configures or queries the total thread count used by the shared thread pool, **including the calling thread** (`1` = single-threaded inline execution with zero background workers; `T >= 2` = calling thread + `T - 1` background workers).
- **Resolution precedence**:
  1. Non-zero `num_threads` set via `mat2SetNumThreads(n)`.
  2. If configured count is `0` (initial state or after `mat2SetNumThreads(0)`): parses the `MAT2_NUM_THREADS` environment variable as a base-10 unsigned integer (ignored if unset, empty, or `0`).
  3. Platform core detection:
     - **Windows 7+**: physical core count across all processor groups via `GetLogicalProcessorInformationEx(RelationProcessorCore, ...)` (avoids SMT FMA-port contention and the 64-CPU single-group limit of `GetSystemInfo`), falling back to `GetSystemInfo`.
     - **POSIX (macOS / Linux / BSD)**: `sysconf(_SC_NPROCESSORS_ONLN)`.
  4. Clamped to `[1, MAT2_MAX_THREADS]` (default cap: `16`).
- **Lifecycle**:
  - The thread pool is initialized lazily on the first parallel-eligible matrix call and destroyed automatically at process exit (`atexit`, skipped if the pool is still busy).
  - `mat2SetNumThreads` immediately shuts down any existing pool so the next parallel call lazily creates a pool with the new count.
  - `mat2GetNumThreads` returns the actual active thread count (`worker_count + 1`, or `1` if single-threaded) when the pool is initialized, or the resolved target thread count beforehand.
- **Concurrency & re-entrancy rules**:
  - **Forbidden**: `mat2SetNumThreads` **must NOT be called concurrently** with any matrix operation.
  - **Safe concurrent / nested matrix calls**: Parallel dispatch is guarded by a non-blocking atomic busy flag. If two caller threads invoke parallel matrix operations simultaneously (or a callback triggers a nested matrix op), the first caller uses the shared pool and concurrent/nested callers safely fall back to inline single-threaded execution without deadlock.

---

## 4. Header: `mat/include/mul.h`

Provides BLIS-style blocked, SIMD-accelerated 2-D and batched 3-D matrix multiplication and general matrix multiply-accumulate (GEMM). Includes `utils.h`.

> **Fast paths (GEMV, Tiny GEMM & Skinny N-parallel)**: `mulMat2`, `gemmMat2`, `mulMat3`, and `gemmMat3` automatically bypass BLIS panel packing (with zero heap allocation) for `M == 1` (row-GEMV), `N == 1` (column-GEMV, mapped onto row-GEMV via transposed views), and Tiny shapes (`M > 1 && N > 1 && (uint64_t)M * N * K <= MATMUL_TINY_MAX_WORK`, default `4,096` MACs; applies in `Mat2`, single-batch `Mat3`, and `Mat3` batch-parallel mode). For skinny shapes (`2 <= M <= 2 * MR`, `ceil(N / NR) >= 4`, `M * N * K >= MATMUL_SKINNY_THREAD_MIN_WORK`, `active_threads > 1`), `Mat2` (and single-batch / intra-slice `Mat3`) partitions `N` panels across the thread pool with stack-local `packA`/`packB` (`MATMUL_SKINNY_KC`) and a single barrier over full `K`. Public signatures, aliasing rules (including `D == C`), fused row-bias broadcast, NaN/Inf protection, and numerical/rounding contracts are unchanged.

### `mulMat2`

```c
void mulMat2(Mat2 *C, const Mat2 *A, const Mat2 *B);
```

- **Operation**: Computes `C = A * B`. Equivalent to `gemmMat2(C, A, B, 1.0f, NULL, 0.0f)`.
- **Parameters**:
  - `C` — output matrix (`M × N`); every element is overwritten.
  - `A` — left operand (`M × K`).
  - `B` — right operand (`K × N`).
- **Preconditions**: `C != NULL && A != NULL && B != NULL`; `A->rows == C->rows`, `B->cols == C->cols`, `A->cols == B->rows`; `C` must not self-overlap.
- **Zero-dimension / NaN protection**:
  - If `M == 0 || N == 0`: safe no-op.
  - If `K == 0` (with `M > 0 && N > 0`): writes `+0.0f` to every element of `C` without reading `A`, `B`, or prior `C`.
  - Pre-existing `NaN`/`Inf` values in `C` are never read and cannot contaminate results.
- **Aliasing**: `C` must not overlap `A` or `B`. `A` and `B` may alias or overlap each other (e.g., `mulMat2(&C, &A, &A)` or `mulMat2(&C, &A, &At)`).
- **Parallelism**:
  - Pack-free GEMV (`M == 1` or `N == 1`): parallelized across the output length (`N` or `M`) when `(uint64_t)K * out_len >= MATMUL_GEMV_THREAD_MIN_WORK` (default `524,288` MACs) and `out_len >= 2`.
  - Pack-free Tiny GEMM (`M > 1 && N > 1 && M * N * K <= MATMUL_TINY_MAX_WORK`): runs inline with SIMD kernels and zero packing/heap overhead.
  - Skinny N-parallel (`2 <= M <= 2 * MR`, `ceil(N / NR) >= 4`, `active_threads > 1`): parallelized across `N` panels with stack-local `packA`/`packB` (`MATMUL_SKINNY_KC`, default `256`) when `M * N * K >= MATMUL_SKINNY_THREAD_MIN_WORK` (default `524,288` MACs).
  - Panel packing (`packB`): parallelized when `(uint64_t)kc * nc >= MATMUL_PACKB_THREAD_MIN_WORK` (default `65,536`).
  - Macro-panel compute (`M` aligned to `2 * MR`): parallelized when `(uint64_t)M * nc * kc >= MATMUL_THREAD_MIN_WORK` (default `524,288` MACs).
  - Clear fallback (`K == 0`): parallelized when `(uint64_t)M * N >= MATMUL_EPILOGUE_THREAD_MIN_WORK` (default `524,288`).
- **Rounding caveat**: Results may differ from a naive triple loop in the last ULP(s) due to FMA, `KC`-blocked accumulation, and multithreading.
- **Usage note**: Works directly on row-major, padded, sub-matrix, and `transposeMat2` views for `A`, `B`, and `C`.

### `gemmMat2`

```c
void gemmMat2(Mat2 *C, const Mat2 *A, const Mat2 *B, float alpha,
              const Mat2 *D, float beta);
```

- **Operation**: Computes `C = alpha * A * B + beta * D`.
- **Parameters**:
  - `C` — output matrix (`M × N`).
  - `A` — left operand (`M × K`).
  - `B` — right operand (`K × N`).
  - `alpha` — scalar multiplier for `A * B`.
  - `D` — optional addend matrix (may be `NULL`). When `D != NULL && beta != 0.0f`, `D` may have shape `M × N` (exact) or **`1 × N` (row-bias broadcast)**: row `0` of `D` is broadcast across all `M` rows of `C`, fused directly into the microkernel epilogue write-back (and handled identically in the `alpha == 0.0f || K == 0` scale path and GEMV/Tiny/Skinny fast paths).
  - `beta` — scalar multiplier for `D`.
- **Preconditions**: `C != NULL && A != NULL && B != NULL`; `A->rows == C->rows`, `B->cols == C->cols`, `A->cols == B->rows`; if `D != NULL && beta != 0.0f`, `(D->rows == C->rows || D->rows == 1) && D->cols == C->cols`; `C` must not self-overlap.
- **Special scalar & `NULL` rules (NaN protection)**:
  - `M == 0 || N == 0`: safe no-op.
  - `alpha == 0.0f` or `K == 0`: **`A` and `B` are never read** (prevents `0 * NaN` / `0 * Inf`).
    - If `beta == 0.0f || D == NULL`: sets `C = +0.0f` without reading `C` or `D`.
    - Otherwise: computes `C = beta * D` (broadcasting row `0` if `D->rows == 1`; if `D` is the exact same non-broadcast view as `C` and `beta == 1.0f`, returns immediately without touching `C`).
  - `alpha != 0.0f && K > 0`:
    - If `beta == 0.0f || D == NULL`: drops the `D` term (`D` and prior `C` are never read) and overwrites `C` with `alpha * A * B`.
    - Otherwise: fuses `+ beta * D` (including `[1, N]` row-bias broadcast via `d_row_stride = 0`) directly into the first `pc == 0` microkernel write-back.
- **Aliasing**:
  - `C` and (when active) `D` must not overlap `A` or `B`. `A` and `B` may alias or overlap each other.
  - **In-place accumulate (`D == C`)**: Permitted **only** when `D` is the **exact same non-broadcast view** as `C` (`D->rows == C->rows`, with identical `data`, `cols`, and active strides), computing `C = alpha * A * B + beta * C`.
  - **Forbidden (Undefined behavior)**: Any partial overlap between `C` and `D` (e.g., shifted sub-views or `D = transposeMat2(&C)`), OR a row-bias broadcast `D` (`D->rows == 1 && C->rows > 1`) overlapping `C` (e.g., `D = subMat2(&C, 0, 0, 1, N)`).
- **Parallelism**: Same thresholds and GEMV/Tiny/Skinny fast paths as `mulMat2` (`MATMUL_TINY_MAX_WORK`, `MATMUL_GEMV_THREAD_MIN_WORK`, `MATMUL_SKINNY_THREAD_MIN_WORK`, `MATMUL_SKINNY_KC`, `MATMUL_PACKB_THREAD_MIN_WORK`, `MATMUL_THREAD_MIN_WORK`, `MATMUL_EPILOGUE_THREAD_MIN_WORK`).
- **Rounding caveat**: Same last-bit FMA/blocking/threading caveat as `mulMat2`.

### `mulMat3`

```c
void mulMat3(Mat3 *C, const Mat3 *A, const Mat3 *B);
```

- **Operation**: Batched 3-D matrix multiply `C[b] = A[b] * B[b]` for `0 <= b < C->batch`. Equivalent to `gemmMat3(C, A, B, 1.0f, NULL, 0.0f)`.
- **Parameters & Shapes**: `C` is `[B, M, N]`, `A` is `[Ba, M, K]`, `B` is `[Bb, K, N]`, with `Ba ∈ {B, 1}` and `Bb ∈ {B, 1}` (`batch == 1` broadcasts slice `0` across all `B` output slices).
- **Preconditions, Aliasing, Parallelism, and Rounding**: Identical to `gemmMat3` with `alpha = 1.0f, D = NULL, beta = 0.0f`.

### `gemmMat3`

```c
void gemmMat3(Mat3 *C, const Mat3 *A, const Mat3 *B, float alpha,
              const Mat3 *D, float beta);
```

- **Operation**: Batched 3-D GEMM `C[b] = alpha * A[b] * B[b] + beta * D[b]` for `0 <= b < C->batch`.
- **Parameters & Shapes**:
  - `C`: `[B, M, N]`.
  - `A`: `[Ba, M, K]` with `Ba ∈ {B, 1}` (`batch == 1` broadcasts across all `B` output slices).
  - `B`: `[Bb, K, N]` with `Bb ∈ {B, 1}` (`batch == 1` broadcasts across all `B` output slices).
  - `D`: optional `[Bd, Md, N]` (required only when `D != NULL && beta != 0.0f`) with `Bd ∈ {B, 1}` and `Md ∈ {M, 1}`, covering `[B, M, N]`, `[1, M, N]`, `[B, 1, N]`, and `[1, 1, N]`. Batch broadcast (`Bd == 1`) and row-bias broadcast (`Md == 1`) compose orthogonally and fuse directly into the microkernel epilogue write-back.
- **Preconditions**: `C != NULL && A != NULL && B != NULL`; matching `M`, `N`, `K` and valid broadcast dimensions (`A->batch ∈ {B, 1}`, `B->batch ∈ {B, 1}`, and when `D != NULL && beta != 0.0f`: `D->batch ∈ {B, 1}`, `D->rows ∈ {M, 1}`, `D->cols == N`); `C` must not self-overlap.
- **Special scalar & `NULL` rules (NaN protection)**:
  - `B == 0 || M == 0 || N == 0`: safe no-op.
  - `alpha == 0.0f` or `K == 0`: `A` and `B` are never read; clears `C` if `beta == 0.0f || D == NULL`, else scales `C = beta * D` with full `[B|1, M|1, N]` broadcasting (immediate no-op if exact non-broadcast `D == C` and `beta == 1.0f`).
  - `beta == 0.0f || D == NULL`: drops `D` without reading `D` or prior `C`.
- **Aliasing**:
  - `C` and (when active) `D` must not overlap `A` or `B`. `A` and `B` may alias or overlap each other.
  - **In-place accumulate (`D == C`)**: Permitted **only** when `D` is the **exact same non-broadcast view** as `C` (which requires `D->batch == C->batch && D->rows == C->rows` and identical `data`, `cols`, and active strides).
  - **Forbidden (Undefined behavior)**:
    - Any partial overlap between `C` and `D`.
    - Any **broadcast `D` (`D->batch == 1 && C->batch > 1`, or `D->rows == 1 && C->rows > 1`) overlapping `C`** (concurrent writes to `C` race with other batches/rows reading broadcast slices or rows of `D`).
- **Parallelism**: Automatically chooses among four execution strategies:
  1. **Single batch (`B == 1`)**: delegates directly to `gemmMat2`.
  2. **Broadcast `B` (`B->batch == 1, C->batch > 1`)**: packs shared `B` once per `(jc, pc)` block (parallel `packB` at `MATMUL_PACKB_THREAD_MIN_WORK`) and dynamically parallelizes across all `(batch, MR-strip)` pairs when `(uint64_t)B * M * nc * kc >= MATMUL_THREAD_MIN_WORK`.
  3. **Intra-slice parallel**: selected when `slice_work = (uint64_t)M * N * K >= MAT3_INTRA_SLICE_MIN_WORK` (default `2^27` = `134,217,728` MACs) with `M >= 4 * MR`, or when `B < active_threads && slice_work >= 4 * MATMUL_THREAD_MIN_WORK && M >= 2 * MR`; loops over `b`, delegating each slice to `gemmMat2`.
  4. **Batch-parallel**: otherwise distributes `[0, B)` across the shared thread pool when `(uint64_t)B * M * N * K >= MATMUL_THREAD_MIN_WORK` (or `>= MATMUL_GEMV_THREAD_MIN_WORK` when `M == 1 || N == 1`). Slices with `M == 1`, `N == 1`, or `M * N * K <= MATMUL_TINY_MAX_WORK` run the pack-free direct GEMV/Tiny path with zero `packB` allocation; larger slices reuse a per-chunk `packB` buffer with zero intra-slice barriers.
  - Epilogue-only paths (`alpha == 0.0f || K == 0`) parallelize flattened `B * M` rows at `MATMUL_EPILOGUE_THREAD_MIN_WORK`.
- **Rounding caveat**: Same last-bit FMA/blocking/threading caveat as `mulMat2`.
- **Usage note**: Supports arbitrary `transposeMat3`, `permuteMat3`, and `subMat3` views for all operands.

---

## 5. Header: `mat/include/elementwise.h`

Provides 2-D and batched 3-D elementwise arithmetic (`add`, `subtract`, `mulElem` — each out-of-place and in-place — plus `axpy`), NumPy-style broadcasting across all axes, per-element unary callbacks (`map`, `mapParallel`), and unary/binary block-level SIMD callbacks (`mapBlock`, `mapBlock2`, and their `Parallel` counterparts). Includes `utils.h`.

> **Naming note**: Elementwise subtraction uses `subtractMat2`/`subtractMat3` (`subtractMat*InPlace`) to distinguish it from the zero-copy sub-matrix/sub-tensor view constructors `subMat2`/`subMat3` in `mat/include/utils.h`. Elementwise (Hadamard) multiplication uses `mulElemMat2`/`mulElemMat3` (`mulElemMat*InPlace`), distinct from matrix multiplication `mulMat2`/`mulMat3` in `mat/include/mul.h`.

### 5.1 Transform Callbacks & Block-Map Contract

```c
typedef float (*MatMapFn)(float x, void *ctx);
typedef void (*MatBlockFn)(float *dst, const float *src, uint32_t n, void *ctx);
typedef void (*MatBlock2Fn)(float *dst, const float *a, const float *b,
                            uint32_t n, void *ctx);
```

- **`MatMapFn`**: Shared by `mapMat2`, `mapMat2Parallel`, `mapMat3`, and `mapMat3Parallel` to compute `y = fn(x, ctx)` element by element (e.g., ReLU, clamp, affine scale). Pass `NULL` for `ctx` when unused.
- **`MatBlockFn`**: Shared by `mapBlockMat2`, `mapBlockMat2Parallel`, `mapBlockMat3`, and `mapBlockMat3Parallel`. Processes a contiguous vector of `n` (`n > 0`) `float` elements from `src` into `dst`, enabling caller-supplied SIMD / vectorized kernels (e.g., `exp`, `GELU`, `SiLU`) while keeping `libmat.a` free of `<math.h>`.
- **`MatBlock2Fn`**: Shared by `mapBlock2Mat2`, `mapBlock2Mat2Parallel`, `mapBlock2Mat3`, and `mapBlock2Mat3Parallel`. Processes contiguous input vectors `a` and `b` of `n` (`n > 0`) `float` elements into `dst` (e.g., fused residual/gate activations, elementwise division/power, custom binary SIMD ops).

**Shared `mapBlock` / `mapBlock2` execution & aliasing guarantees**:
- **Disjoint pointer guarantee**: Whenever `dst` is disjoint from the input view(s), pointers passed into `fn` (`dst`, `src` or `dst`, `a`, `b`) are guaranteed disjoint. Strided, column-broadcast (`[M, 1]`), and scalar-broadcast (`[1, 1]` / `[1, 1, 1]`) inputs are gathered/splatted into 64-byte-aligned stack-local staging tiles of up to `256` floats (`MAT2_MAP_BLOCK_STAGE_LEN`); strided outputs scatter back from a separate stack-local staging tile.
- **Exact same-view in-place contract**: `dst` may alias an input **only** when `dst` is the exact same non-broadcast view as `src` (unary) or `a` and/or `b` (binary) — in which case `fn` must tolerate `dst == src` (or `dst == a` / `dst == b`). In binary block maps, `a` and `b` may always alias each other when both are disjoint from `dst`.
- **Forbidden (Undefined behavior)**: Partial overlap between `dst` and any input, or **any broadcast input aliasing `dst`**.
- **Serial order vs. parallel partitioning**:
  - Serial variants traverse strictly in row-major `(row, col)` (`Mat2`) or `(batch, row, col)` (`Mat3`) order (safe for stateful `ctx`), passing contiguous slices directly to `fn` (chunked at `2^28` elements max per call) when packed/contiguous, or 256-float staging tiles otherwise.
  - Parallel variants (`*Parallel`) require thread-safe `fn` and `ctx`, and dispatch on the shared thread pool at `MAT2_MAP_BLOCK_THREAD_MIN_WORK` (default `65,536` elements). When `dst` is densely packed and each input is either densely packed or a scalar broadcast (`[1, 1]` / `[1, 1, 1]`), the 1-D range is partitioned on cache-line-safe **64-float** (`256 B`, `MAT2_MAP_BLOCK_PAR_ALIGN`) alignment units (`min_chunk = 16` units = `1,024` floats); otherwise work is partitioned over row chunks (`Mat2`) or flattened `(batch, row)` chunks (`Mat3`).

---

### 5.2 `Mat2` Elementwise Functions

All `Mat2` elementwise functions support independent NumPy-style broadcasting on every input operand: `in->rows ∈ {out->rows, 1}` and `in->cols ∈ {out->cols, 1}`, covering `[M, N]`, `[1, N]` (row broadcast), `[M, 1]` (column broadcast), `[1, 1]` (scalar broadcast), and outer combinations such as `[M, 1] op [1, N]`. Arbitrary positive strides are supported (`col_stride == 1` outputs with contiguous or column/scalar-broadcast inputs take hand-written NEON and AVX2 SIMD fast paths). Zero extents are safe no-ops, output views must not self-overlap, **broadcast inputs must never alias the output**, and binary/in-place/`axpy` outputs must not overlap any input.

#### `addMat2`

```c
void addMat2(Mat2 *C, const Mat2 *A, const Mat2 *B);
```

- **Operation**: `C = A + B` with independent `[M|1, N|1]` broadcasting on `A` and `B`.
- **Preconditions**: `C`, `A`, `B` non-`NULL`; `A->rows ∈ {C->rows, 1}`, `A->cols ∈ {C->cols, 1}`, `B->rows ∈ {C->rows, 1}`, `B->cols ∈ {C->cols, 1}`.
- **Aliasing**: `C` must not overlap `A` or `B` (including broadcast inputs). `A` and `B` may alias each other.
- **Parallelism**: SIMD when `C->col_stride == 1` and each input has `col_stride == 1` or column/scalar broadcast (`eff_col_stride == 0`), enabling non-temporal stores above `MAT2_EW_NT_MIN_WORK`; scalar strided otherwise. Shared thread pool (`min_chunk = cols >= 128 ? 1 : 16`) when `(uint64_t)rows * cols >= MAT2_ELEMENTWISE_THREAD_MIN_WORK` (default `524,288` elements).

#### `addMat2InPlace`

```c
void addMat2InPlace(Mat2 *A, const Mat2 *B);
```

- **Operation**: `A += B` with `[M|1, N|1]` broadcasting on `B`.
- **Preconditions**: `A`, `B` non-`NULL`; `B->rows ∈ {A->rows, 1}`, `B->cols ∈ {A->cols, 1}`.
- **Aliasing**: `A` must not overlap `B` (including `A == B` or broadcast `B`; internal contiguous SIMD kernels declare `restrict` pointers).
- **Parallelism**: SIMD when `A->col_stride == 1` and `B` has `col_stride == 1` or column/scalar broadcast. Shared thread pool (`min_chunk = cols >= 128 ? 1 : 16`) at `MAT2_ELEMENTWISE_THREAD_MIN_WORK`.

#### `subtractMat2`

```c
void subtractMat2(Mat2 *C, const Mat2 *A, const Mat2 *B);
```

- **Operation**: `C = A - B` (elementwise subtraction; distinct from `subMat2` in `utils.h`, which constructs a zero-copy sub-matrix view), with independent `[M|1, N|1]` broadcasting on `A` and `B`.
- **Preconditions**: `C`, `A`, `B` non-`NULL`; `A->rows ∈ {C->rows, 1}`, `A->cols ∈ {C->cols, 1}`, `B->rows ∈ {C->rows, 1}`, `B->cols ∈ {C->cols, 1}`.
- **Aliasing**: `C` must not overlap `A` or `B`. `A` and `B` may alias each other.
- **Parallelism**: SIMD when `C->col_stride == 1` and each input has `col_stride == 1` or column/scalar broadcast (enabling non-temporal stores above `MAT2_EW_NT_MIN_WORK`); scalar strided otherwise. Shared thread pool (`min_chunk = cols >= 128 ? 1 : 16`) at `MAT2_ELEMENTWISE_THREAD_MIN_WORK`.

#### `subtractMat2InPlace`

```c
void subtractMat2InPlace(Mat2 *A, const Mat2 *B);
```

- **Operation**: `A -= B` (in-place elementwise subtraction) with `[M|1, N|1]` broadcasting on `B`.
- **Preconditions**: `A`, `B` non-`NULL`; `B->rows ∈ {A->rows, 1}`, `B->cols ∈ {A->cols, 1}`.
- **Aliasing**: `A` must not overlap `B` (including `A == B` or broadcast `B`; internal contiguous SIMD kernels declare `restrict` pointers).
- **Parallelism**: SIMD when `A->col_stride == 1` and `B` has `col_stride == 1` or column/scalar broadcast; scalar strided otherwise. Shared thread pool (`min_chunk = cols >= 128 ? 1 : 16`) at `MAT2_ELEMENTWISE_THREAD_MIN_WORK`.

#### `mulElemMat2`

```c
void mulElemMat2(Mat2 *C, const Mat2 *A, const Mat2 *B);
```

- **Operation**: `C = A * B` (Hadamard / elementwise product; distinct from matrix multiplication `mulMat2` in `mul.h`), with independent `[M|1, N|1]` broadcasting on `A` and `B`.
- **Preconditions**: `C`, `A`, `B` non-`NULL`; `A->rows ∈ {C->rows, 1}`, `A->cols ∈ {C->cols, 1}`, `B->rows ∈ {C->rows, 1}`, `B->cols ∈ {C->cols, 1}`.
- **Aliasing**: `C` must not overlap `A` or `B`. `A` and `B` may alias each other (e.g., elementwise squaring `mulElemMat2(&C, &A, &A)`).
- **Parallelism**: SIMD when `C->col_stride == 1` and each input has `col_stride == 1` or column/scalar broadcast (enabling non-temporal stores above `MAT2_EW_NT_MIN_WORK`); scalar strided otherwise. Shared thread pool (`min_chunk = cols >= 128 ? 1 : 16`) at `MAT2_ELEMENTWISE_THREAD_MIN_WORK`.

#### `mulElemMat2InPlace`

```c
void mulElemMat2InPlace(Mat2 *A, const Mat2 *B);
```

- **Operation**: `A *= B` (in-place Hadamard / elementwise product) with `[M|1, N|1]` broadcasting on `B`.
- **Preconditions**: `A`, `B` non-`NULL`; `B->rows ∈ {A->rows, 1}`, `B->cols ∈ {A->cols, 1}`.
- **Aliasing**: `A` must not overlap `B` (including `A == B` or broadcast `B`; internal contiguous SIMD kernels declare `restrict` pointers).
- **Parallelism**: SIMD when `A->col_stride == 1` and `B` has `col_stride == 1` or column/scalar broadcast; scalar strided otherwise. Shared thread pool (`min_chunk = cols >= 128 ? 1 : 16`) at `MAT2_ELEMENTWISE_THREAD_MIN_WORK`.

#### `axpyMat2`

```c
void axpyMat2(Mat2 *Y, float alpha, const Mat2 *X);
```

- **Operation**: `Y += alpha * X` with `[M|1, N|1]` broadcasting on `X`.
- **Preconditions**: `Y`, `X` non-`NULL`; `X->rows ∈ {Y->rows, 1}`, `X->cols ∈ {Y->cols, 1}`.
- **Aliasing**: `Y` must not overlap `X` (internal contiguous kernels use `restrict`).
- **Parallelism**: SIMD FMA when `Y->col_stride == 1` and `X` has `col_stride == 1` or column/scalar broadcast; scalar `y += alpha * x` otherwise. Shared thread pool (`min_chunk = cols >= 128 ? 1 : 16`) at `MAT2_ELEMENTWISE_THREAD_MIN_WORK`.
- **Usage note**: Unlike `gemmMat2`, `alpha == 0.0f` still evaluates `Y + 0.0f * X` on every element (standard IEEE-754 semantics).

#### `mapMat2`

```c
void mapMat2(Mat2 *dst, const Mat2 *src, MatMapFn fn, void *ctx);
```

- **Operation**: `dst[i, j] = fn(src[i, j], ctx)`, evaluated sequentially in strict row-major order (`row 0..rows-1`, `col 0..cols-1`). Supports `[M|1, N|1]` broadcasting on `src`.
- **Preconditions**: `dst`, `src`, `fn` non-`NULL`; `src->rows ∈ {dst->rows, 1}`, `src->cols ∈ {dst->cols, 1}`.
- **Aliasing**:
  - `src` is never modified unless `dst` is the **exact same non-broadcast view** as `src` (`src->rows == dst->rows && src->cols == dst->cols`, e.g., `mapMat2(&X, &X, relu, NULL)`).
  - Partial overlap between `dst` and `src` (e.g., shifted sub-views or `dst = transposeMat2(&src)`), OR a **broadcast `src` aliasing `dst`**, is **undefined behavior**.
- **Zero-dimension behavior**: Safe no-op; `fn` invoked 0 times.
- **Parallelism**: Strictly sequential; safe for stateful callbacks (e.g., running accumulators or stateful transforms in `ctx`).

#### `mapMat2Parallel`

```c
void mapMat2Parallel(Mat2 *dst, const Mat2 *src, MatMapFn fn, void *ctx);
```

- **Operation**: Parallel counterpart of `mapMat2` over disjoint row chunks on the shared thread pool. Supports `[M|1, N|1]` broadcasting on `src`.
- **Preconditions**: Same as `mapMat2`, plus `fn` **must be thread-safe** with respect to `ctx` (pure math function or read-only `ctx`).
- **Aliasing**: Disjoint `dst`/`src` or exact non-broadcast same view `dst == src` supported; partial overlap or broadcast `src` aliasing `dst` is **undefined behavior**.
- **Zero-dimension behavior**: Safe no-op; `fn` invoked 0 times.
- **Parallelism**: Shared thread pool when `(uint64_t)rows * cols >= MAT2_MAP_THREAD_MIN_WORK` (default `65,536` elements; `min_chunk = cols >= 128 ? 1 : 16`). Falls back inline for smaller views or `rows < 2`.

#### `mapBlockMat2`

```c
void mapBlockMat2(Mat2 *dst, const Mat2 *src, MatBlockFn fn, void *ctx);
```

- **Operation**: Unary block-level transform invoking `fn(dst_slice, src_slice, n, ctx)` on contiguous `float` slices of length `n` (`n > 0`), traversing strictly in row-major `(row, col)` order. Supports `[M|1, N|1]` broadcasting on `src` and arbitrary positive strides.
- **Preconditions**: `dst`, `src`, `fn` non-`NULL`; `src->rows ∈ {dst->rows, 1}`, `src->cols ∈ {dst->cols, 1}`; `dst` must not self-overlap.
- **Aliasing**:
  - When `dst` is disjoint from `src`, disjoint pointers are guaranteed to `fn` (strided / column-broadcast / scalar-broadcast inputs stage through stack-local buffers of up to `256` floats).
  - Exact same non-broadcast view `dst == src` is permitted (in-place transform; `fn` must tolerate `dst == src`).
  - Partial overlap or broadcast `src` aliasing `dst` is **undefined behavior**.
- **Zero-dimension behavior**: Safe no-op; `fn` invoked 0 times.
- **Parallelism**: Strictly sequential in row-major order; safe for stateful `ctx`. Densely packed views flatten into 1-D chunks (up to `2^28` elements per call).

#### `mapBlockMat2Parallel`

```c
void mapBlockMat2Parallel(Mat2 *dst, const Mat2 *src, MatBlockFn fn, void *ctx);
```

- **Operation**: Parallel counterpart of `mapBlockMat2` partitioning disjoint ranges across the shared thread pool. Supports `[M|1, N|1]` broadcasting on `src`.
- **Preconditions**: Same as `mapBlockMat2`, plus `fn` and `ctx` **must be thread-safe**.
- **Aliasing**: Same aliasing contract as `mapBlockMat2`.
- **Zero-dimension behavior**: Safe no-op; `fn` invoked 0 times.
- **Parallelism**: Shared thread pool at `MAT2_MAP_BLOCK_THREAD_MIN_WORK` (default `65,536` elements). When `dst` is densely packed and `src` is densely packed or scalar `[1, 1]`, partitions the flattened 1-D span in **64-float** (`MAT2_MAP_BLOCK_PAR_ALIGN`) units (`min_chunk = 16` units); otherwise partitions rows (`min_chunk = cols >= 128 ? 1 : 16`). Falls back inline below threshold.

#### `mapBlock2Mat2`

```c
void mapBlock2Mat2(Mat2 *dst, const Mat2 *a, const Mat2 *b, MatBlock2Fn fn,
                   void *ctx);
```

- **Operation**: Binary block-level transform invoking `fn(dst_slice, a_slice, b_slice, n, ctx)` on contiguous `float` slices of length `n` (`n > 0`), traversing strictly in row-major `(row, col)` order. `a` and `b` each independently support `[M|1, N|1]` broadcasting and arbitrary positive strides.
- **Preconditions**: `dst`, `a`, `b`, `fn` non-`NULL`; `a->rows, b->rows ∈ {dst->rows, 1}`; `a->cols, b->cols ∈ {dst->cols, 1}`; `dst` must not self-overlap.
- **Aliasing**:
  - When `dst` is disjoint from `a` and `b`, disjoint output/input pointers are guaranteed to `fn` (`a` and `b` may alias each other).
  - `dst` may be the exact same non-broadcast view as `a` and/or `b` (`fn` must tolerate `dst == a` / `dst == b`).
  - Partial overlap or any broadcast input aliasing `dst` is **undefined behavior**.
- **Zero-dimension behavior**: Safe no-op; `fn` invoked 0 times.
- **Parallelism**: Strictly sequential in row-major order; safe for stateful `ctx`. Densely packed / scalar-broadcast combinations flatten across 1-D chunks.

#### `mapBlock2Mat2Parallel`

```c
void mapBlock2Mat2Parallel(Mat2 *dst, const Mat2 *a, const Mat2 *b,
                           MatBlock2Fn fn, void *ctx);
```

- **Operation**: Parallel counterpart of `mapBlock2Mat2` partitioning disjoint ranges across the shared thread pool. Supports independent `[M|1, N|1]` broadcasting on `a` and `b`.
- **Preconditions**: Same as `mapBlock2Mat2`, plus `fn` and `ctx` **must be thread-safe**.
- **Aliasing**: Same aliasing contract as `mapBlock2Mat2`.
- **Zero-dimension behavior**: Safe no-op; `fn` invoked 0 times.
- **Parallelism**: Shared thread pool at `MAT2_MAP_BLOCK_THREAD_MIN_WORK` (default `65,536` elements). When `dst` is densely packed and each of `a`, `b` is densely packed or scalar `[1, 1]`, partitions the 1-D span in **64-float** (`MAT2_MAP_BLOCK_PAR_ALIGN`) units (`min_chunk = 16` units); otherwise partitions rows (`min_chunk = cols >= 128 ? 1 : 16`). Falls back inline below threshold.

---

### 5.3 `Mat3` Elementwise Functions

All `Mat3` elementwise functions support independent NumPy-style broadcasting on all three axes (`in->batch ∈ {out->batch, 1}`, `in->rows ∈ {out->rows, 1}`, `in->cols ∈ {out->cols, 1}`) — row/column/scalar broadcasting is completely orthogonal to `batch == 1` broadcasting. Arbitrary positive strides are supported, zero extents are safe no-ops, output views must not self-overlap, **broadcast inputs must never alias the output**, and binary/in-place/`axpy` outputs must not overlap any input.

#### `addMat3`

```c
void addMat3(Mat3 *C, const Mat3 *A, const Mat3 *B);
```

- **Operation**: `C[b] = A[b] + B[b]` with independent `[B|1, M|1, N|1]` broadcasting on `A` and `B`.
- **Preconditions**: `C`, `A`, `B` non-`NULL`; `A->batch, B->batch ∈ {C->batch, 1}`; `A->rows, B->rows ∈ {C->rows, 1}`; `A->cols, B->cols ∈ {C->cols, 1}`.
- **Aliasing**: `C` must not overlap `A` or `B`. `A` and `B` may alias each other.
- **Parallelism**: SIMD when `C->col_stride == 1` and each input has `col_stride == 1` or column/scalar broadcast (with packed 1-D flattening for all-packed or packed+scalar `[1, 1, 1]` operands, and non-temporal stores gated by `MAT2_EW_NT_MIN_WORK` / `MAT2_EW_SLICE_NT_MIN_ELEMS`). Flattens `C->batch * C->rows` onto the shared thread pool (`min_chunk = cols >= 128 ? 1 : 16`) at `MAT2_ELEMENTWISE_THREAD_MIN_WORK` (falls back to per-slice `addMat2` if `batch * rows > UINT32_MAX`).

#### `addMat3InPlace`

```c
void addMat3InPlace(Mat3 *A, const Mat3 *B);
```

- **Operation**: `A[b] += B[b]` with `[B|1, M|1, N|1]` broadcasting on `B`.
- **Preconditions**: `A`, `B` non-`NULL`; `B->batch ∈ {A->batch, 1}`, `B->rows ∈ {A->rows, 1}`, `B->cols ∈ {A->cols, 1}`.
- **Aliasing**: `A` must not overlap `B`.
- **Parallelism**: SIMD when `A->col_stride == 1` and `B` has `col_stride == 1` or column/scalar broadcast (with packed 1-D flattening for packed or scalar `B`). Flattened `(batch, row)` dispatch (`min_chunk = cols >= 128 ? 1 : 16`) at `MAT2_ELEMENTWISE_THREAD_MIN_WORK` (per-slice fallback if `batch * rows > UINT32_MAX`).

#### `subtractMat3`

```c
void subtractMat3(Mat3 *C, const Mat3 *A, const Mat3 *B);
```

- **Operation**: `C[b] = A[b] - B[b]` (elementwise subtraction; distinct from `subMat3` in `utils.h`, which constructs a zero-copy 3-D sub-tensor view), with independent `[B|1, M|1, N|1]` broadcasting on `A` and `B`.
- **Preconditions**: `C`, `A`, `B` non-`NULL`; `A->batch, B->batch ∈ {C->batch, 1}`; `A->rows, B->rows ∈ {C->rows, 1}`; `A->cols, B->cols ∈ {C->cols, 1}`.
- **Aliasing**: `C` must not overlap `A` or `B`. `A` and `B` may alias each other.
- **Parallelism**: SIMD when `C->col_stride == 1` and each input has `col_stride == 1` or column/scalar broadcast (with packed 1-D flattening and non-temporal stores gated by `MAT2_EW_NT_MIN_WORK` / `MAT2_EW_SLICE_NT_MIN_ELEMS`). Flattens `C->batch * C->rows` onto the shared thread pool (`min_chunk = cols >= 128 ? 1 : 16`) at `MAT2_ELEMENTWISE_THREAD_MIN_WORK` (falls back to per-slice `subtractMat2` if `batch * rows > UINT32_MAX`).

#### `subtractMat3InPlace`

```c
void subtractMat3InPlace(Mat3 *A, const Mat3 *B);
```

- **Operation**: `A[b] -= B[b]` (in-place elementwise subtraction) with `[B|1, M|1, N|1]` broadcasting on `B`.
- **Preconditions**: `A`, `B` non-`NULL`; `B->batch ∈ {A->batch, 1}`, `B->rows ∈ {A->rows, 1}`, `B->cols ∈ {A->cols, 1}`.
- **Aliasing**: `A` must not overlap `B` (including `A == B` or broadcast `B`; internal contiguous SIMD kernels declare `restrict` pointers).
- **Parallelism**: SIMD when `A->col_stride == 1` and `B` has `col_stride == 1` or column/scalar broadcast (with packed 1-D flattening). Flattened `(batch, row)` dispatch (`min_chunk = cols >= 128 ? 1 : 16`) at `MAT2_ELEMENTWISE_THREAD_MIN_WORK` (falls back to per-slice `subtractMat2InPlace` if `batch * rows > UINT32_MAX`).

#### `mulElemMat3`

```c
void mulElemMat3(Mat3 *C, const Mat3 *A, const Mat3 *B);
```

- **Operation**: `C[b] = A[b] * B[b]` (Hadamard / elementwise product; distinct from batched matrix multiplication `mulMat3` in `mul.h`), with independent `[B|1, M|1, N|1]` broadcasting on `A` and `B`.
- **Preconditions**: `C`, `A`, `B` non-`NULL`; `A->batch, B->batch ∈ {C->batch, 1}`; `A->rows, B->rows ∈ {C->rows, 1}`; `A->cols, B->cols ∈ {C->cols, 1}`.
- **Aliasing**: `C` must not overlap `A` or `B`. `A` and `B` may alias each other.
- **Parallelism**: SIMD when `C->col_stride == 1` and each input has `col_stride == 1` or column/scalar broadcast (with packed 1-D flattening and non-temporal stores gated by `MAT2_EW_NT_MIN_WORK` / `MAT2_EW_SLICE_NT_MIN_ELEMS`). Flattens `C->batch * C->rows` onto the shared thread pool (`min_chunk = cols >= 128 ? 1 : 16`) at `MAT2_ELEMENTWISE_THREAD_MIN_WORK` (falls back to per-slice `mulElemMat2` if `batch * rows > UINT32_MAX`).

#### `mulElemMat3InPlace`

```c
void mulElemMat3InPlace(Mat3 *A, const Mat3 *B);
```

- **Operation**: `A[b] *= B[b]` (in-place Hadamard / elementwise product) with `[B|1, M|1, N|1]` broadcasting on `B`.
- **Preconditions**: `A`, `B` non-`NULL`; `B->batch ∈ {A->batch, 1}`, `B->rows ∈ {A->rows, 1}`, `B->cols ∈ {A->cols, 1}`.
- **Aliasing**: `A` must not overlap `B` (including `A == B` or broadcast `B`; internal contiguous SIMD kernels declare `restrict` pointers).
- **Parallelism**: SIMD when `A->col_stride == 1` and `B` has `col_stride == 1` or column/scalar broadcast (with packed 1-D flattening). Flattened `(batch, row)` dispatch (`min_chunk = cols >= 128 ? 1 : 16`) at `MAT2_ELEMENTWISE_THREAD_MIN_WORK` (falls back to per-slice `mulElemMat2InPlace` if `batch * rows > UINT32_MAX`).

#### `axpyMat3`

```c
void axpyMat3(Mat3 *Y, float alpha, const Mat3 *X);
```

- **Operation**: `Y[b] += alpha * X[b]` with `[B|1, M|1, N|1]` broadcasting on `X`.
- **Preconditions**: `Y`, `X` non-`NULL`; `X->batch ∈ {Y->batch, 1}`, `X->rows ∈ {Y->rows, 1}`, `X->cols ∈ {Y->cols, 1}`.
- **Aliasing**: `Y` must not overlap `X`.
- **Parallelism**: SIMD FMA when `Y->col_stride == 1` and `X` has `col_stride == 1` or column/scalar broadcast (with packed 1-D flattening). Flattened `(batch, row)` dispatch (`min_chunk = cols >= 128 ? 1 : 16`) at `MAT2_ELEMENTWISE_THREAD_MIN_WORK` (per-slice fallback if `batch * rows > UINT32_MAX`).

#### `mapMat3`

```c
void mapMat3(Mat3 *dst, const Mat3 *src, MatMapFn fn, void *ctx);
```

- **Operation**: `dst[b, i, j] = fn(src[b, i, j], ctx)` evaluated sequentially in strict `(batch, row, col)` order. Supports independent `[B|1, M|1, N|1]` broadcasting on `src`.
- **Preconditions**: `dst`, `src`, `fn` non-`NULL`; `src->batch ∈ {dst->batch, 1}`, `src->rows ∈ {dst->rows, 1}`, `src->cols ∈ {dst->cols, 1}`.
- **Aliasing**:
  - `src` is never modified unless `dst` is the **exact same non-broadcast view** as `src` (`src->batch == dst->batch && src->rows == dst->rows && src->cols == dst->cols`).
  - Partial overlap OR any **broadcast `src` aliasing `dst`** is **undefined behavior**.
- **Zero-dimension behavior**: Safe no-op; `fn` invoked 0 times.
- **Parallelism**: Strictly sequential; safe for stateful callbacks.

#### `mapMat3Parallel`

```c
void mapMat3Parallel(Mat3 *dst, const Mat3 *src, MatMapFn fn, void *ctx);
```

- **Operation**: Parallel counterpart of `mapMat3` over flattened disjoint `(batch, row)` chunks on the shared thread pool (falls back to per-slice `mapMat2Parallel` if `batch * rows > UINT32_MAX`). Supports independent `[B|1, M|1, N|1]` broadcasting on `src`.
- **Preconditions**: Same as `mapMat3`, plus `fn` **must be thread-safe** with respect to `ctx`.
- **Aliasing**: Same aliasing contract as `mapMat3` (exact non-broadcast `dst == src` only; partial overlap or broadcast `src` aliasing `dst` is UB).
- **Zero-dimension behavior**: Safe no-op; `fn` invoked 0 times.
- **Parallelism**: Shared thread pool when `(uint64_t)batch * rows * cols >= MAT2_MAP_THREAD_MIN_WORK` (default `65,536` elements; `min_chunk = cols >= 128 ? 1 : 16`).

#### `mapBlockMat3`

```c
void mapBlockMat3(Mat3 *dst, const Mat3 *src, MatBlockFn fn, void *ctx);
```

- **Operation**: Unary block-level transform over `Mat3` invoking `fn(dst_slice, src_slice, n, ctx)` on contiguous `float` slices of length `n` (`n > 0`), traversing strictly in `(batch, row, col)` order. Supports independent `[B|1, M|1, N|1]` broadcasting on `src` and arbitrary positive strides.
- **Preconditions**: `dst`, `src`, `fn` non-`NULL`; `src->batch ∈ {dst->batch, 1}`, `src->rows ∈ {dst->rows, 1}`, `src->cols ∈ {dst->cols, 1}`; `dst` must not self-overlap.
- **Aliasing**: Disjoint `dst`/`src` guarantees disjoint pointers to `fn`; exact same non-broadcast view `dst == src` is permitted (`fn` must tolerate `dst == src`). Partial overlap or broadcast `src` aliasing `dst` is **undefined behavior**.
- **Zero-dimension behavior**: Safe no-op; `fn` invoked 0 times.
- **Parallelism**: Strictly sequential in `(batch, row, col)` order; safe for stateful `ctx`. Densely packed views (or packed `dst` with scalar `[1, 1, 1]` `src`) flatten across the full 1-D span.

#### `mapBlockMat3Parallel`

```c
void mapBlockMat3Parallel(Mat3 *dst, const Mat3 *src, MatBlockFn fn, void *ctx);
```

- **Operation**: Parallel counterpart of `mapBlockMat3` partitioning disjoint ranges across the shared thread pool. Supports independent `[B|1, M|1, N|1]` broadcasting on `src`.
- **Preconditions**: Same as `mapBlockMat3`, plus `fn` and `ctx` **must be thread-safe**.
- **Aliasing**: Same aliasing contract as `mapBlockMat3`.
- **Zero-dimension behavior**: Safe no-op; `fn` invoked 0 times.
- **Parallelism**: Shared thread pool at `MAT2_MAP_BLOCK_THREAD_MIN_WORK` (default `65,536` elements). When `dst` is densely packed and `src` is densely packed or scalar `[1, 1, 1]`, partitions the 1-D span in **64-float** (`MAT2_MAP_BLOCK_PAR_ALIGN`) units (`min_chunk = 16` units); otherwise flattens `batch * rows` chunks (`min_chunk = cols >= 128 ? 1 : 16`, with per-slice `mapBlockMat2Parallel` fallback if `batch * rows > UINT32_MAX`).

#### `mapBlock2Mat3`

```c
void mapBlock2Mat3(Mat3 *dst, const Mat3 *a, const Mat3 *b, MatBlock2Fn fn,
                   void *ctx);
```

- **Operation**: Binary block-level transform over `Mat3` invoking `fn(dst_slice, a_slice, b_slice, n, ctx)` on contiguous `float` slices of length `n` (`n > 0`), traversing strictly in `(batch, row, col)` order. `a` and `b` each independently support `[B|1, M|1, N|1]` broadcasting and arbitrary positive strides.
- **Preconditions**: `dst`, `a`, `b`, `fn` non-`NULL`; `a->batch, b->batch ∈ {dst->batch, 1}`; `a->rows, b->rows ∈ {dst->rows, 1}`; `a->cols, b->cols ∈ {dst->cols, 1}`; `dst` must not self-overlap.
- **Aliasing**: Disjoint `dst` from inputs guarantees disjoint output/input pointers to `fn` (`a` and `b` may alias each other); exact same non-broadcast view `dst == a` and/or `dst == b` is permitted (`fn` must tolerate `dst == a` / `dst == b`). Partial overlap or any broadcast input aliasing `dst` is **undefined behavior**.
- **Zero-dimension behavior**: Safe no-op; `fn` invoked 0 times.
- **Parallelism**: Strictly sequential in `(batch, row, col)` order; safe for stateful `ctx`. Densely packed / scalar `[1, 1, 1]` combinations flatten across the full 1-D span.

#### `mapBlock2Mat3Parallel`

```c
void mapBlock2Mat3Parallel(Mat3 *dst, const Mat3 *a, const Mat3 *b,
                           MatBlock2Fn fn, void *ctx);
```

- **Operation**: Parallel counterpart of `mapBlock2Mat3` partitioning disjoint ranges across the shared thread pool. Supports independent `[B|1, M|1, N|1]` broadcasting on `a` and `b`.
- **Preconditions**: Same as `mapBlock2Mat3`, plus `fn` and `ctx` **must be thread-safe**.
- **Aliasing**: Same aliasing contract as `mapBlock2Mat3`.
- **Zero-dimension behavior**: Safe no-op; `fn` invoked 0 times.
- **Parallelism**: Shared thread pool at `MAT2_MAP_BLOCK_THREAD_MIN_WORK` (default `65,536` elements). When `dst` is densely packed and each of `a`, `b` is densely packed or scalar `[1, 1, 1]`, partitions the 1-D span in **64-float** (`MAT2_MAP_BLOCK_PAR_ALIGN`) units (`min_chunk = 16` units); otherwise flattens `batch * rows` chunks (`min_chunk = cols >= 128 ? 1 : 16`, with per-slice `mapBlock2Mat2Parallel` fallback if `batch * rows > UINT32_MAX`).

---

## 6. Header: `mat/include/reduce.h`

Provides full-matrix/full-tensor reductions (`sum`, `mean`, `max`) and axis reductions (`reduceSum`, `reduceMean`, `reduceMax`, `argmax`) for `Mat2` and `Mat3`. Includes `utils.h`.

**Shared reduction contracts**:
- **Zero `<math.h>` dependency**: All reduction implementations use pure IEEE-754 comparisons (`x != x` / SIMD unordered predicates) with zero `<math.h>` (`-lm`) dependency.
- **Arbitrary positive strides**: All functions support row-major, padded, sub-view, transposed, and arbitrarily permuted views. Full reductions transparently canonicalize unit-stride axes (`row_stride == 1` or `batch_stride == 1`) onto the innermost axis and flatten packed views to maximize contiguous 1-D SIMD throughput.
- **`double` precision & deterministic threading**: All `sum`/`mean` paths accumulate chunks in `double` precision and divide/narrow once to `float`: strided, scalar, and row-streaming column reductions (stack-resident 1024-`double` strips, zero heap allocation) widen every element to `double`, while contiguous 1-D SIMD kernels accumulate 256-float blocks in FP32 vector lanes (`<= 16` adds/lane on NEON, `<= 8` adds/lane on AVX2), fold each block into `double`, fall back to exact per-element `double` summation on any non-finite block sum, and accumulate vector/scalar tails directly in `double`. Multi-threaded full reductions (and tall narrow `Mat2` `axis == 0` reductions) write into fixed ordered slots and merge sequentially, guaranteeing zero data races and deterministic results independent of worker scheduling.
- **Strict `keepdim` output shapes**: `reduceSumMat*`, `reduceMeanMat*`, and `reduceMaxMat*` preserve the input rank with the reduced axis set to extent `1` (checked via `<assert.h>`).
- **IEEE-754 `-INFINITY`, `NaN`, and tie semantics**:
  - `maxMat*`, `reduceMaxMat*`, and `argmaxMat*` seed running maxima from the slice's first element (no synthetic `-FLT_MAX` sentinel), handling `-INFINITY` inputs accurately.
  - `maxMat*` and `reduceMaxMat*` propagate `NaN` (returning `NaN` if any element in the reduced slice is `NaN`).
  - `argmaxMat*` returns the **smallest** index when multiple elements tie for the maximum (including `-0.0f` vs `+0.0f`), and returns the index of the **first** `NaN` if any element along the reduced slice is `NaN`.
- **Non-overlapping outputs**: For `reduceSumMat*`, `reduceMeanMat*`, and `reduceMaxMat*`, `dst` must not overlap `src` and must not self-overlap. For `argmaxMat*`, `dst_indices` must not overlap `src->data`.

---

### 6.1 `Mat2` Full Reductions

#### `sumMat2`

```c
float sumMat2(const Mat2 *m);
```

- **Operation**: Returns the sum of all elements of `m`, accumulated in `double` precision and cast once to `float`.
- **Preconditions**: `m != NULL`; valid readable `data` when `m->rows > 0 && m->cols > 0`.
- **Empty-view behavior**: Returns `0.0f` when `m->rows == 0 || m->cols == 0` without dereferencing `m->data`.
- **Aliasing**: Read-only.
- **Parallelism**: Shared thread pool using up to `256` fixed ordered slots (`MAT2_REDUCE_MAX_SLOTS`) when `(uint64_t)rows * cols >= MAT2_ELEMENTWISE_THREAD_MIN_WORK` (default `524,288` elements) and active threads `>= 2`.

#### `meanMat2`

```c
float meanMat2(const Mat2 *m);
```

- **Operation**: Returns the arithmetic mean of all elements of `m` (`(float)(sum_double / ((double)rows * (double)cols))`).
- **Preconditions**: `m != NULL`; valid readable `data` when `m->rows > 0 && m->cols > 0`.
- **Empty-view behavior**: Returns `0.0f` when `m->rows == 0 || m->cols == 0` without dereferencing `m->data`.
- **Aliasing**: Read-only.
- **Parallelism**: Identical to `sumMat2`.

#### `maxMat2`

```c
float maxMat2(const Mat2 *m);
```

- **Operation**: Returns the maximum element of `m`. Handles `-INFINITY` accurately and propagates `NaN` (returns `NaN` if any element is `NaN`).
- **Preconditions**: `m != NULL`, `m->rows > 0 && m->cols > 0`, valid readable `data`.
- **Aliasing**: Read-only.
- **Parallelism**: Shared thread pool using up to `256` fixed ordered slots (`MAT2_REDUCE_MAX_SLOTS`) at `MAT2_ELEMENTWISE_THREAD_MIN_WORK`, merging slots sequentially.

---

### 6.2 `Mat2` Axis Reductions

All `Mat2` axis reductions accept `axis ∈ {0, 1}` (`0` = reduce along rows, `1` = reduce along columns).

#### `reduceSumMat2`

```c
void reduceSumMat2(Mat2 *dst, const Mat2 *src, uint32_t axis);
```

- **Operation**: Sums `src` along `axis` in `double` precision into `dst` with strict `keepdim` shape:
  - `axis == 0`: `dst` must have shape `1 × src->cols` (`dst[0, j] = sum_i src[i, j]`).
  - `axis == 1`: `dst` must have shape `src->rows × 1` (`dst[i, 0] = sum_j src[i, j]`).
- **Preconditions**: `dst != NULL && src != NULL`, `axis <= 1`, matching `keepdim` shape on `dst`; `dst` must not self-overlap.
- **Empty-view behavior**:
  - If the non-reduced dimension is `0` (`dst` is empty): safe no-op.
  - If the reduced dimension is `0` while the non-reduced dimension is `> 0`: fills `dst` with `0.0f`.
- **Aliasing**: `dst` must not overlap `src`.
- **Parallelism**: Shared thread pool at `MAT2_ELEMENTWISE_THREAD_MIN_WORK`. For `axis == 0`, uses cache-friendly row-streaming SIMD strips (`1024` `double`s on stack) across column chunks, or up to `32` fixed row slots for tall narrow matrices (`cols < 64`) to keep all cores saturated deterministically; for `axis == 1`, parallelizes across rows (`min_chunk = cols >= 128 ? 1 : 16`).

#### `reduceMeanMat2`

```c
void reduceMeanMat2(Mat2 *dst, const Mat2 *src, uint32_t axis);
```

- **Operation**: Computes the arithmetic mean of `src` along `axis` in `double` precision (dividing by `(double)rows` for `axis == 0` or `(double)cols` for `axis == 1` before casting to `float`) into `dst` with strict `keepdim` shape (`1 × src->cols` for `axis == 0`; `src->rows × 1` for `axis == 1`).
- **Preconditions, Empty-view behavior, Aliasing, and Parallelism**: Identical to `reduceSumMat2` (including zero-filling `dst` with `0.0f` when the reduced dimension is `0` and the non-reduced dimension is `> 0`).

#### `reduceMaxMat2`

```c
void reduceMaxMat2(Mat2 *dst, const Mat2 *src, uint32_t axis);
```

- **Operation**: Computes the maximum element of `src` along `axis` into `dst` with strict `keepdim` shape (`1 × src->cols` for `axis == 0`; `src->rows × 1` for `axis == 1`). Handles `-INFINITY` accurately and propagates `NaN` independently along each reduced slice.
- **Preconditions**: `dst != NULL && src != NULL`, `axis <= 1`, matching `keepdim` shape on `dst`, and **reduced dimension `> 0`** (`src->rows > 0` for `axis == 0`; `src->cols > 0` for `axis == 1`); `dst` must not self-overlap.
- **Empty-view behavior**: If the reduced dimension is `> 0` and the non-reduced dimension is `0`, returns immediately as a safe no-op.
- **Aliasing**: `dst` must not overlap `src`.
- **Parallelism**: Same parallel strategies and `MAT2_ELEMENTWISE_THREAD_MIN_WORK` threshold as `reduceSumMat2`.

#### `argmaxMat2`

```c
void argmaxMat2(uint32_t *dst_indices, const Mat2 *src, uint32_t axis);
```

- **Operation**: Writes the 0-based index of the maximum element along `axis` into caller-owned array `dst_indices`:
  - `axis == 0`: writes `src->cols` indices (`dst_indices[j] ∈ [0, src->rows)` for `0 <= j < src->cols`).
  - `axis == 1`: writes `src->rows` indices (`dst_indices[i] ∈ [0, src->cols)` for `0 <= i < src->rows`).
- **Tie & `NaN` semantics**: Ties return the smallest index along the reduced axis. If any element along a reduced slice is `NaN`, returns the index of the **first** `NaN` in that slice. Handles `-INFINITY` accurately.
- **Preconditions**: `src != NULL`, `axis <= 1`, and **reduced dimension `> 0`** (`src->rows > 0` for `axis == 0`; `src->cols > 0` for `axis == 1`). When the non-reduced dimension is `> 0`, `dst_indices != NULL` and must have capacity for at least `src->cols` (`axis == 0`) or `src->rows` (`axis == 1`) `uint32_t` elements.
- **Empty-view behavior**: If the reduced dimension is `> 0` and the non-reduced dimension is `0`, returns immediately as a safe no-op without dereferencing `dst_indices`.
- **Aliasing**: `dst_indices` must not overlap `src->data`.
- **Parallelism**: Same parallel strategies and `MAT2_ELEMENTWISE_THREAD_MIN_WORK` threshold as `reduceSumMat2` (tall narrow `axis == 0` slot merge preserves smallest-index and first-`NaN` semantics).

---

### 6.3 `Mat3` Full Reductions

#### `sumMat3`

```c
float sumMat3(const Mat3 *m);
```

- **Operation**: Returns the sum of all elements of `m`, accumulated in `double` precision and cast once to `float`.
- **Preconditions**: `m != NULL`; valid readable `data` when `m->batch > 0 && m->rows > 0 && m->cols > 0`.
- **Empty-view behavior**: Returns `0.0f` when `m->batch == 0 || m->rows == 0 || m->cols == 0` without dereferencing `m->data`.
- **Aliasing**: Read-only.
- **Parallelism**: Flattens packed 3-D views or `(batch, row)` ranges across up to `256` fixed ordered slots (`MAT2_REDUCE_MAX_SLOTS`) on the shared thread pool at `MAT2_ELEMENTWISE_THREAD_MIN_WORK`, merging sequentially.

#### `meanMat3`

```c
float meanMat3(const Mat3 *m);
```

- **Operation**: Returns the arithmetic mean of all elements of `m` (`(float)(sum_double / ((double)batch * (double)rows * (double)cols))`).
- **Preconditions**: `m != NULL`; valid readable `data` when `m->batch > 0 && m->rows > 0 && m->cols > 0`.
- **Empty-view behavior**: Returns `0.0f` when `m->batch == 0 || m->rows == 0 || m->cols == 0` without dereferencing `m->data`.
- **Aliasing**: Read-only.
- **Parallelism**: Identical to `sumMat3`.

#### `maxMat3`

```c
float maxMat3(const Mat3 *m);
```

- **Operation**: Returns the maximum element of `m`. Handles `-INFINITY` accurately and propagates `NaN` (returns `NaN` if any element is `NaN`).
- **Preconditions**: `m != NULL`, `m->batch > 0 && m->rows > 0 && m->cols > 0`, valid readable `data`.
- **Aliasing**: Read-only.
- **Parallelism**: Same fixed-slot parallel dispatch as `sumMat3` at `MAT2_ELEMENTWISE_THREAD_MIN_WORK`, merging sequentially.

---

### 6.4 `Mat3` Axis Reductions

All `Mat3` axis reductions accept `axis ∈ {0, 1, 2}` (`0` = reduce along `batch`, `1` = reduce along `rows`, `2` = reduce along `cols`). Let `B = src->batch`, `M = src->rows`, `N = src->cols`.

#### `reduceSumMat3`

```c
void reduceSumMat3(Mat3 *dst, const Mat3 *src, uint32_t axis);
```

- **Operation**: Sums `src` along `axis` in `double` precision into `dst` with strict `keepdim` shape:
  - `axis == 0`: `dst` must have shape `1 × M × N`.
  - `axis == 1`: `dst` must have shape `B × 1 × N`.
  - `axis == 2`: `dst` must have shape `B × M × 1`.
- **Preconditions**: `dst != NULL && src != NULL`, `axis <= 2`, matching `keepdim` shape on `dst`; `dst` must not self-overlap.
- **Empty-view behavior**:
  - If any non-reduced dimension is `0` (`dst` is empty): safe no-op.
  - If the reduced dimension is `0` while both non-reduced dimensions are `> 0`: fills `dst` with `0.0f`.
- **Aliasing**: `dst` must not overlap `src`.
- **Parallelism**: Shared thread pool at `MAT2_ELEMENTWISE_THREAD_MIN_WORK`:
  - `axis == 0`: flattens contiguous `M × N` slices into a single `B × (M * N)` `reduceSumMat2(..., 0)` call (when `M * N <= UINT32_MAX`); otherwise parallelizes across `M` rows when `M >= active_threads`, or loops per row delegating to `reduceSumMat2`.
  - `axis == 1`: parallelizes across `B` batches when `B >= active_threads`; otherwise loops per batch delegating to `reduceSumMat2(..., 0)`.
  - `axis == 2`: flattens `B * M` rows onto the shared thread pool (`min_chunk = N >= 128 ? 1 : 16`; per-slice fallback if `B * M > UINT32_MAX`).

#### `reduceMeanMat3`

```c
void reduceMeanMat3(Mat3 *dst, const Mat3 *src, uint32_t axis);
```

- **Operation**: Computes the arithmetic mean of `src` along `axis` in `double` precision into `dst` with strict `keepdim` shape (`1 × M × N` for `axis == 0`; `B × 1 × N` for `axis == 1`; `B × M × 1` for `axis == 2`).
- **Preconditions, Empty-view behavior, Aliasing, and Parallelism**: Identical to `reduceSumMat3` (including zero-filling `dst` with `0.0f` when the reduced dimension is `0` and both non-reduced dimensions are `> 0`).

#### `reduceMaxMat3`

```c
void reduceMaxMat3(Mat3 *dst, const Mat3 *src, uint32_t axis);
```

- **Operation**: Computes the maximum element of `src` along `axis` into `dst` with strict `keepdim` shape (`1 × M × N` for `axis == 0`; `B × 1 × N` for `axis == 1`; `B × M × 1` for `axis == 2`). Handles `-INFINITY` accurately and propagates `NaN` independently along each reduced slice.
- **Preconditions**: `dst != NULL && src != NULL`, `axis <= 2`, matching `keepdim` shape on `dst`, and **reduced dimension `> 0`** (`B > 0` for `axis == 0`; `M > 0` for `axis == 1`; `N > 0` for `axis == 2`); `dst` must not self-overlap.
- **Empty-view behavior**: If the reduced dimension is `> 0` and either non-reduced dimension is `0`, returns immediately as a safe no-op.
- **Aliasing**: `dst` must not overlap `src`.
- **Parallelism**: Same axis dispatch and `MAT2_ELEMENTWISE_THREAD_MIN_WORK` threshold as `reduceSumMat3`.

#### `argmaxMat3`

```c
void argmaxMat3(uint32_t *dst_indices, const Mat3 *src, uint32_t axis);
```

- **Operation**: Writes the 0-based index of the maximum element along `axis` in contiguous **row-major** order over the two remaining dimensions into caller-owned array `dst_indices`:
  - `axis == 0`: writes `M * N` indices (`dst_indices[(size_t)i * N + j] ∈ [0, B)`).
  - `axis == 1`: writes `B * N` indices (`dst_indices[(size_t)b * N + j] ∈ [0, M)`).
  - `axis == 2`: writes `B * M` indices (`dst_indices[(size_t)b * M + i] ∈ [0, N)`).
- **Tie & `NaN` semantics**: Ties return the smallest index along the reduced axis. If any element along a reduced slice is `NaN`, returns the index of the **first** `NaN` in that slice. Handles `-INFINITY` accurately.
- **Preconditions**: `src != NULL`, `axis <= 2`, and **reduced dimension `> 0`** (`B > 0` for `axis == 0`; `M > 0` for `axis == 1`; `N > 0` for `axis == 2`). When both non-reduced dimensions are `> 0`, `dst_indices != NULL` and must have capacity for the corresponding output count (`M * N`, `B * N`, or `B * M` `uint32_t` elements).
- **Empty-view behavior**: If the reduced dimension is `> 0` and either non-reduced dimension is `0`, returns immediately as a safe no-op without dereferencing `dst_indices`.
- **Aliasing**: `dst_indices` must not overlap `src->data`.
- **Parallelism**: Same axis dispatch and `MAT2_ELEMENTWISE_THREAD_MIN_WORK` threshold as `reduceSumMat3`.

---

## 7. Optional Vendor Utilities (`vendor/`)

Utilities under `vendor/` are **not compiled or linked into `libmat.a`**. They are optional standalone helpers used by the repository's example application, test suite, and benchmarks.

### 7.1 `vendor/rng/rng.h` (SplitMix64 PRNG)

Compile and link `vendor/rng/rng.c` alongside your application (and pass `-Ivendor/rng`). Header is C++ compatible (`extern "C"`).

```c
typedef struct Rng {
  uint64_t state;
} Rng;

void rng_seed(Rng *rng, uint64_t seed);
uint64_t rng_u(Rng *rng);
float rng_f(Rng *rng);
```

- **`Rng`**: Caller-owned SplitMix64 state (`uint64_t`). Reentrant with zero global state; multiple independent streams can run concurrently on separate `Rng` instances.
- **`rng_seed(Rng *rng, uint64_t seed)`**: Initializes `rng->state = seed`. Any 64-bit seed (including `0`) is valid.
- **`rng_u(Rng *rng)`**: Advances `rng->state` by the 64-bit golden-ratio odd increment (`0x9E3779B97F4A7C15ULL`, full `2^64` period) and mixes it with Stafford's bijective `mix13` finalizer, returning a uniform `uint64_t`.
- **`rng_f(Rng *rng)`**: Returns a uniform single-precision `float` in `[0.0f, 1.0f)` via `(float)(rng_u(rng) >> 40) * 0x1p-24f`, using the top 24 bits to hit all `2^24` exact IEEE-754 mantissa steps without rounding bias.
- **Thread safety**: Independent `Rng` structs are thread-safe; sharing one `Rng` instance across threads requires external synchronization (pair with sequential `initMat2`/`initMat3`, not `initMat*Parallel`).

### 7.2 `vendor/timer/timer.h` (Monotonic Wall-Clock Timer)

Header-only (`-Ivendor/timer`); no `.c` file to link.

```c
static inline double timer_now_ms(void);
```

- **Returns**: Monotonic timestamp in milliseconds (`double`). Use differences (`t1 - t0`) to measure elapsed intervals; the absolute zero epoch is unspecified.
- **Platform backend**:
  - **Windows (`_WIN32`)**: `QueryPerformanceCounter` / `QueryPerformanceFrequency` (returns `0.0` if the query fails or frequency is `0`).
  - **POSIX (macOS, Linux, BSD)**: `clock_gettime(CLOCK_MONOTONIC, &ts)`. On Linux glibc under strict `-std=c11`, define `-D_POSIX_C_SOURCE=200809L`.

---

## 8. Compile-Time Configuration Macros

All **24** overridable macros below (`23` `#ifndef` tuning macros plus `MAT2_FORCE_RUNTIME_AVX2`) are evaluated **when compiling `libmat.a`** (`mat/src/**/*.c`). Override them via compiler flags (`-DMACRO=value` / `/DMACRO=value`) during library build; defining them only in application `.c` files has no effect.

| Macro | Defined In | Default Value | Effect |
|---|---|---|---|
| `MATMUL_KC` | `mat/src/kernels/gemm_kernel.h` | `384u` | `K`-dimension blocking size for `gemmMat2`/`mulMat2` and `gemmMat3` broadcast-`B` / intra-slice modes. Sizes stack-local `packA` (`MAT2_GEMM_MAX_MR * MATMUL_KC * 4` bytes, `<= 12 KB` at default) to remain L1D-resident. |
| `MATMUL_PACKB_MAX_BYTES` | `mat/src/kernels/gemm_kernel.h` | `(4u * 1024u * 1024u)` (4 MiB) | Maximum heap allocation budget for adaptive `nc_block` in `packB`. Small GEMMs fitting in `4096` floats use a stack buffer with zero heap allocation; OOM falls back to the stack buffer with reduced block sizes. |
| `MATMUL_THREAD_MIN_WORK` | `mat/src/kernels/gemm_kernel.h` | `(1u << 19)` (`524,288`) | Minimum multiply-add work (`M * nc * kc` for `Mat2`/broadcast-`B`, `B * M * N * K` for `Mat3` batch-parallel) before dispatching GEMM compute to the thread pool. Also sets the `gemmMat3` few-large-batches threshold (`4 * MATMUL_THREAD_MIN_WORK`). |
| `MATMUL_PACKB_THREAD_MIN_WORK` | `mat/src/kernels/gemm_kernel.h` | `(1u << 16)` (`65,536`) | Minimum `kc * nc` elements in a `B` block before parallelizing `packB` panel packing across threads. |
| `MATMUL_EPILOGUE_THREAD_MIN_WORK` | `mat/src/kernels/gemm_kernel.h` | `(1u << 19)` (`524,288`) | Minimum output elements (`M * N` or `B * M * N`) before parallelizing standalone clear/scale epilogues (`alpha == 0.0f` or `K == 0`). |
| `MATMUL_TINY_MAX_WORK` | `mat/src/kernels/gemm_kernel.h` | `4096u` | Maximum `M * N * K` multiply-add count (overflow-checked) for which `mulMat2`/`gemmMat2` (and `mulMat3`/`gemmMat3` single-batch & batch-parallel modes) with `M > 1 && N > 1` take the pack-free direct Tiny GEMM fast path instead of BLIS panel packing. |
| `MATMUL_GEMV_THREAD_MIN_WORK` | `mat/src/kernels/gemm_kernel.h` | `(1u << 19)` (`524,288`) | Minimum multiply-add work (`K * N` for `M == 1`, `K * M` for `N == 1`, or `B * M * N * K` in `gemmMat3` batch-parallel GEMV mode) before dispatching pack-free GEMV onto the shared thread pool. |
| `MATMUL_SKINNY_THREAD_MIN_WORK` | `mat/src/kernels/gemm_kernel.h` | `(1u << 19)` (`524,288`) | Minimum `M * N * K` multiply-add count for `mulMat2`/`gemmMat2` (and single-batch / intra-slice `Mat3`) with `2 <= M <= 2 * MR`, `ceil(N / NR) >= 4`, and `active_threads > 1` to dispatch the Skinny GEMM N-parallel fast path instead of M-parallel BLIS packing. |
| `MATMUL_SKINNY_KC` | `mat/src/kernels/gemm_kernel.h` | `256u` | `K`-dimension blocking size for the Skinny GEMM N-parallel fast path. Sizes stack-local `pa` (`2 * MAT2_GEMM_MAX_MR * MATMUL_SKINNY_KC * 4` bytes, `<= 16 KB`) and `pb` (`MAT2_GEMM_MAX_NR * MATMUL_SKINNY_KC * 4` bytes, `<= 16 KB`) so both stay L1D-resident with zero heap allocation and a single barrier over full `K`. |
| `MATMUL_GEMV_ROWMAJOR_STRIP` | `mat/src/kernels/gemm_kernel.h` | `1024u` | Stack accumulator strip length (in `float`s; `4 KB` at default) used by pack-free row-major GEMV kernels (`b_col_stride == 1`) to keep output tiles L1D-resident with zero heap allocation. |
| `MATMUL_GEMV_AX_BLOCK` | `mat/src/kernels/gemm_kernel.h` | `4096u` | Stack staging buffer length (in `float`s; `16 KB` at default) used by pack-free column-major GEMV kernels (`b_row_stride == 1`) to prepare scaled/gathered `alpha * A` blocks when `alpha != 1.0f` or the vector stride `!= 1` (zero heap allocation). |
| `MAT3_INTRA_SLICE_MIN_WORK` | `mat/src/mat3/mul.c` | `(1ULL << 27)` (`134,217,728`, i.e., `512³`) | Per-slice `M * N * K` threshold at which `gemmMat3` (non-broadcast `B`, `M >= 4 * MR`) switches from batch-parallel to intra-slice parallel mode (`gemmMat2` per slice) to bound L2/SLC working set and avoid heterogeneous-core tail stragglers. |
| `MAT2_ELEMENTWISE_THREAD_MIN_WORK` | `mat/src/kernels/ew_kernel.h` | `(1u << 19)` (`524,288`) | Minimum element count before parallelizing bandwidth-bound ops: `addMat*`, `subtractMat*`, `mulElemMat*` (out-of-place and in-place), `axpyMat*`, `fillMat*`, `copyMat*`/`copySubMat*`, and all `reduce.h` reductions (`sumMat*`, `meanMat*`, `maxMat*`, `reduceSumMat*`, `reduceMeanMat*`, `reduceMaxMat*`, `argmaxMat*`). |
| `MAT2_INIT_THREAD_MIN_WORK` | `mat/src/kernels/ew_kernel.h` | `(1u << 16)` (`65,536`) | Minimum element count before parallelizing `initMat2Parallel` and `initMat3Parallel`. |
| `MAT2_MAP_THREAD_MIN_WORK` | `mat/src/kernels/ew_kernel.h` | `(1u << 16)` (`65,536`) | Minimum element count before parallelizing `mapMat2Parallel` and `mapMat3Parallel`. |
| `MAT2_MAP_BLOCK_THREAD_MIN_WORK` | `mat/src/kernels/ew_kernel.h` | `(1u << 16)` (`65,536`) | Minimum element count before parallelizing `mapBlockMat2Parallel`, `mapBlock2Mat2Parallel`, `mapBlockMat3Parallel`, and `mapBlock2Mat3Parallel` on the shared thread pool. |
| `MAT2_TRANSPOSE_NT_MIN_WORK` | `mat/src/kernels/ew_kernel.h` | `(1u << 22)` (`4,194,304`, i.e., 16 MiB/buf) | Minimum element count above which disjoint 2-D/3-D transpose copies (`copyMat2`/`copyMat3` with transposed unit-stride pairs) enable cache-line-aligned non-temporal stores (`stnp` on ARM64 NEON, `_mm256_stream_ps` + `_mm_sfence` on AVX2) to avoid write-allocate (RFO) DRAM traffic. |
| `MAT2_EW_NT_MIN_WORK` | `mat/src/kernels/ew_kernel.h` | `(1u << 23)` (`8,388,608`, i.e., 32 MiB/buf) | Minimum element count above which contiguous pure-write 1-D kernels (`addMat*`, `subtractMat*`, `mulElemMat*`, `fillMat*`, and GEMM clear / out-of-place scale epilogues) enable non-temporal stores. Gated by `mat2EwShouldUseNt` (on ARM64 NEON, single-threaded runs keep regular cached stores while multi-threaded runs and x86-64 AVX2 emit NT stores). Set to `UINT64_MAX` to disable. |
| `MAT2_EW_SLICE_NT_MIN_ELEMS` | `mat/src/kernels/ew_kernel.h` | `4096u` | Minimum per-slice element count (`rows * cols`) required for non-packed `Mat3` pure-write operations (`addMat3`, `subtractMat3`, `mulElemMat3`, `fillMat3`, GEMM clear / out-of-place scale, and non-packed contiguous `copyMat3`) to enable non-temporal stores, preventing repeated alignment peeling and x86 `_mm_sfence` overhead on tiny slices. Fully packed 3-D tensors flatten across batches and bypass this floor. |
| `MAT2_EW_COPY_NT_MIN_WORK` | `mat/src/kernels/ew_kernel.h` | `UINT64_MAX` on Apple (`__APPLE__`); `MAT2_EW_NT_MIN_WORK` (`(1u << 23)`) otherwise | Minimum element count above which disjoint contiguous (non-transpose) `copyMat2`/`copyMat3` uses non-temporal SIMD copy instead of `memcpy` (gated by `mat2EwShouldUseNt`). Disabled by default on Apple platforms to preserve `libsystem`'s tuned `memcpy`. |
| `MAT2_MAX_THREADS` | `mat/src/runtime/parallel.c` | `16` | Hard compile-time upper bound on total thread count (calling thread + workers) and internal worker-array capacity. Clamps auto-detection, `MAT2_NUM_THREADS`, and `mat2SetNumThreads()`. |
| `MAT2_POOL_SPIN_ITERS` | `mat/src/runtime/parallel.c` | `4096` | Number of spin-pause (`yield` / `_mm_pause`) iterations performed by workers before sleeping on a condition variable and by the caller before waiting on `job_done`. |
| `MAT2_CACHELINE` | `mat/src/runtime/parallel.c` | `128` on ARM64 (`__aarch64__` / `_M_ARM64`); `64` otherwise | Byte alignment for shared atomic counters and synchronization fields in `Mat2Pool` to eliminate false sharing. |
| `MAT2_FORCE_RUNTIME_AVX2` | `mat/src/internal.h` | *(undefined)* | When defined while compiling `gemm_avx2.c` and `ew_avx2.c` with MSVC `/arch:AVX2`, disables `MAT2_HAVE_AVX2_STATIC` so those TUs export runtime-dispatch symbol names (`mat2GemmUkernelAvx2_6x16`, `mat2Ew*Avx2`) without colliding with `gemm_scalar.c` / `ew_scalar.c`, enabling SSE2 fallback on non-AVX2 x64 CPUs. |

---

## Related Documentation

- [Usage.md](Usage.md) — Building, toolchains, view composition guide, and end-to-end recipes.
- [Design.md](Design.md) — Internal architecture, SIMD microkernels, BLIS blocking, copy engine, and thread pool.
- [Benchmarks.md](Benchmarks.md) — Benchmark suite, Apple M5 baselines, Higham numerical accuracy model, and QA workflow.
