# Architecture & Internals (`mat.c`)

This document describes the internal architecture, data layouts, algorithms,
SIMD microkernels, and runtime concurrency primitives of `mat.c`.

For quick-start guides and build instructions, see [Usage.md](Usage.md). For
the full public API reference and aliasing contracts, see [API.md](API.md). For
detailed benchmark numbers, scaling measurements, and numerical verification
methodology, see [Benchmarks.md](Benchmarks.md).

## Contents

1. [Goals & Layered Module Architecture](#1-goals--layered-module-architecture)
2. [View Algebra & Memory Layout](#2-view-algebra--memory-layout)
3. [GEMM Architecture (BLIS 5-Loop + Hand-Written SIMD Microkernels)](#3-gemm-architecture-blis-5-loop--hand-written-simd-microkernels)
4. [`Mat3` Three-Mode Adaptive Batched GEMM](#4-mat3-three-mode-adaptive-batched-gemm)
5. [Copy Engine: Overlap Detection & Layout Dispatch](#5-copy-engine-overlap-detection--layout-dispatch)
6. [Elementwise, Reductions, Constant Fill, Initialization & Function Mapping](#6-elementwise-reductions-constant-fill-initialization--function-mapping)
7. [Cross-Platform Runtime & Shared Thread Pool](#7-cross-platform-runtime--shared-thread-pool)
8. [Tuning Constants, Limitations & Cross-Links](#8-tuning-constants-limitations--cross-links)

---

## 1. Goals & Layered Module Architecture

`mat.c` is engineered around four constraints:

1. **Views, never ownership.** `Mat2` and `Mat3` are lightweight non-owning
   descriptors over caller-managed `float` buffers. The library never allocates
   persistent matrix storage; transient heap buffers occur only for large GEMM
   `packB` scratch (capped at 4 MB with stack OOM fallback) and general
   complex-overlap snapshots in `copyMat*` (above 1024 elements).
2. **Single unified kernel stack.** Row-major, padded, sub-matrix, transposed,
   sliced, and arbitrarily permuted views all flow through the same packing,
   microkernel, and elementwise code without API combinatorial explosion.
3. **Predictable bare-metal performance.** BLIS-style cache blocking,
   register-saturated hand-written SIMD microkernels (ARM64 NEON, x86-64
   AVX2+FMA), fused epilogues, and a low-latency spin+condvar shared thread
   pool with dynamic chunking for heterogeneous P+E CPUs.
4. **Minimal dependency surface.** `lib/libmat.a` depends strictly on the C11
   standard library and native OS threads (POSIX `pthread` or Win32
   `kernel32.dll` + CRT).

### Directory Tree

```text
mat/
├── include/                          # Public API headers (C11, extern "C" guarded)
│   ├── utils.h                       # Mat2/Mat3 structs, view ops, copy, fill, init, thread config
│   ├── mul.h                         # mulMat2/gemmMat2, mulMat3/gemmMat3 (with [1,N] / [B|1,1,N] row-bias fusion)
│   ├── elementwise.h                 # add, subtract, mulElem, axpy (broadcast), map & mapBlock[2] (seq & parallel, Mat2 & Mat3)
│   └── reduce.h                      # sum, mean, max, reduceSum/Mean/Max, argmax (Mat2 & Mat3)
└── src/                              # Private implementation (never included by mat/include/)
    ├── internal.h                    # ISA feature macros, runtime AVX2 probe, aligned alloc, safe math
    ├── runtime/
    │   ├── platform.h                # POSIX & Win32 threads, locks, condvars, QoS hints, atomics
    │   ├── parallel.h                # Shared pool interface (mat2ParallelRows*, mat2ActiveThreads)
    │   └── parallel.c                # Dynamic-chunking thread pool & lifecycle management
    ├── kernels/
    │   ├── gemm_kernel.h             # GEMM/GEMV/Tiny/Skinny tuning macros, Mat2GemmArch, packB scratch & pack-free dispatch API
    │   ├── gemm_neon.c               # ARM64 NEON 8x12 microkernel, 4x4 transpose packers, Row-GEMV & pack-free Tiny GEMM
    │   ├── gemm_avx2.c               # x86-64 AVX2+FMA 6x16 microkernel (compiler-split K-loop), mat2GemmPack{A,B}Avx2_*, Row-GEMV & Tiny GEMM
    │   ├── gemm_scalar.c             # Portable 4x8 fallback, Row-GEMV & Tiny GEMM fallbacks, generic packers, packB scratch, arch select
    │   ├── ew_kernel.h               # Elementwise/broadcast/block-map/reduction/NT/transpose thresholds & gate, byte-span overlap, strided/staging helpers
    │   ├── ew_neon.c                 # ARM64 NEON 16-float/iter 1D + col/scalar broadcast ops (NT stnp), 4x4 transpose & 1D/col reductions
    │   ├── ew_avx2.c                 # x86-64 AVX2+FMA 32-float/iter 1D + col/scalar broadcast ops (NT stream), 8x8 transpose & 1D/col reductions
    │   └── ew_scalar.c               # Portable scalar 1D + broadcast ops, 32x33 transpose & reductions + runtime AVX2 dispatch / GCC ELF target_clones
    ├── mat2/
    │   ├── mul_internal.h            # Internal mat2Clear / mat2Scale shared with mat3/ (and future matn/)
    │   ├── utils.c                   # print, transpose, sub, overlap-safe copy, fill, init
    │   ├── mul.c                     # BLIS 5-loop GEMM, Skinny N-parallel, pack-free Tiny GEMM & GEMV, row-bias fusion, standalone epilogues
    │   ├── elementwise.c             # 2-D broadcast add/sub/mulElem/axpy, map & 3-tier mapBlock[2] (seq & parallel) drivers
    │   └── reduce.c                  # Deterministic 2-D full & axis (sum/mean/max/argmax) reduction drivers
    └── mat3/
        ├── utils.c                   # print, slice, transpose, permute, sub, overlap-safe copy, fill, init
        ├── mul.c                     # Three-mode adaptive batched GEMM (with row/batch-bias fusion) & 3-D epilogue drivers
        ├── elementwise.c             # Flattened 3-D broadcast elementwise, map & 3-tier mapBlock[2] drivers (with [1,1,1] scalar flattening)
        └── reduce.c                  # Deterministic 3-D full & axis (0/1/2) reduction drivers with 2-D flatten fast paths

benchmark/                            # Outside libmat.a (linked against lib/libmat.a + vendor/ + -lm)
├── compare/
│   └── bench_compare.c               # Cross-library GEMM/GEMV benchmark (standalone / Apple Accelerate / OpenBLAS)
├── mat2/                             # 2-D GEMM and elementwise microbenchmarks
└── mat3/                             # 3-D batched GEMM and elementwise microbenchmarks

vendor/                               # Outside libmat.a (linked only by main, tests, benchmarks)
├── rng/                              # SplitMix64 PRNG (vendor/rng/rng.{h,c})
└── timer/                            # Monotonic wall-clock timer header (vendor/timer/timer.h)
```

### Dependency Flow & Rank Extensibility

```text
                      ┌─────────────────────────────────────────┐
                      │       mat/include/  (Public API)        │
                      │  utils.h  mul.h  elementwise.h reduce.h │
                      └───────────────────▲─────────────────────┘
                                          │ implements
          ┌───────────────────────────────┼───────────────────────────────┐
          │                               │                               │
 ┌────────┴────────┐             ┌────────┴────────┐             ┌────────┴────────┐
 │    mat/src/     │  fallback   │    mat/src/     │             │    mat/src/     │
 │      mat2/      │◄────────────┤      mat3/      │             │  matn/ (future) │
 │ (mul_internal.h)│             │                 │             │                 │
 └────────┬────────┘             └────────┬────────┘             └────────┬────────┘
          │                               │                               │
          └───────────────────────┬───────┴───────────────────────────────┘
                                  │  all rank drivers reuse the shared core
                    ┌─────────────┴─────────────────────────────┐
                    ▼                                           ▼
 ┌────────────────────────────────────┐      ┌──────────────────────────────────────┐
 │          mat/src/kernels/          │      │           mat/src/runtime/           │
 │  gemm_{kernel.h,neon,avx2,scalar}  │      │   parallel.{h,c}  (shared pool)      │
 │  ew_{kernel.h,neon,avx2,scalar}    │      │   platform.h      (POSIX / Win32)    │
 └──────────────────┬─────────────────┘      └──────────────────┬───────────────────┘
                    │                                           │
                    └─────────────────────┬─────────────────────┘
                                          ▼
                           ┌──────────────────────────────┐
                           │       mat/src/internal.h     │
                           │ ISA macros, CPUID/XGETBV,    │
                           │ aligned alloc, safe math     │
                           └──────────────────────────────┘
```

- **Strict public/private boundary:** Public headers in `mat/include/` never
  include anything from `mat/src/`. Downstream users only add `-Imat/include`.
- **Dimension-agnostic core:** `kernels/` operates exclusively on raw `float *`
  pointers, scalar strides, and 1-D/2-D tile bounds; `runtime/` schedules
  arbitrary `[0, M)` work ranges. Consequently, `mat3/` adds zero SIMD or
  threading code, and a future `matn/` rank-N tensor module drops in alongside
  `mat2/` and `mat3/` by reusing `Mat2GemmArch`, `mat2GemmAcquirePackB`,
  `mat2GemmPackBPanelsRange`, `ew_kernel.h` row kernels, and
  `mat2ParallelRowsChunked`.
- **Zero extra runtime dependencies in `libmat.a`:** In `Makefile`, `LIB_SRCS`
  compiles only `mat/src/*.c` and `mat/src/*/*.c` into `lib/libmat.a`.
  `vendor/rng` and `vendor/timer` (as well as `-lm`) are kept strictly outside
  the library archive and linked only into `main`, `tests/`, and `benchmark/`.
  Embedders never inherit unwanted RNG symbols, math-library coupling, or OpenMP
  runtime conflicts; POSIX builds link only `-pthread`, and Windows builds link
  only the standard CRT and `kernel32.dll`.

---

## 2. View Algebra & Memory Layout

### Stride Addressing

Both `Mat2` and `Mat3` store explicit unsigned element strides (`uint32_t`).
All pointer arithmetic inside `mat.c` widens indices to `size_t` before
multiplying by strides to prevent 32-bit overflow on large buffers:

```c
// Mat2: element (i, j), 0 <= i < rows, 0 <= j < cols
data[(size_t)i * row_stride + (size_t)j * col_stride]

// Mat3: element (b, i, j), 0 <= b < batch, 0 <= i < rows, 0 <= j < cols
data[(size_t)b * batch_stride + (size_t)i * row_stride + (size_t)j * col_stride]
```

**Injectivity invariant for output views:** Output views must never map two
distinct logical indices to the same memory address (e.g., stride `0` on a
dimension of size `> 1`, or `row_stride < cols` when `col_stride == 1`). Input
views are read-only and may broadcast along size-`1` axes (`rows == 1`,
`cols == 1`, and `batch == 1` in `Mat3` elementwise/map operations; `D->rows ==
1` and `Mat3` `batch == 1` in GEMM operations).

### Memory Layout & Zero-Copy View Transforms

```text
1. Contiguous row-major Mat2 (2x3, rs=3, cs=1):
   mem:  [ 0,0 | 0,1 | 0,2 | 1,0 | 1,1 | 1,2 ]
         ^row 0            ^row 1 (+3)

2. Padded row-major Mat2 (2x3, rs=5, cs=1) & subMat2(1, 1, 2, 2):
   mem:  [ 0,0 | 0,1 | 0,2 | pad | pad | 1,0 | 1,1 | 1,2 | pad | pad | 2,0 | 2,1 | 2,2 ]
                                               ^sub.data = data + 1*5 + 1*1 (rs=5, cs=1)

3. transposeMat2(&M) of (2x3, rs=3, cs=1) -> (3x2, rs=1, cs=3) [column-major]:
   mem:  [ a00 | a01 | a02 | a10 | a11 | a12 ]
   logical row 0: [a00, a10]  (step col_stride = +3)
   logical row 1: [a01, a11]  (base +1, step +3)
   logical row 2: [a02, a12]  (base +2, step +3)

4. Mat3 [B=2, M=2, N=3] (bs=6, rs=3, cs=1):
   mem:  [ b0:(0,0..1,2) | b1:(0,0..1,2) ]
         ^sliceMat3(0)   ^sliceMat3(1) = data + 1*6

5. permuteMat3(&X, 2, 0, 1) -> [B'=3, M'=2, N'=2] (bs'=1, rs'=6, cs'=3):
   sliceMat3(&P, 0) has rs=6, cs=3  (neither stride is 1 -> general strided path)
```

View operations are pure O(1) value transforms on the descriptor:

| Helper | Descriptor Transformation | Notes |
|---|---|---|
| `transposeMat2(m)` | Swaps `rows <-> cols`, `row_stride <-> col_stride` | Zero-copy; turns row-major into col-major |
| `subMat2(m, r0, c0, r, c)` | `data += r0*rs + c0*cs`, shrinks dims, keeps strides | Does not advance `data` when `r == 0 \|\| c == 0` (avoids UB on `NULL`/end pointers); returns empty `{0, 0, rs, cs, NULL}` on OOB or `{0, 0, 1, 1, NULL}` on non-empty `m->data == NULL` after `assert` |
| `sliceMat3(m, b)` | Returns `Mat2` at `data + b*bs` (skipping pointer addition for empty views or `NULL` data) with `rows, cols, rs, cs` | Bridges `Mat3` directly into every `Mat2` op |
| `transposeMat3(m)` | Swaps `rows <-> cols`, `row_stride <-> col_stride` | Equivalent to `permuteMat3(m, 0, 2, 1)` |
| `permuteMat3(m, d0, d1, d2)` | Permutes both `{batch, rows, cols}` and `{bs, rs, cs}` | Can produce slices where both `rs > 1` and `cs > 1` |
| `subMat3(m, b0, r0, c0, b, r, c)` | `data += b0*bs + r0*rs + c0*cs`, shrinks dims | Same empty-view, OOB, and non-empty `NULL` data safety guards as `subMat2` |

Internally, every kernel classifies a view into one of three stride regimes:

- **Row-major (`col_stride == 1`)**: takes contiguous SIMD row kernels
  (`ew_neon`/`ew_avx2`, with optional non-temporal streaming stores), fast
  `packB` row copies, SIMD-transposed `packA` (4×4 NEON / 6×8 AVX2), and bulk
  `memcpy` or NT copy in `copyMat*`.
- **Column-major / transposed (`row_stride == 1`)**: takes fast `packA` column
  copies, SIMD-transposed `packB` (4×4 NEON / 8×8 AVX2), column-parallel
  `memcpy`/NT copy, and 32×32 SIMD-blocked transposes.
- **Arbitrary strided (`row_stride > 1 && col_stride > 1`)**: produced e.g. by
  `sliceMat3(permuteMat3(...))`; handled seamlessly by generic packing,
  `mat2GemmStoreTileGeneric`, and strided elementwise/copy fallbacks.

### Why View Composition Eliminates Combinatorial APIs

Traditional C matrix libraries either pass BLAS-style layout flags
(`CblasTrans`, `ldA`, `ldB`, `ldC`) or proliferate combinatorial entry points
(`mulSubMat2TransposedA`, `addSubMat2`, `copyTransposedSubMat3`, etc.). By
making every view transform a zero-copy struct return, `mat.c` composes
arbitrary sub-blocks, transposes, slices, and axis permutations directly at the
call site:

```c
Mat2 At = transposeMat2(&A_sub);
Mat2 Bt = sliceMat3(&W_perm, head);
gemmMat2(&C_sub, &At, &Bt, alpha, &C_sub, beta);
```

Even `copySubMat2` and `copySubMat3` are thin bounds-checked wrappers that
construct two `subMat*` views and delegate directly to `copyMat2` / `copyMat3`.

### Raw Pointers vs. Struct-Pointer Aliasing

Drivers (`mat2/`, `mat3/`) accept `Mat2 *` / `Mat3 *` descriptors, but always
unpack raw `float *` base pointers and scalar `uint32_t` strides before
entering `kernels/`. Inside a hot loop, indexing through `C->data[...]` on a
`Mat2 *` struct pointer prevents compilers (notably GCC) from proving that
stores to `C->data[...]` do not alias the `Mat2` descriptor fields or another
view's `data` pointer, forcing repeated reloads or suppressing
auto-vectorization. Passing unpacked `float *restrict` pointers and by-value
strides into `ew_kernel.h` and `ew_scalar.c` gives the optimizer provable
aliasing freedom and loop-invariant stride values.

Conversely, GEMM microkernel signatures (`Mat2MicroKernelFn`) **intentionally
omit `restrict` on `c` and `d`** (while keeping `pa` and `pb` `restrict`)
because the GEMM contract permits in-place `D == C`. Marking `c` and `d`
`restrict` would trigger undefined behavior under `-O3` when a caller executes
`gemmMat2(&C, &A, &B, alpha, &C, beta)`.

---

## 3. GEMM Architecture (BLIS 5-Loop + Hand-Written SIMD Microkernels)

`mulMat2` and `gemmMat2` (`mat/src/mat2/mul.c`) implement a BLIS-style
5-loop matrix multiplication (`C = alpha * A * B + beta * D`) backed by
ISA-specific register-blocked microkernels in `mat/src/kernels/`.

### Full 5-Loop Execution Flow

```text
mulMat2 / gemmMat2 -> gemmMat2Impl (M x K * K x N -> M x N)
 │
 ├── M == 0 || N == 0 ──────────────────────► return
 ├── alpha == 0.0f || K == 0 ───────────────► beta == 0 || !D ? mat2Clear(C)
 │                                                            : mat2Scale(C, D, beta)
 ├── arch = mat2GemmSelectArch()            // MR, NR, pack_{a,b}, ukernel, row_gemv_{rm,cm}, tiny_gemm
 ├── M == 1 ────────────────────────────────► gemv_row_mat2 (Pack-free Row-GEMV: G1 / G2 / strided)
 ├── N == 1 ────────────────────────────────► gemv_row_mat2 via (AB)^T = B^T A^T (Pack-free Col-GEMV; d_rs -> d_col_stride)
 ├── mat2GemmIsTiny(M, N, K) ───────────────► mat2GemmTinyInline (Pack-free Tiny GEMM: T1 / T2 / T3)
 ├── 2 <= M <= 2*MR && n_panels >= 4 &&
 │   work >= 2^19 && threads > 1 ───────────► MAT2_NOINLINE gemm_mat2_skinny_npar (N-parallel, 32 KB L1D stack, 1 barrier)
 └── MAT2_NOINLINE gemm_mat2_packed (isolates 16 KB stack_pack_b frame):
       pb_scratch = mat2GemmAcquirePackB(...) // stack <= 16 KB, heap <= 4 MB, or OOM stack clamp
       │
       │  [Loop 5: jc]  for jc = 0; jc < N; jc += nc_block   (nc = min(N - jc, nc_block))
       │   │
       │   │  [Loop 4: pc]  for pc = 0; pc < K; pc += kc_block   (kc = min(K - pc, kc_block))
       │   │   │
       │   │   ├── Step 1 (Parallel packB):
       │   │   │     mat2ParallelRowsChunked(n_panels = ceil(nc/NR), min_chunk=2,
       │   │   │                             work = kc * nc, min_work = 2^16)
       │   │   │       └─ pack B[pc..pc+kc, jc..jc+nc] into n_panels contiguous
       │   │   │          (kc x NR) panels in pack_b (shared L2/SLC resident)
       │   │   │
       │   │   └── Step 2 (Loop 3: Parallel macro-rows over M):
       │   │         mat2ParallelRowsChunked(M, min_chunk = 2 * MR,
       │   │                                 work = M * nc * kc, min_work = 2^19)
       │   │           │  (each thread allocates stack-local pack_a[MAX_MR * MATMUL_KC] <= 12 KB)
       │   │           │
       │   │           │  [Loop 2: i]  for i = m0; i < m1; i += MR   (mr = min(m1 - i, MR))
       │   │           │   ├─ pack_a <- packA(A[i..i+mr, pc..pc+kc], alpha folded in) [L1D resident]
       │   │           │   │
       │   │           │   └─ [Loop 1: j]  for j = 0; j < nc; j += NR   (nr = min(nc - j, NR))
       │   │           │       └─ [Loop 0: k in ukernel]  4x K-unrolled SIMD FMA over kc
       │   │           │           └─ Fused epilogue write-back into C[i..i+mr, jc+j..jc+j+nr]
       │   │           │              (pc == 0: overwrite or + beta*D; pc > 0: accumulate +=)
       │
       └── mat2GemmReleasePackB(&pb_scratch)
```

### Memory Hierarchy Mapping & Blocking Rationale

Unlike classical single-threaded BLIS—which introduces an explicit `MC` block
(`ic` loop) packing an `MC x KC` slab of `A` into L2—`mat.c` fuses the `ic`
dimension directly into the dynamic thread-pool chunker (`min_chunk = 2 * MR`)
and keeps `pack_a` as a **single stack-local `MR x KC` micro-panel** per
thread (`MAT2_ALIGN(64) float pack_a[MAT2_GEMM_MAX_MR * MATMUL_KC]`):

| Buffer | Scope | Max Size | Residency Target | Rationale |
|---|---|---|---|---|
| `pack_a` | Stack-local per worker | `8 * 384 * 4 = 12 KB` | Private L1D (P & E cores) | Zero heap allocation; fits comfortably in small E-core L1Ds while streaming across all `n_panels` of `pack_b` |
| `pack_b` | Shared across threads | `<= 4 MB` (`MATMUL_PACKB_MAX_BYTES`) | Shared L2 / SLC | Packed once per `(jc, pc)` in parallel; reused across all `ceil(M / MR)` row strips |
| Accumulators | SIMD registers | `8x12` (24 regs) / `6x16` (12 regs) | Register file | Zero spill across the entire `kc` inner loop |

Choosing `MATMUL_KC = 384` (over 256) keeps `pack_a` strictly `<= 12 KB`
while cutting `C` read-modify-write traffic and thread-pool barrier count by
**33%**.

### Adaptive `NC`, Stack Fast Path, and Deterministic OOM Fallback

`mat2GemmAcquirePackB` (`mat/src/kernels/gemm_scalar.c`) sizes and acquires
`pack_b` with three deterministic tiers:

1. **Adaptive `nc_block` calculation:** When `max_nc_cap == 0` (used by `Mat2`
   and `Mat3` Mode 1), `max_kc = min(K, kc_block)` and
   `nc_block = floor((MATMUL_PACKB_MAX_BYTES / 4) / max_kc / NR) * NR`. For
   `K >= 384` and `MATMUL_PACKB_MAX_BYTES = 4 MB` (`1,048,576` floats):
   - ARM64 NEON (`NR = 12`): `nc_block = 227 * 12 = 2724` columns.
   - x86-64 AVX2 (`NR = 16`): `nc_block = 170 * 16 = 2720` columns.
   - Scalar (`NR = 8`): `nc_block = 341 * 8 = 2728` columns.
   Matrices up to `N ~ 2724` complete in a **single `jc` pass**, so `A` is
   packed only once per `pc` block and outer barriers are minimized, while
   arbitrarily huge `N` streams within a hard 4 MB scratch ceiling.
2. **Stack fast path (`MATMUL_STACK_PACKB_FLOATS = 4096` floats = 16 KB):**
   If `round_up(min(N, nc_block), NR) * max_kc <= 4096`, `pack_b` points
   directly to the caller's 64-byte-aligned stack array (`heap = NULL`),
   eliminating `malloc`/`free` overhead entirely on small GEMMs.
3. **Heap allocation + deterministic OOM fallback:** Larger panels allocate
   64-byte-aligned memory via `mat2_aligned_alloc(64, ...)`. If the allocation
   fails (or overflows `size_t`), `mat2GemmAcquirePackB` never aborts or returns
   an error: it clamps `kc_block = min(kc_block, 64)` (always `<= max_kc_cap`,
   preserving the safety bound on stack-local `pack_a`) and computes
   `fallback_nc = (stack_cap / fallback_kc / NR) * NR` (e.g., `60` on NEON,
   `64` on AVX2; shrinking `fallback_kc` further if `stack_cap` is smaller),
   seamlessly executing the full GEMM inside `stack_buf`.

### Hand-Written SIMD Microkernels & Engineering Lessons

| Architecture | Tile (`MR x NR`) | Register Allocation | K-Unroll | Packers | Selection |
|---|---|---|---|---|---|
| ARM64 NEON (`gemm_neon.c`) | `8 x 12` | 24 acc + 2 A + 3 B = **29 / 32** `v` regs | 4× + prefetch | NEON 4×4 transpose (`mat2GemmPackANeon8` / `mat2GemmPackBNeon12`) | Compile-time (`__aarch64__ \|\| _M_ARM64`) |
| x86-64 AVX2+FMA (`gemm_avx2.c`) | `6 x 16` | 12 acc + 2 B + 1 A bcast = **15 / 16** `ymm` regs | 4× + prefetch (GCC/Clang); 1× (MSVC) | AVX2 6×8 / 8×8 transpose (`mat2GemmPackAAvx2_6` / `mat2GemmPackBAvx2_16`) | Static (`-mavx2 -mfma` / `/arch:AVX2`) or runtime dispatch |
| Portable Scalar (`gemm_scalar.c`) | `4 x 8` | Stack `acc[4*8]` (32 floats) | 1× | Generic (`memcpy` fast path on `packB`) | Fallback when NEON/AVX2 unavailable |

#### ARM64 NEON `8x12` (`mat/src/kernels/gemm_neon.c`)

- **Zero-spill register layout:** 8 rows × 3 `float32x4_t` vectors = 24
  accumulators (`c00..c72`), 2 vectors of `A` (`a0` = rows 0..3, `a1` = rows
  4..7), and 3 vectors of `B` (`b0..b2` = cols 0..11) = 29/32 registers.
- **Indexed-lane FMA (`vfmaq_laneq_f32`):** Broadcasts each of the 4 lanes of
  `a0`/`a1` inside the FMA instruction itself, issuing 24 FMAs per `k`-step
  without spending extra instructions or registers on scalar `vdup`.
- **Amortized software prefetch:** Inside the 4× unrolled `k` loop (`pa += 32`,
  `pb += 48`), issues three `__builtin_prefetch` hints (`pa + 64`, `pb + 96`,
  `pb + 128` — 8 `k`-steps ahead) once every 4 steps. This amortizes prefetch
  issue cost on wide out-of-order cores (Apple Silicon) while keeping weaker
  in-order/small-window hardware prefetchers (e.g., Cortex-A72) fed.
- **4×4 in-register NEON transpose packers:** `neon_transpose_4x4` uses two
  `vtrn{1,2}q_f32` + `vzip{1,2}q_f64` stages to convert contiguous source rows
  into micro-panel column order in registers:
  - `mat2GemmPackANeon8`: row-major `mr == 8 && a_col_stride == 1` transposes
    two 4×4 blocks per 4 `k`-steps (folding `alpha` via `vmulq_f32` only when
    `alpha != 1.0f`); col-major `mr == 8 && a_row_stride == 1` copies 8 floats
    directly with two `vld1q_f32`/`vst1q_f32`.
  - `mat2GemmPackBNeon12`: row-major `nr == 12 && b_col_stride == 1` copies 12
    floats directly with three `vld1q_f32`/`vst1q_f32`; transposed `nr == 12 &&
    b_row_stride == 1` runs three 4×4 NEON transposes (48 floats per 4
    `k`-steps).
  - Partial tiles (`mr < 8` or `nr < 12`) and arbitrary strides zero-pad
    unused lanes to `MR`/`NR` so the microkernel inner loop never branches on
    tile size.
- **`MAT2_NOINLINE` edge-tile isolation:** Partial tiles or strided `C`/`D`
  views (`!(mr == 8 && nr == 12 && c_col_stride == 1 && (accumulate || !has_d
  || d_col_stride == 1))`) call `gemmUkernelNeon8x12Edge`, which holds
  `MAT2_ALIGN(16) float tmp[8 * 12]`, runs `gemmUkernelNeon8x12Full` into
  `tmp`, and scatters via `mat2GemmStoreTileGeneric`. Keeping the edge helper
  `MAT2_NOINLINE` prevents the compiler from placing `tmp` on the stack frame
  of `mat2GemmUkernelNeon8x12` — eliminating stack-frame setup and stack canary
  (`__stack_chk_guard`) overhead from the hot full-tile path!
- **Aliasing safety (`D == C`):** `c` and `d` intentionally omit `restrict` in
  `gemmUkernelNeon8x12Full` so `NEON_STORE_ROW_FUSED_D` legally reads `d` and
  overwrites `c` when `D` aliases `C`.

#### x86-64 AVX2+FMA `6x16` (`mat/src/kernels/gemm_avx2.c`)

- **Zero-spill YMM layout & compiler-split K-loop:** 6 rows × 2 `__m256`
  vectors = 12 accumulators (`c00..c51`), 2 B vectors (`b0, b1`), and 1 reused
  broadcast A register (`_mm256_broadcast_ss`) = 15/16 YMM registers with
  `_mm256_fmadd_ps`. The hot K-loop is specialized by compiler:
  - **GCC / Clang (`!defined(_MSC_VER) || defined(__clang__)`):** Prefetches
    the 6 rows of `C` (when `accumulate`) or `D` (when `has_d`) via
    `_mm_prefetch(..., _MM_HINT_T0)` before the K-loop, then runs a 4×
    K-unrolled main loop (`pa += 24`, `pb += 64`) issuing
    `_mm_prefetch(pb + 128, _MM_HINT_T0)` and `_mm_prefetch(pa + 48,
    _MM_HINT_T0)` once per 4 steps (8 `k`-steps ahead).
  - **MSVC (non-Clang, `defined(_MSC_VER) && !defined(__clang__)`):** Switches
    to a **1× single-step loop** (`pa += 6`, `pb += 16`, 24 instructions/step,
    0 stack spills) and omits software prefetches. MSVC 19.x's instruction
    scheduler aggressively hoists B loads across manually unrolled `k`-steps,
    exhausting the 16-register YMM file and spilling 8/12 accumulators to the
    stack (40 YMM spills per 4-step iteration).
- **Dedicated AVX2 packers (mounted in both `MAT2_HAVE_AVX2_STATIC` and
  `MAT2_HAVE_AVX2_RUNTIME` via `mat2GemmSelectArch`):**
  - `mat2GemmPackAAvx2_6`: For row-major full panels (`mr == 6 && a_col_stride
    == 1`), `avx2_store_a6_8cols` performs an in-lane 6×8 transpose (8
    `k`-columns -> 48 contiguous floats) via `_mm256_unpack{lo,hi}_ps` +
    `_mm256_shuffle_ps`, emitting 12 non-overlapping 128-bit `_mm_storeu_ps`
    stores (peak `<= 8/16` YMM; folds `alpha` via `_mm256_mul_ps` only when
    `alpha != 1.0f`). For col-major full panels (`mr == 6 && a_row_stride ==
    1`), copies 4 floats with 128-bit `_mm_loadu_ps`/`_mm_storeu_ps` plus 2
    scalar floats (`col[4]`, `col[5]`) rather than an 8-float YMM load so
    tightly packed `pad == 0` buffers never read past the end of `A`. Partial
    tiles (`mr < 6`) and arbitrary strides zero-pad unused lanes to `MR = 6`.
  - `mat2GemmPackBAvx2_16`: For row-major full panels (`nr == 16 &&
    b_col_stride == 1`), runs a 4-way K-unrolled 2×YMM copy (`64` floats per 4
    `k`-steps) with a 1-row YMM tail. For col-major full panels (`nr == 16 &&
    b_row_stride == 1`), runs two in-register 8×8 AVX2 transposes
    (`avx2_transpose_8x8_to_packb16`, `128` floats per 8 `k`-steps) structured
    as two 4-row halves before `_mm256_permute2f128_ps` so peak live usage
    stays `<= 10/16` YMM (preventing MSVC register spills). Partial row-major
    tiles (`nr < 16 && b_col_stride == 1`) vectorize the first 8 floats when
    `nr >= 8`, then scalar-copy and zero-pad to `NR = 16`.
- **`MAT2_NOINLINE` edge-tile isolation & `MAT2_AVX2_EXIT()`:** Uses the same
  `MAT2_NOINLINE` edge-tile pattern (`gemmUkernelAvx2_6x16Edge`,
  `MAT2_ALIGN(32) float tmp[6 * 16]`) and non-`restrict` `c`/`d` aliasing
  safety as NEON. Crucially, `gemmUkernelAvx2_6x16Edge` executes
  `MAT2_AVX2_EXIT()` (`_mm256_zeroupper()` on runtime-dispatched non-Clang
  MSVC) *before* calling the scalar TU's `mat2GemmStoreTileGeneric`,
  eliminating AVX-to-SSE state-transition stalls across the TU boundary (all
  other runtime AVX2 entry points—`mat2GemmPackAAvx2_6`,
  `mat2GemmPackBAvx2_16`, `mat2GemmRowGemv{RowMajor,ColMajor}Avx2`,
  `mat2GemmTinyAvx2` including before its T3 `mat2GemmTinyGeneric` fallback,
  and the full-tile return path of `mat2GemmUkernelAvx2_6x16`—likewise execute
  `MAT2_AVX2_EXIT()` before returning).
- **Static vs. runtime dispatch (`mat/src/internal.h`):**
  - *Static (`MAT2_HAVE_AVX2_STATIC`):* Active when built with `-mavx2 -mfma`
    (GCC/Clang) or `/arch:AVX2` (MSVC, which implies FMA3 without defining
    `__FMA__`) and `MAT2_FORCE_RUNTIME_AVX2` is not defined. The scalar
    microkernel is compiled out.
  - *Runtime (`MAT2_HAVE_AVX2_RUNTIME`):* Active on x86-64 otherwise.
    - **GCC / Clang:** AVX2 kernels carry `__attribute__((target("avx2,fma")))`.
      `mat2_cpu_has_avx2_fma()` caches
      `__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")` via
      relaxed atomics.
    - **MSVC (non-Clang):** `mat2_cpu_has_avx2_fma()` probes raw hardware and
      OS support directly: `__cpuid(regs, 0)` (max leaf `>= 7`),
      `__cpuid(regs, 1)` (OSXSAVE bit 27, AVX bit 28, FMA bit 12),
      `(_xgetbv(0) & 0x6) == 0x6` (confirming the OS saves XMM+YMM state on
      context switches), and `__cpuidex(regs, 7, 0)` (AVX2 EBX bit 5), cached
      via `_InterlockedExchange`. Runtime-dispatched MSVC AVX2 entry points
      execute `MAT2_AVX2_EXIT()` (`_mm256_zeroupper()`) before returning or
      calling into non-AVX2 scalar TUs to prevent AVX-to-SSE state transition
      stalls.
    - **`MAT2_FORCE_RUNTIME_AVX2`:** Allows MSVC builds to compile *only*
      `gemm_avx2.c` and `ew_avx2.c` with `/arch:AVX2 /DMAT2_FORCE_RUNTIME_AVX2`
      (suppressing warning `C4752` for AVX2 intrinsics in non-`/arch:AVX2` TUs)
      while keeping the rest of the binary SSE2-compatible and preventing
      symbol collisions between `ew_avx2.c` (exporting `mat2Ew*Avx2`) and
      `ew_scalar.c` (exporting `mat2Ew*Contiguous`, `mat2EwCopyTransposed`,
      `mat2EwTransposeSquareInPlaceBlockRow`, `mat2Ew{Sum,Max,Argmax}1D`, and
      `mat2EwCol{Sum,Max,Argmax}Contiguous`).

#### Portable Scalar `4x8` & `MAT2_SIMD`

When neither NEON nor static AVX2 is active, `gemm_scalar.c` compiles
`mat2GemmUkernelScalar4x8` (`MR = 4, NR = 8`) as both the non-x86/non-ARM64
backend and the runtime fallback on x86-64 CPUs lacking AVX2+FMA. For scalar
1-D elementwise fallbacks (`ew_scalar.c`), `MAT2_SIMD` expands to
`__attribute__((target_clones("arch=x86-64-v3", "default")))` strictly on GCC
ELF x86/x86-64 builds (omitted on Clang, MinGW PE/COFF, macOS Mach-O, and GCC
ASan/TSan builds where GNU IFUNC `target_clones` is unsupported or restricted).

### Epilogue Fusion

Epilogue blending is fused directly into the microkernel tile write-back:

- **`pc == 0` (`accumulate == 0`), `!has_d` (`beta == 0` or `D == NULL`):**
  Pure overwrite store (`C = acc`). Never loads `C`, guaranteeing pre-existing
  `NaN`/`Inf` values in `C` cannot corrupt output.
- **`pc == 0` (`accumulate == 0`), `has_d` (`D != NULL && beta != 0`):**
  Fused `C = acc + beta * D` (`vfmaq_f32` / `_mm256_fmadd_ps`) in a single
  memory pass, supporting `D == C` and transposed/strided `C`/`D`.
- **`pc > 0` (`accumulate == 1`):**
  Accumulates `C += acc` into the partial results written on `pc == 0`.
- **Degenerate `alpha == 0` or `K == 0`:**
  Never reads `A` or `B`; dispatches to `mat2Clear`/`mat2Scale` (or
  `clearMat3`/`scaleMat3`). `mat2Scale`/`scaleMat3` detect identical views via
  `mat2SameView(C, D)` / `mat3SameView(C, D)` to select in-place scaling—and
  return immediately in O(1) when `in_place && beta == 1.0f`—threading with
  adaptive `min_chunk = cols >= 128 ? 1 : 16` above
  `MATMUL_EPILOGUE_THREAD_MIN_WORK` (`2^19` elements) and enabling NT streaming
  stores on out-of-place/clear runs above `MAT2_EW_NT_MIN_WORK`. Both
  `mat2SameView` and `mat3SameView` **exempt strides on degenerate dimensions**
  (`batch == 1`, `rows == 1`, or `cols == 1`) from equality checks: because an
  index along a size-1 axis is always `0`, differing unused strides still map
  the exact same addresses, ensuring aliased length-1 views take the in-place
  (or O(1) no-op) path rather than invoking out-of-place `restrict` scale
  kernels.

### Pack-Free Tiny GEMM & Bidirectional GEMV

On single-row/single-column products (`M == 1` or `N == 1`) and very small
matrices (e.g., `4×4`, `8×8`, `16×16`), BLIS `packA`/`packB` overhead and
`MR × NR` edge padding dominate total latency—for GEMV, every element of `B` is
read only once, so packing `B` doubles DRAM traffic for zero data reuse.
`gemmMat2Impl` (`mat/src/mat2/mul.c`) therefore intercepts these regimes before
entering the packed 5-loop driver:

1. **Entry dispatch order & stack-frame isolation:**
   `gemmMat2Impl` routes in strict order:
   1. `M == 0 || N == 0` -> return.
   2. `alpha == 0.0f || K == 0` -> `mat2Clear(C)` or `mat2Scale(C, D, beta)`.
   3. `arch = mat2GemmSelectArch()` -> resolves `{mr, nr, pack_a, pack_b,
      ukernel, row_gemv_rm, row_gemv_cm, tiny_gemm}` once per call.
   4. `M == 1u` -> `gemv_row_mat2(...)` (pack-free Row-GEMV).
   5. `N == 1u` -> `gemv_row_mat2(...)` on logically transposed operands
      (pack-free Col-GEMV, passing `d_rs` as `d_col_stride`).
   6. `mat2GemmIsTiny(M, N, K)` -> `mat2GemmTinyInline(&arch, ...)` (pack-free
      Tiny GEMM, `M > 1 && N > 1`).
   7. `2 <= M <= 2 * MR && n_panels >= 4 && total_work >=
      MATMUL_SKINNY_THREAD_MIN_WORK && mat2ActiveThreads() > 1` ->
      `MAT2_NOINLINE gemm_mat2_skinny_npar(...)` (N-parallel Skinny GEMM).
   8. `MAT2_NOINLINE gemm_mat2_packed(...)` -> BLIS 5-loop packed GEMM.

   Marking `gemm_mat2_skinny_npar` and `gemm_mat2_packed` `MAT2_NOINLINE` keeps
   their stack buffers out of `gemmMat2Impl`'s prologue, preventing stack-frame
   growth, stack-canary setup, and Windows x64 `__chkstk` guard-page probes
   from penalizing tiny GEMMs and small GEMVs.

2. **Row-GEMV (`M == 1`, `C[0, N] = alpha * A[0, K] @ B[K, N] + beta * D[0, N]`):**
   Dispatches on `B`'s unit-stride axis (`g2_ok = (K > 1 && b_row_stride == 1)`,
   `g1_ok = (N > 1 && b_col_stride == 1)`, selecting G2 when
   `g2_ok && (!g1_ok || K >= N)`, else G1 when `g1_ok`, else
   `mat2GemmRowGemvStrided`; `n == 1 && k == 1` short-circuits inline):
   - **Path G1 — Row-major `W[K, N]` (`b_col_stride == 1`, `arch->row_gemv_rm`):**
     Processes output columns in strips of `MATMUL_GEMV_ROWMAJOR_STRIP = 1024`
     inside an L1D-resident 4 KB stack accumulator
     `MAT2_ALIGN(64) float acc[1024]` (zero heap allocation). The outer `k`
     loop unrolls by 4 (`kk += 4`), multiplying four `alpha * A[kk..kk+3]`
     scalars against four sequentially streamed rows of `B`:
     - **NEON (`mat2GemmRowGemvRowMajorNeon`):** 4× `float32x4_t` accumulators
       sweeping `j += 16` floats/iter (`j += 4` tail + scalar cleanup) via
       `vfmaq_f32`.
     - **AVX2 (`mat2GemmRowGemvRowMajorAvx2`):** 4× `__m256` accumulators
       sweeping `j += 32` floats/iter (`j += 8` tail + scalar cleanup) via
       `_mm256_fmadd_ps`. Both `acc` zero-initialization and non-`has_d`
       contiguous write-back use pure `_mm256_storeu_ps`/`_mm256_loadu_ps`
       vector loops—**zero CRT `memset`/`memcpy` calls** inside the AVX2
       function—avoiding MSVC AVX-to-SSE state-transition stalls prior to
       `MAT2_AVX2_EXIT()`.
     - **Scalar (`mat2GemmRowGemvRowMajorScalar`):** 8-wide unrolled `j += 8`
       strip accumulation.
     Each strip finishes with a **single-pass fused write-back** into `C`,
     blending `acc[j] + beta * D[j]` directly via SIMD FMA when
     `c_col_stride == 1 && d_col_stride == 1` (and omitting `restrict` on `c`/
     `d` for safe `D == C` in-place accumulation).
   - **Path G2 — Column-major `W^T` (`b_row_stride == 1`, `arch->row_gemv_cm`):**
     Each column of `B` is contiguous along `K`, turning Row-GEMV into `N`
     contiguous dot products:
     - **Zero-copy input vector fast path:** When `a_col_stride == 1 && alpha
       == 1.0f`, reads `A->data` directly with zero copying or stack buffer.
     - **Scaled/strided input path:** Otherwise invokes a `MAT2_NOINLINE`
       helper (`gemv_colmajor_scaled_inline` in `gemm_scalar.c` or
       `gemv_colmajor_scaled_parallel` in `mat2/mul.c`) that isolates a 16 KB
       `MAT2_ALIGN(64) float ax_stack[MATMUL_GEMV_AX_BLOCK]` (`4096` floats,
       zero heap allocation). It streams `K` in `4096`-float blocks, packing
       `alpha * A` via `mat2GemmPrepScaledVec`, and invokes `row_gemv_cm` with
       `accumulate = (pc > 0)`. Isolating `ax_stack` out-of-line keeps the 16
       KB frame off zero-copy GEMV and packed GEMM stacks.
     - **4-column parallel dot product with dual accumulators (0-spill):** The
       inner loop computes 4 columns (`b0..b3`) per `j += 4` step, reusing each
       `ax` load across 4 columns and maintaining two independent accumulators
       per column (`s{0..3}a`, `s{0..3}b`) to hide FMA latency:
       - **NEON (`mat2GemmRowGemvColMajorNeon`):** `kk += 8` (2 `float32x4_t`
         `ax` loads + 8 accumulators = 10/32 registers, `kk += 4` tail, reduced
         via `vaddvq_f32`).
       - **AVX2 (`mat2GemmRowGemvColMajorAvx2`):** `kk += 16` (8 `__m256`
         accumulators + sequential `x0`/`x1` = **10/16 YMM registers, 0
         spills**, `kk += 8` tail, reduced via `avx2_hsum_ps` +
         `MAT2_AVX2_EXIT()`).
       - **Scalar (`mat2GemmRowGemvColMajorScalar`):** 4-column scalar dot
         product with single-column tail cleanup.
   - **Multithreaded `N`-dimension splitting (`gemv_row_mat2`):**
     Below `MATMUL_GEMV_THREAD_MIN_WORK = 2^19` (`524,288` MACs = **2 MB** of
     `B` weights, or when `N < 2`), Row-GEMV runs inline via
     `mat2GemmRowGemvInline` to avoid thread-pool wakeup latency on cache-bound
     `256²`/`512²` shapes. At `work >= 2^19`, `gemv_row_mat2` parallelizes
     strictly along `N` via `mat2ParallelRowsChunked` with layout-matched chunk
     floors: **`min_chunk = 64`** for G1 (`gemv_rowmajor_range`), **`4`** for
     G2 (`gemv_colmajor_range`), and **`16`** for general strided views
     (`gemv_strided_range`).

3. **Col-GEMV (`N == 1`, zero-duplication reuse of Row-GEMV):**
   Using `(A B)^T = B^T A^T`, `C^T[1, M] = alpha * B^T[1, K] @ A^T[K, M] + beta
   * D^T[1, M]`. `gemmMat2Impl` calls `gemv_row_mat2` directly with `a = B`
   (`a_col_stride = B->row_stride`), `b = A` (`b_row_stride = A->col_stride`,
   `b_col_stride = A->row_stride`), `c = C` (`c_col_stride = C->row_stride`,
   length `M`), and `d = D` (`d_col_stride = D->row_stride`). Because standard
   row-major `A[M, K]` has `A->col_stride == 1`, standard `y = A x` Col-GEMV
   automatically hits **G2**'s 4-column dot-product path (zero-copy on `B` when
   `B->row_stride == 1 && alpha == 1.0f`), while transposed `A` hits **G1**—all
   with zero duplicated SIMD kernels.

4. **Pack-Free Tiny GEMM (`M > 1 && N > 1`):**
   - **Overflow-safe predicate (`mat2GemmIsTiny` in `gemm_kernel.h`):**
     Computes `mn = (uint64_t)m * (uint64_t)n` and checks
     `mn <= limit && (uint64_t)k <= limit / mn` against
     `MATMUL_TINY_MAX_WORK = 4096u`, avoiding 64-bit multiplication overflow
     while routing tiny shapes (up to `16×16×16`) straight to `arch->tiny_gemm`
     with zero `packA`/`packB` scratch.
   - **Three layout tiers (`mat2GemmTiny{Neon,Avx2,Scalar}`):**
     - **T1 (`(k == 1 || a_col_stride == 1) && b_col_stride == 1`, row-major
       `A` & `B`):** Direct 4-row register-blocked tiles (`i += 4`, plus
       single-row tail) with fused `beta * D` write-back supporting both
       unit-stride and strided `C`/`D`:
       - **NEON (`mat2GemmTinyNeon`):** `4×8` (`j += 8`, 8 `float32x4_t`
         accumulators) -> `4×4` (`j += 4`) -> scalar tail via
         `neon_tiny_store_vec4`.
       - **AVX2 (`mat2GemmTinyAvx2`):** `4×16` (`j += 16`, 8 `__m256`
         accumulators + 2 B + 1 A = **11/16 YMM, 0 spills**) -> `4×8`
         (`j += 8`) -> `4×4` (`j += 4` 128-bit `__m128` FMA) -> scalar tail via
         `avx2_tiny_store_vec{8,4}`.
       - **Scalar (`mat2GemmTinyScalar`):** Row-wise 64-float stack strip
         `acc[64]` streamed across `k`.
     - **T2 (`k > 1 && a_col_stride == 1 && b_row_stride == 1`, `A @ B^T`):**
       Per row of `A`, computes 4 columns of `B` simultaneously (`j += 4`,
       single-column tail) using SIMD dot products (`kk += 4` NEON ->
       `vaddvq_f32`; `kk += 8` AVX2 -> `avx2_hsum_ps`; scalar loop in
       `mat2GemmTinyScalar`).
     - **T3 (general strided fallback):** Calls `mat2GemmTinyGeneric` (after
       `MAT2_AVX2_EXIT()` on AVX2).

### GEMM Row-Bias Broadcast Fusion & Skinny GEMM N-Parallel (`P1-3`)

1. **Zero-microkernel-intrusion row-bias fusion (`d_rs = 0`):**
   `gemmMat2` accepts `D` of shape `[M, N]` or `[1, N]`, and `gemmMat3` accepts
   `D` of shape `[B|1, M|1, N]` (`[B, M, N]`, `[1, M, N]`, `[B, 1, N]`,
   `[1, 1, N]`). Rather than duplicating microkernels or adding runtime
   branches inside the hot write-back loops, the drivers normalize `D`'s
   effective row stride once:

   ```c
   const uint32_t d_rs = (has_d && D->rows > 1u) ? D->row_stride : 0u;
   ```

   and thread `d_rs` cleanly through **every** `Mat2` and `Mat3` execution path
   with zero modifications to NEON/AVX2/Scalar microkernels:
   - **`alpha == 0 || K == 0` standalone epilogue (`mat2Scale` / `scaleMat3`):**
     Computes `d_rs = (D->rows == 1u && C->rows > 1u) ? 0u : D->row_stride`
     into `mat2EwScaleContiguous` / `mat2EwScaleStrided`. In `scaleMat3`,
     `mat3IsPacked(D, batch, M, N)` strictly requires `D->batch == batch &&
     D->rows == M`, preventing broadcast `D` from flattening; `mat2SameView` /
     `mat3SameView` require exact `rows`/`batch` equality so broadcast `D`
     never enters the in-place path.
   - **Row-GEMV (`M == 1`):** `D` already has 1 row; passes `D->col_stride`
     directly.
   - **Col-GEMV (`N == 1`):** Transposes `(A B)^T = B^T A^T` and passes `d_rs`
     directly as `d_col_stride` to `gemv_row_mat2` (and `Mat3` Mode 2
     `batch_gemm_direct_range`). When `D` is `[1, 1]` broadcast across `M > 1`
     rows, `d_col_stride == 0u` causes `row_gemv_{rm,cm}` and
     `mat2GemmRowGemvStrided` to skip unit-stride vector loads of `D` and read
     `d[(size_t)j * 0] == d[0]` cleanly for every output row.
   - **Pack-free Tiny GEMM (`mat2GemmTinyInline`):** Passes `d_rs = 0u` so
     every row pointer `d + (size_t)i * d_rs` addresses row 0 while preserving
     unit-stride vector loads along `j` when `d_col_stride == 1`.
   - **Skinny N-parallel (`gemm_mat2_skinny_npar`), Packed BLIS
     (`gemm_mat2_packed`), and `Mat3` Mode 1 (`gemm_mat3_broadcast_b`), Mode 2
     (`batch_gemm_packed_range` / `batch_gemm_direct_range`), and Mode 3
     (per-slice `gemmMat2`):** Every caller computes
     `d_src = d_base + (size_t)i * d_rs + (size_t)(jc + j) * d_cs` and passes
     `d_rs` into `arch.ukernel`. Inside NEON `8×12`, AVX2 `6×16`, Scalar `4×8`,
     and `mat2GemmStoreTileGeneric`, every row offset `d + r * d_row_stride`
     resolves to row 0 with zero extra instructions or cache misses.

2. **Skinny GEMM N-parallel (`MAT2_NOINLINE gemm_mat2_skinny_npar`):**
   In `gemm_mat2_packed`, `gemm_macro_rows_range` aligns row chunks to
   `row_chunk_align = 2 * MR` (`16` NEON / `12` AVX2 / `8` Scalar). On skinny
   matrices with `2 <= M <= 2 * MR` and large `N, K` (such as small-batch LLM
   decode projections `M = 2..16`), `M`-parallelism collapses to a single chunk,
   leaving worker threads idle while still paying `packB` barriers on every
   `pc` block. `gemmMat2Impl` therefore intercepts skinny shapes:
   - **Activation predicate:** `M >= 2u && M <= arch.mr * 2u`,
     `n_panels = ceil(N / NR) >= 4u`, overflow-checked
     `total_work = M * N * K >= MATMUL_SKINNY_THREAD_MIN_WORK` (`2^19` MACs),
     and `mat2ActiveThreads() > 1u`.
   - **Out-of-line N-panel dispatch (`gemm_mat2_skinny_npar`):** Kept
     `MAT2_NOINLINE` for stack-frame isolation from Tiny GEMM and GEMV.
     Partitions `[0, n_panels)` across the shared pool with
     `min_panel_chunk = (n_panels >= 32u) ? 4u : 1u` (`4` panels = `192B` NEON /
     `256B` AVX2, preventing cache-line false sharing on wide `N` while keeping
     moderate `N` parallelizable).
   - **32 KB L1D-resident stack buffers & single barrier over full `K`:**
     Inside `gemm_skinny_panels_range`, each worker allocates 64B-aligned
     stack-local `pa[2 * MAT2_GEMM_MAX_MR * MATMUL_SKINNY_KC]` (`<= 16 KB`) and
     `pb[MAT2_GEMM_MAX_NR * MATMUL_SKINNY_KC]` (`<= 16 KB`, **32 KB total**,
     **zero heap allocation**) with `MATMUL_SKINNY_KC = 256u`. Each worker
     loops independently over the entire `K` dimension (`pc = 0 .. K`,
     `kc <= 256`): packing `A`'s `n_strips = ceil(M / MR) <= 2` panels once per
     `pc`, then streaming its assigned `B` panels `p in [p0, p1)` through `pb`
     and `arch.ukernel` (`accumulate = pc > 0`). Because `pa` and `pb` stay
     100% L1D-resident and workers own disjoint `N` columns of `C`, the entire
     GEMM completes with **zero heap allocation and a single thread-pool
     barrier across full `K`**.

---

## 4. `Mat3` Three-Mode Adaptive Batched GEMM

`gemmMat3` (`mat/src/mat3/mul.c`) computes `C[b] = alpha * A[b] * B[b] + beta *
D[b]` with optional `batch == 1` broadcasting on `A`, `B`, and `D` plus
`D->rows == 1` row-bias fusion (`d_rs = 0` threaded identically through
`scaleMat3`, Mode 1, Mode 2 direct/packed, and Mode 3). Rather than
forcing one parallelism strategy onto shapes as diverse as Multi-Head Attention
(`[64, 128, 64]`), batched linear projections (`[32, 64, 1024] x [1, 1024,
1024]`), and small batches of large matrices (`[3, 1024, 1024]`), it routes
automatically across three regimes:

```text
gemmMat3(C[B,M,N], A[Ba,M,K], B[Bb,K,N], alpha, D[Bd,Md,N], beta)
 │
 ├── B == 0 || M == 0 || N == 0 ──────────► return
 ├── alpha == 0 || K == 0 ────────────────► clearMat3 / scaleMat3
 ├── B == 1 ──────────────────────────────► sliceMat3(..., 0) -> gemmMat2
 │
 ├── Bb == 1 (Broadcast B) ───────────────► [Mode 1: Broadcast B (Shared packB)]
 │                                           Pack B once per (jc, pc) block (4 MB cap)
 │                                           Dynamic parallel over (batch, m_strip) pairs
 │
 ├── slice_work >= 2^27 && M >= 4*MR  OR
 │   (B < threads && slice_work >= 2^21
 │    && M >= 2*MR) ──────────────────────► [Mode 3: Intra-Slice Parallel]
 │                                           Loop b in [0, B): delegate slice b to gemmMat2
 │                                           All cores cooperate on 1 slice at a time
 │
 └── Otherwise ───────────────────────────► [Mode 2: Batch-Parallel]
                                             Dynamic parallel over b in [0, B), min_chunk=1
                                             batch_gemm_range splits into MAT2_NOINLINE:
                                              - batch_gemm_direct_range (M==1 / N==1 / Tiny: pack-free)
                                              - batch_gemm_packed_range (KC=256, NC=384, zero barriers)
```

### Regime Engineering Rationale

1. **Mode 1 — Broadcast `B` (`B->batch == 1, C->batch > 1`):**
   Models batched linear / projection layers (`X[B, M, K] @ W[1, K, N]`).
   Packing `W` independently per slice would repeat `packB` `B` times. Mode 1
   packs `W` **once** per `(jc, pc)` block (in parallel across `n_panels`, with
   the same `MATMUL_KC = 384` and 4 MB adaptive `nc_block` as `Mat2`), then
   flattens all `(batch, m_strip)` pairs into `total_strips = B * ceil(M / MR)`
   dynamic tasks (`min_chunk = 2`). Even when `M` is small (e.g., `M = 16` or
   `64`), flattening batch and row strips exposes ample work for every core.
   (If `total_strips > UINT32_MAX`, it falls back cleanly to per-slice
   `gemmMat2`.)

2. **Mode 2 — Batch-Parallel (`batch_gemm_range`):**
   Optimized for many small/medium independent slices (e.g., Multi-Head
   Attention, batched tiny transforms, batched GEMV, and shapes below ~`512^3`).
   Dispatches `[0, B)` with `min_chunk = 1` across the thread pool (using
   `MATMUL_GEMV_THREAD_MIN_WORK` as `batch_min_work` when `M == 1 || N == 1`,
   else `MATMUL_THREAD_MIN_WORK`), incurring **zero intra-slice barriers**
   (only one pool dispatch for the entire `gemmMat3` call). Inside
   `batch_gemm_range`, execution splits into two `MAT2_NOINLINE` helpers:
   - **`batch_gemm_direct_range` (`M == 1 || N == 1 || mat2GemmIsTiny(M, N,
     K)`):** Runs each batch slice directly via `mat2GemmRowGemvInline` (`M ==
     1`, or logically transposed for `N == 1`) or `mat2GemmTinyInline` (tiny
     `M > 1 && N > 1`), completely skipping `packB`, `packA`, and
     `mat2GemmAcquirePackB` while avoiding the 24 KB packed stack buffers.
   - **`batch_gemm_packed_range` (general slices):** Isolates per-worker stack
     buffers (`stack_pack_b[4096]` = 16 KB and `pack_a[8 * 256]` = 8 KB) and
     uses tighter per-thread blocking caps (`MAT3_BATCH_KC = 256`,
     `MAT3_BATCH_NC = 384`, `pack_b <= 384 KB`) so `T` concurrent slices do not
     thrash shared L2/SLC caches.

3. **Mode 3 — Intra-Slice Parallel (delegated to `gemmMat2`):**
   Triggered when `slice_work = M * N * K` saturates the machine
   (`>= MAT3_INTRA_SLICE_MIN_WORK = 2^27` MACs ≈ `512^3` with `M >= 4 * MR`),
   or when `batch < mat2ActiveThreads()` on medium/large slices
   (`slice_work >= 4 * MATMUL_THREAD_MIN_WORK = 2^21` MACs with `M >= 2 * MR`).
   - Prevents core underutilization when `batch < threads` (e.g., `B = 3` on a
     10-core CPU).
   - Bounds the shared L2/SLC working set to a single slice's `packB` instead
     of `T` concurrent `packB` buffers.
   - Eliminates coarse-grained **E-core tail stragglers** on heterogeneous ARM
     CPUs: if a slow E-core grabbed one `512^3` or `1024^3` slice in Mode 2,
     the whole call would stall waiting for that single slice, whereas Mode 3
     lets P-cores dynamically steal `2 * MR`-row chunks until completion.

---

## 5. Copy Engine: Overlap Detection & Layout Dispatch

`copyMat2` (`mat/src/mat2/utils.c`) and `copyMat3` (`mat/src/mat3/utils.c`)
copy `src` into the leading `src->rows x src->cols` (or `B x M x N`) region of
`dst` for arbitrary positive strides and arbitrary `dst`/`src` buffer overlap
(including in-place transposes and overlapping sub-matrix shifts).

### Overflow-Checked Byte-Span Overlap Test

Before choosing a fast path, `copyMat2`/`copyMat3` first handle an O(1) exact
self-copy no-op (`dst->data == src->data` and all active strides match for
dimensions `> 1`), then compute the half-open byte interval `[lo, hi)` spanned
by the **actually accessed** `M x N` (or `B x M x N`) elements of each view via
`mat2_add_u64_checked` and `mat2_byte_span` (`mat/src/kernels/ew_kernel.h`):

```text
dst accessed span:  [dst.data,  dst.data + (B-1)*bs + (M-1)*rs + (N-1)*cs + 1)  in bytes
src accessed span:  [src.data,  src.data + (B-1)*bs + (M-1)*rs + (N-1)*cs + 1)  in bytes

disjoint  <==>  both spans overflow-free  AND  (dst_hi <= src_lo || src_hi <= dst_lo)
```

Two subtle properties make this test both fast and strictly sound:

1. **Spans use `src`'s dimensions (`M x N` / `B x M x N`), not `dst`'s full
   dimensions:** When copying a smaller matrix into the top-left of a larger
   view inside the same backing buffer, `src` may reside inside `dst`'s unused
   tail. Bounding `dst` to the actually written leading region recognizes these
   copies as disjoint and avoids unnecessary temporary snapshots.
2. **`uintptr_t` interval comparison with overflow fallback:** Standard C
   forbids relational `<`/`<=` comparison between pointers to distinct objects.
   Converting spans to `uintptr_t` with explicit checks against `UINT64_MAX`,
   `UINTPTR_MAX / sizeof(float)`, and wraparound (`start > UINTPTR_MAX -
   byte_span`) avoids UB. Any arithmetic overflow conservatively yields
   `disjoint = 0`, routing to the overlap-safe fallback.

### Layout Dispatch Matrix

#### Disjoint Fast Paths (`disjoint == 1`, threaded above `MAT2_ELEMENTWISE_THREAD_MIN_WORK = 2^19`)

| Layout Condition | `Mat2` Path | `Mat3` Path | Chunking & Kernel Detail |
|---|---|---|---|
| Packed row-major (`cs == 1`, `rs == N`, and `bs == M*N` for `Mat3`) | `mat2EwCopyContiguous` | `COPY_MAT3_PACKED` | Collapses entire `[m0, m1)` chunk into a **single `memcpy`** (or flattened 1-D `mat2EwCopyNtContiguous` stream when `use_nt == 1`; `min_chunk = N >= 128 ? 1 : 16`) |
| Padded row-major (`cs == 1`) | `mat2EwCopyContiguous` | `COPY_MAT3_CONTIGUOUS` | Row-parallel per-row `memcpy` or `mat2EwCopyNtContiguous` when `use_nt == 1` (`Mat3` non-packed also requires `M*N >= MAT2_EW_SLICE_NT_MIN_ELEMS`; `min_chunk = N >= 128 ? 1 : 16`) |
| Column-major (`rs == 1`, both views) | `copyMat2ColMajorCols` (column-parallel over `[0, N)`) | `COPY_MAT3_COL_MAJOR` (`mat2EwCopyColMajor`) | Packed cols/slices collapse to single `memcpy` (or NT stream on `Mat2`); padded cols do per-column `memcpy` (`Mat2`: `M >= 128 ? 1 : 16`; `Mat3`: `32`) |
| Cross-layout transpose (`dst.cs==1 && src.rs==1` or vice versa) | `mat2EwCopyTransposed` (`min_chunk = 32`) | `COPY_MAT3_TRANSPOSED` (`copyMat3TransposedBatches` if `B >= threads`, else `copyMat3FlatRows`) | ISA-dispatched `32×32` (`MAT2_TRANSPOSE_TILE`) SIMD transpose (`ew_neon`/`ew_avx2`, NT stores above `2^22`) or scalar `tile[32][33]` (`ew_scalar`) |
| Arbitrary strided | `mat2EwCopyStrided` | `COPY_MAT3_STRIDED` | Scalar element copy (`min_chunk = N >= 128 ? 1 : 16`) |

#### ISA-Dispatched 2-D SIMD Transpose & Parallel In-Place Square Transpose

- **Disjoint 2-D transpose (`mat2EwCopyTransposed`):** Dispatched per ISA across
  `MAT2_TRANSPOSE_TILE = 32` blocks for both `(dst.cs == 1 && src.rs == 1)` and
  `(dst.rs == 1 && src.cs == 1)` layouts. All backends use pure bit-movement
  instructions (no FP arithmetic), strictly preserving exact IEEE-754 bit
  patterns (`-0.0f`, subnormals, quiet NaN payloads). Disjoint transpose sets
  `use_nt = (total_work >= MAT2_TRANSPOSE_NT_MIN_WORK)` (`2^22` = 4M floats =
  16 MB/buf, where two-buffer `src + dst = 32 MB` already evicts L2/L3):
  - **ARM64 NEON (`ew_neon.c`):** Below 4M floats (`!use_nt`), full `32×32`
    tiles run `neon_transpose_32x32_direct`—a **zero-buffer** direct 4×4
    in-register transpose (`vtrn{1,2}q_f32` + `vzip{1,2}q_f64`) that halves L1
    load/store port traffic and preserves L2 cache residency. At `>= 4M` floats
    (`use_nt`) or on partial edge tiles, transposes into a 64B-aligned
    `float buf[32 * 32]` (`neon_transpose_to_buf32`) and flushes via
    `neon_copy_from_buf32`; when destination stride is a multiple of 32 floats,
    leading columns/rows are peeled so full `32×32` tiles align to **128B cache
    lines**, streaming 32-float rows via `neon_store_nt_row32` -> true 32B
    `stnp %q0, %q1` pairs (`neon_stream_store_16`).
  - **x86-64 AVX2 (`ew_avx2.c`, static or runtime `mat2EwCopyTransposedAvx2`):**
    Runs in-register 8×8 AVX2 transposes (`avx2_transpose_8x8_to_buf`, split
    into two 4-row halves to keep peak live registers `<= 10/16` YMM and avoid
    MSVC stack spills) into a 64B-aligned `float buf[32 * 32]`. When `use_nt`,
    peels leading columns/rows (when destination stride is a multiple of 16
    floats) to align full `32×32` tiles to **64B cache lines** (even on
    16B-aligned `malloc` buffers), streams 4×YMM (128B = two full x86 cache
    lines) per tile row via `_mm256_stream_ps` when 64B-aligned, and emits a
    single `_mm_sfence()` before returning.
  - **Portable Scalar (`ew_scalar.c`):** Retains stack `float tile[32][33]`
    (`MAT2_TRANSPOSE_TILE x (MAT2_TRANSPOSE_TILE + 1)`). A 32-float row stride
    is 128 bytes (a power of two), so column reads across `tile[0..31][ii]`
    would repeatedly collide on the same L1 cache sets and SRAM banks; padding
    to `33` shifts each row by 4 bytes to eliminate bank conflicts and
    store-forwarding stalls while keeping source reads and destination writes
    unit-stride.
- **Parallel in-place square transpose (`copyMat2InPlaceSquareTranspose`):**
  For contiguous (`cs == 1`, or col-major `rs == 1` normalized by swapping
  `rs <-> cs`) square `N × N` matrices, partitions into
  `num_blocks = ceil(N / 32)` tile rows and dispatches
  `num_pairs = (num_blocks + 1) / 2` **symmetric block-row pairs** via
  `copyMat2InPlaceSquarePairs` (`min_chunk = 1`, threaded on `N * N` above
  `MAT2_ELEMENTWISE_THREAD_MIN_WORK`). Pairing `(br1 = k, br2 = num_blocks - 1
  - k)` balances the linearly decreasing upper-triangular workload (`1`
  diagonal tile + `num_blocks - 1 - br` off-diagonal swaps) into uniform
  ~`num_blocks`-tile work units with strictly disjoint memory accesses. Each
  block row calls the ISA-dispatched `mat2EwTransposeSquareInPlaceBlockRow`
  (NEON 4×4 or AVX2 8×8 dual `buf_a`/`buf_b[32 * 32]` staging with regular
  stores, or scalar `tile_a`/`tile_b[32][33]`); arbitrary strided squares use
  zero-allocation blocked `32×32` scalar swaps.
- **`Mat3` batch vs. intra-slice transpose parallelism (`mat/src/mat3/utils.c`):**
  - Disjoint `COPY_MAT3_TRANSPOSED` checks `B >= mat2ActiveThreads()`: when
    true, dispatches **batch-parallel** via `copyMat3TransposedBatches`
    (`min_chunk = 1` over `[0, B)`), running `mat2EwCopyTransposed` on whole
    slices `[0, M)` so alignment peeling and `32×32` tiling stay unfragmented;
    otherwise falls back to flattened row-parallel `copyMat3FlatRows`
    (`min_chunk = 32`) so all cores cooperate on few large slices.
  - Overlapping Path 4 (disjoint-slice same-base views, e.g., batched in-place
    square transpose) adapts similarly: when
    `slice_work = M * N < MAT2_ELEMENTWISE_THREAD_MIN_WORK` or
    `B >= mat2ActiveThreads()`, dispatches batches in parallel via
    `copyMat3DisjointSlices` (`min_chunk = 1`, threaded on `B * slice_work`,
    with each slice's `copyMat2` running inline while `g_pool_busy == 1`);
    otherwise loops `b in [0, B)` on the caller thread so each large slice
    parallelizes internally inside `copyMat2` (e.g., via
    `copyMat2InPlaceSquarePairs`).
    For non-transpose slices larger than `MAT_COPY_STACK_FLOATS` (`1024`)
    elements that require snapshots, `copyMat3` reserves a single upfront
    scratch buffer of up to `min(B, active_threads)` packed slices before
    writing any destination batch (`copyMat3SnapshotSlices`), and each task
    reuses its own slice slot across its batch range. Likewise, `copyMat2` and
    `copyMat3` Path 5 allocate their snapshot buffer upfront before touching
    `dst`, guaranteeing atomic OOM behavior with zero partial writes.

#### Overlapping Safe Paths (`disjoint == 0`)

| Priority | Overlap Pattern | Strategy | Heap Alloc |
|---|---|---|---|
| 0 | Exact self-copy (`data` and active strides match) | Immediate O(1) return | None |
| 1 | `Mat3` with `B == 1` | Delegate to `copyMat2` (inherits square transpose, col-major shift, & atomic OOM) | None (unless Path 5) |
| 2 | `Mat2` square in-place transpose (`M==N`, `dst.data==src.data`, swapped strides) | `copyMat2InPlaceSquareTranspose`: symmetric block-row pairs (`copyMat2InPlaceSquarePairs`) calling ISA-dispatched `mat2EwTransposeSquareInPlaceBlockRow` (or blocked `32×32` strided swaps) | **Zero** |
| 3 | Same-stride contiguous-row (or `Mat2` col-major) shift (`N <= rs`, and `M*rs <= bs` for `Mat3`) | Single `memmove` if packed; otherwise directional forward (`dst < src`) or backward (`dst >= src`) per-row/per-column `memmove` | **Zero** |
| 4 | `Mat3` disjoint-slice same-base overlap (`dst.data == src.data`, equal `bs`, `dst_rc_off < bs && src_rc_off < bs`, e.g., batched in-place square transpose) | Adaptive batch-parallel (`copyMat3DisjointSlices` / `copyMat3SnapshotSlices` when `slice_work < 2^19 \|\| B >= threads`) or caller-loop delegating each slice to internally parallel `copyMat2` | **Zero** for square transposes or `<= 1024`-elem slices; otherwise one upfront reservation for up to `min(B, threads)` slices (atomic OOM) |
| 5 | General complex overlap (e.g., non-square in-place transpose, stride mismatch, cross-slice `permuteMat3`) | Snapshot `src -> tmp -> dst` via `copyMat*Disjoint` | Stack `tmp[MAT_COPY_STACK_FLOATS]` (`1024` floats = `4 KB`), else one upfront `malloc` before any writes (`SIZE_MAX` checked; atomic OOM; `Mat3` falls back to slice loop if `M*N > UINT32_MAX`) |

---

## 6. Elementwise, Reductions, Constant Fill, Initialization & Function Mapping

### 1-D SIMD Contiguous Kernels & Strided Fallbacks

All memory-bandwidth-bound 1-D kernels live in `mat/src/kernels/ew_*` and are
shared identically across `Mat2`, `Mat3`, and future `MatN`:

| Operation | Contiguous Fast Path (`col_stride == 1`) | Strided Fallback (`ew_kernel.h`) |
|---|---|---|
| `add` (`C = A + B`) | `mat2EwAddContiguous` (`use_nt`) | `mat2EwAddStrided` |
| `addInPlace` (`A += B`) | `mat2EwAddInPlaceContiguous` | `mat2EwAddInPlaceStrided` |
| `subtract` (`C = A - B`) | `mat2EwSubContiguous` (`use_nt`) | `mat2EwSubStrided` |
| `subtractInPlace` (`A -= B`) | `mat2EwSubInPlaceContiguous` | `mat2EwSubInPlaceStrided` |
| `mulElem` (`C = A * B`, Hadamard) | `mat2EwMulContiguous` (`use_nt`) | `mat2EwMulStrided` |
| `mulElemInPlace` (`A *= B`, Hadamard) | `mat2EwMulInPlaceContiguous` | `mat2EwMulInPlaceStrided` |
| `axpy` (`Y += alpha * X`) | `mat2EwAxpyContiguous` (FMA) | `mat2EwAxpyStrided` |
| `addCol` (`C = V + S`, `[M,1]`/`[1,1]`) | `mat2EwAddColContiguous` (`use_nt`) | `mat2EwAddStrided` |
| `subCol` (`C = V - S` or `S - V`) | `mat2EwSubColContiguous` (`reverse`, `use_nt`) | `mat2EwSubStrided` |
| `mulCol` (`C = V * S`) | `mat2EwMulColContiguous` (`use_nt`) | `mat2EwMulStrided` |
| `addInPlaceCol` (`A += S`) | `mat2EwAddInPlaceColContiguous` | `mat2EwAddInPlaceStrided` |
| `subInPlaceCol` (`A -= S`) | `mat2EwSubInPlaceColContiguous` | `mat2EwSubInPlaceStrided` |
| `mulInPlaceCol` (`A *= S`) | `mat2EwMulInPlaceColContiguous` | `mat2EwMulInPlaceStrided` |
| `axpyCol` (`Y += alpha * X`) | `mat2EwAxpyColContiguous` (single-rounding FMA) | `mat2EwAxpyStrided` |
| `binaryColCol` (`C = A op B`, both `cs == 0`) | `mat2EwBinaryColColContiguous` (`op` 0/1/2, `use_nt`) | `mat2Ew{Add,Sub,Mul}Strided` |
| `scale` (`C = beta * D`) | `mat2EwScaleContiguous` (`use_nt`) | `mat2EwScaleStrided` |
| `scaleInPlace` (`C *= beta`) | `mat2EwScaleInPlaceContiguous` | `mat2EwScaleInPlaceStrided` |
| `fill` (`C = value`) | `mat2EwFillContiguous` (`use_nt`) | `mat2EwFillStrided` |
| `clear` (`C = 0.0f`, GEMM epilogue) | `mat2EwClearContiguous` (`use_nt` -> `mat2EwFillContiguous(0.0f, ..., 1)`; non-NT packed single `memset` or per-row `memset`) | `mat2EwClearStrided` |
| `copy` (contiguous disjoint) | `mat2EwCopyContiguous` (`use_nt` -> `mat2EwCopyNtContiguous`; non-NT packed single `memcpy` or per-row `memcpy`) | `mat2EwCopyStrided` |

- **`ew_neon.c`:** 4× unrolled `float32x4_t` main loop processing **16
  floats/iter** (with optional 64B `stnp` NT streaming on pure-write kernels),
  followed by a 4-float vector tail and scalar cleanup; collapses packed
  (`row_stride == N`, plus `s_rs == 0` for scalar broadcasts) ranges into a
  single 1-D sweep.
- **`ew_avx2.c`:** 4× unrolled `__m256` main loop processing **32 floats/iter**
  (with optional 64B-aligned `_mm256_stream_ps` + single `_mm_sfence()` on
  pure-write kernels), followed by an 8-float vector tail, scalar cleanup, and
  `MAT2_AVX2_EXIT()` (`_mm256_zeroupper` in MSVC runtime-dispatch mode);
  collapses packed (`row_stride == N`, plus `s_rs == 0` for scalar broadcasts)
  ranges into a single 1-D sweep.
- **`ew_scalar.c`:** Dispatches at runtime to `mat2Ew*Avx2` when
  `MAT2_HAVE_AVX2_RUNTIME && mat2_cpu_has_avx2_fma()` (covering `add`/`sub`/
  `mul`/`axpy`/`scale`/`fill`, all 7 `*ColAvx2` kernels +
  `mat2EwBinaryColColAvx2`, `mat2EwCopyNtAvx2`, `mat2EwCopyTransposedAvx2`,
  `mat2EwTransposeSquareInPlaceBlockRowAvx2`, `mat2Ew{Sum,Max,Argmax}1DAvx2`,
  and `mat2EwCol{Sum,Max,Argmax}Avx2`), otherwise executes `MAT2_SIMD`-annotated
  scalar loops (`target_clones("arch=x86-64-v3", "default")` on GCC ELF without
  sanitizers, falling back to `memcpy` for `mat2EwCopyNtContiguous`).

**Bit-exact `fillMat*` via SIMD stores instead of `memset`:** `memset` repeats
a single byte, so it can only represent byte-periodic bit patterns (such as
`+0.0f` = `0x00000000`, which `mat2EwClearContiguous` uses safely on non-NT
paths—and collapses into a single `memset` when `c_row_stride == N`).
`mat2EwFillContiguous` instead broadcasts the 32-bit `float` into a SIMD
register (`vdupq_n_f32` / `_mm256_set1_ps`) and streams 16 or 32 floats/iter
with vector stores (or NT stores when `use_nt == 1`, also reused by
`mat2EwClearContiguous` for NT zero-fills), saturating memory bandwidth while
preserving exact IEEE-754 bit patterns (`-0.0f`, `NAN` payloads, arbitrary
floats) and never overwriting row padding.

### NumPy-Style Elementwise Broadcasting (`Mat2` / `Mat3`) (`P1-1`)

All `Mat2` (`add`, `subtract`, `mulElem`, `axpy`, `map`, `mapBlock`,
`mapBlock2`) and `Mat3` elementwise operators independently support size-`1`
broadcasting on every axis (`rows in {M, 1}`, `cols in {N, 1}`, and
`batch in {B, 1}` on `Mat3`), covering `[M, N]`, `[1, N]`, `[M, 1]`, `[1, 1]`,
and outer combinations such as `[M, 1] op [1, N]`:

1. **Effective stride normalization (`mat{2,3}Eff{Row,Col}Stride`):**
   - `eff_rs = (x->rows == 1u && M > 1u) ? 0u : x->row_stride`
   - `eff_cs = (x->cols == 1u && (N > 1u || (x->rows == 1u && M > 1u))) ? 0u : x->col_stride`
   Normalizing `eff_cs = 0` also when `x` is `[1, 1]` broadcast to `[M, 1]`
   (`N == 1, M > 1`) ensures scalar inputs always carry `(rs = 0, cs = 0)`
   instead of exposing an arbitrary unused `col_stride`.

2. **3-way SIMD dispatch (when destination `c_cs == 1`):**
   - **Path A (`a_cs == 1 && b_cs == 1`, or `rhs_cs == 1` for in-place/axpy) —
     zero-new-kernel row broadcast:** Row-broadcast `[1, N]` views normalize to
     `(rs = 0, cs = 1)` and route straight into the existing contiguous kernels
     (`mat2Ew{Add,Sub,Mul,Axpy}*Contiguous`). Every row `i` reads
     `src + (size_t)i * 0 = src`, keeping row 0 hot in L1D with zero extra
     kernel code.
   - **Path B (one operand `cs == 1`, one `cs == 0`; or `rhs_cs == 0` for
     in-place/axpy) — 7 `*ColContiguous` SIMD kernels:** Dispatches to
     `mat2Ew{Add,Sub,Mul}ColContiguous`, `mat2Ew{Add,Sub,Mul}InPlaceColContiguous`,
     and `mat2EwAxpyColContiguous`:
     - *Non-commutative `SubCol`:* Accepts `int reverse` (`0` = `v - s`, `1` =
       `s - v`) so `[M, 1] - [M, N]` swaps `(v, s)` and sets `reverse = 1`
       without multiplying kernel count.
     - *Single-rounding FMA `AxpyCol`:* Broadcasts `va = alpha` and
       `vx = x[i * x_rs]` separately and executes `vfmaq_f32(y, va, vx)` /
       `_mm256_fmadd_ps(va, vx, y)` instead of pre-multiplying `alpha * xv` in
       `float`, matching `mat2EwAxpyContiguous` rounding behavior.
     - *`[1, 1]` scalar 1-D flattening:* When `s_rs == 0` and vector/output
       strides are packed (`rs == N`), every `*ColContiguous` kernel flattens
       `[m0, m1) x N` into a single 1-D SIMD sweep with one scalar broadcast
       load `s[0]` (and `MulCol` / `MulInPlaceCol` directly reuse
       `*_ew_scale[_in_place]_1d`).
   - **Path C (`a_cs == 0 && b_cs == 0`) — `mat2EwBinaryColColContiguous`:**
     Handles `[M, 1]`/`[1, 1]` × `[M, 1]`/`[1, 1]` (`op` = `0: add`, `1: sub`,
     `2: mul`). Computes one scalar `val = a[i * a_rs] op b[i * b_rs]` per row
     and streams a SIMD fill (`neon_ew_fill_1d` / `avx2_ew_fill_1d`, collapsing
     to one 1-D fill when `a_rs == 0 && b_rs == 0 && c_rs == N`), emitting a
     **single `_mm_sfence()`** per kernel call on AVX2 when NT stores fire.

3. **Strided fallback covering all 16 / 64 broadcast combinations:**
   Whenever `c_cs != 1` or any input has arbitrary `cs > 1` (transposed or
   permuted views), the drivers pass normalized `rs`/`cs` (with `0` on
   broadcast axes) to `mat2Ew*Strided`, transparently handling all `2^4 = 16`
   `Mat2` and `2^6 = 64` `Mat3` broadcast combinations with zero combinatorial
   code paths.

4. **`Mat3` strict `mat3IsPacked` & cross-batch `[1, 1, 1]` scalar flattening:**
   `mat3IsPacked(x, B, M, N)` strictly checks `x->batch == B && x->rows == M &&
   x->cols == N && x->col_stride == 1 && (M == 1 || x->row_stride == N) &&
   (B == 1 || x->batch_stride == (uint64_t)M * N)` so broadcast inputs are
   never misclassified as packed. In parallel, `mat3BinFlatMode`
   (`MAT3_BIN_FLAT_{ALL, A_SCALAR_B, SCALAR_A_B, SCALAR_AB}`) and
   `mat3IpFlatMode` (`MAT3_IP_FLAT_{ALL, SCALAR_RHS}`) recognize packed outputs
   paired with cross-batch `[1, 1, 1]` scalar views (`mat3IsScalar`), flattening
   all `B * M * N` elements into a single 1-D `*ColContiguous` /
   `BinaryColColContiguous` call (`s_rs = 0`) and bypassing the
   `MAT2_EW_SLICE_NT_MIN_ELEMS` per-slice NT guard.

### Architecture-Aware Non-Temporal (NT) Streaming Stores

On write-allocate caches, pure-write kernels (`add`, `subtract`, `mulElem`,
`scale`, `fill`, `clear`, `copy`, `transpose`) otherwise trigger
Read-For-Ownership (RFO) cache-line loads before overwriting destination memory,
inflating DRAM traffic once buffers exceed L2/L3. `mat.c` gates non-temporal
streaming stores through tiered thresholds (`mat/src/kernels/ew_kernel.h`) and
ISA-specific lowering:

- **Tiered thresholds:**
  - `MAT2_TRANSPOSE_NT_MIN_WORK` (`1 << 22` = 4M floats = **16 MB/buf**):
    Two-buffer strided transpose (`src + dst = 32 MB`) already evicts L2/L3 at
    16 MB/buf; enabled directly in `copyMat{2,3}Disjoint`.
  - `MAT2_EW_NT_MIN_WORK` (`1 << 23` = 8M floats = **32 MB/buf**): Pure-write
    1-D ops (`add`, `subtract`, `mulElem`, `scale`, `fill`, `clear`), staying
    above Apple Silicon 16 MB P-L2 and x86-64 32 MB L3 so cache-resident
    workloads stay hot.
  - `MAT2_EW_COPY_NT_MIN_WORK`: Defaults to **`UINT64_MAX` on Apple platforms
    (`__APPLE__`)** to preserve `libsystem`'s hand-tuned `memcpy`, and to
    `MAT2_EW_NT_MIN_WORK` (`1 << 23`) on all other platforms.
  - `MAT2_EW_SLICE_NT_MIN_ELEMS` (`4096`): Per-slice element floor for
    **non-packed** 3-D pure-write kernels (`addMat3`, `subtractMat3`,
    `mulElemMat3`, `scaleMat3`, `clearMat3`, `fillMat3`,
    `COPY_MAT3_CONTIGUOUS`), preventing tiny-slice broadcast or padded-batch
    tensors (e.g., `[16384, 8, 8]`) from repeatedly paying alignment peeling
    and x86 `_mm_sfence()` on every slice. Packed 3-D tensors flatten across
    batches and bypass this floor.
- **Unified gate (`mat2EwShouldUseNt(total_elems, min_elems)`):** Short-circuits
  to `0` when `min_elems == UINT64_MAX || total_elems < min_elems` before
  lazily querying `mat2ActiveThreads()`. On ARM64 NEON (`MAT2_HAVE_NEON`),
  single-threaded runs (`mat2ActiveThreads() <= 1`) keep regular stores so
  subsequent single-core reads retain cache residency, while multi-threaded
  ARM64 runs and all x86-64 runs return `1` to bypass RFO.
- **NEON 64B streaming (`neon_stream_store_16` in `ew_neon.c`):** When
  `use_nt && count >= 32` and `dst` is 4B-aligned, peels up to 7 leading floats
  to reach 32B (8-float) alignment, then emits 64B per iteration via two 32B
  quad-word store pairs (`stnp %q0, %q1, [%2]` and `stnp %q0, %q1, [%2, #32]`)
  in inline assembly on AArch64 GCC/Clang—working around Apple Clang 21
  lowering `__builtin_nontemporal_store` on `float32x4_t` into `mov d` +
  `stnp d, d` scalar-pair stores. Under ASan/TSan (`MAT2_NEON_IN_SANITIZER`),
  it automatically switches to instrumented `__builtin_nontemporal_store` (when
  available) or `vst1q_f32` fallback so sanitizer checks stay intact.
- **AVX2 64B-aligned streaming (`ew_avx2.c`):** When `use_nt && count >= 64`
  and `dst` is 4B-aligned, peels up to 15 leading floats to reach **64B
  (16-float) cache-line alignment**, streams 32 floats/iter (plus a 16-float
  tail) via `_mm256_stream_ps`, and executes a single `_mm_sfence()` before
  returning (and before `MAT2_AVX2_EXIT()`).

### Sequential vs. Explicit `*Parallel` Callbacks (`initMat*` & `mapMat*`)

`initMat{2,3}` and `mapMat{2,3}` intentionally default to **strict sequential
traversal** (`row -> col` / `batch -> row -> col`), separated from explicit
`initMat{2,3}Parallel` and `mapMat{2,3}Parallel` opt-in variants:

- **Why sequential default?** User callbacks receive an opaque `void *ctx` that
  frequently holds mutable non-thread-safe state (e.g., an `Rng *` PRNG state,
  counters, or running accumulators). Auto-threading callbacks would introduce
  data races and break deterministic seeding across different CPU core counts.
- **Explicit `*Parallel` contract:** Callers opt in when `fn` is thread-safe
  with respect to `ctx` (stateless coordinate formulas, pure math activations
  like `sigmoid`/`relu`, or read-only parameter structs).
- **Lower threading threshold (`2^16` vs. `2^19`):** Because per-element
  indirect function calls (`fn(...)`) and nonlinear math cost far more cycles
  per element than bandwidth-bound `add`/`axpy`, `MAT2_INIT_THREAD_MIN_WORK`,
  `MAT2_MAP_THREAD_MIN_WORK`, and `MAT2_MAP_BLOCK_THREAD_MIN_WORK` default to
  64K elements (8× lower than `MAT2_ELEMENTWISE_THREAD_MIN_WORK`).

### Block-Level SIMD Mapping (`mapBlock[2]Mat{2,3}[Parallel]`) (`P1-2`)

Per-element `MatMapFn` callbacks incur an indirect call on every float,
preventing SIMD vectorization of activations and transcendental kernels (`exp`,
`tanh`, `GELU`, `SiLU`, fused ReLU backward). `mapBlockMat{2,3}[Parallel]`
(`MatBlockFn(dst, src, n, ctx)`) and `mapBlock2Mat{2,3}[Parallel]`
(`MatBlock2Fn(dst, a, b, n, ctx)`) invert control so callers run auto-vectorized
or hand-written SIMD loops over contiguous `n`-float slices while keeping
**`libmat.a` strictly free of `<math.h>` / `-lm`**.

Both `mat2/elementwise.c` and `mat3/elementwise.c` share a 3-tier execution
engine backed by `mat/src/kernels/ew_kernel.h`:

1. **Tier 1 — 1-D Packed Flat Path (packed `dst` + packed or `[1, 1]` /
   `[1, 1, 1]` scalar inputs):**
   - *Sequential:* Invokes `mat2EwCallBlock[2]Chunked` across all `total_elems`
     in chunks bounded by `MAT2_MAP_BLOCK_MAX_CALL = 2^28` (`uint32_t`-safe
     call length), or `mat2EwCallBlock[2]Scalar[Scalar]1D` (pre-filling a
     64B-aligned 256-float stack buffer once for scalar operands).
   - *Parallel (`*Parallel`):* Runs inline below
     `MAT2_MAP_BLOCK_THREAD_MIN_WORK` (`2^16`). Above threshold, partitions
     `total_elems` into `num_units = ceil(total_elems / MAT2_MAP_BLOCK_PAR_ALIGN)`
     units of **`MAT2_MAP_BLOCK_PAR_ALIGN = 64` floats (256 B)** — aligning
     every worker boundary to `2× 128B` Apple Silicon / `4× 64B` x86-64 cache
     lines to prevent false sharing — and dispatches via
     `mat2ParallelRowsChunked(num_units, 16u, ...)` (`min_chunk = 16` units =
     `1024` floats = 4 KB; guards `num_units <= UINT32_MAX`). Partitioning in
     1-D elements unlocks full multi-core scaling even on **wide single-row
     `[1, N]` vectors** (or `[1, 1, N]` `Mat3` tensors) where row splitting
     would collapse to a single row.
2. **Tier 2 — Row-Contiguous Direct Slice Path (`dst_cs == 1` & all input
   `cs == 1`, inside `mat2EwMapBlock[2]Rows`):**
   - When an assigned row range `[m0, m1)` is intra-slice packed (`dst_rs == N`
     and input `rs == N`), merges all `(m1 - m0) * N` elements into a single
     `mat2EwCallBlock[2]Chunked` call (even when `Mat3` slices have batch
     padding or batch broadcast).
   - Otherwise calls `mat2EwCallBlock[2]Chunked` directly per row with **zero
     copying** (including `[1, N]` row-broadcast inputs where `rs == 0` reads
     row 0 directly). Packed slices paired with `[1, 1]` scalars similarly take
     a fast 1-D scalar-staged sweep.
3. **Tier 3 — Stack-Staged Fallback (col-broadcast `cs == 0` or strided
   `cs > 1` on `dst` or any input):**
   - Tiles each row in `MAT2_MAP_BLOCK_STAGE_LEN = 256`-float chunks using
     **strictly separate 64B-aligned stack staging buffers** — `tmp_dst[256]` +
     `tmp_src[256]` (unary, 2 KB) or `tmp_dst[256]` + `tmp_a[256]` +
     `tmp_b[256]` (binary, 3 KB) — with **zero heap allocation**.
   - Contiguous (`cs == 1`) operands pass direct row pointers without copying;
     scalar (`cs == 0, rs == 0`) buffers fill once outside the row loop;
     col-broadcast (`cs == 0, rs != 0`) buffers fill once per row; strided
     (`cs > 1`) operands gather into their own `tmp_*` buffer and scatter from
     `tmp_dst` when `dst_cs != 1`.
   - **Contract preservation:** Because every staging buffer is distinct,
     disjoint user views are **strictly guaranteed disjoint pointers** inside
     `fn` regardless of strides or broadcasting, while exact non-broadcast
     in-place calls (`dst == src`, or `dst == a` / `dst == b`) pass matching
     direct pointers (Tiers 1–2) or stage into disjoint stack tiles before
     scattering back (Tier 3), safely preserving `fn`'s exact same-view
     in-place contract.

### Packed 1-D Flattening, Wide-Short Chunking & Overflow-Free `Mat3` Stepping

1. **Packed 1-D flattening (2-D & non-broadcast `Mat3`):**
   - Every contiguous 1-D SIMD kernel (`ew_neon.c` and `ew_avx2.c` across all
     pure-write and in-place ops: `add`, `addInPlace`, `subtract`,
     `subtractInPlace`, `mulElem`, `mulElemInPlace`, `axpy`, `scale`,
     `scaleInPlace`, `fill`, `copy_nt`, plus `mat2EwClearContiguous`,
     `mat2EwCopyContiguous`, and packed-aware scalar kernels in `ew_scalar.c`)
     detects packed row layouts (`row_stride == N`) and flattens `[m0, m1) x N`
     into a single contiguous 1-D loop of `(m1 - m0) * N` elements—eliminating
     per-row loop overhead, vector tails, and alignment peels.
   - In `Mat3` (`addMat3`, `addMat3InPlace`, `subtractMat3`,
     `subtractMat3InPlace`, `mulElemMat3`, `mulElemMat3InPlace`, `axpyMat3`,
     `clearMat3`, `scaleMat3`, `fillMat3`, and `COPY_MAT3_PACKED`),
     `mat3IsPacked` checks that all operands are non-broadcast (`batch == B`,
     `rows == M`, `cols == N`), unit-col-stride, row-packed
     (`M == 1 || row_stride == N`), and batch-packed
     (`B == 1 || batch_stride == (uint64_t)M * N`). When packed (or paired with
     `[1, 1, 1]` scalars via `mat3{Bin,Ip}FlatMode`),
     flat-row callbacks invoke the 2-D contiguous kernel **once** over `[r0,
     r1)` with `row_stride = N`, which in turn flattens across batch boundaries
     into one 1-D sweep—crucially eliminating per-slice alignment peels and
     per-slice `_mm_sfence()` stalls on large-batch, small-slice tensors (e.g.,
     `[4096, 32, 64]`).
2. **Unified adaptive `min_chunk = cols >= 128 ? 1 : 16`:** Applied uniformly
   across all 2-D and 3-D row-parallel drivers—`add`, `addInPlace`,
   `subtract`, `subtractInPlace`, `mulElem`, `mulElemInPlace`, `axpy`, `clear`,
   `scale`, `fill`, `copy` (row-major and strided paths, plus `Mat2` col-major
   using `M >= 128 ? 1 : 16`), `Mat2` `axis == 1` / `Mat3` `axis == 2`
   reductions, `initMat{2,3}Parallel`, `mapMat{2,3}Parallel`, and Tier 2/3
   `mapBlock[2]Mat{2,3}Parallel` (only cache-blocked `32×32` transpose and
   `Mat3` col-major keep `min_chunk = 32`, Tier 1 1-D `mapBlock[2]` uses `16`
   64-float units, while batch/pair/slot dispatches use `1`).
   On wide-short views (e.g., `8 x 131072`), a fixed `min_chunk = 16` would
   round the chunk size above `M = 8` and force single-threaded execution.
   Dropping `min_chunk` to `1` once `cols >= 128` (`>= 512` bytes/row, multiple
   cache lines wide) unlocks row-level parallelism without false sharing, while
   keeping `min_chunk = 16` on narrow-tall matrices (`cols < 128`) coalesces
   tiny rows and avoids atomic contention.
3. **`uint32_t` overflow-free flattened `Mat3` dispatch:** `Mat3` elementwise,
   copy, fill, init, and epilogue drivers flatten `[B, M]` into
   `uint64_t total_rows = (uint64_t)B * M` for a single
   `mat2ParallelRowsChunked` dispatch—minimizing barriers when `B` is large and
   `M` is small (supporting `batch == 1` input broadcast natively via
   `X->batch == 1 ? 0 : b * X->batch_stride`). Two guards ensure 32-bit safety:
   - If `total_rows > UINT32_MAX`, drivers fall back to iterating `b in [0, B)`
     and invoking the 2-D routine (or per-slice `initMat3SliceRows` in
     `initMat3Parallel` so `fn(b, i, j, ctx)` still receives the true batch
     index `b`).
   - Inside flat-row callbacks (`fillMat3FlatRows`, `initMat3FlatRows`,
     `copyMat3FlatRows`, `mapMat3FlatRows`, `mapBlock[2]Mat3FlatRows`), row
     ranges `[r0, r1)` advance across slice boundaries using:
     ```c
     uint32_t b = r / M, i0 = r % M;
     uint32_t rem = r1 - r;
     uint32_t step = rem < (M - i0) ? rem : (M - i0);
     uint32_t i1 = i0 + step;
     ```
     Bounding `step` by `M - i0` guarantees `i0 + step <= M` and `r + step <=
     r1` can never overflow `uint32_t`, even near `UINT32_MAX`.

### Deterministic Precision-Safe Reductions (`reduce.h`, `mat{2,3}/reduce.c`)

`mat/include/reduce.h` exposes full-view (`sumMat*`, `meanMat*`, `maxMat*`) and
strict-`keepdim` axis reductions (`reduceSumMat*`, `reduceMeanMat*`,
`reduceMaxMat*`, `argmaxMat*`) across `Mat2` (`axis in {0, 1}`) and `Mat3`
(`axis in {0, 1, 2}`), all with **zero heap allocation**, arbitrary positive
stride support, and bitwise cross-run determinism.

1. **Precision-safe & IEEE-754-exact 1-D SIMD kernels (`ew_{neon,avx2,scalar}.c`):**
   - **`mat2EwSum1D` (256-float blocked SIMD -> `double` with overflow guard):**
     Accumulates contiguous inputs in **256-float blocks** across 4 independent
     `float` SIMD vectors (`a0..a3`, 16 floats/iter NEON / 32 floats/iter AVX2),
     then widens and folds each block into `double` (`neon_sum4_to_f64` via
     `vcvt_f64_f32`; AVX2 `avx2_ps_to_pd_sum` via `_mm256_cvtps_pd` +
     `avx2_hsum_pd`). Limiting each `float` lane to `<= 16` (NEON, 16 lanes
     across 4 vectors) / `<= 8` (AVX2, 32 lanes across 4 vectors) FP32
     additions per 256-float block bounds single-precision drift while
     sustaining full memory bandwidth. After each block, an explicit zero-`<math.h>` non-finite
     check—`if (block_sum - block_sum != 0.0)`—detects intermediate `float32`
     overflow (e.g., summing large finite values near `1e38f`) or genuine
     `±Inf`/`NaN` without linking `-lm`, cleanly re-summing that 256-float
     block element-by-element in `double`. Vector tails (`4`-wide NEON /
     `8`-wide AVX2) widen directly into `double`; `ewSum1DScalar` and
     `mat2EwSum1DStrided` accumulate in 4-way unrolled `double`.
   - **`mat2EwMax1D` & `mat2EwArgmax1D` (first-element init, explicit NaN
     propagation, deterministic ties):**
     - **First-element initialization:** Seeds `best` from `x[0]` (or initial
       vector loads from `x[0..]`, never `-FLT_MAX`), so buffers containing
       solely `-INFINITY` return `-INFINITY` and index `0`.
     - **Explicit NaN propagation:** NEON uses IEEE-754 NaN-propagating
       `vmaxq_f32` / `vmaxvq_f32` (`fmax`/`fmaxv`). Because x86 `vmaxps`
       returns its second operand when the first is NaN, `avx2_ew_max_1d`
       maintains a sticky unordered mask `nan_acc` via
       `_mm256_cmp_ps(..., _CMP_UNORD_Q)`; whenever `_mm256_movemask_ps(nan_acc)
       != 0`, it returns the first NaN element directly before horizontal max
       (`avx2_hmax_ps`).
     - **`mat2EwArgmax1D` tie & first-NaN contract:** Returns `0` immediately
       if `x[0] != x[0]` and scans linearly when `count < 32`. For `count >=
       32`, NEON and AVX2 scan in **256-float blocks** via `mat2EwMax1D` /
       `avx2_ew_max_1d`: if `bmax != bmax`, a linear pass returns the **index
       of the first NaN**; if `bmax > best` (strict `>` preserves the **smallest
       index on ties**), SIMD equality lookup (`neon_find_eq_first` via
       `vceqq_f32` + `vmaxvq_u32`; `avx2_find_eq_first` via `_CMP_EQ_OQ` +
       `_mm256_movemask_ps`) locates the earliest matching index in that block.

2. **Row-streaming `axis == 0` column reductions & inner-dimension
   normalization:**
   - **Zero-allocation stack-tiled row streaming (`mat2EwReduceCols*Range` in
     `ew_kernel.h`):** When `src_row_stride == 1` (col-major / transposed
     view), each column is contiguous and dispatches directly to
     `mat2Ew{Sum,Max,Argmax}1D`. Otherwise, to avoid stride-thrashing across
     rows, `axis == 0` tiles columns in strips of `MAT2_REDUCE_COL_TILE = 1024`
     (8 KB `double acc[1024]`, 4 KB `float best[1024]`, 4 KB `uint32_t
     idx[1024]` on the stack) and streams **sequentially row-by-row** (`m0..m1`)
     through `src`.
   - **Branchless SIMD column kernels:** For contiguous rows
     (`src_col_stride == 1`), `mat2EwColSumContiguous` widens 8 floats/iter to
     `double`; `mat2EwColMaxContiguous` updates 16 floats/iter (NEON
     `vmaxq_f32`; AVX2 `avx2_max_nan_ps` blending NaN lanes via `_CMP_UNORD_Q`
     + `_mm256_blendv_ps`); and `mat2EwColArgmaxContiguous` updates
     `(best[j], idx[j])` 8 floats/iter via **branchless SIMD masks** evaluating
     `best_is_ordered && !(v <= best)` (true iff `v > best || isnan(v)` while
     locking in any prior NaN and keeping the smaller index on ties):
     - NEON: `take = vbicq_u32(vceqq_f32(b, b), vcleq_f32(v, b))` with
       `vbslq_f32` / `vbslq_u32`.
     - AVX2: `take = _mm256_andnot_ps(_mm256_cmp_ps(vv, vb, _CMP_LE_OQ),
       _mm256_cmp_ps(vb, vb, _CMP_EQ_OQ))` with `_mm256_blendv_ps` /
       `_mm256_blendv_epi8`.
   - **Auto inner-dimension normalization with degenerate `> 1` guards:**
     Full reductions normalize non-unit `col_stride` views by moving a
     unit-stride axis into `cols` via zero-copy transforms—`transposeMat2(m)`
     when `row_stride == 1 && rows > 1` in `Mat2`, and `transposeMat3(m)`
     (`row_stride == 1 && rows > 1`) or `permuteMat3(m, 1, 2, 0)`
     (`batch_stride == 1 && batch > 1`) in `Mat3`—unlocking 1-D packed SIMD
     sweeps on transposed/permuted tensors. The strict **`> 1` degenerate-axis
     guard** prevents a size-1 axis carrying an unused stride of `1` from
     triggering spurious swaps or infinite recursion.
   - **`Mat3` axis routing (`mat/src/mat3/reduce.c`):** `axis == 0` flattens
     row-packed `(B, M, N)` slices into a 2-D `(B, M*N)` view (when `M*N <=
     UINT32_MAX`) to reuse `Mat2` `axis == 0` (including tall-slot parallelism),
     or parallelizes over `M` when `M >= mat2ActiveThreads()`; `axis == 1`
     parallelizes over `B` when `B >= mat2ActiveThreads()`, else delegates each
     slice to `Mat2` `axis == 0`; `axis == 2` flattens `[B, M]` into a single
     row-parallel dispatch (`min_chunk = N >= 128 ? 1 : 16`, with `UINT32_MAX`
     per-slice fallback).

3. **Fixed ordered-slot parallel determinism (TSan 0 race & bitwise
   reproducibility):**
   Dynamic work-stealing across threads would yield non-deterministic rounding
   if partial sums merged in completion order. Instead, parallel reductions
   partition work into a fixed number of ordered stack slots via
   `reduceChooseSlots` / `reduce3ChooseSlots` (gated by
   `total_work >= MAT2_ELEMENTWISE_THREAD_MIN_WORK`, `mat2ActiveThreads() > 1`,
   and `total_work / 8192` minimum granularity per slot):
   - **Full reductions (`sumMat*`, `meanMat*`, `maxMat*`):** Up to
     `MAT2_REDUCE_MAX_SLOTS = 256` slots (`partials[256]`) over packed elements
     or flattened rows.
   - **Narrow-tall `Mat2` `axis == 0` reductions:** When
     `N < MAT2_REDUCE_TALL_MAX_COLS` (`64`) and
     `src->row_stride != 1 || N < mat2ActiveThreads()`, partitions `rows` into
     up to `MAT2_REDUCE_TALL_MAX_SLOTS = 32` stack slots (`partials[32][64]`,
     plus `idx_p[32][64]` for `argmaxMat2`), preventing core starvation on
     tall-narrow matrices (e.g., `100000 × 8`).
   - **Overflow-free slot boundaries (`reduce2SlotBound` / `reduce3SlotBound`):**
     Computes `(slot * total) / num_slots` as `q * slot + (r * slot) / ns`
     (`q = total / ns`, `r = total % ns`, paired with `mat3SafeElems` overflow
     saturation), avoiding 64-bit multiplication overflow near `UINT64_MAX`.
   - **Disjoint slot writes + ordered main-thread merge:** Workers claim slot
     indices dynamically (`min_chunk = 1`) for P+E load balancing, writing
     exclusively to their own `partials[s]` entry (**zero data races under
     TSan**). After the barrier, the caller thread merges `s = 0 .. num_slots-1`
     in strict ascending order—guaranteeing **bitwise-identical results across
     runs** as well as exact tie-breaking and first-NaN precedence across slot
     boundaries.

---

## 7. Cross-Platform Runtime & Shared Thread Pool

### Platform Abstraction Layer (`mat/src/runtime/platform.h` & `internal.h`)

| Primitive | POSIX (macOS / Linux / BSD) | Windows Native (`_WIN32`) |
|---|---|---|
| Thread creation | `pthread_create` / `pthread_join` | `_beginthreadex` / `WaitForSingleObject` + `CloseHandle` |
| Mutex & Condvar | `pthread_mutex_t` (`PTHREAD_MUTEX_INITIALIZER`), `pthread_cond_t` | `SRWLOCK` (`SRWLOCK_INIT`), `CONDITION_VARIABLE` (`SleepConditionVariableSRW`) |
| Core detection | `sysconf(_SC_NPROCESSORS_ONLN)` | Windows 7+: `GetLogicalProcessorInformationEx(RelationProcessorCore)` counts **physical cores across all processor groups** (avoids SMT FMA-port contention & `GetSystemInfo`'s 64-CPU single-group cap); fallback `GetSystemInfo` |
| Worker QoS hint | macOS: `pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0)` (keeps workers on P-cores instead of background throttling) | Dynamic `GetProcAddress("SetThreadInformation")` from `kernel32.dll` (`ThreadPowerThrottling = 3`, `StateMask = 0`): opts out of Win11 EcoQoS throttling while remaining compatible with older Windows/SDKs |
| Aligned allocation (`internal.h`) | C11 `aligned_alloc` (rounds `size` to multiple of `alignment`; avoids needing `_POSIX_C_SOURCE` on macOS 10.15+, where defining `_POSIX_C_SOURCE` hides Darwin extensions `_SC_NPROCESSORS_ONLN` & `pthread_set_qos_class_self_np`); fallback `posix_memalign` | `_aligned_malloc` / `_aligned_free` |
| Atomics & Pause | GCC/Clang `__atomic_*` builtins + `yield` (ARM) / `__builtin_ia32_pause` (x86) | MSVC (non-Clang): **non-locking** loads (`__iso_volatile_load32` on ARM64/ARM, aligned volatile load on x86/x64) + explicit `__dmb(_ARM64_BARRIER_ISH)` (ARM64) or `_ReadWriteBarrier()` (x86 TSO), paired with `_InterlockedExchange` (`store_sc`) and `_InterlockedExchangeAdd_nf` (ARM `fetch_add_rlx`); `__yield()` / `_mm_pause()` |

**Why non-locking MSVC atomics matter:** Using locked RMW intrinsics (like
`_InterlockedOr(p, 0)`) to emulate atomic loads forces a cache-line write
invalidation (Modified state) on every spin iteration, saturating the
interconnect across cores. Non-locking volatile loads with inner-shareable DMB
fences (ARM64) or TSO compiler barriers (x86-64) keep spun cache lines cleanly
in the Shared state.

### Shared Thread Pool (`mat/src/runtime/parallel.c`)

`mat2ParallelRows` and `mat2ParallelRowsChunked` execute row-range callbacks
across a process-wide lazy-initialized thread pool:

1. **False-sharing elimination (`MAT2_CACHELINE`):** `MAT2_CACHELINE` is `128`
   bytes on ARM64 (matching Apple Silicon and server ARM64 coherence lines) and
   `64` bytes on x86/32-bit. `Mat2Pool` is allocated at `MAT2_CACHELINE`
   alignment, and every hot atomic (`next_chunk`, `generation`, `done_workers`,
   `sleeping_workers`, `caller_waiting`, `stop`) plus `mutex` is placed on its
   own cache line.
2. **Caller participation:** For `N` configured threads, only `N - 1`
   background workers are created; the calling thread executes chunks directly
   via `pool_execute_chunks`, saving one thread wake-up and avoiding core
   oversubscription.
3. **Dynamic atomic chunking:** `pool_run_chunked` targets
   `target_chunks = total_threads * 4`, rounding `ceil(M / target_chunks)` up
   to a multiple of `min_chunk`. If `chunk_size >= M` or `num_chunks <= 1`, it
   runs `fn(context, 0, M)` inline without touching workers. Otherwise, all
   threads pull indices with `mat2_fetch_add_rlx(&pool->next_chunk, 1)`. On
   heterogeneous P+E CPUs, faster P-cores naturally claim more chunks while
   slower E-cores claim fewer, eliminating static-partition tail stragglers.
4. **Hybrid spin + condvar handshake (`seq_cst` Dekker protocol):**

```text
  Caller Thread                                  Worker Thread (i = 0..N-2)
  ─────────────                                  ──────────────────────────
  write fn, ctx, M, chunk_size, num_chunks       (idle spin up to MAT2_POOL_SPIN_ITERS=4096)
  store_rel(next_chunk = 0)                        cpu_pause(); load_rlx(generation) != seen_gen?
  store_rel(done_workers = 0)                      if still idle:
  store_rel(caller_waiting = 0)                      lock(mutex)
                                                     fetch_add_sc(sleeping_workers, +1)  ◄──┐
  store_sc(generation = next_gen)  ◄───────────┐     while (load_sc(generation)==seen_gen   │
  if (load_sc(sleeping_workers) > 0):  ◄───────┼───►        && !load_sc(stop))              │
    lock(mutex); cond_broadcast(work_ready);   │       cond_wait(work_ready, mutex)         │
    unlock(mutex)                              │     fetch_add_sc(sleeping_workers, -1)     │
                                               │     unlock(mutex)                          │
         seq_cst Store-Load handshake ─────────┴────────────────────────────────────────────┘
         (prevents lost wakeup on ARM64)

  pool_execute_chunks(pool)                      pool_execute_chunks(pool)
  (spin up to 4096 on done_workers)              done = fetch_add_sc(done_workers, +1) + 1 ◄─┐
  if (done_workers < worker_count):              if (done == worker_count                    │
    lock(mutex)                                      && load_sc(caller_waiting)):            │
    store_sc(caller_waiting = 1)  ◄────────────┐   lock(mutex)                               │
    while (load_sc(done_workers) < count)  ◄───┼─► cond_signal(job_done)                     │
      cond_wait(job_done, mutex)               │   unlock(mutex)                             │
    store_rel(caller_waiting = 0)              │                                             │
    unlock(mutex)                              └──── symmetric seq_cst completion barrier ───┘
```

   - **Back-to-back speed:** Within the 4096-iteration spin window, consecutive
     dispatches (`pc` blocks, `packB` -> `macro_rows`, back-to-back layers)
     stay 100% in user space with sub-microsecond latency and zero mutex locks.
   - **Zero idle CPU:** Once idle past `MAT2_POOL_SPIN_ITERS`, workers sleep on
     `work_ready` at 0% CPU.
   - **ARM64 memory-ordering soundness:** Weakly ordered ARM64 allows
     Store-Load reordering. Both the dispatch pair (`Store(generation) ->
     Load(sleeping_workers)` vs. `FetchAdd(sleeping_workers) ->
     Load(generation)`) and the completion pair (`FetchAdd(done_workers) ->
     Load(caller_waiting)` vs. `Store(caller_waiting) -> Load(done_workers)`)
     use `seq_cst` operations, making it impossible for both sides to observe
     stale values simultaneously.

5. **Non-blocking reentrancy (`g_pool_busy`):** `mat2ParallelRowsChunked`
   claims the pool via `mat2_exchange_sc(&g_pool_busy, 1) != 0`. If the pool is
   already active (nested call from a user callback or concurrent application
   threads), secondary callers execute inline (`fn(context, 0, M)`) without
   deadlocking, blocking, or oversubscribing CPU cores.
6. **Lock-free thread-count fast path (`g_active_threads`):** Once
   `pool_get_or_init` completes, it publishes `g_pool ? (g_pool->worker_count +
   1) : 1` via `mat2_store_rel(&g_active_threads, ...)` before setting
   `g_pool_initialized = 1`. In steady state, `mat2GetNumThreads()` and
   `mat2ActiveThreads()` perform a lock-free `mat2_load_acq(&g_active_threads)`
   and return immediately without touching `g_global_lock`—eliminating global
   mutex contention on hot dispatch probes (`mat2EwShouldUseNt`, `gemmMat3`,
   `copyMat3`). Both `mat2SetNumThreads` and `pool_atexit_cleanup` reset
   `g_active_threads = 0` alongside `g_pool_initialized = 0` under
   `g_global_lock`.
7. **Configuration & `atexit` teardown:** `resolve_target_threads` resolves the
   thread count in order: `mat2SetNumThreads(n)` -> `MAT2_NUM_THREADS` env var
   -> `mat2_detect_cores()`, clamped to `[1, MAT2_MAX_THREADS]`. Parsing of
   `MAT2_NUM_THREADS` uses strict unsigned base-10 validation: leading/trailing
   ASCII spaces and tabs are trimmed, the first non-whitespace byte must be an
   ASCII digit (`'0'..'9'`, rejecting negative numbers, signs, and non-numeric
   strings), `strtoul(..., 10)` must consume all non-whitespace characters
   before `'\0'` (rejecting trailing garbage), `ERANGE` overflow or values
   `> MAT2_MAX_THREADS` clamp to `MAT2_MAX_THREADS`, and `0` or rejected
   strings fall through to `mat2_detect_cores()`. `pool_get_or_init` registers
   `pool_atexit_cleanup` via `atexit` once; on clean process exit (skipping if
   `g_pool_busy != 0`), it sets `stop = 1`, broadcasts `work_ready`, joins all
   workers, and frees `Mat2Pool`. Calling `mat2SetNumThreads` destroys the
   existing pool and resets `g_active_threads = 0` and `g_pool_initialized = 0`
   for lazy recreation.

---

## 8. Tuning Constants, Limitations & Cross-Links

### Tuning Constants

Macros marked **Overridable** are wrapped in `#ifndef` and can be customized at
build time via `-D<NAME>=<VAL>`.

| Constant | Default | Location | Overridable | Purpose |
|---|---|---|---|---|
| `MATMUL_KC` | `384` | `kernels/gemm_kernel.h` | Yes | K-blocking depth for `Mat2` & `Mat3` Mode 1 (`packA <= 12 KB` on stack) |
| `MATMUL_PACKB_MAX_BYTES` | `4 MB` | `kernels/gemm_kernel.h` | Yes | Adaptive `packB` memory ceiling (`nc_block` up to 2724 NEON / 2720 AVX2 / 2728 scalar) |
| `MATMUL_STACK_PACKB_FLOATS` | `4096` | `kernels/gemm_kernel.h` | No | 16 KB stack fast path & OOM fallback buffer size for `packB` |
| `MAT2_GEMM_MAX_MR` | `8` | `kernels/gemm_kernel.h` | No | Upper bound on `MR` across ISAs (sizes stack-local `packA`) |
| `MAT2_GEMM_MAX_NR` | `16` | `kernels/gemm_kernel.h` | No | Upper bound on `NR` across ISAs (sizes stack-local `pb` in Skinny N-parallel) |
| `MATMUL_THREAD_MIN_WORK` | `2^19` (524,288) | `kernels/gemm_kernel.h` | Yes | Multiply-adds per panel/batch before dispatching GEMM to the thread pool |
| `MATMUL_PACKB_THREAD_MIN_WORK` | `2^16` (65,536) | `kernels/gemm_kernel.h` | Yes | `kc * nc` elements before parallelizing `packB` across `n_panels` |
| `MATMUL_EPILOGUE_THREAD_MIN_WORK` | `2^19` (524,288) | `kernels/gemm_kernel.h` | Yes | Elements before threading standalone `clear`/`scale` GEMM epilogues |
| `MATMUL_TINY_MAX_WORK` | `4096` | `kernels/gemm_kernel.h` | Yes | Max `M * N * K` MACs routed to pack-free Tiny GEMM (`mat2GemmIsTiny`) |
| `MATMUL_GEMV_THREAD_MIN_WORK` | `2^19` (524,288) | `kernels/gemm_kernel.h` | Yes | `K * N` weights (2 MB) before threading Row/Col-GEMV & `Mat3` Mode 2 GEMV batches |
| `MATMUL_SKINNY_THREAD_MIN_WORK` | `2^19` (524,288) | `kernels/gemm_kernel.h` | Yes | Min `M * N * K` MACs before routing skinny `Mat2` GEMMs (`2 <= M <= 2*MR`, `n_panels >= 4`) to `gemm_mat2_skinny_npar` |
| `MATMUL_SKINNY_KC` | `256` | `kernels/gemm_kernel.h` | Yes | K-blocking depth in Skinny GEMM N-parallel (`pa` + `pb` <= 32 KB L1D-resident stack) |
| `MATMUL_GEMV_ROWMAJOR_STRIP` | `1024` | `kernels/gemm_kernel.h` | Yes | L1D-resident stack strip length (`4 KB` `acc[1024]`) for row-major Row-GEMV (G1) |
| `MATMUL_GEMV_AX_BLOCK` | `4096` | `kernels/gemm_kernel.h` | Yes | Stack K-block length (`16 KB` `ax_stack[4096]`) for scaled/strided col-major Row-GEMV (G2) |
| `MAT3_BATCH_KC` | `256` | `mat3/mul.c` | No | Per-worker K-block in `Mat3` Mode 2 batch-parallel GEMM (`packA <= 8 KB`) |
| `MAT3_BATCH_NC` | `384` | `mat3/mul.c` | No | Per-worker N-block cap in `Mat3` Mode 2 (`packB <= 384 KB` per worker) |
| `MAT3_INTRA_SLICE_MIN_WORK` | `2^27` (~`512^3`) | `mat3/mul.c` | Yes | Per-slice MACs above which `Mat3` switches from Mode 2 to Mode 3 intra-slice parallel |
| `MAT2_ELEMENTWISE_THREAD_MIN_WORK` | `2^19` (524,288) | `kernels/ew_kernel.h` | Yes | Elements before threading `add`/`subtract`/`mulElem`/`axpy`, `fillMat*`, disjoint `copyMat*`, parallel in-place square transpose, and reductions |
| `MAT2_INIT_THREAD_MIN_WORK` | `2^16` (65,536) | `kernels/ew_kernel.h` | Yes | Elements before threading `initMat{2,3}Parallel` |
| `MAT2_MAP_THREAD_MIN_WORK` | `2^16` (65,536) | `kernels/ew_kernel.h` | Yes | Elements before threading `mapMat{2,3}Parallel` |
| `MAT2_MAP_BLOCK_THREAD_MIN_WORK` | `2^16` (65,536) | `kernels/ew_kernel.h` | Yes | Elements before threading `mapBlock[2]Mat{2,3}Parallel` |
| `MAT2_MAP_BLOCK_STAGE_LEN` | `256` | `kernels/ew_kernel.h` | No | 64B-aligned stack staging tile length (in floats) for strided / col-broadcast `mapBlock[2]` |
| `MAT2_MAP_BLOCK_MAX_CALL` | `2^28` (268,435,456) | `kernels/ew_kernel.h` | No | Maximum `n` passed in a single `MatBlockFn` / `MatBlock2Fn` invocation |
| `MAT2_MAP_BLOCK_PAR_ALIGN` | `64` | `kernels/ew_kernel.h` | No | Cache-line-safe alignment unit (`64` floats = `256 B`) for parallel 1-D packed `mapBlock[2]` partitioning |
| `MAT2_REDUCE_COL_TILE` | `1024` | `kernels/ew_kernel.h` | No | Stack column-strip width (`8 KB` `double` / `4 KB` `float` + `uint32_t`) for zero-alloc row-streaming `axis == 0` reductions |
| `MAT2_REDUCE_MAX_SLOTS` | `256` | `kernels/ew_kernel.h` | No | Max fixed ordered slots (`partials[256]`) for deterministic multi-threaded full reductions |
| `MAT2_REDUCE_TALL_MAX_COLS` | `64` | `mat2/reduce.c` | No | Column-width ceiling below which tall `Mat2` `axis == 0` reductions switch to row-slotted parallelism |
| `MAT2_REDUCE_TALL_MAX_SLOTS` | `32` | `mat2/reduce.c` | No | Max fixed ordered row slots (`partials[32][64]`) for tall-narrow `Mat2` `axis == 0` reductions |
| `MAT2_TRANSPOSE_TILE` | `32` | `kernels/ew_kernel.h` | No | Tile size (in floats) for blocked 2-D and in-place square transpose (`128B` Apple Silicon / `2×64B` x86-64 & Neoverse lines) |
| `MAT2_TRANSPOSE_NT_MIN_WORK` | `2^22` (4,194,304) | `kernels/ew_kernel.h` | Yes | Elements (`16 MB/buf`) above which disjoint 2-D transpose enables cache-line-aligned NT stores |
| `MAT2_EW_NT_MIN_WORK` | `2^23` (8,388,608) | `kernels/ew_kernel.h` | Yes | Elements (`32 MB/buf`) above which pure-write 1-D ops (`add`, `subtract`, `mulElem`, `scale`, `fill`, `clear`) enable NT stores |
| `MAT2_EW_SLICE_NT_MIN_ELEMS` | `4096` | `kernels/ew_kernel.h` | Yes | Per-slice element floor for non-packed 3-D pure-write kernels to enable NT stores (avoids per-slice peel/`_mm_sfence()`) |
| `MAT2_EW_COPY_NT_MIN_WORK` | `UINT64_MAX` (Apple) / `2^23` | `kernels/ew_kernel.h` | Yes | Elements above which contiguous `copyMat*` uses NT stores (disabled on `__APPLE__` to preserve `libsystem` `memcpy`) |
| `MAT2_MAX_THREADS` | `16` | `runtime/parallel.c` | Yes | Hard upper cap on shared thread pool size |
| `MAT2_POOL_SPIN_ITERS` | `4096` | `runtime/parallel.c` | Yes | User-space spin iterations before condvar sleep |
| `MAT2_CACHELINE` | `128` (ARM64) / `64` | `runtime/parallel.c` | Yes | Cache-line alignment spacing for `Mat2Pool` atomics |
| `MAT2_FORCE_RUNTIME_AVX2` | *(unset)* | `internal.h` | Build flag | Keeps runtime AVX2 symbol names when compiling only `*_avx2.c` TUs with `/arch:AVX2` on MSVC |
| `MAT2_NUM_THREADS` | *(unset)* | `runtime/parallel.c` | Env var | Runtime thread count override when `mat2SetNumThreads` is `0` (auto) |

### Known Limitations & Contracts

- **Floating-point last-bit variance:** In GEMM/GEMV, FMA (`vfmaq` /
  `_mm256_fmadd_ps`), K-blocking, and multithreading change accumulation order
  relative to a naive triple loop, causing small ULP differences in the lowest
  bits. Reductions (`reduce.h`) mitigate both drift and thread nondeterminism
  by accumulating into `double` across fixed ordered slots, ensuring bitwise
  cross-run reproducibility for a given thread configuration.
- **Data type & index width:** Single-precision `float` only; dimensions and
  strides are `uint32_t` (internal address offsets widen to `size_t`/`uint64_t`,
  and `Mat3` guards `batch * rows > UINT32_MAX`).
- **Aliasing discipline:** Output views must never self-overlap. `mul`/`add`/
  `subtract`/`mulElem`/`axpy` and `reduce*`/`argmax*` require outputs disjoint
  from inputs; broadcast inputs must never alias outputs; `gemmMat*` allows
  exact `D == C` only when non-broadcast (`D->rows == C->rows` and, for `Mat3`,
  `D->batch == C->batch`); `mapMat*` and `mapBlock[2]Mat*` allow exact
  `dst == input` only when non-broadcast (disjoint views receive guaranteed
  disjoint pointers in `mapBlock[2]`); only `copyMat*` supports arbitrary
  `dst`/`src` overlap.
- **Pool reconfiguration & concurrency:** `mat2SetNumThreads` must not be
  called concurrently with in-flight matrix operations. When multiple external
  application threads call `mat.c` concurrently, one thread uses the shared
  pool while concurrent callers execute inline to avoid oversubscription.
- **ISA coverage:** Hand-written microkernels target ARM64 NEON and x86-64
  AVX2+FMA; AVX-512, ARM SVE, and Apple AMX/SME are not currently implemented
  (those targets use AVX2 or NEON respectively, and other architectures use the
  portable `4x8` scalar backend).

### Related Documentation

- [Usage.md](Usage.md) — Building (`make`, MSVC, `clang-cl`, MinGW), view
  examples, and quick-start usage patterns.
- [API.md](API.md) — Complete public header reference, function signatures,
  preconditions, and aliasing contracts.
- [Benchmarks.md](Benchmarks.md) — Throughput tables (GFLOP/s & GB/s), scaling
  behavior across regimes, and numerical accuracy verification methodology.
