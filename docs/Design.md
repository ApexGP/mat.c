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
6. [Elementwise, Constant Fill, Initialization & Function Mapping](#6-elementwise-constant-fill-initialization--function-mapping)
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
│   ├── mul.h                         # mulMat2/gemmMat2, mulMat3/gemmMat3
│   └── elementwise.h                 # add, addInPlace, axpy, map/mapParallel (Mat2 & Mat3)
└── src/                              # Private implementation (never included by mat/include/)
    ├── internal.h                    # ISA feature macros, runtime AVX2 probe, aligned alloc, safe math
    ├── runtime/
    │   ├── platform.h                # POSIX & Win32 threads, locks, condvars, QoS hints, atomics
    │   ├── parallel.h                # Shared pool interface (mat2ParallelRows*, mat2ActiveThreads)
    │   └── parallel.c                # Dynamic-chunking thread pool & lifecycle management
    ├── kernels/
    │   ├── gemm_kernel.h             # GEMM tuning macros, Mat2GemmArch, packB scratch API
    │   ├── gemm_neon.c               # ARM64 NEON 8x12 microkernel + 4x4 transpose packers
    │   ├── gemm_avx2.c               # x86-64 AVX2+FMA 6x16 microkernel (static or runtime)
    │   ├── gemm_scalar.c             # Portable 4x8 fallback, generic packers, packB scratch, arch select
    │   ├── ew_kernel.h               # Elementwise/copy thresholds, byte-span overlap, strided/copy/transpose
    │   ├── ew_neon.c                 # ARM64 NEON 16-float/iter contiguous 1D kernels
    │   ├── ew_avx2.c                 # x86-64 AVX2+FMA 32-float/iter contiguous 1D kernels
    │   └── ew_scalar.c               # Portable scalar + runtime AVX2 dispatch / GCC ELF target_clones
    ├── mat2/
    │   ├── mul_internal.h            # Internal mat2Clear / mat2Scale shared with mat3/ (and future matn/)
    │   ├── utils.c                   # print, transpose, sub, overlap-safe copy, fill, init
    │   ├── mul.c                     # BLIS 5-loop GEMM driver & standalone epilogue drivers
    │   └── elementwise.c             # 2-D add, addInPlace, axpy, map/mapParallel drivers
    └── mat3/
        ├── utils.c                   # print, slice, transpose, permute, sub, overlap-safe copy, fill, init
        ├── mul.c                     # Three-mode adaptive batched GEMM & 3-D epilogue drivers
        └── elementwise.c             # Flattened 3-D elementwise & map drivers with batch==1 broadcast

vendor/                               # Outside libmat.a (linked only by main, tests, benchmarks)
├── rng/                              # SplitMix64 PRNG (vendor/rng/rng.{h,c})
└── timer/                            # Monotonic wall-clock timer header (vendor/timer/timer.h)
```

### Dependency Flow & Rank Extensibility

```text
                      ┌─────────────────────────────────────────┐
                      │       mat/include/  (Public API)        │
                      │   utils.h   mul.h   elementwise.h       │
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
views are read-only and may broadcast along `batch == 1` in `Mat3` operations.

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
| `subMat2(m, r0, c0, r, c)` | `data += r0*rs + c0*cs`, shrinks dims, keeps strides | Does not advance `data` when `r == 0 \|\| c == 0` (avoids UB on `NULL`/end pointers); returns empty `{0, 0, rs, cs, NULL}` on OOB after `assert` |
| `sliceMat3(m, b)` | Returns `Mat2` at `data + b*bs` with `rows, cols, rs, cs` | Bridges `Mat3` directly into every `Mat2` op |
| `transposeMat3(m)` | Swaps `rows <-> cols`, `row_stride <-> col_stride` | Equivalent to `permuteMat3(m, 0, 2, 1)` |
| `permuteMat3(m, d0, d1, d2)` | Permutes both `{batch, rows, cols}` and `{bs, rs, cs}` | Can produce slices where both `rs > 1` and `cs > 1` |
| `subMat3(m, b0, r0, c0, b, r, c)` | `data += b0*bs + r0*rs + c0*cs`, shrinks dims | Same empty-view and OOB safety guards as `subMat2` |

Internally, every kernel classifies a view into one of three stride regimes:

- **Row-major (`col_stride == 1`)**: takes contiguous SIMD row kernels
  (`ew_neon`/`ew_avx2`), fast `packB` row copies, 4×4 NEON transposed `packA`,
  and bulk `memcpy` in `copyMat*`.
- **Column-major / transposed (`row_stride == 1`)**: takes fast `packA` column
  copies, 4×4 NEON transposed `packB`, column-parallel `memcpy`, and 32×32
  blocked transposes.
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
mulMat2 / gemmMat2 (M x K * K x N -> M x N)
 │
 ├── M == 0 || N == 0 ──────────────────────► return
 ├── alpha == 0.0f || K == 0 ───────────────► beta == 0 || !D ? mat2Clear(C)
 │                                                            : mat2Scale(C, D, beta)
 └── Compute path:
       arch = mat2GemmSelectArch()            // MR, NR, pack_a, pack_b, ukernel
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
| ARM64 NEON (`gemm_neon.c`) | `8 x 12` | 24 acc + 2 A + 3 B = **29 / 32** `v` regs | 4× + prefetch | NEON 4×4 transpose (`packA`/`packB`) | Compile-time (`__aarch64__ \|\| _M_ARM64`) |
| x86-64 AVX2+FMA (`gemm_avx2.c`) | `6 x 16` | 12 acc + 2 B + 1 A bcast = **15 / 16** `ymm` regs | 4× | Generic (`memcpy` fast path on `packB`) | Static (`-mavx2 -mfma` / `/arch:AVX2`) or runtime dispatch |
| Portable Scalar (`gemm_scalar.c`) | `4 x 8` | Stack `acc[4*8]` (32 floats) | 1× | Generic | Fallback when NEON/AVX2 unavailable |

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

- **Zero-spill YMM layout:** 6 rows × 2 `__m256` vectors = 12 accumulators
  (`c00..c51`), 2 B vectors (`b0, b1`), and 1 reused broadcast A register
  (`_mm256_broadcast_ss`) = 15/16 YMM registers, 4× K-unrolled (`pa += 24`,
  `pb += 64`) with `_mm256_fmadd_ps`. Uses the same `MAT2_NOINLINE` edge-tile
  pattern (`MAT2_ALIGN(32) float tmp[6 * 16]`) and omits `restrict` on `c`/`d`.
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
      execute `_mm256_zeroupper()` before returning to prevent AVX-to-SSE state
      transition stalls in non-AVX2 callers.
    - **`MAT2_FORCE_RUNTIME_AVX2`:** Allows MSVC builds to compile *only*
      `gemm_avx2.c` and `ew_avx2.c` with `/arch:AVX2 /DMAT2_FORCE_RUNTIME_AVX2`
      (suppressing warning `C4752` for AVX2 intrinsics in non-`/arch:AVX2` TUs)
      while keeping the rest of the binary SSE2-compatible and preventing
      symbol collisions between `ew_avx2.c` (exporting `mat2Ew*Avx2`) and
      `ew_scalar.c` (exporting `mat2Ew*Contiguous`).

#### Portable Scalar `4x8` & `MAT2_SIMD`

When neither NEON nor static AVX2 is active, `gemm_scalar.c` compiles
`mat2GemmUkernelScalar4x8` (`MR = 4, NR = 8`) as both the non-x86/non-ARM64
backend and the runtime fallback on x86-64 CPUs lacking AVX2+FMA. For scalar
1-D elementwise fallbacks (`ew_scalar.c`), `MAT2_SIMD` expands to
`__attribute__((target_clones("arch=x86-64-v3", "default")))` strictly on GCC
ELF x86/x86-64 builds (omitted on Clang, MinGW PE/COFF, and macOS Mach-O where
GNU IFUNC `target_clones` is unsupported).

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
  `clearMat3`/`scaleMat3`). `mat2Scale`/`scaleMat3` detect identical views
  (`mat*SameView(C, D)`) to select in-place scaling—and return immediately in
  O(1) when `in_place && beta == 1.0f`—threading above
  `MATMUL_EPILOGUE_THREAD_MIN_WORK` (`2^19` elements).

---

## 4. `Mat3` Three-Mode Adaptive Batched GEMM

`gemmMat3` (`mat/src/mat3/mul.c`) computes `C[b] = alpha * A[b] * B[b] + beta *
D[b]` with optional `batch == 1` broadcasting on `A`, `B`, and `D`. Rather than
forcing one parallelism strategy onto shapes as diverse as Multi-Head Attention
(`[64, 128, 64]`), batched linear projections (`[32, 64, 1024] x [1, 1024,
1024]`), and small batches of large matrices (`[3, 1024, 1024]`), it routes
automatically across three regimes:

```text
gemmMat3(C[B,M,N], A[Ba,M,K], B[Bb,K,N], alpha, D[Bd,M,N], beta)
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
                                             Per-worker packB (KC=256, NC=384) & zero barriers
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
   Attention and shapes below ~`512^3`). Dispatches `[0, B)` with
   `min_chunk = 1` across the thread pool, incurring **zero intra-slice
   barriers** (only one pool dispatch for the entire `gemmMat3` call). Each
   worker uses tighter per-thread blocking caps (`MAT3_BATCH_KC = 256`,
   `MAT3_BATCH_NC = 384`, `pack_a <= 8 KB`, `pack_b <= 384 KB` or 16 KB stack
   fast path) so `T` concurrent slices do not thrash shared L2/SLC caches.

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
| Packed row-major (`cs == 1`, `rs == N`, and `bs == M*N` for `Mat3`) | `mat2EwCopyContiguous` | `COPY_MAT3_PACKED` | Collapses entire `[m0, m1)` chunk into a **single `memcpy`** (`min_chunk = N >= 128 ? 1 : 16`) |
| Padded row-major (`cs == 1`) | `mat2EwCopyContiguous` | `COPY_MAT3_CONTIGUOUS` | Row-parallel per-row `memcpy` (`min_chunk = N >= 128 ? 1 : 16`) |
| Column-major (`rs == 1`, both views) | `copyMat2ColMajorCols` (column-parallel over `[0, N)`) | `COPY_MAT3_COL_MAJOR` (`mat2EwCopyColMajor`) | Packed cols/slices collapse to single `memcpy`; padded cols do per-column `memcpy` (`Mat2`: `M >= 128 ? 1 : 16`; `Mat3`: `32`) |
| Cross-layout transpose (`dst.cs==1 && src.rs==1` or vice versa) | `mat2EwCopyTransposed` | `COPY_MAT3_TRANSPOSED` | 32×32 cache-blocked transpose (`min_chunk = 32`) using stack `float tile[32][33]` |
| Arbitrary strided | `mat2EwCopyStrided` | `COPY_MAT3_STRIDED` | Scalar element copy (`min_chunk = N >= 128 ? 1 : 16`) |

**Why `tile[32][33]`?** In `mat2EwCopyTransposed` and
`copyMat2InPlaceSquareTranspose`, a 32-float row stride is 128 bytes (a power
of two). Reading column `ii` across `tile[0..31][ii]` hits the exact same L1
cache sets and SRAM banks on every access, causing severe bank conflicts and
load/store-forwarding stalls. Padding the inner dimension to `33` shifts each
row by 4 bytes, spreading column accesses evenly across cache banks while
keeping both source reads and destination writes strictly unit-stride.

#### Overlapping Safe Paths (`disjoint == 0`)

| Priority | Overlap Pattern | Strategy | Heap Alloc |
|---|---|---|---|
| 0 | Exact self-copy (`data` and active strides match) | Immediate O(1) return | None |
| 1 | `Mat3` with `B == 1` | Delegate to `copyMat2` (inherits square transpose & col-major shift) | None (unless Path 5) |
| 2 | `Mat2` square in-place transpose (`M==N`, `dst.data==src.data`, swapped strides) | `copyMat2InPlaceSquareTranspose`: diagonal in-place swaps + 32×32 off-diagonal swaps via `tile_a[32][33]`/`tile_b[32][33]` (or blocked strided swaps) | **Zero** |
| 3 | Same-stride contiguous-row (or `Mat2` col-major) shift (`N <= rs`, and `M*rs <= bs` for `Mat3`) | Single `memmove` if packed; otherwise directional forward (`dst < src`) or backward (`dst >= src`) per-row/per-column `memmove` | **Zero** |
| 4 | `Mat3` disjoint-slice same-base overlap (`dst.data == src.data`, equal `bs`, `dst_rc_off < bs && src_rc_off < bs`, e.g., batched in-place square transpose) | Loop `b in [0, B)` delegating each slice to `copyMat2` (each slice is self-contained inside `[b*bs, (b+1)*bs)`) | **Zero** (for square/shift slices) |
| 5 | General complex overlap (e.g., non-square in-place transpose, stride mismatch, cross-slice `permuteMat3`) | Snapshot `src -> tmp -> dst` via `copyMat*Disjoint` | Stack `tmp[1024]` (`<= 4 KB`), else `malloc` (`SIZE_MAX` checked; `Mat3` falls back to slice loop if `M*N > UINT32_MAX`) |

---

## 6. Elementwise, Constant Fill, Initialization & Function Mapping

### 1-D SIMD Contiguous Kernels & Strided Fallbacks

All memory-bandwidth-bound 1-D kernels live in `mat/src/kernels/ew_*` and are
shared identically across `Mat2`, `Mat3`, and future `MatN`:

| Operation | Contiguous Fast Path (`col_stride == 1`) | Strided Fallback (`ew_kernel.h`) |
|---|---|---|
| `add` (`C = A + B`) | `mat2EwAddContiguous` | `mat2EwAddStrided` |
| `addInPlace` (`A += B`) | `mat2EwAddInPlaceContiguous` | `mat2EwAddInPlaceStrided` |
| `axpy` (`Y += alpha * X`) | `mat2EwAxpyContiguous` (FMA) | `mat2EwAxpyStrided` |
| `scale` (`C = beta * D`) | `mat2EwScaleContiguous` | `mat2EwScaleStrided` |
| `scaleInPlace` (`C *= beta`) | `mat2EwScaleInPlaceContiguous` | `mat2EwScaleInPlaceStrided` |
| `fill` (`C = value`) | `mat2EwFillContiguous` | `mat2EwFillStrided` |
| `clear` (`C = 0.0f`, GEMM epilogue) | `mat2EwClearContiguous` (per-row `memset`) | `mat2EwClearStrided` |

- **`ew_neon.c`:** 4× unrolled `float32x4_t` main loop processing **16
  floats/iter**, followed by a 4-float vector tail and scalar cleanup.
- **`ew_avx2.c`:** 4× unrolled `__m256` main loop processing **32 floats/iter**,
  followed by an 8-float vector tail and scalar cleanup (plus `_mm256_zeroupper`
  in MSVC runtime-dispatch mode).
- **`ew_scalar.c`:** Dispatches at runtime to `mat2Ew*Avx2` when
  `MAT2_HAVE_AVX2_RUNTIME && mat2_cpu_has_avx2_fma()`, otherwise executes
  `MAT2_SIMD`-annotated scalar loops (`target_clones("arch=x86-64-v3",
  "default")` on GCC ELF).

**Bit-exact `fillMat*` via SIMD stores instead of `memset`:** `memset` repeats
a single byte, so it can only represent byte-periodic bit patterns (such as
`+0.0f` = `0x00000000`, which `mat2EwClearContiguous` uses safely).
`mat2EwFillContiguous` instead broadcasts the 32-bit `float` into a SIMD
register (`vdupq_n_f32` / `_mm256_set1_ps`) and streams 16 or 32 floats/iter
with vector stores, saturating memory bandwidth while preserving exact IEEE-754
bit patterns (`-0.0f`, `NAN` payloads, arbitrary floats) and never overwriting
row padding.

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
  per element than bandwidth-bound `add`/`axpy`, `MAT2_INIT_THREAD_MIN_WORK`
  and `MAT2_MAP_THREAD_MIN_WORK` default to 64K elements (8× lower than
  `MAT2_ELEMENTWISE_THREAD_MIN_WORK`).

### Wide-Short Chunking & Overflow-Free Flattened `Mat3` Stepping

1. **Adaptive `min_chunk = cols >= 128 ? 1 : 16`:** Used in `fillMat{2,3}`,
   `initMat{2,3}Parallel`, `mapMat{2,3}Parallel`, and `copyMat{2,3}` (row-major
   and strided paths; `add`/`addInPlace`/`axpy` use fixed `min_chunk = 16`).
   On wide-short views (e.g., `8 x 131072`), a fixed `min_chunk = 16` would
   round the chunk size above `M = 8` and force single-threaded execution.
   Dropping `min_chunk` to `1` once `cols >= 128` (`>= 512` bytes/row, multiple
   cache lines wide) unlocks row-level parallelism without false sharing, while
   keeping `min_chunk = 16` on narrow-tall matrices (`cols < 128`) coalesces
   tiny rows and avoids atomic contention.
2. **`uint32_t` overflow-free flattened `Mat3` dispatch:** `Mat3` elementwise,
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
     `copyMat3FlatRows`, `mapMat3FlatRows`), row ranges `[r0, r1)` advance
     across slice boundaries using:
     ```c
     uint32_t b = r / M, i0 = r % M;
     uint32_t rem = r1 - r;
     uint32_t step = rem < (M - i0) ? rem : (M - i0);
     uint32_t i1 = i0 + step;
     ```
     Bounding `step` by `M - i0` guarantees `i0 + step <= M` and `r + step <=
     r1` can never overflow `uint32_t`, even near `UINT32_MAX`.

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
6. **Configuration & `atexit` teardown:** Thread count resolves in order:
   `mat2SetNumThreads(n)` -> `MAT2_NUM_THREADS` env var -> `mat2_detect_cores()`,
   clamped to `[1, MAT2_MAX_THREADS]`. `pool_get_or_init` registers
   `pool_atexit_cleanup` via `atexit` once; on clean process exit (skipping if
   `g_pool_busy != 0`), it sets `stop = 1`, broadcasts `work_ready`, joins all
   workers, and frees `Mat2Pool`. Calling `mat2SetNumThreads` destroys the
   existing pool and resets `g_pool_initialized = 0` for lazy recreation.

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
| `MATMUL_THREAD_MIN_WORK` | `2^19` (524,288) | `kernels/gemm_kernel.h` | Yes | Multiply-adds per panel/batch before dispatching GEMM to the thread pool |
| `MATMUL_PACKB_THREAD_MIN_WORK` | `2^16` (65,536) | `kernels/gemm_kernel.h` | Yes | `kc * nc` elements before parallelizing `packB` across `n_panels` |
| `MATMUL_EPILOGUE_THREAD_MIN_WORK` | `2^19` (524,288) | `kernels/gemm_kernel.h` | Yes | Elements before threading standalone `clear`/`scale` GEMM epilogues |
| `MAT3_BATCH_KC` | `256` | `mat3/mul.c` | No | Per-worker K-block in `Mat3` Mode 2 batch-parallel GEMM (`packA <= 8 KB`) |
| `MAT3_BATCH_NC` | `384` | `mat3/mul.c` | No | Per-worker N-block cap in `Mat3` Mode 2 (`packB <= 384 KB` per worker) |
| `MAT3_INTRA_SLICE_MIN_WORK` | `2^27` (~`512^3`) | `mat3/mul.c` | Yes | Per-slice MACs above which `Mat3` switches from Mode 2 to Mode 3 intra-slice parallel |
| `MAT2_ELEMENTWISE_THREAD_MIN_WORK` | `2^19` (524,288) | `kernels/ew_kernel.h` | Yes | Elements before threading `add`/`addInPlace`/`axpy`, `fillMat*`, and disjoint `copyMat*` |
| `MAT2_INIT_THREAD_MIN_WORK` | `2^16` (65,536) | `kernels/ew_kernel.h` | Yes | Elements before threading `initMat{2,3}Parallel` |
| `MAT2_MAP_THREAD_MIN_WORK` | `2^16` (65,536) | `kernels/ew_kernel.h` | Yes | Elements before threading `mapMat{2,3}Parallel` |
| `MAT2_MAX_THREADS` | `16` | `runtime/parallel.c` | Yes | Hard upper cap on shared thread pool size |
| `MAT2_POOL_SPIN_ITERS` | `4096` | `runtime/parallel.c` | Yes | User-space spin iterations before condvar sleep |
| `MAT2_CACHELINE` | `128` (ARM64) / `64` | `runtime/parallel.c` | Yes | Cache-line alignment spacing for `Mat2Pool` atomics |
| `MAT2_FORCE_RUNTIME_AVX2` | *(unset)* | `internal.h` | Build flag | Keeps runtime AVX2 symbol names when compiling only `*_avx2.c` TUs with `/arch:AVX2` on MSVC |
| `MAT2_NUM_THREADS` | *(unset)* | `runtime/parallel.c` | Env var | Runtime thread count override when `mat2SetNumThreads` is `0` (auto) |

### Known Limitations & Contracts

- **Floating-point last-bit variance:** FMA (`vfmaq` / `_mm256_fmadd_ps`),
  K-blocking, and dynamic multithreading change accumulation order relative to
  a naive triple loop, causing small ULP differences in the lowest bits.
- **Data type & index width:** Single-precision `float` only; dimensions and
  strides are `uint32_t` (internal address offsets widen to `size_t`/`uint64_t`,
  and `Mat3` guards `batch * rows > UINT32_MAX`).
- **Aliasing discipline:** Output views must never self-overlap. `mul`/`add`/
  `axpy` require outputs disjoint from inputs; `gemmMat*` allows exact `D == C`
  (not partial overlap or broadcast `D` aliasing `C`); `mapMat*` allows exact
  `dst == src` (not partial overlap or broadcast `src` aliasing `dst`); only
  `copyMat*` supports arbitrary `dst`/`src` overlap.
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
