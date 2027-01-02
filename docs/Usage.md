# Usage Guide

A practical guide to building, linking, composing zero-copy views, and using
`mat.c` from C11 and C++17.

- Need exact parameter contracts and edge cases? See [API.md](API.md).
- Want kernel, cache-blocking, and thread-pool internals? See [Design.md](Design.md).
- Looking for benchmark methodology and measured performance? See [Benchmarks.md](Benchmarks.md).

## Contents

- [Building, Linking & Toolchains](#building-linking--toolchains)
  - [POSIX (macOS Apple Clang, Linux GCC/Clang)](#posix-macos-apple-clang-linux-gccclang)
  - [Makefile Target Guide](#makefile-target-guide)
  - [Windows (MSVC, clang-cl, MinGW-w64 / MSYS2 UCRT64)](#windows-msvc-clang-cl-mingw-w64--msys2-ucrt64)
  - [C++17 Integration](#c17-integration)
- [Core Mental Model: Views, Strides & Zero-Copy View Composition](#core-mental-model-views-strides--zero-copy-view-composition)
  - [View Descriptors and Stride Indexing](#view-descriptors-and-stride-indexing)
  - [Zero-Copy View Composition](#zero-copy-view-composition)
  - [Complete View Composition Example](#complete-view-composition-example)
  - [Why `copySubMat2` and `copySubMat3` Exist](#why-copysubmat2-and-copysubmat3-exist)
- [Cookbook: End-to-End Recipes](#cookbook-end-to-end-recipes)
  - [Recipe 1 — Initialization & Constant Fill](#recipe-1--initialization--constant-fill)
  - [Recipe 2 — Sub-Views, Copying & Overlap Safety](#recipe-2--sub-views-copying--overlap-safety)
  - [Recipe 3 — GEMM & Fused Epilogue](#recipe-3--gemm--fused-epilogue)
  - [Recipe 4 — Elementwise Arithmetic & Custom Function Mapping](#recipe-4--elementwise-arithmetic--custom-function-mapping)
  - [Recipe 5 — Neural Network Linear + Sigmoid Layer & Multi-Head Attention](#recipe-5--neural-network-linear--sigmoid-layer--multi-head-attention)
  - [Recipe 6 — Reductions (`reduce.h`) & Mini Backprop Pattern](#recipe-6--reductions-reduceh--mini-backprop-pattern)
  - [Recipe 7 — Fused Linear + Bias, Broadcasting & Block-Level Vectorized Activations (`mapBlock[2]`)](#recipe-7--fused-linear--bias-broadcasting--block-level-vectorized-activations-mapblock2)
- [Runtime Thread Control & Compile-Time Tuning](#runtime-thread-control--compile-time-tuning)
  - [Thread Configuration & Precedence](#thread-configuration--precedence)
  - [Reentrancy & Concurrent Callers](#reentrancy--concurrent-callers)
  - [Compile-Time Tuning Macros](#compile-time-tuning-macros)
- [Running Benchmarks](#running-benchmarks)
- [See Also](#see-also)

---

## Building, Linking & Toolchains

### POSIX (macOS Apple Clang, Linux GCC/Clang)

Build the static archive and link your application against `lib/libmat.a`:

```sh
make lib
cc -std=c11 -O3 -Imat/include app.c -Llib -lmat -pthread -o app
```

- **Minimal dependencies:** `lib/libmat.a` requires only libc and platform
  threads (`-pthread` on POSIX, standard Win32 threads on Windows).
- **Math library (`-lm`):** `libmat.a` does not call `<math.h>` functions
  itself. Add `-lm` only when your application calls math functions (for
  example, `expf` or `sqrtf` inside a `MatMapFn`, `MatBlockFn`, or
  `MatBlock2Fn` callback).
- **Optional vendor helpers:** `vendor/rng` (reentrant SplitMix64 RNG) and
  `vendor/timer` (header-only `timer_now_ms()`) are kept out of `libmat.a`. Link
  them only when used:

  ```sh
  cc -std=c11 -O3 -Imat/include -Ivendor/rng -Ivendor/timer \
     app.c vendor/rng/rng.c -Llib -lmat -pthread -lm -o app
  ```

- **Linux glibc feature-test note:** Under strict `-std=c11`, Linux glibc hides
  POSIX APIs such as `clock_gettime` and `setenv`. The `Makefile` automatically
  appends `-D_POSIX_C_SOURCE=200809L` on Linux and intentionally omits it on
  macOS so Darwin extensions (`_SC_NPROCESSORS_ONLN`,
  `pthread_set_qos_class_self_np`) remain visible. Keep the same convention if
  you compile `mat/src/` files inside your own build system.

### Makefile Target Guide

Make tracks compiler and build-flag configuration stamps under `obj/`, `lib/`,
and `bin/`, and compiles objects with `-MMD -MP` header dependency tracking
(handling deleted or renamed headers cleanly). Changing `CC`, `EXTRA_CFLAGS`, or
`OBJ` rebuilds affected artifacts, including when switching back to defaults.
Comparison-only flags (`COMPARE_CFLAGS`, `COMPARE_LDLIBS`) affect only
`bin/benchmark/compare/bench_compare`.

| Target / Variable | Description |
| --- | --- |
| `make` / `make all` | Build `bin/main` (built-in smoke benchmark from `main.c`). |
| `make lib` | Build the static library `lib/libmat.a` from `mat/src/`. |
| `make bench` | Build all standard benchmarks in `bin/benchmark/{mat2,mat3}/` (excludes `benchmark/compare/`). |
| `make bench-compare` | Build and run the optional cross-library comparison benchmark `bin/benchmark/compare/bench_compare` (isolated from `make bench` and `libmat.a`). Auto-enables Apple Accelerate on macOS; standalone by default on Linux. |
| `make test` | Build and run every test binary (`bin/test_copy_failure`, `bin/test_internal`, `bin/test_mat`, `bin/test_mat3`). |
| `make sanitize` | Build and run tests under ASan + UBSan (`-O2 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined`). |
| `make tsan` | Build and run tests under ThreadSanitizer (`-O2 -g -fsanitize=thread`). |
| `make run` | Build (if stale) and run `bin/main`. |
| `make hot` | Watch `.c`/`.h` sources and re-run `make run` on save (`entr` on POSIX, `watchexec` on Windows). |
| `make cdb` | Generate `compile_commands.json` via Bear (`bear -- make -B all bench ...`) for `clangd`/`clang-tidy`. |
| `make clean` | Remove `bin/`, `obj/`, and `lib/`. |
| `JOBS=N` | Set parallel build jobs (defaults to `nproc` / `sysctl -n hw.ncpu`; skipped when `clean` is in the same invocation; `-jN` also works). |
| `EXTRA_CFLAGS="..."` | Append extra compiler flags without overriding default `CFLAGS` (for example, `make test EXTRA_CFLAGS="-mavx2 -mfma"` or `-D` tuning macros). |
| `COMPARE_CFLAGS` / `COMPARE_LDLIBS` | Override reference BLAS compile/link flags for `make bench-compare` without touching `libmat.a` (defaults to `-DMAT_COMPARE_ACCELERATE -DACCELERATE_NEW_LAPACK` / `-framework Accelerate` on macOS; empty on Linux). |
| `COMPARE_ARGS="..."` | Pass CLI options to `bench_compare` (e.g. `COMPARE_ARGS="--threads 1 --only row_gemv --rounds 5"`). |

```sh
make test JOBS=4
make sanitize
make tsan
```

### Windows (MSVC, clang-cl, MinGW-w64 / MSYS2 UCRT64)

No extra Windows import libraries are required beyond the standard CRT and
`kernel32.dll`. On Windows 7+, the default thread count queries physical cores
across processor groups via `GetLogicalProcessorInformationEx` (avoiding SMT
contention on FMA units), and can always be overridden with
`mat2SetNumThreads()` or `MAT2_NUM_THREADS`.

> **Object-directory layout:** `mat\src\mat2\` and `mat\src\mat3\` both contain
> `utils.c`, `mul.c`, `elementwise.c`, and `reduce.c`. Compile each source
> directory into its own `/Fo:` subdirectory (`obj\runtime\`, `obj\kernels\`,
> `obj\mat2\`, `obj\mat3\`) before archiving `lib\mat.lib` so `mat3` objects do
> not overwrite `mat2` objects; the `mat\src\mat2\*.c` and `mat\src\mat3\*.c`
> wildcards below pick up `reduce.c` automatically (list both `reduce.c` files
> explicitly if your build system enumerates sources by name).
> `/D_CRT_SECURE_NO_WARNINGS` silences MSVC `C4996` warnings from `getenv`.

#### 1. MSVC x64 — Default (runtime AVX2/FMA dispatch)

Compiles with baseline SSE2 codegen and selects the hand-written AVX2+FMA
microkernels at runtime via `__cpuid`/`__cpuidex` + `_xgetbv`:

```bat
mkdir obj\runtime obj\kernels obj\mat2 obj\mat3 lib
cl /nologo /std:c11 /O2 /D_CRT_SECURE_NO_WARNINGS /c /Imat\include /Imat\src ^
   mat\src\runtime\*.c /Fo:obj\runtime\
cl /nologo /std:c11 /O2 /D_CRT_SECURE_NO_WARNINGS /c /Imat\include /Imat\src ^
   mat\src\kernels\*.c /Fo:obj\kernels\
cl /nologo /std:c11 /O2 /D_CRT_SECURE_NO_WARNINGS /c /Imat\include /Imat\src ^
   mat\src\mat2\*.c /Fo:obj\mat2\
cl /nologo /std:c11 /O2 /D_CRT_SECURE_NO_WARNINGS /c /Imat\include /Imat\src ^
   mat\src\mat3\*.c /Fo:obj\mat3\
lib /nologo /OUT:lib\mat.lib obj\runtime\*.obj obj\kernels\*.obj ^
    obj\mat2\*.obj obj\mat3\*.obj
cl /nologo /std:c11 /O2 /D_CRT_SECURE_NO_WARNINGS ^
   /Imat\include /Ivendor\rng /Ivendor\timer ^
   vendor\rng\rng.c main.c lib\mat.lib /Fo:obj\ /Fe:main.exe
```

#### 2. MSVC x64 — Static AVX2+FMA

When deploying exclusively to AVX2+FMA machines, `/arch:AVX2` enables both AVX2
and FMA3 statically across all translation units:

```bat
mkdir obj\runtime obj\kernels obj\mat2 obj\mat3 lib
cl /nologo /std:c11 /O2 /arch:AVX2 /D_CRT_SECURE_NO_WARNINGS /c ^
   /Imat\include /Imat\src mat\src\runtime\*.c /Fo:obj\runtime\
cl /nologo /std:c11 /O2 /arch:AVX2 /D_CRT_SECURE_NO_WARNINGS /c ^
   /Imat\include /Imat\src mat\src\kernels\*.c /Fo:obj\kernels\
cl /nologo /std:c11 /O2 /arch:AVX2 /D_CRT_SECURE_NO_WARNINGS /c ^
   /Imat\include /Imat\src mat\src\mat2\*.c /Fo:obj\mat2\
cl /nologo /std:c11 /O2 /arch:AVX2 /D_CRT_SECURE_NO_WARNINGS /c ^
   /Imat\include /Imat\src mat\src\mat3\*.c /Fo:obj\mat3\
lib /nologo /OUT:lib\mat.lib obj\runtime\*.obj obj\kernels\*.obj ^
    obj\mat2\*.obj obj\mat3\*.obj
cl /nologo /std:c11 /O2 /arch:AVX2 /D_CRT_SECURE_NO_WARNINGS ^
   /Imat\include /Ivendor\rng /Ivendor\timer ^
   vendor\rng\rng.c main.c lib\mat.lib /Fo:obj\ /Fe:main.exe
```

#### 3. MSVC x64 — Per-TU `/arch:AVX2` with runtime dispatch

To avoid MSVC `C4752` warnings while keeping full SSE2 compatibility on older
CPUs, compile **only** `gemm_avx2.c` and `ew_avx2.c` with
`/arch:AVX2 /DMAT2_FORCE_RUNTIME_AVX2` (keeping the runtime-dispatch symbol
names distinct from `gemm_scalar.c`/`ew_scalar.c`), and compile every other TU
without `/arch:AVX2`:

```bat
mkdir obj\runtime obj\kernels obj\mat2 obj\mat3 lib
cl /nologo /std:c11 /O2 /arch:AVX2 /DMAT2_FORCE_RUNTIME_AVX2 ^
   /D_CRT_SECURE_NO_WARNINGS /c /Imat\include /Imat\src ^
   mat\src\kernels\gemm_avx2.c mat\src\kernels\ew_avx2.c /Fo:obj\kernels\
cl /nologo /std:c11 /O2 /D_CRT_SECURE_NO_WARNINGS /c /Imat\include /Imat\src ^
   mat\src\kernels\gemm_scalar.c mat\src\kernels\ew_scalar.c /Fo:obj\kernels\
cl /nologo /std:c11 /O2 /D_CRT_SECURE_NO_WARNINGS /c /Imat\include /Imat\src ^
   mat\src\runtime\*.c /Fo:obj\runtime\
cl /nologo /std:c11 /O2 /D_CRT_SECURE_NO_WARNINGS /c /Imat\include /Imat\src ^
   mat\src\mat2\*.c /Fo:obj\mat2\
cl /nologo /std:c11 /O2 /D_CRT_SECURE_NO_WARNINGS /c /Imat\include /Imat\src ^
   mat\src\mat3\*.c /Fo:obj\mat3\
lib /nologo /OUT:lib\mat.lib obj\runtime\*.obj obj\kernels\*.obj ^
    obj\mat2\*.obj obj\mat3\*.obj
cl /nologo /std:c11 /O2 /D_CRT_SECURE_NO_WARNINGS ^
   /Imat\include /Ivendor\rng /Ivendor\timer ^
   vendor\rng\rng.c main.c lib\mat.lib /Fo:obj\ /Fe:main.exe
```

#### 4. `clang-cl`

`clang-cl` accepts the same per-directory object layout and MSVC-style flags
(default runtime AVX2/FMA dispatch, or pass `/arch:AVX2` for static AVX2+FMA).
Archive `lib\mat.lib` with `llvm-lib` (or MSVC `lib`):

```bat
mkdir obj\runtime obj\kernels obj\mat2 obj\mat3 lib
clang-cl /nologo /std:c11 /O2 /D_CRT_SECURE_NO_WARNINGS /c ^
         /Imat\include /Imat\src mat\src\runtime\*.c /Fo:obj\runtime\
clang-cl /nologo /std:c11 /O2 /D_CRT_SECURE_NO_WARNINGS /c ^
         /Imat\include /Imat\src mat\src\kernels\*.c /Fo:obj\kernels\
clang-cl /nologo /std:c11 /O2 /D_CRT_SECURE_NO_WARNINGS /c ^
         /Imat\include /Imat\src mat\src\mat2\*.c /Fo:obj\mat2\
clang-cl /nologo /std:c11 /O2 /D_CRT_SECURE_NO_WARNINGS /c ^
         /Imat\include /Imat\src mat\src\mat3\*.c /Fo:obj\mat3\
llvm-lib /nologo /OUT:lib\mat.lib obj\runtime\*.obj obj\kernels\*.obj ^
         obj\mat2\*.obj obj\mat3\*.obj
clang-cl /nologo /std:c11 /O2 /D_CRT_SECURE_NO_WARNINGS ^
         /Imat\include /Ivendor\rng /Ivendor\timer ^
         vendor\rng\rng.c main.c lib\mat.lib /Fo:obj\ /Fe:main.exe
```

#### 5. MinGW-w64 / MSYS2 UCRT64

Launch an MSYS2 UCRT64 shell (for example, `ucrt64` from PowerShell). The
`Makefile` automatically defaults `CC := gcc` on `Windows_NT`:

```sh
make run
make test
make hot                  # uses watchexec on Windows
make cdb CC=gcc AR=ar     # generates compile_commands.json via Bear
```

### C++17 Integration

All public headers (`utils.h`, `mul.h`, `elementwise.h`, `reduce.h`) and
`vendor/rng/rng.h` already include `#ifdef __cplusplus extern "C" { #endif`
guards. Include them directly from C++17 and back views with
`std::vector<float>` or any contiguous storage:

```cpp
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

#include "elementwise.h"
#include "mul.h"

int main() {
  constexpr uint32_t M = 4, K = 3, N = 2;
  std::vector<float> a(M * K, 1.0f);
  std::vector<float> b(K * N, 0.5f);
  std::vector<float> c(M * N, 0.0f);

  Mat2 A{M, K, K, 1, a.data()};
  Mat2 B{K, N, N, 1, b.data()};
  Mat2 C{M, N, N, 1, c.data()};

  mulMat2(&C, &A, &B);

  // Non-capturing lambdas convert cleanly to MatMapFn function pointers.
  MatMapFn sigmoid = [](float x, void *) -> float {
    return 1.0f / (1.0f + std::exp(-x));
  };
  mapMat2Parallel(&C, &C, sigmoid, nullptr);

  std::cout << "C[0,0] = " << C.data[0] << '\n';
  return 0;
}
```

Compile and link against `lib/libmat.a`:

```sh
make lib
c++ -std=c++17 -O3 -Imat/include app.cpp -Llib -lmat -pthread -o app
```

---

## Core Mental Model: Views, Strides & Zero-Copy View Composition

### View Descriptors and Stride Indexing

`Mat2` and `Mat3` are lightweight, non-owning stride descriptors. The caller
always owns the underlying `float` buffer (stack array, `malloc`, arena, or
`std::vector<float>`).

```c
typedef struct {
  uint32_t rows, cols;
  uint32_t row_stride; // elements between consecutive rows
  uint32_t col_stride; // elements between consecutive columns (1 = row-major)
  float *data;
} Mat2;

typedef struct {
  uint32_t batch, rows, cols;
  uint32_t batch_stride; // elements between consecutive 2-D slices
  uint32_t row_stride;   // elements between consecutive rows
  uint32_t col_stride;   // elements between consecutive columns (1 = row-major)
  float *data;
} Mat3;
```

Element addressing is defined strictly by positive element strides:

- **`Mat2`:** element `(i, j)` lives at `data[i * row_stride + j * col_stride]`
- **`Mat3`:** element `(b, i, j)` lives at
  `data[b * batch_stride + i * row_stride + j * col_stride]`

Key layout rules:

- **Arbitrary positive strides** are supported by every operation (contiguous,
  padded, sub-matrix, transposed, sliced, and arbitrarily permuted views).
- **Vectorized fast paths** activate automatically when `col_stride == 1`
  (row-major, with or without row padding) or `row_stride == 1` (transposed).
- **No self-overlapping outputs:** output views must never map two distinct
  coordinate tuples to the same `float` address.

### Zero-Copy View Composition

All view transformations return plain `Mat2` or `Mat3` structs **by value**
without allocating memory or copying elements:

| Function | Returns | Effect |
| --- | --- | --- |
| `subMat2(&m, row_off, col_off, rows, cols)` | `Mat2` | Sub-matrix window inside `m` |
| `transposeMat2(&m)` | `Mat2` | Swaps `rows <-> cols` and `row_stride <-> col_stride` |
| `sliceMat3(&m, b)` | `Mat2` | 2-D slice at batch index `b` |
| `subMat3(&m, b_off, r_off, c_off, B, R, C)` | `Mat3` | 3-D sub-tensor window inside `m` |
| `transposeMat3(&m)` | `Mat3` | Swaps last two axes (`rows <-> cols`) |
| `permuteMat3(&m, d0, d1, d2)` | `Mat3` | Arbitrary axis permutation of `{0, 1, 2}` |

Because view helpers return regular `Mat2` / `Mat3` values — **not separate
wrapper types** — every compute, reduction, fill, initialization, copy, and map
function accepts composed views directly.

**There is no need for `mulSubMat2`, `addSubMat2`, `mapSubMat2`, or
`fillSubMat2`.** Compose the view you want (`subMat2`, `transposeMat2`,
`sliceMat3`, `subMat3`, `transposeMat3`, `permuteMat3`) and pass it straight
into `mulMat2`, `gemmMat2`, `addMat2`, `addMat2InPlace`, `subtractMat2`,
`mulElemMat2`, `axpyMat2`, `sumMat2`, `reduceSumMat2`, `mapMat2`,
`mapMat2Parallel`, `mapBlockMat2`, `mapBlock2Mat2`, `fillMat2`, `initMat2`,
`initMat2Parallel`, `copyMat2`, or their `Mat3` counterparts. Memory outside
the view is never touched.

### Complete View Composition Example

The program below carves disjoint sub-views out of a single `8 x 8` backing
buffer and composes `subMat2` and `transposeMat2` directly with `fillMat2`,
`mulMat2`, `addMat2InPlace`, and `mapMat2`. The surrounding sentinel elements
stay untouched:

```c
#include <assert.h>
#include <stdio.h>

#include "elementwise.h"
#include "mul.h"
#include "utils.h"

static float relu_fn(float x, void *ctx) {
  (void)ctx;
  return x > 0.0f ? x : 0.0f;
}

int main(void) {
  float buf[64];
  Mat2 Canvas = {8, 8, 8, 1, buf};

  // Mark the entire 8x8 canvas with a sentinel value.
  fillMat2(&Canvas, -9.0f);

  // Carve non-overlapping tiles inside Canvas (zero-copy Mat2 views).
  Mat2 A_sub = subMat2(&Canvas, 1, 1, 2, 3);    // rows 1..2, cols 1..3 (2x3)
  Mat2 B_raw = subMat2(&Canvas, 1, 5, 2, 3);    // rows 1..2, cols 5..7 (2x3)
  Mat2 Bias_sub = subMat2(&Canvas, 5, 1, 2, 2); // rows 5..6, cols 1..2 (2x2)
  Mat2 C_sub = subMat2(&Canvas, 5, 5, 2, 2);    // rows 5..6, cols 5..6 (2x2)

  // Populate sub-views directly — no fillSubMat2 needed.
  fillMat2(&A_sub, 2.0f);
  fillMat2(&B_raw, 1.5f);
  fillMat2(&Bias_sub, -10.0f);

  // Compose transposeMat2 on top of subMat2: B_T is 3x2, sharing B_raw's buffer.
  Mat2 B_T = transposeMat2(&B_raw);

  // Compute C_sub = relu(A_sub * B_T + Bias_sub) entirely on sub-views.
  // Each entry of A_sub * B_T is 3 * (2.0 * 1.5) = 9.0; + (-10.0) = -1.0 -> relu = 0.0.
  mulMat2(&C_sub, &A_sub, &B_T);
  addMat2InPlace(&C_sub, &Bias_sub);
  mapMat2(&C_sub, &C_sub, relu_fn, NULL);

  // Confirm computation inside C_sub and untouched sentinel border outside.
  assert(C_sub.data[0] == 0.0f);
  assert(Canvas.data[0] == -9.0f);         // (0, 0) untouched
  assert(Canvas.data[7 * 8 + 7] == -9.0f); // (7, 7) untouched

  printf("C_sub (2x2):\n");
  printMat2(&C_sub);
  return 0;
}
```

### Why `copySubMat2` and `copySubMat3` Exist

Although `copySubMat2(&dst, dr, dc, &src, sr, sc, rows, cols)` is equivalent to:

```c
Mat2 d = subMat2(&dst, dr, dc, rows, cols);
Mat2 s = subMat2(&src, sr, sc, rows, cols);
copyMat2(&d, &s);
```

blitting a rectangular region from one offset to another (padding, cropping,
tile extraction, sliding windows) is common enough that `copySubMat2` and
`copySubMat3` are provided as single-call convenience wrappers around `subMat*`
+ `copyMat*`.

---

## Cookbook: End-to-End Recipes

### Recipe 1 — Initialization & Constant Fill

Use `fillMat{2,3}` for constants, `initMat{2,3}` for deterministic/stateful
callbacks, and `initMat{2,3}Parallel` for stateless or read-only-context
formulas.

**Why sequential `initMat*` and parallel `initMat*Parallel` are separate APIs:**
a stateful callback such as `Rng *` mutates `ctx` on every call and depends on
strict traversal order for reproducibility. Running it concurrently across
worker threads would introduce data races and non-deterministic output. Keeping
`initMat*` strictly sequential (row-major `row -> col` / `batch -> row -> col`)
and offering `initMat*Parallel` for thread-safe callbacks makes the contract
explicit at the call site.

- `fillMat2` / `fillMat3`: SIMD + shared thread pool (above
  `MAT2_ELEMENTWISE_THREAD_MIN_WORK`), preserving exact float bit patterns
  (including `-0.0f` and `NAN`).
- `initMat2Parallel` / `initMat3Parallel`: dispatches disjoint row /
  `(batch, row)` chunks on the thread pool when the view reaches
  `MAT2_INIT_THREAD_MIN_WORK` (default `65536` elements) and falls back inline
  for smaller views.

```c
#include <stdlib.h>

#include "rng.h"
#include "utils.h"

static float rng_init2(uint32_t row, uint32_t col, void *ctx) {
  (void)row;
  (void)col;
  return rng_f((Rng *)ctx); // mutates Rng -> use sequential initMat2
}

typedef struct {
  float diag;
  float off_diag;
} DiagParams;

static float diag_init2(uint32_t row, uint32_t col, void *ctx) {
  const DiagParams *p = (const DiagParams *)ctx; // read-only -> thread-safe
  return row == col ? p->diag : p->off_diag;
}

static float pos_init3(uint32_t batch, uint32_t row, uint32_t col, void *ctx) {
  (void)ctx;
  return (float)batch + 0.01f * (float)row + 0.0001f * (float)col;
}

int main(void) {
  const uint32_t N = 512;
  float *a = (float *)malloc((size_t)N * N * sizeof(float));
  float *d = (float *)malloc((size_t)N * N * sizeof(float));
  float *t = (float *)malloc((size_t)4 * 64 * 64 * sizeof(float));
  if (!a || !d || !t)
    return 1;

  Mat2 A = {N, N, N, 1, a};
  Mat2 D = {N, N, N, 1, d};
  Mat3 T = {4, 64, 64, 64 * 64, 64, 1, t};

  // 1) Constant fill (SIMD + multi-threaded for large views)
  fillMat2(&A, 0.0f);
  fillMat3(&T, -0.0f); // preserves exact IEEE-754 sign bit

  // 2) Sequential deterministic initialization with stateful Rng
  Rng rng;
  rng_seed(&rng, 42u);
  initMat2(&A, rng_init2, &rng);

  // 3) Parallel stateless / read-only-ctx initialization
  DiagParams params = {.diag = 1.0f, .off_diag = 0.0f};
  initMat2Parallel(&D, diag_init2, &params);
  initMat3Parallel(&T, pos_init3, NULL);

  free(a);
  free(d);
  free(t);
  return 0;
}
```

### Recipe 2 — Sub-Views, Copying & Overlap Safety

`copyMat2` and `copyMat3` copy `src` into the **leading region** of `dst`
(`src->rows <= dst->rows`, `src->cols <= dst->cols`, and
`src->batch <= dst->batch` for `Mat3`), leaving any extra rows, columns, or
batches in `dst` untouched.

Overlap handling is automatic and safe across all layouts:

| Case | Strategy used by `copyMat2` / `copyMat3` |
| --- | --- |
| Disjoint views (contiguous) | Multi-threaded `memcpy` (row- or column-contiguous) |
| Disjoint views (transposed) | Multi-threaded `32 x 32` cache-blocked transpose |
| Overlapping same-stride sub-matrix shift | Zero-allocation directional `memmove` |
| In-place square transpose (`copyMat2(&AT, &A)`) | Zero-allocation `32 x 32` cache-blocked swaps |
| General / mismatched-stride overlap | Temporary snapshot buffer |

```c
#include <assert.h>
#include <stddef.h>

#include "utils.h"

static float seq_init2(uint32_t row, uint32_t col, void *ctx) {
  (void)ctx;
  return (float)(row * 10u + col);
}

int main(void) {
  // 1) Leading-region copy (src <= dst in shape): extra dst entries stay intact
  float small_buf[4] = {1, 2, 3, 4};
  float big_buf[16];
  Mat2 Small = {2, 2, 2, 1, small_buf};
  Mat2 Big = {4, 4, 4, 1, big_buf};

  fillMat2(&Big, -1.0f);
  copyMat2(&Big, &Small); // writes Big[0..1, 0..1]; rest remains -1.0f
  assert(Big.data[0 * 4 + 1] == 2.0f);
  assert(Big.data[3 * 4 + 3] == -1.0f);

  // 2) Overlapping in-place shift inside the same matrix (directional memmove)
  initMat2(&Big, seq_init2, NULL);
  // Shift 3x3 top-left block down by 1 row and right by 1 column:
  copySubMat2(&Big, 1, 1, &Big, 0, 0, 3, 3);
  assert(Big.data[1 * 4 + 1] == 0.0f);  // old (0, 0)
  assert(Big.data[3 * 4 + 3] == 22.0f); // old (2, 2)

  // 3) In-place square transpose without a full temporary matrix
  float sq_buf[16];
  Mat2 A = {4, 4, 4, 1, sq_buf};
  initMat2(&A, seq_init2, NULL);
  Mat2 AT = transposeMat2(&A);
  copyMat2(&AT, &A); // A is now transposed in place
  assert(A.data[1 * 4 + 3] == 31.0f); // old A(3, 1)

  // 4) Mat3 sub-view and sub-tensor copy
  float src3_buf[2 * 4 * 4];
  float dst3_buf[3 * 4 * 4];
  Mat3 S3 = {2, 4, 4, 16, 4, 1, src3_buf};
  Mat3 D3 = {3, 4, 4, 16, 4, 1, dst3_buf};
  fillMat3(&S3, 7.0f);
  fillMat3(&D3, 0.0f);
  copySubMat3(&D3, 1, 1, 1, &S3, 0, 0, 0, 2, 2, 2);
  Mat3 Check = subMat3(&D3, 1, 1, 1, 2, 2, 2);
  assert(Check.data[0] == 7.0f);

  return 0;
}
```

### Recipe 3 — GEMM & Fused Epilogue

`mulMat2` computes `C = A * B`, and `gemmMat2` computes
`C = alpha * A * B + beta * D` with the epilogue fused directly into the
microkernel write-back. `D` may have shape `[M, N]` or `[1, N]` (row-bias
broadcast across all `M` rows of `C`, zero bias replication). `mulMat3` and
`gemmMat3` extend this to rank-3 batches where any input (`A`, `B`, `D`) with
`batch == 1` broadcasts across `C->batch`, and `D` independently supports
`D->rows == 1` (covering `[B, M, N]`, `[1, M, N]`, `[B, 1, N]`, and
`[1, 1, N]`).

Important contract rules (see [mat/include/mul.h](../mat/include/mul.h)):

- **`alpha == 0.0f`:** computes `C = beta * D` without reading `A` or `B` (safe
  even if `A` or `B` contain `NAN`/`INF`).
- **`beta == 0.0f` or `D == NULL`:** drops the `D` term without reading `D`
  (NaN-safe — never computes `0.0f * NAN`), and zero-initializes `C` when
  `alpha == 0.0f` or `K == 0`.
- **In-place accumulation (`D == C`):** permitted ONLY when `D` is the exact
  same non-broadcast view as `C` (`D->rows == C->rows`, and
  `D->batch == C->batch` for `Mat3`). Partial overlap between `C` and `D`, or
  any broadcast `D` aliasing `C`, is undefined behavior. `C` and `D` must never
  overlap `A` or `B`.
- **Zero-copy transposes:** `A`, `B`, `D`, and even output `C` can be
  `transposeMat2` / `transposeMat3` views.
- **Rounding caveat:** FMA, cache blocking, and multithreading can change the
  last ULPs relative to a naive triple loop.

```c
#include <math.h>
#include <stddef.h>

#include "mul.h"
#include "utils.h"

int main(void) {
  float a_buf[6] = {1, 2, 3, 4, 5, 6}; // 2x3
  float b_buf[6] = {1, 0, 2, 1, 3, 2}; // 3x2
  float c_buf[4], d_buf[4] = {10, 20, 30, 40};
  float bias_buf[2] = {0.5f, -0.5f};

  Mat2 A = {2, 3, 3, 1, a_buf};
  Mat2 B = {3, 2, 2, 1, b_buf};
  Mat2 C = {2, 2, 2, 1, c_buf};
  Mat2 D = {2, 2, 2, 1, d_buf};
  Mat2 Bias = {1, 2, 2, 1, bias_buf}; // [1, N] row-bias broadcast

  // 1) Plain C = A * B
  mulMat2(&C, &A, &B);

  // 2) Fused epilogue: C = 2.0 * A * B + 0.5 * D
  gemmMat2(&C, &A, &B, 2.0f, &D, 0.5f);

  // 3) Fused [1, N] row-bias broadcast: C = A * B + Bias (zero replication)
  gemmMat2(&C, &A, &B, 1.0f, &Bias, 1.0f);

  // 4) In-place accumulate: C = 1.0 * A * B + 0.5 * C (non-broadcast D == C)
  gemmMat2(&C, &A, &B, 1.0f, &C, 0.5f);

  // 5) NaN-safe beta == 0 / D == NULL: D is never read even if it holds NaN
  d_buf[0] = NAN;
  gemmMat2(&C, &A, &B, 1.0f, &D, 0.0f);   // beta == 0 drops D safely
  gemmMat2(&C, &A, &B, 1.0f, NULL, 1.0f); // D == NULL drops D safely

  // 6) alpha == 0 skips reading A and B (scales D into C)
  d_buf[0] = 10.0f;
  gemmMat2(&C, &A, &B, 0.0f, &D, 2.0f); // C = 2.0 * D

  // 7) Zero-copy transposed inputs and transposed output
  //    C^T = A * A^T (2x2 written in column-major order via transposed view of C)
  Mat2 AT = transposeMat2(&A);
  Mat2 CT = transposeMat2(&C);
  mulMat2(&CT, &A, &AT);

  // 8) Batched Mat3 GEMM with batch == 1 and row == 1 broadcast on B and D
  float ba_buf[3 * 2 * 3], bb_buf[1 * 3 * 2], bd_buf[1 * 1 * 2], bc_buf[3 * 2 * 2];
  Mat3 BA = {3, 2, 3, 6, 3, 1, ba_buf};
  Mat3 BB = {1, 3, 2, 6, 2, 1, bb_buf}; // shared weight matrix across all 3 batches
  Mat3 BD = {1, 1, 2, 2, 2, 1, bd_buf}; // shared 1-D bias broadcast over batch & rows
  Mat3 BC = {3, 2, 2, 4, 2, 1, bc_buf};
  fillMat3(&BA, 1.0f);
  fillMat3(&BB, 2.0f);
  fillMat3(&BD, 0.5f);

  mulMat3(&BC, &BA, &BB);
  gemmMat3(&BC, &BA, &BB, 1.0f, &BD, 1.0f);
  return 0;
}
```

### Recipe 4 — Elementwise Arithmetic & Custom Function Mapping

Built-in elementwise arithmetic (`addMat{2,3}[InPlace]`,
`subtractMat{2,3}[InPlace]`, `mulElemMat{2,3}[InPlace]`, and `axpyMat{2,3}`)
uses hand-written NEON/AVX2 kernels on `col_stride == 1` views and supports
full NumPy-style broadcasting on every axis (`rows in {dst->rows, 1}`,
`cols in {dst->cols, 1}`, and `batch in {dst->batch, 1}` on `Mat3`).

- **Naming distinction:** `subtractMat{2,3}[InPlace]` computes elementwise
  subtraction (`C = A - B` / `A -= B`), whereas `subMat{2,3}` in `utils.h`
  creates a zero-copy sub-matrix or sub-tensor view.
- **Hadamard product:** `mulElemMat{2,3}[InPlace]` computes elementwise
  multiplication (`C = A * B` / `A *= B`), distinct from matrix multiplication
  (`mulMat{2,3}`).

Custom scalar transforms use `mapMat{2,3}` (sequential, safe for stateful
`ctx`) and `mapMat{2,3}Parallel` (parallel above `MAT2_MAP_THREAD_MIN_WORK` =
64K elements, requires thread-safe `fn` and `ctx`); for vectorized slice
callbacks without per-element call overhead, see `mapBlock[2]Mat{2,3}[Parallel]`
in [Recipe 7](#recipe-7--fused-linear--bias-broadcasting--block-level-vectorized-activations-mapblock2):

- **Non-destructive by default:** `mapMat2(&z0, &a0, sigmoid_fn, NULL)` leaves
  `a0` untouched.
- **Exact in-place allowed:** `mapMat2(&a, &a, ...)` is supported ONLY when
  `src` is the exact same non-broadcast view as `dst` (`src->rows == dst->rows`,
  `src->cols == dst->cols`, and `src->batch == dst->batch` for `Mat3`). Partial
  overlap or a broadcast input aliasing `dst` is undefined behavior.
- **Axis broadcasting:** `mapMat{2,3}` and `mapMat{2,3}Parallel` support
  row/col (and `batch == 1` on `Mat3`) broadcasting whenever `dst` and `src`
  are disjoint.

```c
#include <assert.h>
#include <math.h>
#include <stddef.h>

#include "elementwise.h"
#include "utils.h"

static float sigmoid_fn(float x, void *ctx) {
  (void)ctx;
  return 1.0f / (1.0f + expf(-x));
}

static float leaky_relu_fn(float x, void *ctx) {
  float slope = *(const float *)ctx;
  return x >= 0.0f ? x : slope * x;
}

typedef struct {
  float lo;
  float hi;
} ClampParams;

static float clamp_fn(float x, void *ctx) {
  const ClampParams *p = (const ClampParams *)ctx;
  if (x < p->lo)
    return p->lo;
  if (x > p->hi)
    return p->hi;
  return x;
}

int main(void) {
  float a0_buf[4] = {-2.0f, 0.0f, 1.0f, 3.0f};
  float b0_buf[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  float z0_buf[4];

  Mat2 a0 = {2, 2, 2, 1, a0_buf};
  Mat2 b0 = {2, 2, 2, 1, b0_buf};
  Mat2 z0 = {2, 2, 2, 1, z0_buf};

  // 1) Elementwise arithmetic (add, subtract, Hadamard product, axpy)
  addMat2(&z0, &a0, &b0);        // z0 = a0 + b0
  addMat2InPlace(&z0, &b0);      // z0 += b0
  subtractMat2(&z0, &a0, &b0);   // z0 = a0 - b0  (subMat2 is sub-view)
  subtractMat2InPlace(&z0, &b0); // z0 -= b0
  mulElemMat2(&z0, &a0, &b0);    // z0 = a0 * b0  (Hadamard product)
  mulElemMat2InPlace(&z0, &b0);  // z0 *= b0
  axpyMat2(&z0, -0.5f, &a0);     // z0 += -0.5 * a0

  // 2) Out-of-place sigmoid: z0 = sigmoid(a0), preserving a0 unmodified
  mapMat2(&z0, &a0, sigmoid_fn, NULL);
  assert(a0_buf[0] == -2.0f);

  // 3) Parameterized callbacks via ctx (parallel for large views)
  float slope = 0.01f;
  mapMat2Parallel(&z0, &a0, leaky_relu_fn, &slope);

  // 4) Exact in-place transform: clamp a0 in place
  ClampParams bounds = {.lo = -1.0f, .hi = 2.0f};
  mapMat2(&a0, &a0, clamp_fn, &bounds);
  assert(a0_buf[0] == -1.0f && a0_buf[3] == 2.0f);

  // 5) Mat3 elementwise + map with src->batch == 1 broadcast
  float s1_buf[4] = {-1.0f, 0.0f, 1.0f, 2.0f};
  float d3_buf[3 * 4];
  Mat3 S1 = {1, 2, 2, 4, 2, 1, s1_buf};
  Mat3 D3 = {3, 2, 2, 4, 2, 1, d3_buf};

  mapMat3Parallel(&D3, &S1, sigmoid_fn, NULL); // broadcast slice 0 across 3 batches
  subtractMat3InPlace(&D3, &S1);               // D3[b] -= S1[0]
  mulElemMat3InPlace(&D3, &S1);                // D3[b] *= S1[0]
  axpyMat3(&D3, 0.1f, &S1);                    // D3[b] += 0.1 * S1[0]
  return 0;
}
```

### Recipe 5 — Neural Network Linear + Sigmoid Layer & Multi-Head Attention

Two compact deep-learning patterns showcasing `Mat3` broadcast GEMM, parallel
activations, and zero-copy axis permutation:

```c
#include <math.h>
#include <stdlib.h>

#include "elementwise.h"
#include "mul.h"
#include "utils.h"

static float sigmoid_fn(float x, void *ctx) {
  (void)ctx;
  return 1.0f / (1.0f + expf(-x));
}

// Pattern A: Batched linear layer Y = sigmoid(X * W + bias)
//   X: [B, S, Din], W: [1, Din, Dout] (batch broadcast),
//   Bias: [1, 1, Dout] (batch + row broadcast fused into GEMM epilogue)
static void linear_sigmoid_layer(Mat3 *Y, const Mat3 *X, const Mat3 *W_shared,
                                 const Mat3 *Bias_shared) {
  gemmMat3(Y, X, W_shared, 1.0f, Bias_shared, 1.0f);
  mapMat3Parallel(Y, Y, sigmoid_fn, NULL);
}

// Pattern B: Multi-Head Attention scores & value projection via zero-copy views
//   Q, K, V, Out all have storage layout [S, H, Dh] (seq, heads, head_dim).
//   Scores scratch has layout [H, S, S].
static void mha_scores_and_values(Mat3 *Out, Mat3 *Scores, const Mat3 *Q,
                                  const Mat3 *K, const Mat3 *V) {
  const uint32_t Dh = Q->cols;
  const float scale = 1.0f / sqrtf((float)Dh);

  // Permute [S, H, Dh] -> [H, S, Dh] with zero copies
  Mat3 Q_h = permuteMat3(Q, 1, 0, 2);
  Mat3 K_h = permuteMat3(K, 1, 0, 2);
  Mat3 V_h = permuteMat3(V, 1, 0, 2);
  Mat3 Out_h = permuteMat3(Out, 1, 0, 2);

  // Transpose K_h: [H, S, Dh] -> [H, Dh, S] (zero-copy)
  Mat3 K_hT = transposeMat3(&K_h);

  // 1) Scaled dot-product scores: Scores[h] = (1/sqrt(Dh)) * Q_h[h] * K_h[h]^T
  gemmMat3(Scores, &Q_h, &K_hT, scale, NULL, 0.0f);

  // (Apply row-wise softmax to Scores in place here in a full transformer.)

  // 2) Weighted value sum: Out_h[h] = Scores[h] * V_h[h], writing directly
  //    into Out's [S, H, Dh] memory layout through the permuted Out_h view.
  mulMat3(&Out_h, Scores, &V_h);
}

int main(void) {
  const uint32_t B = 8, S = 16, Din = 32, Dout = 32, H = 4, Dh = 8;

  float *x_buf = (float *)calloc((size_t)B * S * Din, sizeof(float));
  float *w_buf = (float *)calloc((size_t)Din * Dout, sizeof(float));
  float *bias_row = (float *)calloc((size_t)Dout, sizeof(float));
  float *y_buf = (float *)calloc((size_t)B * S * Dout, sizeof(float));

  Mat3 X = {B, S, Din, S * Din, Din, 1, x_buf};
  Mat3 W = {1, Din, Dout, Din * Dout, Dout, 1, w_buf};
  Mat3 Bias = {1, 1, Dout, Dout, Dout, 1, bias_row}; // zero bias replication
  Mat3 Y = {B, S, Dout, S * Dout, Dout, 1, y_buf};

  linear_sigmoid_layer(&Y, &X, &W, &Bias);

  // Multi-head attention buffers: [S, H, Dh] and [H, S, S]
  float *q_buf = (float *)calloc((size_t)S * H * Dh, sizeof(float));
  float *k_buf = (float *)calloc((size_t)S * H * Dh, sizeof(float));
  float *v_buf = (float *)calloc((size_t)S * H * Dh, sizeof(float));
  float *o_buf = (float *)calloc((size_t)S * H * Dh, sizeof(float));
  float *s_buf = (float *)calloc((size_t)H * S * S, sizeof(float));

  Mat3 Q = {S, H, Dh, H * Dh, Dh, 1, q_buf};
  Mat3 K = {S, H, Dh, H * Dh, Dh, 1, k_buf};
  Mat3 V = {S, H, Dh, H * Dh, Dh, 1, v_buf};
  Mat3 Out = {S, H, Dh, H * Dh, Dh, 1, o_buf};
  Mat3 Scores = {H, S, S, S * S, S, 1, s_buf};

  mha_scores_and_values(&Out, &Scores, &Q, &K, &V);

  free(x_buf);
  free(w_buf);
  free(bias_row);
  free(y_buf);
  free(q_buf);
  free(k_buf);
  free(v_buf);
  free(o_buf);
  free(s_buf);
  return 0;
}
```

### Recipe 6 — Reductions (`reduce.h`) & Mini Backprop Pattern

`reduce.h` provides full-view scalar reductions (`sumMat{2,3}`, `meanMat{2,3}`,
`maxMat{2,3}`) and strict-`keepdim` axis reductions (`reduceSumMat{2,3}`,
`reduceMeanMat{2,3}`, `reduceMaxMat{2,3}`, `argmaxMat{2,3}`):

- **Double-precision accumulation:** `sum*`, `mean*`, `reduceSum*`, and
  `reduceMean*` accumulate in `double` for numerical stability and return `0.0f`
  on empty reduced dimensions.
- **Strict `keepdim` output shapes:** `Mat2` reduces `axis == 0` (rows) to
  `1 x cols` and `axis == 1` (cols) to `rows x 1`; `Mat3` reduces `axis == 0/1/2`
  to `1 x M x N`, `B x 1 x N`, and `B x M x 1`. `dst` must not overlap `src`.
- **Max & argmax semantics:** require a non-empty reduced dimension, propagate
  `NaN`, and break `argmax` ties toward the smallest index (or the first `NaN`
  if present).

The example below combines zero-copy views (`subMat2`, `transposeMat2`) with
`subtractMat2`, `mulElemMat2`, `reduceSumMat2`, `reduceMaxMat2`, `argmaxMat2`,
and `meanMat2` in a single mini-batch inference + MSE loss + backprop step:

```c
#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "elementwise.h"
#include "mul.h"
#include "reduce.h"
#include "utils.h"

static float sigmoid_fn(float x, void *ctx) {
  (void)ctx;
  return 1.0f / (1.0f + expf(-x));
}

static float sigmoid_grad_fn(float p, void *ctx) {
  (void)ctx;
  return p * (1.0f - p);
}

int main(void) {
  // Backing dataset (6 samples x 3 features); slice a 4-sample mini-batch
  // with zero copies via subMat2.
  float all_x[6 * 3] = {
      0.0f,  0.0f,  0.0f,  // row 0 (outside mini-batch)
      1.0f,  0.5f,  -1.0f, // batch sample 0
      -1.0f, 1.0f,  0.5f,  // batch sample 1
      0.5f,  -0.5f, 1.0f,  // batch sample 2
      -0.5f, -1.0f, 0.5f,  // batch sample 3
      0.0f,  0.0f,  0.0f,  // row 5 (outside mini-batch)
  };
  Mat2 AllX = {6, 3, 3, 1, all_x};
  Mat2 X = subMat2(&AllX, 1, 0, 4, 3); // B = 4, Din = 3 (zero-copy)

  // Layer weights W (3 x 2), bias (1 x 2), and one-hot targets (4 x 2)
  float w_buf[3 * 2] = {0.8f, -0.5f, -0.4f, 0.7f, 0.3f, 0.6f};
  float bias_buf[1 * 2] = {0.1f, -0.1f};
  float target_buf[4 * 2] = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f};
  Mat2 W = {3, 2, 2, 1, w_buf};
  Mat2 Bias = {1, 2, 2, 1, bias_buf};
  Mat2 Target = {4, 2, 2, 1, target_buf};

  // Scratch buffers for forward pass, inference, and gradients
  float z_buf[4 * 2], pred_buf[4 * 2], err_buf[4 * 2], sq_err_buf[4 * 2];
  float act_grad_buf[4 * 2], dz_buf[4 * 2], row_max_buf[4 * 1];
  float dw_buf[3 * 2], dbias_buf[1 * 2];
  uint32_t pred_class[4];

  Mat2 Z = {4, 2, 2, 1, z_buf};
  Mat2 Pred = {4, 2, 2, 1, pred_buf};
  Mat2 Err = {4, 2, 2, 1, err_buf};
  Mat2 SqErr = {4, 2, 2, 1, sq_err_buf};
  Mat2 ActGrad = {4, 2, 2, 1, act_grad_buf};
  Mat2 dZ = {4, 2, 2, 1, dz_buf};
  Mat2 RowMax = {4, 1, 1, 1, row_max_buf}; // keepdim for axis == 1
  Mat2 dW = {3, 2, 2, 1, dw_buf};
  Mat2 dBias = {1, 2, 2, 1, dbias_buf};    // keepdim for axis == 0

  // 1) Forward pass: Z = X * W + bias (fused [1, N] row-bias broadcast), Pred = sigmoid(Z)
  gemmMat2(&Z, &X, &W, 1.0f, &Bias, 1.0f);
  mapMat2(&Pred, &Z, sigmoid_fn, NULL);

  // 2) Classification inference along axis == 1 (top confidence & class per sample)
  reduceMaxMat2(&RowMax, &Pred, 1);
  argmaxMat2(pred_class, &Pred, 1);

  // 3) Prediction error & scalar MSE loss
  subtractMat2(&Err, &Pred, &Target); // Err = Pred - Target
  mulElemMat2(&SqErr, &Err, &Err);    // SqErr = Err * Err (Hadamard)
  float mse = meanMat2(&SqErr);       // double-precision mean over all elements

  // 4) Backprop: dZ = Err * sigmoid'(Z), dBias = sum(dZ, axis=0), dW = scale * X^T * dZ
  mapMat2(&ActGrad, &Pred, sigmoid_grad_fn, NULL);
  mulElemMat2(&dZ, &Err, &ActGrad);   // Hadamard gradient multiply
  reduceSumMat2(&dBias, &dZ, 0);      // sum across batch rows -> 1 x 2

  const float scale = 2.0f / (float)(Pred.rows * Pred.cols);
  Mat2 X_T = transposeMat2(&X);       // 3 x 4 zero-copy transpose of subMat2 view
  gemmMat2(&dW, &X_T, &dZ, scale, NULL, 0.0f);

  // 5) SGD parameter step
  const float lr = 0.1f;
  axpyMat2(&W, -lr, &dW);
  axpyMat2(&Bias, -lr * scale, &dBias);

  assert(mse >= 0.0f);
  assert(row_max_buf[0] == pred_buf[pred_class[0]]);
  printf("MSE = %.4f, sample 0: class=%u (prob=%.3f)\n", (double)mse,
         pred_class[0], (double)row_max_buf[0]);
  return 0;
}
```

### Recipe 7 — Fused Linear + Bias, Broadcasting & Block-Level Vectorized Activations (`mapBlock[2]`)

Three P1 capabilities compose directly for high-throughput neural network and
scientific workloads with **zero `<math.h>` dependency** inside `libmat.a`:

1. **Fused Linear + `[1, N]` Row-Bias Broadcast (`gemmMat2`):** passing a
   `[1, N]` bias view as `D` fuses `+ bias` straight into the GEMM microkernel
   write-back (and automatically takes the N-parallel Skinny GEMM path when
   `2 <= M <= 2 * MR` on large `N`).
2. **NumPy-Style Broadcasting (`addMat2`, `subtractMat2`, `mulElemMat2`,
   `axpyMat2`):** `[1, N]` row, `[M, 1]` column (such as `keepdim` outputs of
   `reduceMaxMat2` / `reduceSumMat2`), and `[1, 1]` scalar views broadcast via
   dedicated SIMD kernels without copying or reshaping.
3. **Block-Level Vectorized Callbacks (`mapBlockMat2Parallel` /
   `mapBlock2Mat2Parallel`):** instead of one indirect call per float
   (`MatMapFn`), `MatBlockFn` and `MatBlock2Fn` operate on contiguous `n`-float
   slices so the compiler auto-vectorizes (or you can drop in explicit NEON/AVX2
   intrinsics). Both support broadcasting, arbitrary strides, disjoint-pointer
   guarantees on disjoint views, and exact non-broadcast in-place updates
   (`dst == input`).

```c
#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "elementwise.h"
#include "mul.h"
#include "reduce.h"
#include "utils.h"

// Unary MatBlockFn: ReLU forward over a contiguous n-float slice.
// Auto-vectorizes cleanly; tolerates exact in-place dst == src.
static void relu_block_fn(float *dst, const float *src, uint32_t n, void *ctx) {
  (void)ctx;
  for (uint32_t i = 0; i < n; ++i)
    dst[i] = src[i] > 0.0f ? src[i] : 0.0f;
}

// Binary MatBlock2Fn: fused ReLU backward dZ = dA * (Z > 0).
static void relu_bwd_block_fn(float *dst, const float *da, const float *z,
                              uint32_t n, void *ctx) {
  (void)ctx;
  for (uint32_t i = 0; i < n; ++i)
    dst[i] = z[i] > 0.0f ? da[i] : 0.0f;
}

// Binary MatBlock2Fn: fused (a - b) * scale (demonstrates [M, 1] broadcast on b).
static void sub_scale_block_fn(float *dst, const float *a, const float *b,
                               uint32_t n, void *ctx) {
  const float scale = *(const float *)ctx;
  for (uint32_t i = 0; i < n; ++i)
    dst[i] = (a[i] - b[i]) * scale;
}

int main(void) {
  // Inputs X (3 x 2), weights W (2 x 3), and 1-D row bias (1 x 3)
  float x_buf[3 * 2] = {1.0f, -2.0f, -1.0f, 3.0f, 2.0f, 1.0f};
  float w_buf[2 * 3] = {1.0f, -1.0f, 0.5f, 0.5f, 1.0f, 2.0f};
  float bias_buf[1 * 3] = {0.5f, -0.5f, 1.0f};

  float z_buf[3 * 3], act_buf[3 * 3], da_buf[3 * 3], dz_buf[3 * 3];
  float row_max_buf[3 * 1], centered_buf[3 * 3], shifted_buf[3 * 3],
      scaled_buf[3 * 3];

  Mat2 X = {3, 2, 2, 1, x_buf};
  Mat2 W = {2, 3, 3, 1, w_buf};
  Mat2 Bias = {1, 3, 3, 1, bias_buf};
  Mat2 Z = {3, 3, 3, 1, z_buf};
  Mat2 A = {3, 3, 3, 1, act_buf};
  Mat2 dA = {3, 3, 3, 1, da_buf};
  Mat2 dZ = {3, 3, 3, 1, dz_buf};
  Mat2 RowMax = {3, 1, 1, 1, row_max_buf}; // keepdim [M, 1]
  Mat2 Centered = {3, 3, 3, 1, centered_buf};
  Mat2 Shifted = {3, 3, 3, 1, shifted_buf};
  Mat2 Scaled = {3, 3, 3, 1, scaled_buf};

  // 1) Fused Linear + [1, N] row-bias broadcast: Z = X @ W + Bias
  //    Z = [[0.5, -3.5, -2.5], [1.0, 3.5, 6.5], [3.0, -1.5, 4.0]]
  gemmMat2(&Z, &X, &W, 1.0f, &Bias, 1.0f);
  assert(z_buf[0] == 0.5f && z_buf[1] == -3.5f && z_buf[5] == 6.5f);

  // 2) Vectorized unary activation: A = ReLU(Z) via mapBlockMat2Parallel
  mapBlockMat2Parallel(&A, &Z, relu_block_fn, NULL);
  assert(act_buf[0] == 0.5f && act_buf[1] == 0.0f && act_buf[5] == 6.5f);

  // 3) Fused binary ReLU backward: dZ = dA * (Z > 0) via mapBlock2Mat2Parallel
  fillMat2(&dA, 2.0f);
  mapBlock2Mat2Parallel(&dZ, &dA, &Z, relu_bwd_block_fn, NULL);
  assert(dz_buf[0] == 2.0f && dz_buf[1] == 0.0f && dz_buf[7] == 0.0f &&
         dz_buf[8] == 2.0f);

  // 4) Column & row broadcasting:
  //    - subtractMat2 with [M, 1] reduceMaxMat2 (numerically stable centering)
  //    - addMat2 with [1, N] row broadcast
  reduceMaxMat2(&RowMax, &Z, 1); // RowMax = [0.5, 6.5, 4.0]^T
  subtractMat2(&Centered, &Z, &RowMax);
  addMat2(&Shifted, &Centered, &Bias);
  assert(centered_buf[0] == 0.0f && centered_buf[1] == -4.0f &&
         centered_buf[5] == 0.0f);
  assert(shifted_buf[0] == 0.5f && shifted_buf[1] == -4.5f);

  // 5) Binary block-map with [M, 1] broadcast: Scaled = (Z - RowMax) * 0.5
  float inv_temp = 0.5f;
  mapBlock2Mat2Parallel(&Scaled, &Z, &RowMax, sub_scale_block_fn, &inv_temp);
  assert(scaled_buf[0] == 0.0f && scaled_buf[1] == -2.0f &&
         scaled_buf[2] == -1.5f);

  printf("Recipe 7 ok: A[1,2]=%.1f, dZ[0,0]=%.1f, Scaled[0,1]=%.1f\n",
         (double)act_buf[5], (double)dz_buf[0], (double)scaled_buf[1]);
  return 0;
}
```

---

## Runtime Thread Control & Compile-Time Tuning

### Thread Configuration & Precedence

Large operations execute on a shared cross-platform thread pool (POSIX pthreads
or Windows native threads) with dynamic atomic chunking so heterogeneous P+E
cores stay balanced. The calling thread participates directly in execution.

Thread count is resolved in the following priority order (always clamped to
`[1, MAT2_MAX_THREADS]`):

1. Explicit call to `mat2SetNumThreads(n)` with `n > 0`.
2. Environment variable `MAT2_NUM_THREADS` (positive base-10 integer) when the
   configured count is `0` (default or reset).
3. Automatic core detection: physical cores on Windows 7+ via
   `GetLogicalProcessorInformationEx`, or online CPUs via
   `sysconf(_SC_NPROCESSORS_ONLN)` on POSIX.

```c
#include <stdio.h>
#include "utils.h"

int main(void) {
  printf("Default threads: %u\n", mat2GetNumThreads());

  mat2SetNumThreads(4); // tear down existing pool; lazily rebuild with 4 threads
  printf("Configured threads: %u\n", mat2GetNumThreads());

  mat2SetNumThreads(0); // restore MAT2_NUM_THREADS / auto-detected default
  return 0;
}
```

```sh
MAT2_NUM_THREADS=8 bin/benchmark/mat2/bench_mul 1024 5
```

> **Concurrency rule:** `mat2SetNumThreads()` destroys and resets the shared
> pool and **must not** be called concurrently with active matrix operations.

### Reentrancy & Concurrent Callers

The shared thread pool is guarded by an atomic busy flag (`g_pool_busy`). If a
parallel matrix operation is invoked **reentrantly** (for instance, calling a
matrix op from inside a `mapMat2Parallel` or `initMat2Parallel` callback) or
**concurrently from multiple application threads**, the first caller acquires
the shared pool while nested or concurrent callers execute inline on their own
calling thread. This guarantees:

- No deadlocks on nested calls.
- No thread oversubscription when outer application threads run independent
  matrix calls in parallel.

### Compile-Time Tuning Macros

Every blocking parameter, threading threshold, and pool constant can be
overridden with `-D` flags when building `libmat.a`:

| Macro | Default | Location | Purpose |
| --- | --- | --- | --- |
| `MATMUL_KC` | `384u` | `mat/src/kernels/gemm_kernel.h` | K-dimension cache block (keeps stack `packA` <= 12 KB L1D-resident). |
| `MATMUL_PACKB_MAX_BYTES` | `4 MB` (`4u * 1024u * 1024u`) | `mat/src/kernels/gemm_kernel.h` | Cap on packed-`B` scratch allocation for adaptive `NC` blocking. |
| `MATMUL_THREAD_MIN_WORK` | `1u << 19` (524,288 MACs) | `mat/src/kernels/gemm_kernel.h` | Minimum `M * N * K` work to parallelize GEMM compute. |
| `MATMUL_EPILOGUE_THREAD_MIN_WORK` | `1u << 19` (524,288 elems) | `mat/src/kernels/gemm_kernel.h` | Minimum elements to parallelize standalone clear/scale epilogues. |
| `MATMUL_PACKB_THREAD_MIN_WORK` | `1u << 16` (65,536 elems) | `mat/src/kernels/gemm_kernel.h` | Minimum `kc * nc` elements to parallelize `packB`. |
| `MATMUL_TINY_MAX_WORK` | `4096u` | `mat/src/kernels/gemm_kernel.h` | Maximum `M * N * K` work routed to the pack-free Tiny GEMM fast path (`M > 1 && N > 1`). |
| `MATMUL_GEMV_THREAD_MIN_WORK` | `1u << 19` (524,288 MACs) | `mat/src/kernels/gemm_kernel.h` | Minimum work to parallelize pack-free Row-GEMV (`M == 1`), Col-GEMV (`N == 1`), and batched `Mat3` GEMV paths. |
| `MATMUL_SKINNY_THREAD_MIN_WORK` | `1u << 19` (524,288 MACs) | `mat/src/kernels/gemm_kernel.h` | Minimum `M * N * K` work to route skinny `Mat2` GEMMs (`2 <= M <= 2*MR`, `n_panels >= 4`) to the N-parallel path. |
| `MATMUL_SKINNY_KC` | `256u` | `mat/src/kernels/gemm_kernel.h` | K-dimension cache block in Skinny GEMM N-parallel (keeps stack `pa` + `pb` <= 32 KB L1D-resident). |
| `MAT3_INTRA_SLICE_MIN_WORK` | `1ULL << 27` (~134M MACs) | `mat/src/mat3/mul.c` | Per-slice work threshold to switch `mulMat3`/`gemmMat3` to intra-slice threading. |
| `MAT2_ELEMENTWISE_THREAD_MIN_WORK` | `1u << 19` (524,288 elems) | `mat/src/kernels/ew_kernel.h` | Minimum elements to parallelize `add*`, `subtract*`, `mulElem*`, `axpy*`, `fill*`, disjoint `copy*`, and reductions. |
| `MAT2_INIT_THREAD_MIN_WORK` | `1u << 16` (65,536 elems) | `mat/src/kernels/ew_kernel.h` | Minimum elements to parallelize `initMat2Parallel` / `initMat3Parallel`. |
| `MAT2_MAP_THREAD_MIN_WORK` | `1u << 16` (65,536 elems) | `mat/src/kernels/ew_kernel.h` | Minimum elements to parallelize `mapMat2Parallel` / `mapMat3Parallel`. |
| `MAT2_MAP_BLOCK_THREAD_MIN_WORK` | `1u << 16` (65,536 elems) | `mat/src/kernels/ew_kernel.h` | Minimum elements to parallelize `mapBlockMat{2,3}Parallel` and `mapBlock2Mat{2,3}Parallel`. |
| `MAT2_MAX_THREADS` | `16` | `mat/src/runtime/parallel.c` | Hard upper bound on thread pool size. |
| `MAT2_POOL_SPIN_ITERS` | `4096` | `mat/src/runtime/parallel.c` | Spin iterations before worker/caller sleeps on the condition variable. |
| `MAT2_CACHELINE` | `128` (ARM64) / `64` (other) | `mat/src/runtime/parallel.c` | Cache-line alignment for pool atomics to avoid false sharing. |
| `MAT2_FORCE_RUNTIME_AVX2` | *(unset)* | `mat/src/internal.h` | Keeps runtime-dispatch symbol names when building only `gemm_avx2.c`/`ew_avx2.c` with `/arch:AVX2` on MSVC. |

Example custom rebuild using `EXTRA_CFLAGS` (appends to default `CFLAGS` and
preserves platform flags such as Linux's `-D_POSIX_C_SOURCE=200809L`):

```sh
make clean
make lib EXTRA_CFLAGS="-DMATMUL_KC=256u -DMATMUL_TINY_MAX_WORK=8192u \
  -DMATMUL_GEMV_THREAD_MIN_WORK=262144u -DMAT2_MAX_THREADS=8 \
  -DMAT2_MAP_THREAD_MIN_WORK=32768u"
```

---

## Running Benchmarks

Standard standalone benchmarks (`make bench` excludes `benchmark/compare/`):

```sh
make bench
bin/benchmark/mat2/bench_mul 1024 5            # [n] [iters]
bin/benchmark/mat2/bench_elementwise 4096 5    # [n] [iters]
bin/benchmark/mat3/bench_mul 5                 # [iters]
bin/benchmark/mat3/bench_elementwise 64 512 5  # [batch] [n] [iters]
```

Optional cross-library comparison benchmark (`make bench-compare`) builds
`bin/benchmark/compare/bench_compare` against `lib/libmat.a` without linking
any external BLAS library into `libmat.a`. Supported `COMPARE_ARGS` flags:
`--threads <n|auto|all>`, `--rounds <n>`, `--min-ms <ms>`, and
`--only <all|square|tiny|row_gemv|col_gemv|skinny>`.

```sh
# macOS: auto-enables Apple Accelerate (-framework Accelerate)
make bench-compare
make bench-compare COMPARE_ARGS="--threads 1 --only row_gemv --rounds 5"

# Linux: compare against OpenBLAS (runs standalone libmat-only if unset)
make bench-compare \
  COMPARE_CFLAGS="-DMAT_COMPARE_OPENBLAS" \
  COMPARE_LDLIBS="-lopenblas" \
  COMPARE_ARGS="--threads 1 --only square --rounds 5"

# macOS: override with Homebrew OpenBLAS (or pass empty flags for standalone)
make bench-compare \
  COMPARE_CFLAGS="-DMAT_COMPARE_OPENBLAS -I/opt/homebrew/opt/openblas/include" \
  COMPARE_LDLIBS="-L/opt/homebrew/opt/openblas/lib -lopenblas"
```

> Make tracks `COMPARE_CFLAGS` and `COMPARE_LDLIBS` via a config stamp, so
> switching comparison backends automatically relinks
> `bin/benchmark/compare/bench_compare` without cleaning or rebuilding
> `lib/libmat.a`.

See [Benchmarks.md](Benchmarks.md) for detailed methodology and results.

---

## See Also

- [API.md](API.md) — Complete reference for every public type, function
  signature, stride rule, and aliasing contract.
- [Design.md](Design.md) — Architecture, SIMD microkernels, BLIS blocking,
  epilogue fusion, and shared thread-pool design.
- [Benchmarks.md](Benchmarks.md) — Benchmark suite, hardware methodology, and
  measured throughput.
