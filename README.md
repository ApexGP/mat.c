# mat.c

[![CI](https://github.com/ApexGP/mat.c/actions/workflows/ci.yml/badge.svg)](https://github.com/ApexGP/mat.c/actions/workflows/ci.yml)
[![Benchmarks](https://github.com/ApexGP/mat.c/actions/workflows/bench.yml/badge.svg)](https://github.com/ApexGP/mat.c/actions/workflows/bench.yml)

A small, self-contained 2-D and 3-D (batched) matrix library in C with
hand-written SIMD microkernels for ARM64 (NEON) and x86-64 (AVX2+FMA).

This project was inspired by the video below.

<div align="center">

[![Bilibili](https://img.shields.io/badge/Bilibili-video-FB7299?logo=bilibili&logoColor=white)](https://www.bilibili.com/video/BV1iPnM6NEN1)

[<img src="assets/bv.png" alt="Bilibili video cover" width="480">](https://www.bilibili.com/video/BV1iPnM6NEN1)

</div>

## Features

- **Views, not ownership.** `Mat2` (2-D) and `Mat3` (3-D batched) are explicit-
  stride descriptors. Zero-copy sub-views (`subMat2`/`subMat3`), slices
  (`sliceMat3`), transposes (`transposeMat2`/`transposeMat3`), and arbitrary
  axis permutations (`permuteMat3`) return plain views that compose directly
  with every kernel.
- **Overlap-safe copying & unified initialization.** `copyMat2`/`copyMat3` and
  `copySubMat2`/`copySubMat3` handle disjoint, shifted, in-place square
  transpose, and arbitrarily overlapping views safely. `fillMat2`/`fillMat3`,
  sequential `initMat2`/`initMat3`, and parallel
  `initMat2Parallel`/`initMat3Parallel` initialize any view without touching
  surrounding memory.
- **Optimized GEMM & Batched GEMM.** `mulMat2`/`gemmMat2` and
  `mulMat3`/`gemmMat3` (`C = alpha*A*B + beta*D`, with `[1,N]` and `[B|1,M|1,N]`
  batch+row-bias broadcast fused into the microkernel epilogue) combine
  BLIS-style cache blocking, hand-written SIMD microkernels (ARM64 NEON 8x12,
  x86-64 AVX2+FMA 6x16, portable 4x8 fallback), pack-free bidirectional GEMV
  (`M == 1` / `N == 1`) & Tiny GEMM fast paths, Skinny N-parallel GEMM
  (`2 <= M <= 2*MR`), and a cross-platform shared thread pool with dynamic
  chunking.
- **Elementwise ops, broadcasting & block SIMD mapping.** `add`, `subtract`,
  `mulElem` (out-of-place and in-place), and `axpy` across `Mat2`/`Mat3`
  support row (`[1,N]`), column (`[M,1]`), scalar (`[1,1]`), and `Mat3`
  `batch=1` broadcasting with hand-written NEON and AVX2 fast paths.
  `mapMat{2,3}[Parallel]` run per-element callbacks, while unary and binary
  block callbacks (`mapBlockMat{2,3}[Parallel]`, `mapBlock2Mat{2,3}[Parallel]`)
  feed contiguous slices to caller-supplied SIMD kernels (e.g. exp, GELU, SiLU).
- **Reductions (`reduce.h`).** Full-view (`sum`, `mean`, `max`) and
  strict-`keepdim` axis (`reduceSum`, `reduceMean`, `reduceMax`, `argmax`)
  reductions for `Mat2`/`Mat3` with `double`-precision accumulation,
  deterministic fixed-slot threading, and IEEE-754 `NaN`/`-Inf` semantics.
- **Small dependencies.** `lib/libmat.a` has zero `<math.h>` (`-lm`)
  dependency and needs only libc and platform threads (POSIX pthreads or
  Windows Win32 threads). The SplitMix64 RNG in `vendor/rng` is separate.

## Build

```sh
make           # bin/main (built-in smoke benchmark)
make lib       # lib/libmat.a
make test      # build and run tests/ (bin/test_internal, bin/test_mat, bin/test_mat3)
make sanitize  # build and run tests with ASan + UBSan
make tsan      # build and run tests with ThreadSanitizer
make bench     # bin/benchmark/{mat2,mat3}/bench_{mul,elementwise}
make cdb       # generate compile_commands.json via Bear
make run       # run bin/main
make clean
```

The library supports POSIX (link with `-pthread`) and Windows native threads.

## Quick start

```c
#include <stddef.h>

#include "elementwise.h"
#include "mul.h"

int main(void) {
  float a[4] = {1, 2, 3, 4}, b[4] = {5, 6, 7, 8}, c[4];
  Mat2 A = {2, 2, 2, 1, a}; // rows, cols, row_stride, col_stride, data
  Mat2 B = {2, 2, 2, 1, b};
  Mat2 C = {2, 2, 2, 1, c};

  mulMat2(&C, &A, &B);                     // C = A * B
  gemmMat2(&C, &A, &B, 2.0f, NULL, 0.0f);  // C = 2 * A * B
  addMat2InPlace(&C, &A);                  // C += A
  return 0;
}
```

`mat/include/mul.h` documents the shape/aliasing contract; `docs/` has usage
examples and design notes.

## Layout

``` bash
mat/include/          # public headers: utils.h, mul.h, elementwise.h, reduce.h
mat/src/runtime/      # cross-platform OS primitives & shared thread pool
mat/src/kernels/      # reusable GEMM & 1D elementwise SIMD kernels (NEON/AVX2/scalar)
mat/src/mat2/         # Mat2 view helpers, GEMM, elementwise & reduction drivers
mat/src/mat3/         # Mat3 view helpers, batched GEMM, elementwise & reduction drivers
vendor/rng/           # SplitMix64 RNG (not part of libmat)
vendor/timer/         # cross-platform monotonic timer header (not part of libmat)
tests/                # correctness and concurrency test suite (`make test`)
benchmark/mat2/       # Mat2 benchmarks (`make bench`)
benchmark/mat3/       # Mat3 benchmarks (`make bench`)
docs/                 # usage examples and design notes
.github/workflows/    # multi-platform CI and observational benchmark workflows
main.c                # small benchmark / smoke test
```

## Documentation

- [Usage.md](docs/Usage.md) - toolchains, view composition, end-to-end recipes,
  thread control, and compile-time tuning.
- [API.md](docs/API.md) - complete reference for types, functions, strides, and
  aliasing contracts.
- [Design.md](docs/Design.md) - kernel selection, streaming, epilogue fusion,
  and thread-pool internals.
- [Benchmarks.md](docs/Benchmarks.md) - benchmark suite, methodology, and
  measured performance.

## Notes

- Hand-written NEON (ARM64) and AVX2+FMA (x86-64, selected at compile or
  runtime) microkernels are used automatically, with a portable 4x8 fallback.
- FMA, blocking, and multithreading can change the last bits of a result
  compared with a naive triple loop.
- Formatting is enforced by `.clang-format`.

## TODO

`mat.c` stays focused on zero-dependency (`<math.h>`-free), non-owning C11
numerical primitives; neural-network semantics (owning tensors, autograd,
activations, losses, optimizers) live in the companion `nn.c` layer.

- **P2 — Inference reuse, arbitrary-rank tensors & next-gen CPU kernels**
  - [ ] Add reusable pre-packed weights (`Mat2PackedB`) for repeated inference.
  - [ ] Add arbitrary-rank `MatN` support under `mat/src/matn/`, reusing
        `mat/src/runtime/` and `mat/src/kernels/`.
  - [ ] Explore x86-64 AVX-512 and Apple Silicon AMX/SME (or ARMv8.2+ dot/matrix
        extensions) to push past AVX2/NEON peak throughput.
  - [ ] Replace inline fallback with a shared work queue under high multi-caller
        contention.
- **P3 — Future / on-demand (explicitly deferred)**
  - [ ] Additional dtypes (`FP16`, `BF16`, `INT8`, `FP64`) and heterogeneous
        device backends (`Metal`, `CUDA`) if downstream workloads justify the
        complexity.
