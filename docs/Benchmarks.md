# Benchmarks, Numerical Accuracy & QA

This document describes how to run and interpret the `libmat` benchmark suite,
records verified Apple M5 bare-metal performance baselines alongside
multi-platform CI observational snapshots, defines the IEEE-754 numerical
accuracy model, and documents the testing and quality-assurance workflow.

## 1. Running Benchmarks

### Build and invoke

```sh
make               # builds bin/main (built-in smoke benchmark)
make bench         # builds default benchmark binaries under bin/benchmark/
make bench-compare # optional cross-library GEMM/GEMV suite (not in `make bench`)
```

All default benchmark executables accept optional positional arguments and print
the fastest elapsed time across `iters` runs:

| Binary | Source | CLI Arguments (Defaults) | Workloads Covered |
|---|---|---|---|
| `bin/main` | `main.c` | none (`RUNS = 32`) | `mulMat2` `1024 x 1024`, `mulMat3` `[32, 512, 512]` |
| `bin/benchmark/mat2/bench_mul` | `benchmark/mat2/bench_mul.c` | `[n] [iters]` (`1024`, `5`) | `A * B`, `A * B^T`, `A^T * B`, `A^T * B^T`, fused `beta=1`, `gemm bias [1,N]` |
| `bin/benchmark/mat2/bench_elementwise` | `benchmark/mat2/bench_elementwise.c` | `[n] [iters]` (`2048`, `5`) | `add`/`add_ip`, `axpy`, `fill`, `init`, `copy`/`copy^T`, `map`, `[1,N]`/`[M,1]` bcast, `mapBlock`/`mapBlock2` |
| `bin/benchmark/mat3/bench_mul` | `benchmark/mat3/bench_mul.c` | `[iters]` (`5`) | 3 regimes: BMM `[64,128,128]`, BMM `[32,256,256]`, Linear `[32,64,1024]xW[1]` (+ `bias[1,1,N]`), Large `[3,1024,1024]` |
| `bin/benchmark/mat3/bench_elementwise` | `benchmark/mat3/bench_elementwise.c` | `[batch] [n] [iters]` (`64`, `512`, `5`) | Core `Mat2` ops plus `add bcast B[1]`, `add bcast [1,1,N]`, `mapBlock`, `mapBlock2` |
| `bin/benchmark/compare/bench_compare` | `benchmark/compare/bench_compare.c` | `--threads`, `--rounds`, `--min-ms`, `--only` (`make bench-compare`) | Square, Tiny GEMM, Row/Col-GEMV, Skinny GEMM (median/best vs BLAS) |

**Optional cross-library comparison (`make bench-compare`)**:
`benchmark/compare/bench_compare.c` is excluded from default `make bench` so
`libmat.a` remains zero-dependency. On macOS, `make bench-compare` links Apple
Accelerate (`-DMAT_COMPARE_ACCELERATE -framework Accelerate`) by default;
OpenBLAS is reserved via `-DMAT_COMPARE_OPENBLAS` (`COMPARE_CFLAGS` /
`COMPARE_LDLIBS`), and building without either macro reports timings only. The
comparison fails if a reference difference is non-finite or exceeds tolerance.

Typical baseline commands (using `4096 x 4096` for `Mat2` elementwise so each
64 MB operand exceeds last-level cache and matches `Mat3 [64, 512, 512]`):

```sh
bin/main
bin/benchmark/mat2/bench_mul 1024 10
bin/benchmark/mat2/bench_elementwise 4096 10
bin/benchmark/mat3/bench_mul 10
bin/benchmark/mat3/bench_elementwise 64 512 10
```

### Metric definitions

Timings use `timer_now_ms()` from `vendor/timer/timer.h`
(`clock_gettime(CLOCK_MONOTONIC)` on POSIX; `QueryPerformanceCounter` on
Windows) and report the minimum (`best`) millisecond duration across `iters`.

- **GEMM throughput (`GFLOP/s`)**:
  $$\mathrm{GFLOP/s} = \frac{2 \cdot B \cdot M \cdot N \cdot K}{\text{best\_ms} \times 10^6}$$
  where $B = 1$ for `Mat2` and each multiply-accumulate counts as 2 FLOPs. Note
  that `bench_mul` uses the same $2 B M N K$ formula for `gemmMat{2,3}`
  (`beta = 1`) and fused bias (`[1, N]` / `[1, 1, N]`), so epilogue overhead is
  directly comparable against `mulMat{2,3}`.
- **Elementwise & memory throughput (`GB/s`, decimal $10^9$ B/s)**:
  $$\mathrm{GB/s} = \frac{\text{bytes\_per\_elem} \times \text{total\_elems}}{\text{best\_ms} \times 10^6}$$
  with algorithmic traffic per `float` element defined as:
  - **12 bytes/elem** (`add`, `add inplace`, `axpy`, `subtract`,
    `subtract inplace`, `mulElem`, `mulElem inplace`, `mapBlock2 relu_bwd`): 2
    reads + 1 write ($4 + 4 + 4$ B; in-place ops read and rewrite the
    destination operand).
  - **8 bytes/elem** (`copy`, `copy transpose`, `map sigmoid`, `map sigmoid par`,
    `mapBlock relu par`, `add bcast B[1]`, `add bcast [1,N]`, `add bcast [M,1]`,
    `add bcast [1,1,N]`): 1 read + 1 write ($4 + 4$ B). Broadcast vectors
    (`[1, N]`, `[M, 1]`, `[1, 1, N]`, 16 KB at `4096`) and the `[1, 512, 512]`
    (1 MB) `B[1]` slice remain cache-resident, so DRAM traffic is dominated by
    streaming `A` and writing `C`.
  - **4 bytes/elem** (`fill`, `init`, `init parallel`, and full reductions
    `sum`, `max`): 1 write (or 1 read for reductions; $4$ B). Below
    `MAT2_EW_NT_MIN_WORK` ($2^{23}$ floats = 32 MB/buffer) or on scalar /
    single-threaded NEON paths, write-allocate caches may add
    read-for-ownership (RFO) DRAM fetches; at `>= 8M` floats on multi-threaded
    NEON (32-byte `stnp q, q`) and x86-64 AVX2 (`_mm256_stream_ps` +
    `_mm_sfence()`), pure-write 1-D kernels (`fill`, `clear`, `add`,
    `subtract`, `mulElem`, `scale`, and non-Apple `copy`) bypass RFO via
    non-temporal streaming stores. Axis reductions on `N x N` matrices
    (`reduceSum`, `reduceMax`, `argmax`) account for **`4·(N² + N)` bytes**
    (reading $N^2$ elements and writing $N$ outputs). In all cases, traffic
    reports useful algorithmic bandwidth.

---

## 2. Benchmarking Methodology

- **Warmup and best-of-`iters` selection**: Every binary under `benchmark/`
  runs one unmeasured warmup call before timing. Warmup absorbs lazy
  thread-pool worker creation, OS page faulting, TLB population, and CPU
  frequency ramp-up. Recording the minimum (`best`) duration across `iters`
  filters transient OS scheduler preemptions. (`bin/main` skips a separate
  warmup call and takes the best of `RUNS = 32` iterations.)
- **Working-set sizing for memory benchmarks**: `bench_elementwise` defaults to
  `n = 2048` (16 MB per matrix), which can partially reside in large L3/SLC
  caches. Pass `n = 4096` (64 MB per matrix; 192 MB across `A`, `B`, `C`) to
  measure sustained DRAM bandwidth—matching `Mat3 [64, 512, 512]`
  ($64 \times 512^2 = 16{,}777{,}216$ floats = 64 MB per tensor).
- **Thermal throttling & background-load noise**: Passively cooled laptops
  (such as fanless Apple Silicon notebooks) reduce sustained multi-core NEON
  clocks under continuous GEMM heat load, and background OS daemons introduce
  tail latency. Across sessions, this produces normal variance (for example,
  `mulMat2 1024^2` ranging ~2.93–3.45 ms). Close heavy background apps, leave
  brief cooldown pauses between back-to-back sweeps, and use `iters >= 10` for
  reproducible numbers.
- **Alternating A/B comparisons**: Never run all baseline trials followed by all
  candidate trials—thermal drift biases whichever binary runs second. Instead,
  keep two binaries built and interleave runs with fixed thread count:

  ```sh
  for round in 1 2 3 4 5; do
    echo "=== Round $round (baseline) ==="
    MAT2_NUM_THREADS=10 ./bench_mul_base 1024 10
    echo "=== Round $round (candidate) ==="
    MAT2_NUM_THREADS=10 ./bench_mul_new  1024 10
    sleep 2
  done
  ```

- **Sweeping `MAT2_NUM_THREADS`**: Use `MAT2_NUM_THREADS` to measure scaling
  across performance cores alone (e.g., `1`–`4` on M5) versus full heterogeneous
  P+E execution (`6`–`10`) and verify dynamic atomic chunking balance:

  ```sh
  for t in 1 2 4 6 8 10; do
    echo "--- MAT2_NUM_THREADS=$t ---"
    MAT2_NUM_THREADS=$t bin/benchmark/mat2/bench_mul 1024 10
    MAT2_NUM_THREADS=$t bin/benchmark/mat2/bench_elementwise 4096 10
  done
  ```

---

## 3. Performance Baselines (Apple M5, 10T, `-O3`)

All bare-metal baselines below were measured on the same reference platform
(`Mat2`/`Mat3` GEMM + bias, Skinny GEMM, broadcast `add`, and
`mapBlock`/`mapBlock2` tables report verified P1 results with `iters = 5` /
`rounds = 5`; baseline elementwise `Med / Best` tables retain 3-round `0a2e2b3`
baselines, and Tiny GEMM/GEMV and `subtract` / `mulElem` / reduction tables
were measured at `0a2e2b3`):

- **Hardware**: Apple M5 (`Mac17,3`), 10 cores (4 Performance + 6 Efficiency)
- **OS / Toolchain**: macOS arm64, Apple Clang 21, `-O3` (`-std=c11 -pthread`)
- **Active Kernels**: Hand-written ARM64 NEON `8x12` GEMM microkernel with SIMD
  `packA`/`packB`, fused `[1,N]`/`[1,1,N]` bias epilogue, pack-free Tiny GEMM
  (`M*N*K <= 4096`), Row/Col-GEMV (`>= 2^19` MT), and Skinny GEMM N-parallel
  (`2 <= M <= 2*MR`, `MATMUL_SKINNY_KC = 256`); 4x unrolled NEON elementwise
  (with NumPy-style broadcast), `MatBlock[2]Fn` block-map, and reduction
  kernels with 32-byte `stnp q, q` non-temporal streaming (`>= 8M` for 1-D
  pure-write ops, `>= 4M` for 2-D disjoint transpose); default 10 threads
  (`MAT2_NUM_THREADS` unset)

### `Mat2` GEMM baselines (`1024 x 1024 x 1024`, 10T)

Measured in P1 via `mat2/bench_mul 1024 5` (10T, **Best**):

| Case | Dimensions (`M x N x K`) | Latency (ms, Best) | Throughput (GFLOP/s, Best) | Primary Bottleneck |
|---|---:|---:|---:|---|
| `mulMat2` (`A * B`) | `1024 x 1024 x 1024` | 2.980 | **720.63** | Compute-bound (NEON FMA) |
| `mulMat2` (`A * B^T`) | `1024 x 1024 x 1024` | 2.939 | **730.69** | NEON FMA + SIMD `packB` |
| `mulMat2` (`A^T * B`) | `1024 x 1024 x 1024` | 2.962 | **725.01** | NEON FMA + SIMD `packA` |
| `mulMat2` (`A^T * B^T`) | `1024 x 1024 x 1024` | 2.981 | **720.39** | NEON FMA + SIMD `packA`/`packB` |
| `gemmMat2` (fused `beta=1`) | `1024 x 1024 x 1024` | 3.065 | **700.65** | NEON FMA + fused `D` epilogue |
| `gemmMat2` (`bias [1, N]`) | `1024 x 1024 x 1024` | 2.968 | **723.55** | Zero epilogue overhead vs `A * B` |

### `Mat3` batched GEMM baselines (10T)

Measured in P1 via `mat3/bench_mul 5` (10T, **Best**):

| Case | Shape `[B, M, N, K]` | Parallel Regime | Latency (ms, Best) | Throughput (GFLOP/s, Best) | Primary Bottleneck |
|---|---|---|---:|---:|---|
| Attention BMM | `[64, 128, 128, 64]` | Mode 2: batch-parallel | 0.228 | **588.67** | NEON FMA + short-`K` packing |
| BMM | `[32, 256, 256, 64]` | Mode 2: batch-parallel | 0.401 | **669.42** | NEON FMA + short-`K` packing |
| Broadcast Linear | `[32, 64, 1024, 1024]` (`Bb=1`) | Mode 1: shared `packB` | 5.862 | **732.68** | NEON FMA (shared `B` pack) |
| Large | `[3, 1024, 1024, 1024]` | Mode 3: intra-slice | 9.294 | **693.18** | NEON FMA (bounded L2/SLC) |
| Linear + `bias [1,1,N]` | `[32, 64, 1024, 1024]` (`Bb=1`) | Mode 1: shared `packB` | 5.848 | **734.43** | Zero epilogue overhead vs Linear |

### Tiny GEMM & GEMV vs Apple Accelerate (Apple M5, 10T)

Measured via `make bench-compare` (median latency, 10T), comparing pre-P0
`HEAD` (`6b6a821`) against `0a2e2b3` (`P0`) and Apple Accelerate (speedup
ratios `> 1.0x` mean `0a2e2b3` is faster):

| Case | HEAD (med) | P0 (med) | vs HEAD | vs Accelerate |
|---|---:|---:|---:|---:|
| `xor_l1_4x2x3` (`A*B`) | 46.9 ns | **11.9 ns** | **3.94x** | **1.68x** |
| `xor_l2_4x1x3` (`A*B`) | 48.2 ns | **8.9 ns** | **5.42x** | **2.56x** |
| `sq_4` (`A*B` / `A*B^T`) | 50.5 / 47.4 ns | **9.6 / 12.8 ns** | **5.26x / 3.70x** | **1.93x / 1.73x** |
| `sq_8` (`A*B` / `A*B^T`) | 72.2 / 69.1 ns | **18.9 / 37.1 ns** | **3.82x / 1.86x** | **2.20x / 1.39x** |
| `sq_16` (`A*B` / `A*B^T`) | 187.3 / 195.1 ns | **100.7** / 216.4 ns | **1.86x** / 0.90x | **1.96x** / 0.88x |
| `sq_24` (`A*B` / `A*B^T`) | 265.4 / 261.1 ns | 266.0 / 268.5 ns | 1.00x / 0.97x | — (packed) |
| `row_gemv_32` (`x*W` / `x*W^T`) | 426.5 / 444.9 ns | **55.8 / 40.8 ns** | **7.64x / 10.9x** | 0.58x / **1.24x** |
| `row_gemv_256` (`x*W` / `x*W^T`) | 39.23 / 40.90 us | **2.35 / 2.26 us** | **16.7x / 18.1x** | — |
| `row_gemv_1024` (`x*W` / `x*W^T`) | 253.6 / 233.3 us | **44.24 / 44.23 us** | **5.73x / 5.27x** | — |
| `row_gemv_4096` (`x*W` / `x*W^T`) | 3.932 / 4.568 ms | **706.8 / 547.0 us** | **5.56x / 8.35x** | **1.16x / 1.60x** |
| `col_gemv_32` (`A*x`) | 357.9 ns | **39.4 ns** | **9.08x** | **1.24x** |
| `col_gemv_1024` (`A*x`) | 250.00 us | **37.55 us** | **6.66x** | — |
| `col_gemv_4096` (`A*x`) | 2.332 ms | **517.60 us** | **4.51x** | **1.69x** |

- **Additional intermediate GEMV points & DRAM saturation**: `row_gemv_512`
  dropped `96.16 / 96.56 us` → **`9.98 / 9.77 us`** (**9.64x / 9.88x**) and
  `col_gemv_256` dropped `15.91 us` → **`2.26 us`** (**7.04x**). At `4096`,
  `row_gemv_4096` reaches **95–123 GB/s** and `col_gemv_4096` reaches
  **130 GB/s**, outperforming Apple Accelerate by **1.16–1.69x**.
- **Large-matrix parity & Apple AMX context**: Large GEMM shows zero
  regression—`sq_1024` reaches `662–668 GFLOP/s` median (`720.4–730.7 GFLOP/s`
  best in `mat2/bench_mul`) and `sq_2048` reaches `682–742 GFLOP/s` median
  (`748 GFLOP/s` best). On `1024^2`–`2048^2`, Apple Accelerate dispatches to
  the dedicated Apple AMX hardware matrix coprocessor (`~1950–2140 GFLOP/s`,
  `~2 TFLOP/s`), where portable ARM64 NEON achieves `~0.33–0.39x` of AMX
  throughput.
- **Calibrated dispatch thresholds**: Four-tier empirical sweeps confirmed
  `MATMUL_TINY_MAX_WORK = 4096u` (`sq_16` boundary, handing off cleanly to the
  packed path at `sq_24`) and `MATMUL_GEMV_THREAD_MIN_WORK = 2^19` (2 MB) as
  global optima.

### Skinny GEMM N-Parallel vs 1T & Apple Accelerate (Apple M5, `N=K=1024`)

Measured in P1 via `bench_compare --only skinny --rounds 5` (10T vs 1T and
Apple Accelerate; `BW` is effective operand traffic at 10T median):

| Case (`N=K=1024`) | 1T Med (us) | 1T GF/s | 10T Med / Best (us) | 10T GF/s (Med / Best) | 10T BW (GB/s) | vs 1T | vs Accelerate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `skinny_m2` (`A*B`) | 276.11 | 15.19 | **83.62 / 79.28** | **50.16 / 52.90** | 50.35 | **3.30x** | 0.22x |
| `skinny_m2` (`A*B^T`) | 213.33 | 19.66 | **91.18 / 88.85**\* | **46.00–55.21**\* | 46.2–55.4\* | **2.34–2.76x**\* | **0.82–0.98x**\* |
| `skinny_m4` (`A*B`) | 275.00 | 30.50 | **90.13 / 81.56** | **93.08 / 102.85** | 46.90 | **3.05x** | 0.23x |
| `skinny_m4` (`A*B^T`) | 213.69 | 39.26 | **76.12 / 75.15** | **110.20 / 111.62** | 55.53 | **2.81x** | **1.00x** |
| `skinny_m8` (`A*B`) | 275.50 | 60.90 | **89.56 / 87.97** | **187.33 / 190.71** | 47.56 | **3.08x** | 0.26x |
| `skinny_m8` (`A*B^T`) | 211.08 | 79.48 | **69.60 / 68.77** | **241.05 / 243.96** | 61.20 | **3.03x** | **1.07x** |
| `skinny_m16` (`A*B`) | 398.00 | 84.31 | **98.28 / 96.09** | **341.41 / 349.18** | 44.01 | **4.05x** | 0.23x |
| `skinny_m16` (`A*B^T`) | 339.25 | 98.91 | **96.16 / 92.59** | **348.96 / 362.38** | 44.98 | **3.53x** | **0.79x** |

- `*` On `skinny_m2` (`A*B^T`), the 5-round run reports `91.18 / 88.85 us`
  (`46.00 GF/s`, `46.2 GB/s`, `2.34x` vs 1T, `0.82x` Accelerate), while clean
  runs reach **75.97 us** (**55.21 GF/s**, **55.4 GB/s**, **2.76x** vs 1T,
  **0.98x** Accelerate).
- **N-parallel skinny dispatch (`2 <= M <= 2*MR`, `n_panels >= 4`, work
  `>= 2^19`)**: Standard `gemm_mat2_packed` aligns row chunks to `2*MR` (`16`
  on NEON) and cannot parallelize `M <= 16` along `M`. Partitioning `N` panels
  across workers with `MATMUL_SKINNY_KC = 256` delivers **2.34–4.05x** over 1T
  (peaking at **362.38 GFLOP/s** on `m16`), reaching **0.79–1.07x** Apple
  Accelerate on `A*B^T` (**1.00x** on `m4`, **1.07x** on `m8`) while `A*B`
  runs at `0.22–0.26x` of Accelerate's AMX-accelerated path.

### `Mat2` elementwise, fill, init, copy & map baselines (`4096 x 4096`, 10T)

Working set: $4096 \times 4096 = 16{,}777{,}216$ floats (64 MB per matrix,
exceeding `MAT2_EW_NT_MIN_WORK = 2^23` = 32 MB/buffer).

| Operation | Traffic (B/elem) | Latency (ms, Med / Best) | Bandwidth (GB/s, Med / Best) | Speedup vs Seq | Primary Bottleneck |
|---|---:|---:|---:|---:|---|
| `add` (`addMat2`) | 12 | 1.633 / 1.459 | 123.29 / **137.99** | — | DRAM NT stream (`stnp q, q`) |
| `add inplace` (`addMat2InPlace`) | 12 | 1.511 / 1.459 | 133.24 / **137.99** | — | DRAM RMW (write-allocate) |
| `axpy` (`axpyMat2`) | 12 | 1.484 / 1.470 | 135.66 / **136.96** | — | DRAM RMW (write-allocate) |
| `fill` (`fillMat2`) | 4 | 0.469 / 0.459 | 143.09 / **146.21** | — | DRAM NT write (`stnp q, q`) |
| `init` (`initMat2`, seq) | 4 | 8.498 / 8.409 | 7.90 / 7.98 | 1.0x | 1T indirect callback |
| `init parallel` (`initMat2Parallel`) | 4 | 1.592 / 1.422 | 42.15 / 47.19 | 5.3–5.9x | MT indirect callback |
| `copy` (`copyMat2`) | 8 | 0.953 / 0.939 | 140.84 / **142.94** | — | `libsystem memcpy` |
| `copy transpose` (`copyMat2` `A^T`) | 8 | 1.412 / 1.378 | 95.06 / **97.40** | — | NEON 4x4 + 128B NT |
| `map sigmoid` (`mapMat2`, seq) | 8 | 23.452 / 23.450 | 5.72 / 5.72 | 1.0x | 1T `expf(-x)` latency |
| `map sigmoid par` (`mapMat2Parallel`) | 8 | 3.939 / 3.936 | 34.07 / 34.10 | 6.0x | MT scalar `expf(-x)` |

#### Cache-resident `Mat2` (`2048 x 2048`, 16 MB/buf, 10T)

Below `MAT2_EW_NT_MIN_WORK` (32 MB/buf), 1-D ops keep write-allocate stores to
preserve L2/SLC locality, while disjoint `copy transpose` (`>= 4M`) uses NT
stores:

| Operation | Traffic (B/elem) | Latency (ms, Med / Best) | Bandwidth (GB/s, Med / Best) | Store Path / Speedup |
|---|---:|---:|---:|---|
| `add` | 12 | 0.355 / 0.345 | 141.78 / **145.89** | Write-allocate (L2/SLC) |
| `add inplace` | 12 | 0.213 / 0.206 | 236.30 / **244.33** | Write-allocate (L2/SLC) |
| `axpy` | 12 | 0.223 / 0.196 | 225.70 / **256.79** | Write-allocate (L2/SLC) |
| `fill` | 4 | 0.143 / 0.125 | 117.32 / **134.22** | Write-allocate (L2/SLC) |
| `init` (seq) | 4 | 3.264 / 3.257 | 5.14 / 5.15 | 1.0x baseline |
| `init parallel` | 4 | 0.454 / 0.450 | 36.95 / 37.28 | 7.2x vs seq |
| `copy` | 8 | 0.254 / 0.177 | 132.10 / **189.57** | `libsystem memcpy` |
| `copy transpose` | 8 | 0.318 / 0.199 | 105.52 / **168.62** | NEON 4x4 + NT (`>= 4M`) |
| `map sigmoid` (seq) | 8 | 6.528 / 6.510 | 5.14 / 5.15 | 1.0x baseline |
| `map sigmoid par` | 8 | 1.009 / 0.997 | 33.26 / 33.66 | 6.5x vs seq |

### `Mat3` elementwise, fill, init, copy & map baselines (`[64, 512, 512]`, 10T)

Working set: $64 \times 512 \times 512 = 16{,}777{,}216$ floats (64 MB per
tensor, exceeding `MAT2_EW_NT_MIN_WORK = 2^23` = 32 MB/buffer).

| Operation | Traffic (B/elem) | Latency (ms, Med / Best) | Bandwidth (GB/s, Med / Best) | Speedup vs Seq | Primary Bottleneck |
|---|---:|---:|---:|---:|---|
| `add` (`addMat3`) | 12 | 1.505 / 1.463 | 133.77 / **137.61** | — | DRAM NT stream (`stnp q, q`) |
| `add inplace` (`addMat3InPlace`) | 12 | 1.517 / 1.479 | 132.71 / **136.12** | — | DRAM RMW (write-allocate) |
| `axpy` (`axpyMat3`) | 12 | 1.489 / 1.476 | 135.21 / **136.40** | — | DRAM RMW (write-allocate) |
| `add bcast B[1]` (`addMat3`, `Bb=1`) | 8 | 0.958 / 0.940 | 140.10 / **142.78** | — | L2/SLC `B[0]` + NT stream |
| `fill` (`fillMat3`) | 4 | 0.440 / 0.431 | 152.52 / **155.71** | — | DRAM NT write (`stnp q, q`) |
| `init` (`initMat3`, seq) | 4 | 11.169 / 9.126 | 6.01 / 7.35 | 1.0x | 1T 3-D indirect callback |
| `init parallel` (`initMat3Parallel`) | 4 | 1.660 / 1.655 | 40.43 / 40.55 | 5.5–6.7x | MT 3-D indirect callback |
| `copy` (`copyMat3`) | 8 | 0.962 / 0.953 | 139.52 / **140.84** | — | Flat contiguous `memcpy` |
| `copy transpose` (`copyMat3` `A^T`) | 8 | 1.233 / 1.218 | 108.85 / **110.20** | — | Batch NEON 4x4 + 128B NT |
| `map sigmoid` (`mapMat3`, seq) | 8 | 25.377 / 25.317 | 5.29 / 5.30 | 1.0x | 1T `expf(-x)` latency |
| `map sigmoid par` (`mapMat3Parallel`) | 8 | 4.423 / 4.418 | 30.35 / 30.38 | 5.7x | MT scalar `expf(-x)` |

#### Specialized aspect-ratio & packed-batch shapes (P2.5, 10T)

| Shape | Operation | Bandwidth (GB/s, Med / Best) | Active Optimization |
|---|---|---:|---|
| `Mat2 [8, 262144]` | `addMat2InPlace` | 344.7 / **349.5** | `min_chunk = 1` (`cols >= 128`; 2.44x vs 1T) |
| `Mat2 [8, 262144]` | `axpyMat2` | 354.5 / **364.7** | `min_chunk = 1` (`cols >= 128`; 2.51x vs 1T) |
| `Mat2 [262144, 7]` | `addMat2InPlace` | 333.6 / **344.1** | Compact 1-D flattening |
| `Mat2 [262144, 7]` | `axpyMat2` | 333.6 / **379.7** | Compact 1-D flattening |
| `Mat3 [65536, 16, 8]` | `addMat3` | 142.6 / **145.1** | Cross-batch 1-D flattening + NT (32 MB/buf) |
| `Mat3 [65536, 16, 8]` | `fillMat3` | 124.3 / **151.2** | Cross-batch 1-D flattening + NT (32 MB/buf) |

### Subtract, Hadamard & Reduction baselines (`4096 x 4096`, 10T)

Measured at `0a2e2b3` on Apple M5 (10T, `-O3`, 64 MB/buf, **Best**):

| Operation | Traffic | Latency (ms, Best) | Bandwidth (GB/s, Best) | Primary Path |
|---|---|---:|---:|---|
| `subtractMat2` | 12 B/e | 1.457 | **138.18** | DRAM NT stream (`stnp q, q`) |
| `subtractMat2InPlace` | 12 B/e | 1.462 | **137.71** | DRAM RMW (write-allocate) |
| `mulElemMat2` | 12 B/e | 1.438 | **140.00** | DRAM NT stream (`stnp q, q`) |
| `mulElemMat2InPlace` | 12 B/e | 1.488 | **135.30** | DRAM RMW (write-allocate) |
| `sumMat2` | 4 B/e | 0.499 | **134.49** | Multi-slot NEON (`float64` acc) |
| `maxMat2` | 4 B/e | 0.492 | **136.40** | Multi-slot NEON (NaN-safe) |
| `reduceSumMat2 (axis=0)` | `4·(N²+N)` B | 0.775 | **86.61** | Column-tiled NEON (`float64` acc) |
| `reduceSumMat2 (axis=1)` | `4·(N²+N)` B | 0.445 | **150.84** | Row-contiguous NEON (`float64` acc) |
| `reduceMaxMat2 (axis=0)` | `4·(N²+N)` B | 0.655 | **102.48** | Column-tiled NEON max |
| `reduceMaxMat2 (axis=1)` | `4·(N²+N)` B | 0.444 | **151.18** | Row-contiguous NEON max |
| `argmaxMat2 (axis=0)` | `4·(N²+N)` B | 0.770 | **87.18** | Column-tiled NEON argmax |
| `argmaxMat2 (axis=1)` | `4·(N²+N)` B | 0.447 | **150.17** | Row-contiguous NEON argmax |

### Broadcast & Block-Map baselines (`64 MB/buf`, 10T)

Measured in P1 on Apple M5 (10T, `-O3`, `iters = 5`, **Best**) via
`mat2/bench_elementwise 4096 5` (`4096 x 4096`) and
`mat3/bench_elementwise 64 512 5` (`[64, 512, 512]`):

| Shape | Operation | Traffic | Latency (ms, Best) | Bandwidth (GB/s, Best) | Primary Path |
|---|---|---:|---:|---:|---|
| `Mat2 [4096, 4096]` | `add bcast [1, N]` | 8 B/e | 0.934 | **143.70** | L1D row vec + NEON NT stream |
| `Mat2 [4096, 4096]` | `add bcast [M, 1]` | 8 B/e | 0.946 | **141.88** | Scalar-bcast NEON + NT stream |
| `Mat2 [4096, 4096]` | `mapBlock relu par` | 8 B/e | 1.128 | **118.99** | MT contiguous chunk `MatBlockFn` |
| `Mat2 [4096, 4096]` | `mapBlock2 relu_bwd` | 12 B/e | 1.628 | **123.66** | MT binary chunk `MatBlock2Fn` |
| `Mat3 [64, 512, 512]` | `add bcast [1, 1, N]` | 8 B/e | 0.936 | **143.40** | L1D row vec + NEON NT stream |
| `Mat3 [64, 512, 512]` | `mapBlock relu par` | 8 B/e | 1.115 | **120.37** | MT contiguous chunk `MatBlockFn` |
| `Mat3 [64, 512, 512]` | `mapBlock2 relu_bwd` | 12 B/e | 2.049 | **98.26** | MT binary chunk `MatBlock2Fn` |

- **DRAM-saturated broadcast & vectorized callbacks**: 1-D broadcast `add`
  (`[1, N]`, `[M, 1]`, `[1, 1, N]`) sustains **141.88–143.70 GB/s**, matching
  contiguous `copy` (`142.94 GB/s`) via L1D broadcast reuse and NT streaming.
  Contiguous-chunk `mapBlock` / `mapBlock2` callbacks sustain
  **98.26–123.66 GB/s** (**3.5–4.0x** over scalar `mapMat{2,3}Parallel`),
  removing per-element indirect call overhead for user activations and backward
  passes.

### Multi-platform CI observational snapshots (`8be9720`)

Snapshots from GitHub Actions on commit `8be9720` (`CI` Run `#52937059577`, 7/7
PASS; `Benchmarks` Run `#52937059538`, 4/4 PASS; `mat2_gemm_n=1024`,
`mat2_ew_n=2048`, `mat3_ew=[64, 512, 512]`, `iters=5`). Cloud VM figures are
observational due to shared-host jitter and differing runner silicon (AMD EPYC
9V45 on Linux x86-64, AMD EPYC 9V74 on Windows MSVC, ARM Neoverse-N2 on Linux
ARM64, and virtualized Apple M1 on macOS ARM64).

#### Runner environment

| Platform | CPU | Threads | Compiler |
|---|---|---:|---|
| **Linux x86-64** (`ubuntu-latest`) | AMD EPYC 9V45 | 4 | GCC 15.2.0 |
| **Windows MSVC** (`windows-latest`) | AMD EPYC 9V74 | 2 (2P / 4L) | MSVC 19.52 |
| **Linux ARM64** (`ubuntu-24.04-arm`) | ARM Neoverse-N2 | 4 | GCC 13.3.0 |
| **macOS ARM64 VM** (`macos-latest`) | Apple M1 (Virtual) | 3 | Apple Clang 21.0 |

#### GEMM throughput (GFLOP/s)

| Case | Linux x86-64 (4T) | Windows MSVC (2T) | Linux ARM64 (4T) | macOS ARM64 VM (3T) |
|---|---:|---:|---:|---:|
| `Mat2` `A * B` (`1024^2`) | **237.43** | 204.19 | 125.93\* | 198.42 |
| `Mat2` `A * B^T` (`1024^2`) | **237.68** | 188.33 | 157.71 | 200.85 |
| `Mat2` `A^T * B` (`1024^2`) | **227.11** | 192.44 | 179.73 | 185.06 |
| `Mat2` `A^T * B^T` (`1024^2`) | **239.60** | 119.14\* | 180.41 | 197.67 |
| `Mat2` `gemm fused beta=1` | **225.82** | 168.60 | 180.34 | 209.92 |
| `Mat2` `gemm bias [1,N]` | **240.02** | 177.72 | 181.24 | 202.84 |
| `Mat3` BMM `[64,128,128,64]` | **233.97** | 102.45 | 109.86 | 208.74 |
| `Mat3` BMM `[32,256,256,64]` | **253.49** | 140.01 | 160.21 | 220.03 |
| `Mat3` Linear `[32,64,1024,1024]` | **250.05** | 149.35 | 183.64 | 167.73\* |
| `Mat3` Large `[3,1024,1024,1024]` | **233.91** | 176.60 | 180.41 | 152.56 |
| `Mat3` `Linear + bias [1,1,N]` | **249.18** | 178.93 | 182.78 | 208.28 |

#### `Mat2` `2048 x 2048` elementwise bandwidth (GB/s, 16 MB/buf)

| Operation | Linux x86-64 (4T) | Windows MSVC (2T) | Linux ARM64 (4T) | macOS ARM64 VM (3T) |
|---|---:|---:|---:|---:|
| `add` | 82.68 | 62.46 | **192.35** | 47.44 |
| `add inplace` | 213.50 | 141.58 | **231.16** | 57.72 |
| `axpy` | **213.31** | 158.03 | 168.77 | 58.25 |
| `fill` | 186.03 | 159.33 | **213.28** | 52.92 |
| `init` (seq) | 2.84 | 2.91 | 2.25 | **2.95** |
| `init parallel` | 8.51 | 5.81 | **16.10** | 6.15 |
| `copy` | 171.33 | 57.09 | **235.92** | 52.59 |
| `copy transpose` | 66.95 | 49.24 | **79.06** | 25.73 |
| `map sigmoid` (seq) | **3.08** | 2.42 | 1.97 | 2.87 |
| `map sigmoid par` | 6.57 | 3.87 | **7.82** | 6.15 |
| `add bcast [1,N]` | 153.56 | 52.63 | **224.36** | 56.21 |
| `add bcast [M,1]` | 172.10 | 80.27 | **240.89** | 57.16 |
| `mapBlock relu par` | 180.25 | 69.98 | **212.85** | 51.23 |
| `mapBlock2 relu_bwd` | **91.31** | 39.15 | 73.59 | 45.02 |

#### `Mat3` `[64, 512, 512]` elementwise bandwidth (GB/s, 64 MB/buf)

| Operation | Linux x86-64 (4T) | Windows MSVC (2T) | Linux ARM64 (4T) | macOS ARM64 VM (3T) |
|---|---:|---:|---:|---:|
| `add` | 60.42 | 55.12 | **129.63** | 50.43 |
| `add inplace` | 75.97 | 69.45 | **188.31** | 49.44 |
| `axpy` | 75.32 | 69.32 | **207.98** | 49.21 |
| `add bcast B[1]` | 59.60 | 54.56 | **134.58** | 49.24 |
| `fill` | 43.15 | 28.29 | **215.19** | 55.37 |
| `init` (seq) | 2.79 | 2.16 | **3.98** | 2.74 |
| `init parallel` | 8.27 | 4.17 | **15.82** | 6.18 |
| `copy` | 64.24 | 54.94 | **162.49** | 44.53 |
| `copy transpose` | 36.51 | 24.77 | **74.37** | 34.49 |
| `map sigmoid` (seq) | **3.35** | 2.39 | 1.96 | 2.48 |
| `map sigmoid par` | 6.77 | 3.89 | **7.85** | 7.38 |
| `add bcast [1,1,N]` | 60.15 | 54.03 | **152.36** | 52.16 |
| `mapBlock relu par` | 43.91 | 43.12 | **173.77** | 52.88 |
| `mapBlock2 relu_bwd` | 46.80 | 38.57 | **73.73** | 38.42 |

- **Zero-overhead cross-platform bias fusion**: `gemm bias [1,N]` matches or
  beats unfused GEMM across runners (`240.02` vs `237.43 GFLOP/s` `A * B` on
  Linux x86-64, `181.24` vs `180.41` `A^T * B^T` on Linux ARM64, `202.84` vs
  `198.42` `A * B` on macOS M1 VM, `177.72` on 2T MSVC);
  `Linear + bias [1,1,N]` stays at parity with `Linear` (`249.18` vs `250.05`
  on x86-64, `182.78` vs `183.64` on ARM64, `178.93` on MSVC, `208.28` on macOS
  M1 VM).
- **Broadcast & `mapBlock` bandwidth**: `add bcast` (`[1,N]`, `[M,1]`,
  `[1,1,N]`) tracks `copy` / `add` across every target, peaking at
  **224.36–240.89 GB/s** (`Mat2`) and **152.36 GB/s** (`Mat3`) on Neoverse-N2
  and **153.56–172.10 GB/s** (`Mat2`) / **60.15 GB/s** (`Mat3`) on EPYC 9V45.
  `mapBlock relu par` reaches **180.25 / 212.85 GB/s** (`Mat2`) and
  **173.77 GB/s** (`Mat3`, Neoverse-N2), while `mapBlock2 relu_bwd` sustains
  **38.42–91.31 GB/s** across all four runners.
- **Shared-VM jitter (`*`)**: Transient noisy-neighbor or frequency-ramp spikes
  affect isolated rows—most notably Windows MSVC `A^T * B^T` (`119.14 GFLOP/s`
  vs `188.33–204.19` on sibling layouts), Linux ARM64 `A * B` (`125.93` vs
  `179.73–181.24`), and macOS VM `Linear` (`167.73` vs `208.28` with bias). Use
  bare-metal alternating A/B runs (Section 2) for strict regression gating.

### Optimization milestones

| Commit | Change | Key Verified Impact |
|---|---|---|
| `6c31325` (P0) | SIMD register transpose, aligned NT streaming, parallel in-place transpose | `Mat3 copy^T`: Linux x86-64 **2.6x** (10.6→28.4 GB/s), ARM64 **1.9x** (38.3→73.8), MSVC **1.75x** (16.8→29.5) |
| `81ec20e` (P1) | AVX2 `packA`/`packB`, prefetching, edge `vzeroupper` fix | Linux x86-64 `Mat2 1024^2` hit **228.9–248.8 GFLOP/s** (`NN/NT/TN` `< 1%`); `Mat3` BMM up to **255.5** |
| `7d3e4c8` (P1.5) | Single-step MSVC AVX2 `6x16` loop eliminating 40 YMM spills | Windows MSVC (EPYC 9V74) rose `103–109` → **182.0–207.3 GFLOP/s** (`A*B` +87.8%), matching 4T GCC |
| `efe60bb` (P2) | Architecture-aware 1-D NT streaming (`>= 8M` floats) for pure-write ops | M5 `fill` rose `~90` → **146.2** (`Mat2`) / **155.7 GB/s** (`Mat3`); `add` matched `add inplace` (~138 GB/s) |
| `0a2ca2d` (P2.5) | Uniform `2^22` transpose NT, `min_chunk=1` wide rows, 1-D flattening | x86-64 `Mat2 copy^T` hit **70.55** / **66.95 GB/s**; M5 special shapes hit **349.5–379.7** (`Mat2`) & **151.2** (`Mat3`) |
| `0a2e2b3` (P0) | Compare bench, pack-free Tiny GEMM & Row/Col-GEMV, `subtract`/`mulElem`, reductions | M5: Tiny **1.9–5.4x**, GEMV **4.5–18.1x** (up to **2.56x** / **1.69x** vs Accelerate), `sub`/`mulElem` **135–140**, `reduce` **87–151 GB/s** |
| `8be9720` (P1) | NumPy elementwise broadcast, `MatBlock`/`MatBlock2`, GEMM bias `[1,N]`/`[1,1,N]`, Skinny GEMM N-parallel | M5: bcast `add` **141.9–143.7**, `mapBlock` **98.3–123.7 GB/s**; bias **723.6/734.4 GF/s** (0% overhead); Skinny **2.3–4.1x** vs 1T (**1.07x** Accel) |

### Roofline takeaways

1. **Compute-bound (NEON & AVX2 FMA) & low-latency small/GEMV/skinny fast paths**:
   `packA` (`<= 12 KB`) stays L1D-resident and `packB` (`<= 4 MB`) fits shared
   L2/SLC. Dedicated SIMD `packA`/`packB` eliminate transpose stalls, and
   zero-spill microkernels (NEON `8x12`, AVX2 `6x16` with single-step MSVC
   unroll) keep `NN/NT/TN/TT`, fused `beta=1`, and broadcast bias (`[1, N]` /
   `[1, 1, N]` via `d_rs = 0`) throughput tightly clustered (`723.6` / `734.4
   GFLOP/s` with zero epilogue overhead). For tiny shapes (`M*N*K <= 4096`) and
   Row/Col-GEMV, pack-free fast paths bypass BLIS packing and pool overhead
   (1.9–18.1x speedups, 95–130 GB/s at `4096`); for skinny GEMM (`2 <= M <=
   2*MR`), N-parallel panel partitioning scales **2.34–4.05x** over 1T and
   reaches **1.07x** Apple Accelerate on `A*B^T`.
2. **Memory-bandwidth-bound (NT streaming, broadcast, reductions & flattening)**:
   Above threshold, pure-write ops (`add`, `subtract`, `mulElem`, `scale`,
   `fill`, `clear`, and NumPy-style broadcast variants) bypass DRAM
   write-allocate RFO via 32B NEON `stnp q, q` or AVX2 `_mm256_stream_ps` +
   `_mm_sfence()`, bringing out-of-place binary ops to parity with in-place RMW
   (~135–140 GB/s), driving 1-D broadcast `add` to **141.9–143.7 GB/s**, and
   saturating write bandwidth on `fill`; below threshold, normal stores
   preserve L2/SLC residency. Row-contiguous `axis=1` reductions saturate DRAM
   read bandwidth (~150–151 GB/s), while column-tiled `axis=0` reductions
   sustain 87–102 GB/s. Compact 1-D flattening and
   `min_chunk = (cols >= 128 ? 1 : 16)` prevent thread underutilization on
   extreme aspect ratios and packed small-slice batches.
3. **Callback & transcendental compute-bound**: Sequential `init` (indirect
   call per element) and `map sigmoid` (`expf(-x)` latency) are instruction-
   rather than DRAM-bound; shared-pool parallel dispatch delivers **5.3–7.2x**
   speedups across `Mat2` and `Mat3`. For custom activations and backward
   passes, contiguous-block `mapBlock` / `mapBlock2` amortize callback overhead
   and enable auto-vectorization, reaching **98.3–123.7 GB/s**.

#### NT streaming threshold policy

| Kernel Class | Threshold Macro | Default | Platform Gate |
|---|---|---|---|
| Disjoint 2-D `copy transpose` | `MAT2_TRANSPOSE_NT_MIN_WORK` | `2^22` (4M floats / 16 MB) | Uniform across SIMD platforms (`total_work >= threshold`) |
| 1-D pure-write (`add`, `subtract`, `mulElem`, `scale`, `fill`, `clear`, bcast) | `MAT2_EW_NT_MIN_WORK` | `2^23` (8M floats / 32 MB) | Multi-threaded NEON (`> 1T`); all x86-64 AVX2 |
| 1-D contiguous `copy` | `MAT2_EW_COPY_NT_MIN_WORK` | `2^23` (non-Apple) / `UINT64_MAX` | Disabled on Apple (`libsystem memcpy`); else matches `MAT2_EW_NT_MIN_WORK` |
| Non-packed 3-D per-slice floor | `MAT2_EW_SLICE_NT_MIN_ELEMS` | `4096` floats / slice | Guards non-packed/broadcast `Mat3`; packed 3-D flattens to 1-D |

---

## 4. Numerical Accuracy & Precision Model

### Why `float32` GEMM differs in the last bits from a naive triple loop

`mulMat{2,3}` and `gemmMat{2,3}` perform IEEE-754 binary32 arithmetic, so
results can differ from a scalar `for i, j, k` reference in the least
significant bits for three structural reasons:

1. **Fused Multiply-Add (FMA) single rounding**: Both ARM64 NEON
   (`vfmaq_laneq_f32`) and x86-64 AVX2+FMA (`_mm256_fmadd_ps`) evaluate
   $a \cdot b + c$ with one rounding instead of two
   ($\mathrm{fl}(\mathrm{fl}(a \cdot b) + c)$). Single rounding generally
   improves accuracy but changes tie-breaking ULPs relative to unfused code.
2. **`KC` cache blocking, `alpha` folding, and fused epilogue order**:
   - The inner dimension `K` is split into blocks of `MATMUL_KC = 384` (or
     `MAT3_BATCH_KC = 256` in `Mat3` Mode 2 batch-parallel), and microkernels
     unroll `K` by 4 (NEON and GCC/Clang AVX2; single-step on MSVC AVX2 to
     avoid register spills).
   - `alpha` is folded into `packA` once before accumulation rather than
     multiplying the final dot product.
   - On the first `K`-block (`pc == 0`), the fused epilogue adds `beta * D` via
     FMA directly during tile write-back; subsequent `pc > 0` blocks load `C`,
     add the `kc` partial sum, and store back in `float32`. Because
     floating-point addition is non-associative, grouping summation by `KC`
     changes rounding order.
3. **Multi-threaded partitioning & ISA/mode dispatch**: Row strips are
   dynamically partitioned across worker threads in chunks aligned to `2 * MR`
   (or `N` panels with `MATMUL_SKINNY_KC = 256` on Skinny GEMM). Each output
   element $C_{ij}$ is still computed by a single thread within each `pc` pass
   (avoiding nondeterministic cross-thread reduction races), but switching ISA
   microkernels (NEON `8x12` vs AVX2 `6x16` vs scalar `4x8`) or switching
   `Mat3`/skinny parallel modes (`KC = 256` vs `MATMUL_KC = 384`) changes
   blocking boundaries and FMA contraction.

### Higham per-element backward-error verification bound

The precision tests (`test_gemm_precision` in `tests/test_mat.c` and
`test_gemm3_precision` in `tests/test_mat3.c`) compare every checked `float32`
output against a `double` (`float64`) reference using the standard Higham
componentwise backward-error bound:

$$|\mathrm{got}_{ij} - \mathrm{ref}_{ij}| \le (K + 4)\,\mathrm{FLT\_EPSILON}\,\Big(|\alpha|\,(|A|\,|B|)_{ij} + |\beta|\,|D_{ij}|\Big) + 4\,\mathrm{FLT\_MIN}$$

where:

- $\mathrm{ref}_{ij}$ and $(|A|\,|B|)_{ij} = \sum_{k=0}^{K-1} |A_{ik}|\,|B_{kj}|$
  are accumulated in `double`,
- $\mathrm{FLT\_EPSILON} = 2^{-23} \approx 1.192 \times 10^{-7}$,
- $\mathrm{FLT\_MIN} = 2^{-126} \approx 1.175 \times 10^{-38}$ (protects
  near-underflow tests such as $A, B \in [-10^{-18}, 10^{-18}]$).

Why this bound is strictly better than fixed absolute or naive relative
tolerances:

- **Large magnitudes & positive-only $O(K)$ growth**: With entries in
  $[\pm 10^3]$–$[\pm 10^5]$ or all-positive $[500, 1500]$ across $K > 384$,
  partial sums grow as $O(K \cdot \|A\|\,\|B\|)$, so fixed absolute tolerances
  break immediately. Scaling by $(K + 4)\,\mathrm{FLT\_EPSILON}\,(|A||B|)_{ij}$
  tracks true binary32 ULP growth accurately.
- **Catastrophic cancellation**: When large opposite-sign products cancel—both
  across adjacent $k$ pairs and across the `MATMUL_KC = 384` `pc`-block
  boundary ($k < K/2$ vs $k \ge K/2$ with $\pm 10^4$ terms plus $O(1)$
  perturbation)—the exact result $|\mathrm{ref}_{ij}|$ is tiny while
  intermediate sums are $O(10^8)$. A naive relative check
  $c \cdot |\mathrm{ref}_{ij}|$ would falsely fail valid IEEE-754 arithmetic;
  Higham's bound scales with $(|A||B|)_{ij}$ and matches the true condition
  number of the inner product.

### Exactness & IEEE-754 preservation guarantees

- **Bit-exact integer GEMM ($\le 2^{24}$)**: Every integer with magnitude
  $\le 2^{24} = 16{,}777{,}216$ is exact in IEEE-754 `float32`. Both
  `test_mat.c` and `test_mat3.c` verify bit-exact equality
  (`got == (float)ref`) across multi-`pc` passes (`K = 400 > MATMUL_KC`), fused
  `D`, and in-place transposed `D == C` using integer operands whose maximum
  intermediate magnitude stays below $2.41 \times 10^6 < 2^{24}$.
- **IEEE-754 bit preservation in `fill` and `copy`**: `fillMat{2,3}`,
  `copyMat{2,3}`, and `copySubMat{2,3}` preserve exact bit representations—
  including `-0.0f` (sign bit), `NAN` (including explicit quiet NaN payloads
  `0x7FC12345` / `0xFFC54321` in both `copyMat2` and `copyMat3`), `±INFINITY`,
  and subnormals (`FLT_TRUE_MIN`, `±1e-40f`)—across contiguous, padded,
  SIMD-transposed (both normal and non-temporal paths), permuted, and
  overlapping paths.
- **Bit-exact parallel determinism for `init`, `map` & `mapBlock`**:
  `initMat{2,3}Parallel`, `mapMat{2,3}Parallel`, `mapBlockMat{2,3}Parallel`,
  and `mapBlock2Mat{2,3}Parallel` match their sequential counterparts
  bit-for-bit (for deterministic callbacks).
- **NaN-safe GEMM short-circuits**:
  - `beta == 0` or `D == NULL`: the microkernel overwrites `C` on `pc == 0`
    without reading pre-existing `C` (verified with `NAN`-filled `C`).
  - `alpha == 0` or `K == 0`: skips `A` and `B` completely and dispatches
    directly to `clearMat` / `scaleMat` (`C = beta * D`), verified with
    `NAN`-filled `A` and `B`.

---

## 5. Testing & Quality Assurance Suite

### Test binaries (`make test`)

| Target | Source | Role |
|---|---|---|
| `bin/test_copy_failure` | `tests/test_copy_failure.c` | Atomic OOM on snapshot copies (`Mat2`/`Mat3`), parallel slice reuse, allocation-free transpose |
| `bin/test_internal` | `tests/test_internal.c` | Private arithmetic invariants, SIMD `packA`/`packB`, `packB` allocation, init order, sum boundaries |
| `bin/test_mat` | `tests/test_mat.c` | `Mat2` GEMM/Tiny/GEMV/Skinny, bias, Higham precision, bcast/NT/block-map, reductions, concurrency |
| `bin/test_mat3` | `tests/test_mat3.c` | `Mat3` views, batched GEMM/bias/Tiny/GEMV, bcast/NT/block-map, reductions, concurrency |
| `cpp17_check` (manual/CI) | `tests/test_cpp17.cpp` | C++17 `extern "C"` headers (`reduce.h`, `MatBlock[2]Fn`, bcast, bias) and `lib/libmat.a` linkage |

#### Coverage by category

| Category | Suite | Key Coverage & Representative Tests |
|---|---|---|
| **Mat2 GEMM & Epilogue** | `test_mat` | 14 shapes, AVX2 `pad=0` edges, fused `D`/bias, strides, NaN guards, `test_tiny_and_gemv2`, `test_gemm2_bias_and_skinny`, `test_gemm2_same_view_degenerate`. |
| **Mat3 Views & Batched GEMM** | `test_mat3` | `sliceMat3`/`transposeMat3`/`permuteMat3`, Mode 1/2/3 (`K>KC`, `N>NC`), AVX2 edges, `test_tiny_and_gemv3`, `test_gemm3_bias`, `test_gemm3_same_view_degenerate`. |
| **Numerical Precision (Higham)** | `test_mat`, `test_mat3` | Multi-`pc`/`jc` (`K=405, 805`, `N=2800`), `±1e5` scale, `O(K)` positive growth, cancellation, underflow, bit-exact ints (`<= 2^24`), `1024^3` sampled checks. |
| **Elementwise & NT Streaming** | `test_mat`, `test_mat3` | `subtract`/`mulElem` (`test_sub_mul_elem{2,3}`), `>= 8M` NT (`test_large_nt_streaming{2,3}`), wide/tall flattening (`test_ew2_wide_and_tall_flat`, `test_wide_short_inplace3`), packed batch NT (`test_large_batch_packed_nt3`), non-packed floor (`test_small_slice_nonpacked_bcast3`). |
| **Broadcast & Block-Map (P1)** | `test_mat`, `test_mat3` | NumPy broadcast (`add`/`sub`/`mulElem`/`axpy`/`map`) and `MatBlock`/`MatBlock2` (seq/par, in-place, strided) via `test_ew2_broadcast`, `test_ew3_broadcast`, `test_map_block2`, `test_map_block3`. |
| **Reductions (Full & Axis)** | `test_mat`, `test_mat3` | Full `sum`/`mean`/`max` and axis `reduceSum`/`reduceMean`/`reduceMax`/`argmax` (keepdim, NaN propagation, first-NaN tie-break, strided/tall MT) via `test_reduce{2,3}`. |
| **Copy, Transpose & IEEE-754 Bits** | `test_mat`, `test_mat3`, `test_copy_failure` | `pad=0` SIMD transpose, `2048^2` NT transpose, IEEE-754 bit preservation, 2-D/3-D overlaps, atomic OOM, MT in-place square transpose, `NULL`-data guards. |
| **Runtime & Concurrency** | `test_mat`, `test_mat3` | Strict `MAT2_NUM_THREADS` parsing (`test_env_num_threads_parsing`), pool teardown/rebuild (`2->4->1->3->auto`), 6-thread concurrent reentrancy stress across GEMM and transpose. |
| **Internal Invariants & C++17** | `test_internal`, `test_cpp17` | Overflow-safe helpers, SIMD `pack_a`/`pack_b`, `packB` fallbacks, and C++17 `extern "C"` linkage (`reduce.h`, `MatBlock[2]Fn`, broadcast, bias). |

### Verification commands

Run the full test, sanitizer, formatting, cross-compilation, and C++ linkage
checks before submitting changes:

```sh
# 1. Release unit & stress suite (-O3)
make test

# 2. AddressSanitizer + UndefinedBehaviorSanitizer (-O2 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined)
make sanitize

# 3. ThreadSanitizer (-O2 -g -fsanitize=thread; P1 Apple M5 wall time: 33.68s)
make tsan

# 4. Code formatting check (must exit 0 with zero diff)
clang-format --dry-run --Werror \
  main.c mat/include/*.h mat/src/*.h mat/src/*/*.h mat/src/*/*.c \
  vendor/rng/*.h vendor/rng/*.c vendor/timer/*.h \
  tests/*.h tests/*.c tests/*.cpp benchmark/*/*.c
```

#### `x86_64` AVX2 cross-compilation checks (from macOS arm64)

Verify all three x86-64 ISA dispatch configurations compile cleanly under
`-Wall -Wextra -Wpedantic` without symbol collisions:

```sh
# A) Runtime AVX2+FMA dispatch (MAT2_HAVE_AVX2_RUNTIME=1, default portable x86_64)
cc -arch x86_64 -std=c11 -O3 -Wall -Wextra -Wpedantic -pthread \
  -Imat/include -Imat/src -Ivendor/rng \
  mat/src/runtime/*.c mat/src/kernels/*.c mat/src/mat2/*.c mat/src/mat3/*.c \
  vendor/rng/rng.c tests/test_mat.c -lm -o /tmp/test_mat_x86_rt

# B) Static AVX2+FMA build (MAT2_HAVE_AVX2_STATIC=1)
cc -arch x86_64 -mavx2 -mfma -std=c11 -O3 -Wall -Wextra -Wpedantic -pthread \
  -Imat/include -Imat/src -Ivendor/rng \
  mat/src/runtime/*.c mat/src/kernels/*.c mat/src/mat2/*.c mat/src/mat3/*.c \
  vendor/rng/rng.c tests/test_mat.c -lm -o /tmp/test_mat_x86_static

# C) Forced-runtime AVX2 (per-TU -mavx2 -mfma -DMAT2_FORCE_RUNTIME_AVX2 on AVX2
#    kernels only, preserving SSE2 compatibility on remaining TUs)
cc -arch x86_64 -mavx2 -mfma -DMAT2_FORCE_RUNTIME_AVX2 \
  -std=c11 -O3 -Wall -Wextra -Wpedantic -Imat/include -Imat/src \
  -c mat/src/kernels/gemm_avx2.c -o /tmp/gemm_avx2_rt.o
cc -arch x86_64 -mavx2 -mfma -DMAT2_FORCE_RUNTIME_AVX2 \
  -std=c11 -O3 -Wall -Wextra -Wpedantic -Imat/include -Imat/src \
  -c mat/src/kernels/ew_avx2.c -o /tmp/ew_avx2_rt.o
cc -arch x86_64 -std=c11 -O3 -Wall -Wextra -Wpedantic -pthread \
  -Imat/include -Imat/src -Ivendor/rng \
  /tmp/gemm_avx2_rt.o /tmp/ew_avx2_rt.o \
  mat/src/runtime/*.c mat/src/kernels/gemm_neon.c mat/src/kernels/gemm_scalar.c \
  mat/src/kernels/ew_neon.c mat/src/kernels/ew_scalar.c \
  mat/src/mat2/*.c mat/src/mat3/*.c vendor/rng/rng.c tests/test_mat.c \
  -lm -o /tmp/test_mat_x86_forced

rm -f /tmp/test_mat_x86_rt /tmp/test_mat_x86_static /tmp/test_mat_x86_forced \
      /tmp/gemm_avx2_rt.o /tmp/ew_avx2_rt.o
```

*(On native x86-64 Linux, drop `-arch x86_64`, add
`-D_POSIX_C_SOURCE=200809L`, and pass `-march=x86-64` on the non-AVX2 TUs in
check C when the system compiler defaults to `x86-64-v3`, such as Ubuntu 26.04
GCC.)*

#### C++17 `extern "C"` linkage check

Verify that all public headers in `mat/include/` compile cleanly as C++17 and
link against `lib/libmat.a` using `tests/test_cpp17.cpp`:

```sh
make lib
c++ -std=c++17 -Wall -Wextra -Wpedantic -Werror -Imat/include \
  tests/test_cpp17.cpp lib/libmat.a -pthread -o /tmp/cpp17_check
/tmp/cpp17_check && rm -f /tmp/cpp17_check
```

### Continuous Integration (GitHub Actions)

`.github/workflows/ci.yml` runs a blocking 7-job correctness matrix on pushes to
`main`, pull requests, and `workflow_dispatch`:

| Job | Runner / Toolchain | Checks |
|---|---|---|
| **Format** | `ubuntu-latest` / `clang-format 23.x` | `--dry-run --Werror` across all C/C++ sources and headers |
| **Linux x86-64 (GCC)** | `ubuntu-latest` / GCC | Runtime, static, forced-runtime AVX2; incremental `NDEBUG` & `OBJ`-switch rebuilds; bench smoke; C++17; ASan+UBSan; TSan (`setarch -R`) |
| **Linux x86-64 (Clang)** | `ubuntu-latest` / Clang | Runtime, static, forced-runtime AVX2; incremental `NDEBUG` & `OBJ`-switch rebuilds; bench smoke; C++17; ASan+UBSan; TSan (`setarch -R`) |
| **Linux ARM64** | `ubuntu-24.04-arm` / GCC | NEON tests; bench smoke; C++17; ASan+UBSan; TSan (`setarch -R`) |
| **macOS ARM64** | `macos-latest` / Apple Clang | NEON tests; bench smoke; Accelerate/standalone switches; C++17; ASan+UBSan; TSan; 3-mode `x86_64` cross-compile |
| **Windows MSVC** | `windows-latest` / MSVC x64 | Runtime, static `/arch:AVX2`, & forced-runtime AVX2; bench smoke; C++17 |
| **Windows MinGW** | `windows-latest` / MSYS2 UCRT64 GCC | Native `Makefile` build & test; bench smoke; C++17 |

`.github/workflows/bench.yml` runs non-blocking observational benchmarks on
`main` pushes and manual `workflow_dispatch` (configurable `mat2_gemm_n`,
`mat2_ew_n`, `mat3_ew_batch`, `mat3_ew_n`, `iters`) across Linux x86-64, Linux
ARM64, macOS ARM64, and Windows MSVC, publishing CPU/compiler metadata to
`$GITHUB_STEP_SUMMARY` and uploading 30-day report artifacts. It is kept
observational because shared cloud VMs exhibit tenant and boost-clock jitter;
use bare-metal alternating A/B runs (Section 2) for strict regression gating.

---

## 6. Related Documentation

- [Usage.md](Usage.md) — building, linking, view construction, GEMM,
  elementwise ops, and runtime configuration examples.
- [API.md](API.md) — full public API reference, parameter contracts, and
  aliasing rules for `mat/include/`.
- [Design.md](Design.md) — BLIS 5-loop blocking, SIMD microkernels, epilogue
  fusion, `Mat3` dispatch regimes, thread pool internals, and tuning constants.
