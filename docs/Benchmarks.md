# Benchmarks, Numerical Accuracy & QA

This document describes how to run and interpret the `libmat` benchmark suite,
records verified Apple M5 bare-metal performance baselines alongside
multi-platform CI observational snapshots, defines the IEEE-754 numerical
accuracy model, and documents the testing and quality-assurance workflow.

## 1. Running Benchmarks

### Build and invoke

```sh
make          # builds bin/main (built-in smoke benchmark)
make bench    # builds all benchmark binaries under bin/benchmark/
```

All benchmark executables accept optional positional arguments and print the
fastest elapsed time across `iters` runs:

| Binary | Source | CLI Arguments (Defaults) | Workloads Covered |
|---|---|---|---|
| `bin/main` | `main.c` | none (`RUNS = 32`) | `mulMat2` `1024 x 1024`, `mulMat3` `[32, 512, 512]` |
| `bin/benchmark/mat2/bench_mul` | `benchmark/mat2/bench_mul.c` | `[n] [iters]` (`1024`, `5`) | `A * B`, `A * B^T`, `A^T * B`, `A^T * B^T`, `gemmMat2` fused (`alpha=1, beta=1`) |
| `bin/benchmark/mat2/bench_elementwise` | `benchmark/mat2/bench_elementwise.c` | `[n] [iters]` (`2048`, `5`) | `add`, `add inplace`, `axpy`, `fill`, `init`, `init parallel`, `copy`, `copy transpose`, `map sigmoid`, `map sigmoid par` |
| `bin/benchmark/mat3/bench_mul` | `benchmark/mat3/bench_mul.c` | `[iters]` (`5`) | All 3 adaptive parallel regimes: Attention BMM `[64,128,128]x[64,64]`, BMM `[32,256,256]x[32,64]`, Broadcast Linear `[32,64,1024]xW[1]`, Large `[3,1024,1024]x[3]` |
| `bin/benchmark/mat3/bench_elementwise` | `benchmark/mat3/bench_elementwise.c` | `[batch] [n] [iters]` (`64`, `512`, `5`) | All 10 `Mat2` ops plus `add bcast B[1]` (`B.batch == 1` broadcast) |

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
  that `bench_mul` uses the same $2 N^3$ formula for `gemmMat2` (`beta = 1`) so
  fused epilogue overhead is directly comparable against `mulMat2`.
- **Elementwise & memory throughput (`GB/s`, decimal $10^9$ B/s)**:
  $$\mathrm{GB/s} = \frac{\text{bytes\_per\_elem} \times \text{total\_elems}}{\text{best\_ms} \times 10^6}$$
  with algorithmic traffic per `float` element defined as:
  - **12 bytes/elem** (`add`, `add inplace`, `axpy`): 2 reads + 1 write
    ($4 + 4 + 4$ B; in-place ops read and rewrite the destination operand).
  - **8 bytes/elem** (`copy`, `copy transpose`, `map sigmoid`, `map sigmoid par`,
    `add bcast B[1]`): 1 read + 1 write ($4 + 4$ B). For `add bcast B[1]` at
    `[64, 512, 512]`, the single `[1, 512, 512]` (1 MB) broadcast slice stays
    cache-resident across batches, so DRAM traffic is dominated by streaming
    `A` and writing `C`.
  - **4 bytes/elem** (`fill`, `init`, `init parallel`): 1 write ($4$ B). Below
    `MAT2_EW_NT_MIN_WORK` ($2^{23}$ floats = 32 MB/buffer) or on scalar /
    single-threaded NEON paths, write-allocate caches may add
    read-for-ownership (RFO) DRAM fetches; at `>= 8M` floats on multi-threaded
    NEON (32-byte `stnp q, q`) and x86-64 AVX2 (`_mm256_stream_ps` +
    `_mm_sfence()`), pure-write 1-D kernels (`fill`, `clear`, `add`, `scale`,
    and non-Apple `copy`) bypass RFO via non-temporal streaming stores. In all
    cases, 4 B/elem (and 12 / 8 B/elem above) reports useful algorithmic
    bandwidth.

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
across 3 consecutive rounds (`iters = 5` per round, reporting **Median / Best**
across rounds; P0+P1+P1.5+P2+P2.5 complete):

- **Hardware**: Apple M5 (`Mac17,3`), 10 cores (4 Performance + 6 Efficiency)
- **OS / Toolchain**: macOS arm64, Apple Clang 21, `-O3` (`-std=c11 -pthread`)
- **Active Kernels**: Hand-written ARM64 NEON `8x12` GEMM microkernel with SIMD
  `packA`/`packB`, 4x unrolled NEON elementwise kernels with 32-byte `stnp q, q`
  non-temporal streaming (`>= 8M` for 1-D pure-write ops, `>= 4M` for 2-D
  disjoint transpose), default 10 threads (`MAT2_NUM_THREADS` unset)

### `Mat2` GEMM baselines (`1024 x 1024 x 1024`, 10T)

| Case | Dimensions (`M x N x K`) | Latency (ms, Med / Best) | Throughput (GFLOP/s, Med / Best) | Primary Bottleneck |
|---|---:|---:|---:|---|
| `mulMat2` (`A * B`) | `1024 x 1024 x 1024` | 3.211 / 2.978 | 668.79 / **721.12** | Compute-bound (NEON FMA) |
| `mulMat2` (`A * B^T`) | `1024 x 1024 x 1024` | 2.969 / 2.927 | 723.30 / **733.68** | NEON FMA + SIMD `packB` |
| `mulMat2` (`A^T * B`) | `1024 x 1024 x 1024` | 2.989 / 2.967 | 718.46 / **723.79** | NEON FMA + SIMD `packA` |
| `mulMat2` (`A^T * B^T`) | `1024 x 1024 x 1024` | 3.024 / 2.960 | 710.15 / **725.50** | NEON FMA + SIMD `packA`/`packB` |
| `gemmMat2` (fused `beta=1`) | `1024 x 1024 x 1024` | 3.020 / 2.988 | 711.09 / **718.70** | NEON FMA + fused `D` epilogue |

### `Mat3` batched GEMM baselines (10T)

| Case | Shape `[B, M, N, K]` | Parallel Regime | Latency (ms, Med / Best) | Throughput (GFLOP/s, Med / Best) | Primary Bottleneck |
|---|---|---|---:|---:|---|
| Attention BMM | `[64, 128, 128, 64]` | Mode 2: batch-parallel | 0.221 / 0.220 | 607.32 / **610.08** | NEON FMA + short-`K` packing |
| BMM | `[32, 256, 256, 64]` | Mode 2: batch-parallel | 0.401 / 0.399 | 669.42 / **672.77** | NEON FMA + short-`K` packing |
| Broadcast Linear | `[32, 64, 1024, 1024]` (`Bb=1`) | Mode 1: shared `packB` | 5.819 / 5.766 | 738.09 / **744.88** | NEON FMA (shared `B` pack) |
| Large | `[3, 1024, 1024, 1024]` | Mode 3: intra-slice | 9.084 / 8.999 | 709.21 / **715.91** | NEON FMA (bounded L2/SLC) |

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

### Multi-platform CI observational snapshots (`eb6f5e3`)

Snapshots from GitHub Actions `Benchmarks` (Commit `eb6f5e3`, Run
`#52584086477`, `mat2_gemm_n=1024`, `mat2_ew_n=2048`, `mat3_ew=[64, 512, 512]`,
`iters=5`). Cloud VM figures are observational due to shared-host jitter; on
identical EPYC 9V45 silicon, 2-thread Windows MSVC and 4-thread Linux GCC now
reach parity across both GEMM and NT streaming.

#### Runner environment

| Platform | CPU | Threads | Compiler |
|---|---|---:|---|
| **Linux x86-64** (`ubuntu-latest`) | AMD EPYC 9V45 | 4 | GCC 15.2.0 |
| **Windows MSVC** (`windows-latest`) | AMD EPYC 9V45 | 2 (2P / 4L) | MSVC 19.52 |
| **Linux ARM64** (`ubuntu-24.04-arm`) | ARM Neoverse-V3 | 4 | GCC 13.3.0 |
| **macOS ARM64 VM** (`macos-latest`) | Apple M1 (Virtual) | 3 | Apple Clang 21.0 |

#### GEMM throughput (GFLOP/s)

| Platform | `Mat2 1024^2` | `BMM 128` | `BMM 256` | `Linear` | `Large` |
|---|---:|---:|---:|---:|---:|
| **Linux x86-64** | 230.14–236.37 | 191.37 | **251.45** | **236.40** | **235.24** |
| **Windows MSVC** | 189.45–236.80 | **194.57** | 219.58 | 225.22 | 224.75 |
| **Linux ARM64** | 165.37–167.48 | 153.62 | 158.29 | 167.31 | 166.23 |
| **macOS ARM64 VM** | 176.83–216.85 | 147.49 | 207.61 | 155.93 | 189.93 |

#### Elementwise & transpose bandwidth (GB/s)

`Mat3` shape is `[64, 512, 512]` (64 MB/buf); `Mat2` shape is `2048 x 2048`
(16 MB/buf).

| Platform | `Mat3 add` | `Mat3 add_ip` | `Mat3 fill` | `Mat3 copy` | `Mat3 copy^T` | `Mat2 copy` | `Mat2 copy^T` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Linux x86-64** | 68.03 | 85.25 | 43.74 | 64.96 | 36.85 | **179.25** | **70.55** |
| **Windows MSVC** | 62.81 | 71.73 | 42.77 | 67.15 | 39.06 | 86.95 | **66.95** |
| **Linux ARM64** | 157.97 | 197.19 | **181.42** | 153.10 | 86.77 | 174.60 | **107.05** |
| **macOS ARM64 VM** | 36.37 | 42.65 | **51.42** | 53.07 | 36.86 | 42.31 | 23.93 |

### Optimization milestones

| Commit | Change | Key Verified Impact |
|---|---|---|
| `6c31325` (P0) | SIMD register transpose, aligned NT streaming, parallel in-place transpose | `Mat3 copy^T`: Linux x86-64 **2.6x** (10.6→28.4 GB/s), ARM64 **1.9x** (38.3→73.8), MSVC **1.75x** (16.8→29.5) |
| `81ec20e` (P1) | AVX2 `packA`/`packB`, prefetching, edge `vzeroupper` fix | Linux x86-64 `Mat2 1024^2` hit **228.9–248.8 GFLOP/s** (`NN/NT/TN` `< 1%`); `Mat3` BMM up to **255.5** |
| `7d3e4c8` (P1.5) | Single-step MSVC AVX2 `6x16` loop eliminating 40 YMM spills | Windows MSVC (EPYC 9V74) rose `103–109` → **182.0–207.3 GFLOP/s** (`A*B` +87.8%), matching 4T GCC |
| `efe60bb` (P2) | Architecture-aware 1-D NT streaming (`>= 8M` floats) for pure-write ops | M5 `fill` rose `~90` → **146.2** (`Mat2`) / **155.7 GB/s** (`Mat3`); `add` matched `add inplace` (~138 GB/s) |
| `0a2ca2d` (P2.5) | Uniform `2^22` transpose NT, `min_chunk=1` wide rows, 1-D flattening | x86-64 `Mat2 copy^T` hit **70.55** / **66.95 GB/s**; M5 special shapes hit **349.5–379.7** (`Mat2`) & **151.2** (`Mat3`) |

### Roofline takeaways

1. **Compute-bound (NEON & AVX2 FMA)**: `packA` (`<= 12 KB`) stays L1D-resident
   and `packB` (`<= 4 MB`) fits shared L2/SLC. Dedicated SIMD `packA`/`packB`
   eliminate transpose stalls, and zero-spill microkernels (NEON `8x12`, AVX2
   `6x16` with single-step MSVC unroll) keep `NN/NT/TN/TT` and fused `beta=1`
   throughput tightly clustered.
2. **Memory-bandwidth-bound (NT streaming & layout flattening)**: Above
   threshold, pure-write ops bypass DRAM write-allocate RFO via 32B NEON
   `stnp q, q` or AVX2 `_mm256_stream_ps` + `_mm_sfence()`, bringing
   out-of-place `add` to parity with in-place RMW and saturating write bandwidth
   on `fill`; below threshold, normal stores preserve L2/SLC residency. Compact
   1-D flattening and `min_chunk = (cols >= 128 ? 1 : 16)` prevent thread
   underutilization on extreme aspect ratios and packed small-slice batches.
3. **Callback & transcendental compute-bound**: Sequential `init` (indirect
   call per element) and `map sigmoid` (`expf(-x)` latency) are instruction-
   rather than DRAM-bound; shared-pool parallel dispatch delivers **5.3–7.2x**
   speedups across `Mat2` and `Mat3`.

#### NT streaming threshold policy

| Kernel Class | Threshold Macro | Default | Platform Gate |
|---|---|---|---|
| Disjoint 2-D `copy transpose` | `MAT2_TRANSPOSE_NT_MIN_WORK` | `2^22` (4M floats / 16 MB) | Uniform across SIMD platforms (`total_work >= threshold`) |
| 1-D pure-write (`add`, `scale`, `fill`, `clear`) | `MAT2_EW_NT_MIN_WORK` | `2^23` (8M floats / 32 MB) | Multi-threaded NEON (`> 1T`); all x86-64 AVX2 |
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
   dynamically partitioned across worker threads in chunks aligned to `2 * MR`.
   Each output element $C_{ij}$ is still computed by a single thread within each
   `pc` pass (avoiding nondeterministic cross-thread reduction races), but
   switching ISA microkernels (NEON `8x12` vs AVX2 `6x16` vs scalar `4x8`) or
   switching `Mat3` parallel modes (`MAT3_BATCH_KC = 256` vs `MATMUL_KC = 384`)
   changes blocking boundaries and FMA contraction.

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
- **Bit-exact parallel determinism for `init` and `map`**: `initMat{2,3}Parallel`
  matches `initMat{2,3}` bit-for-bit, and `mapMat{2,3}Parallel` matches
  `mapMat{2,3}` bit-for-bit (for deterministic callbacks).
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
| `bin/test_internal` | `tests/test_internal.c` | Private arithmetic invariants, SIMD `packA`/`packB`, and `packB` allocation |
| `bin/test_mat` | `tests/test_mat.c` | `Mat2` GEMM, Higham precision, elementwise/NT, copy/transpose, and concurrency |
| `bin/test_mat3` | `tests/test_mat3.c` | `Mat3` views, batched GEMM regimes, broadcast/packed NT, and concurrency |
| `cpp17_check` (manual/CI) | `tests/test_cpp17.cpp` | C++17 `extern "C"` header compilation and `lib/libmat.a` linkage |

#### Coverage by category

| Category | Suite | Key Coverage & Representative Tests |
|---|---|---|
| **Mat2 GEMM & Epilogue** | `test_mat` | 14 shapes + `pad=0` AVX2 `6x16` edges (`NN/NT/TN/TT`, `C^T`, fused/in-place `D`), `alpha/beta==0` NaN guards, double-non-1 strides, `test_gemm2_same_view_degenerate`. |
| **Mat3 Views & Batched GEMM** | `test_mat3` | `sliceMat3`/`transposeMat3`/all 6 `permuteMat3`, Mode 1/2/3 dispatch (incl. `K>KC`, `N>NC`, `slice_saturates`), `pad=0` AVX2 edges, `test_gemm3_same_view_degenerate`. |
| **Numerical Precision (Higham)** | `test_mat`, `test_mat3` | Multi-`pc`/`jc` (`K=405, 805`, `N=2800`), `±1e5` scale, `O(K)` positive growth, cancellation, underflow, bit-exact ints (`<= 2^24`), `1024^3` sampled checks. |
| **Elementwise & NT Streaming** | `test_mat`, `test_mat3` | `>= 8M` misaligned/padded NT (`test_large_nt_streaming{2,3}`), wide/tall flattening (`test_ew2_wide_and_tall_flat`, `test_wide_short_inplace3`), packed batch NT (`test_large_batch_packed_nt3`), non-packed floor (`test_small_slice_nonpacked_bcast3`). |
| **Copy, Transpose & IEEE-754 Bits** | `test_mat`, `test_mat3` | `pad=0` SIMD transpose edges, `2048^2` misaligned NT transpose (`>= 4M`), `-0.0f`/qNaN/subnormal bit preservation, 8-dir & 3-D overlaps, MT in-place square transpose. |
| **Runtime & Concurrency** | `test_mat`, `test_mat3` | Strict `MAT2_NUM_THREADS` parsing (`test_env_num_threads_parsing`), pool teardown/rebuild (`2->4->1->3->auto`), 6-thread concurrent reentrancy stress across GEMM and transpose. |
| **Internal Invariants & C++17** | `test_internal`, `test_cpp17` | Overflow-safe `ceil_div`/`round_up`, `pad=0`/NaN-gap SIMD `pack_a`/`pack_b`, `mat2GemmAcquirePackB` stack/heap/OOM fallbacks, and C++17 `extern "C"` linkage. |

### Verification commands

Run the full test, sanitizer, formatting, cross-compilation, and C++ linkage
checks before submitting changes:

```sh
# 1. Release unit & stress suite (-O3)
make test

# 2. AddressSanitizer + UndefinedBehaviorSanitizer (-O2 -g -fsanitize=address,undefined)
make sanitize

# 3. ThreadSanitizer (-O2 -g -fsanitize=thread)
make tsan

# 4. Code formatting check (must exit 0 with zero diff)
clang-format --dry-run --Werror \
  main.c mat/include/*.h mat/src/*.h mat/src/*/*.h mat/src/*/*.c \
  vendor/rng/*.h vendor/rng/*.c vendor/timer/*.h \
  tests/*.c tests/*.cpp benchmark/*/*.c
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
| **Linux x86-64 (GCC)** | `ubuntu-latest` / GCC | Runtime, static, & forced-runtime AVX2; bench smoke; C++17; ASan+UBSan; TSan (`setarch -R`) |
| **Linux x86-64 (Clang)** | `ubuntu-latest` / Clang | Runtime, static, & forced-runtime AVX2; bench smoke; C++17; ASan+UBSan; TSan (`setarch -R`) |
| **Linux ARM64** | `ubuntu-24.04-arm` / GCC | NEON tests; bench smoke; C++17; ASan+UBSan; TSan (`setarch -R`) |
| **macOS ARM64** | `macos-latest` / Apple Clang | NEON tests; bench smoke; C++17; ASan+UBSan; TSan; 3-mode `x86_64` cross-compile |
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
