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
| `mulMat2` (`A * B^T`) | `1024 x 1024 x 1024` | 2.969 / 2.927 | 723.30 / **733.68** | Compute-bound (NEON FMA + SIMD `packB`) |
| `mulMat2` (`A^T * B`) | `1024 x 1024 x 1024` | 2.989 / 2.967 | 718.46 / **723.79** | Compute-bound (NEON FMA + SIMD `packA`) |
| `mulMat2` (`A^T * B^T`) | `1024 x 1024 x 1024` | 3.024 / 2.960 | 710.15 / **725.50** | Compute-bound (NEON FMA + SIMD `packA`/`packB`) |
| `gemmMat2` (fused `beta=1`) | `1024 x 1024 x 1024` | 3.020 / 2.988 | 711.09 / **718.70** | Compute-bound FMA + fused `D` read on `pc == 0` |

### `Mat3` batched GEMM baselines (10T)

| Case (`bench_mul` label) | Shape `[B, M, N, K]` | Parallel Regime | Latency (ms, Med / Best) | Throughput (GFLOP/s, Med / Best) | Primary Bottleneck |
|---|---|---|---:|---:|---|
| Attention BMM (`[64, 128, 128] x [64,64]`) | `[64, 128, 128, 64]` | Mode 2: batch-parallel | 0.221 / 0.220 | 607.32 / **610.08** | Compute-bound FMA + short-`K` packing/dispatch |
| BMM (`[32, 256, 256] x [32,64]`) | `[32, 256, 256, 64]` | Mode 2: batch-parallel | 0.401 / 0.399 | 669.42 / **672.77** | Compute-bound FMA + short-`K` packing |
| Broadcast Linear (`[32, 64, 1024] x W[1]`) | `[32, 64, 1024, 1024]` (`Bb = 1`) | Mode 1: shared `packB` broadcast | 5.819 / 5.766 | 738.09 / **744.88** | Compute-bound (NEON FMA; `B` packed once) |
| Large (`[3, 1024, 1024] x [3]`) | `[3, 1024, 1024, 1024]` | Mode 3: intra-slice parallel | 9.084 / 8.999 | 709.21 / **715.91** | Compute-bound (NEON FMA; bounded L2/SLC working set) |

### `Mat2` elementwise, fill, init, copy & map baselines (`4096 x 4096`, 10T)

Working set: $4096 \times 4096 = 16{,}777{,}216$ floats (64 MB per matrix,
exceeding `MAT2_EW_NT_MIN_WORK = 2^23` = 32 MB/buffer).

| Operation | Traffic (B/elem) | Latency (ms, Med / Best) | Bandwidth (GB/s, Med / Best) | Speedup vs Seq | Primary Bottleneck |
|---|---:|---:|---:|---:|---|
| `add` (`addMat2`) | 12 | 1.633 / 1.459 | 123.29 / **137.99** | — | DRAM streaming via 32B NEON NT stores (`stnp q, q`; parity with `add inplace`) |
| `add inplace` (`addMat2InPlace`) | 12 | 1.511 / 1.459 | 133.24 / **137.99** | — | DRAM bandwidth (read-modify-write, write-allocate) |
| `axpy` (`axpyMat2`) | 12 | 1.484 / 1.470 | 135.66 / **136.96** | — | DRAM bandwidth (read-modify-write, write-allocate) |
| `fill` (`fillMat2`) | 4 | 0.469 / 0.459 | 143.09 / **146.21** | — | DRAM write-streaming via 32B NEON NT stores (`stnp q, q`; RFO bypassed) |
| `init` (`initMat2`, seq) | 4 | 8.498 / 8.409 | 7.90 / 7.98 | 1.0x | Single-core per-element indirect callback |
| `init parallel` (`initMat2Parallel`) | 4 | 1.592 / 1.422 | 42.15 / 47.19 | 5.3–5.9x | Multi-core indirect callback overhead |
| `copy` (`copyMat2`) | 8 | 0.953 / 0.939 | 140.84 / **142.94** | — | DRAM bandwidth (Apple libsystem tuned `memcpy`; NT disabled on Apple) |
| `copy transpose` (`copyMat2` `A^T`) | 8 | 1.412 / 1.378 | 95.06 / **97.40** | — | NEON 4x4 register transpose + 128B-aligned NT stores (`stnp`, `>= 4M`) |
| `map sigmoid` (`mapMat2`, seq) | 8 | 23.452 / 23.450 | 5.72 / 5.72 | 1.0x | Single-core transcendental `expf(-x)` latency |
| `map sigmoid par` (`mapMat2Parallel`) | 8 | 3.939 / 3.936 | 34.07 / 34.10 | 6.0x | Multi-core scalar `expf(-x)` throughput |

> **Cache-resident `2048 x 2048` (16 MB/buf, Med / Best)**: Below
> `MAT2_EW_NT_MIN_WORK = 2^23` (32 MB/buf), 1-D ops intentionally keep
> write-allocate stores to preserve L2/SLC locality: `add` **0.355 / 0.345 ms
> (141.78 / 145.89 GB/s)**, `add inplace` **0.213 / 0.206 ms (236.30 / 244.33
> GB/s)**, `axpy` **0.223 / 0.196 ms (225.70 / 256.79 GB/s)**, `fill` **0.143 /
> 0.125 ms (117.32 / 134.22 GB/s)**, `copy` **0.254 / 0.177 ms (132.10 / 189.57
> GB/s)**, `init` / `init parallel` **3.264 / 3.257 ms (5.14 / 5.15 GB/s)** vs
> **0.454 / 0.450 ms (36.95 / 37.28 GB/s, 7.2x)**, and `map sigmoid` / `par`
> **6.528 / 6.510 ms (5.14 / 5.15 GB/s)** vs **1.009 / 0.997 ms (33.26 / 33.66
> GB/s, 6.5x)**. Disjoint 2-D `copy transpose` (`>= MAT2_TRANSPOSE_NT_MIN_WORK =
> 2^22`) uses NT stores and reaches **0.318 / 0.199 ms (105.52 / 168.62 GB/s)**.
>
> **Extreme aspect-ratio `Mat2` shapes (P2.5, 10T Med / Best)**: Unifying
> `min_chunk = (cols >= 128 ? 1 : 16)` eliminates single-thread stalls on
> wide-short in-place `Mat2 [8, 262144]`: `addMat2InPlace` reaches **344.7 /
> 349.5 GB/s** (2.44x vs 1T) and `axpyMat2` reaches **354.5 / 364.7 GB/s**
> (2.51x vs 1T). Compact 1-D flattening on tall-skinny `Mat2 [262144, 7]` lifts
> `addMat2InPlace` to **333.6 / 344.1 GB/s** and `axpyMat2` to **333.6 / 379.7
> GB/s**.

### `Mat3` elementwise, fill, init, copy & map baselines (`[64, 512, 512]`, 10T)

Working set: $64 \times 512 \times 512 = 16{,}777{,}216$ floats (64 MB per
tensor, exceeding `MAT2_EW_NT_MIN_WORK = 2^23` = 32 MB/buffer).

| Operation | Traffic (B/elem) | Latency (ms, Med / Best) | Bandwidth (GB/s, Med / Best) | Speedup vs Seq | Primary Bottleneck |
|---|---:|---:|---:|---:|---|
| `add` (`addMat3`) | 12 | 1.505 / 1.463 | 133.77 / **137.61** | — | DRAM streaming via 32B NEON NT stores (`stnp q, q`; parity with `add inplace`) |
| `add inplace` (`addMat3InPlace`) | 12 | 1.517 / 1.479 | 132.71 / **136.12** | — | DRAM bandwidth (read-modify-write, write-allocate) |
| `axpy` (`axpyMat3`) | 12 | 1.489 / 1.476 | 135.21 / **136.40** | — | DRAM bandwidth (read-modify-write, write-allocate) |
| `add bcast B[1]` (`addMat3`, `Bb=1`) | 8 | 0.958 / 0.940 | 140.10 / **142.78** | — | DRAM streaming (`B[0]` L2/SLC-cached + 32B NEON NT stores) |
| `fill` (`fillMat3`) | 4 | 0.440 / 0.431 | 152.52 / **155.71** | — | DRAM write-streaming via 32B NEON NT stores (`stnp q, q`; RFO bypassed) |
| `init` (`initMat3`, seq) | 4 | 11.169 / 9.126 | 6.01 / 7.35 | 1.0x | Single-core 3-D indirect callback |
| `init parallel` (`initMat3Parallel`) | 4 | 1.660 / 1.655 | 40.43 / 40.55 | 5.5–6.7x | Multi-core indirect callback overhead |
| `copy` (`copyMat3`) | 8 | 0.962 / 0.953 | 139.52 / **140.84** | — | DRAM bandwidth (single flat contiguous `memcpy` chunks) |
| `copy transpose` (`copyMat3` `A^T`) | 8 | 1.233 / 1.218 | 108.85 / **110.20** | — | Batch-parallel NEON 4x4 transpose + 128B-aligned NT stores (`stnp`, `>= 4M`) |
| `map sigmoid` (`mapMat3`, seq) | 8 | 25.377 / 25.317 | 5.29 / 5.30 | 1.0x | Single-core transcendental `expf(-x)` latency |
| `map sigmoid par` (`mapMat3Parallel`) | 8 | 4.423 / 4.418 | 30.35 / 30.38 | 5.7x | Multi-core scalar `expf(-x)` throughput |

> **Large-batch small-slice packed `Mat3` (P2.5, 10T Med / Best)**: Flattening
> contiguous packed 3-D tensors across batches into a single 1-D NT stream
> (`Mat3 [65536, 16, 8]`, 32 MB/buf) sustains **142.6 / 145.1 GB/s** on
> `addMat3` and **124.3 / 151.2 GB/s** on `fillMat3` while avoiding per-slice
> loop and alignment-peel overhead.

### Multi-platform CI observational snapshots (`efe60bb`)

The table below summarizes verified multi-platform snapshots from GitHub Actions
`Benchmarks` (Commit `efe60bb`, Run `#52575374606`, `mat2_gemm_n=1024`,
`mat2_ew_n=2048`, `mat3_ew=[64, 512, 512]`, `iters=5`). Treat cloud VM numbers
as **observational** (host CPU SKU, boost clocks, and tenant noise vary across
runs); use bare-metal alternating A/B tests (Section 2) for strict regression
gating.

| Platform (CPU / Threads / Compiler) | `Mat2 1024^2` GEMM (GFLOP/s) | `Mat3` GEMM: BMM128 / BMM256 / Linear / Large (GFLOP/s) | `Mat3 [64,512^2]` `add` / `add_ip` / `fill` (GB/s) | `Mat2 2048^2` `copy` / `copy^T` (GB/s) | `Mat3 [64,512^2]` `copy` / `copy^T` (GB/s) |
|---|---:|---:|---:|---:|---:|
| **Linux x86-64** (EPYC 9V45, 4T, GCC 15.2) | 163.7–177.8 | 113.9 / 175.4 / 167.0 / 154.2 | 44.5 / 53.9 / 41.1 | 77.4 / 23.9\* | 56.0 / 21.8 |
| **Windows MSVC** (EPYC 7763, 2P/2T, MSVC 19.52) | 140.1–177.0 | 105.6 / 127.5 / 114.7 / 161.8 | 58.0 / 67.2 / 25.5 | 51.0 / 28.1\* | 50.3 / 21.0 |
| **Linux ARM64** (Neoverse-N2, 4T, GCC 13.3) | 178.4–179.4 | 144.3 / 157.0 / 178.8 / 180.2 | 113.5 / 152.3 / **179.2** | 176.8 / 76.0 | 137.6 / 63.2 |
| **macOS ARM64 VM** (Apple M1 VM, 3T, Clang 21) | 143.6–214.3 | 179.2 / 172.5 / 147.0 / 151.4 | 35.8 / 42.2 / **50.4** | 45.9 / 33.7 | 46.1 / 31.0 |

> \* **Note on x86-64 `Mat2 2048^2` `copy^T` in `efe60bb`**: In commit `efe60bb`
> (P2), non-NEON `MAT2_TRANSPOSE_NT_MIN_WORK` was temporarily raised to `2^23`
> (32 MB/buf), so x86-64 `2048^2` (16 MB/buf) `copy transpose` fell back to
> regular stores in Run `#52575374606` (`23.9 GB/s` Linux / `28.1 GB/s`
> Windows). Follow-up P2.5 changes restore `MAT2_TRANSPOSE_NT_MIN_WORK = 2^22`
> (16 MB/buf) uniformly across all platforms to recover the prior
> `7d3e4c8`/`81ec20e` NT streaming rates (`44–64 GB/s` Linux / `38–49 GB/s`
> Windows); this will refresh automatically on the next CI `Benchmarks` run
> after push.
>
> **Note on cloud runner SKU & tenant variance**: In Run `#52575374606`,
> `windows-latest` ran on Zen 3 **EPYC 7763** (`140.1–177.0 GFLOP/s`), whereas
> the earlier `7d3e4c8` snapshot (Run `#52533248384`) ran on Zen 4 **EPYC 9V74**
> (`182.0–207.3 GFLOP/s` on `Mat2 1024^2`, `94.1 / 157.2 / 163.0 / 186.3
> GFLOP/s` on `Mat3`). Similarly, `ubuntu-latest` (`EPYC 9V45`) and
> `macos-latest` (`Apple M1 Virtual`) experienced higher hypervisor contention
> in this run than in earlier `81ec20e`/`7d3e4c8` runs (`228.9–248.8 GFLOP/s` on
> EPYC 9V45; `226.4–236.7 GFLOP/s` on M1 VM).

Key cross-platform optimization milestones confirmed on bare-metal & CI
hardware:

- **Architecture-aware 1-D NT streaming (`efe60bb` + P2.5)**: Enabling
  non-temporal stores (32-byte `stnp q, q` on multi-threaded ARM64 NEON;
  `_mm256_stream_ps` + `_mm_sfence()` on x86-64 AVX2) for pure-write 1-D ops
  (`add`, `scale`, `fill`, `clear`, and non-Apple `copy`) at
  `>= MAT2_EW_NT_MIN_WORK` (`2^23` = 8M floats / 32 MB/buf) eliminated DRAM
  write-allocate RFO: bare-metal Apple M5 `4096^2` `fill` rose from `~89–93` to
  **`143.1 / 146.2 GB/s`**, `Mat3 [64,512^2]` `fill` rose from `~99–102` to
  **`152.5 / 155.7 GB/s`**, and out-of-place `add` matched `add inplace`
  (`~138 GB/s`). On CI (`efe60bb`), Linux ARM64 Neoverse-N2 `Mat3 [64,512^2]`
  `fill` hit **`179.2 GB/s`**, macOS M1 VM `fill` hit **`50.4 GB/s`** (above
  `copy` and `add inplace`), and x86-64 `Mat3` out-of-place `add` reached
  **83–86%** of `add inplace` (`44.5 / 53.9 GB/s` Linux, `58.0 / 67.2 GB/s`
  Windows).
- **SIMD register transpose + aligned NT streaming (`6c31325`)**: On DRAM-bound
  `Mat3 [64, 512, 512]`, `copy transpose` improved from `10.6 -> 27.8–28.4 GB/s`
  (**2.6x**) on Linux x86-64, `38.3 -> 71.0–73.8 GB/s` (**1.9x**) on Linux
  ARM64 (Neoverse-N2), and `16.8 -> 29.0–29.5 GB/s` (**1.75x**) on Windows MSVC.
- **AVX2 `packA`/`packB` + MSVC zero-spill 6x16 loop (`81ec20e`, `7d3e4c8`)**:
  On Linux x86-64 (Zen 5 EPYC 9V45, Run `#52528820893`), `Mat2 1024^2` reached
  `228.9–248.8 GFLOP/s` (`A*B`, `A*B^T`, `A^T*B` within `< 1%`) and `Mat3` BMM
  reached `229.2–255.5 GFLOP/s`. Eliminating MSVC's 40 YMM stack spills in the
  manually unrolled 6x16 loop lifted Windows MSVC on identical EPYC 9V74 silicon
  from `103–109` to **`182.0–207.3 GFLOP/s`** (`A*B` +87.8%, `A*B^T` 207.3
  GFLOP/s matching 4T GCC 15.2 with 2 physical-core threads; `Mat3` BMM256
  +75.2%, Linear +58.0%, Large +71.7%).

### Roofline takeaways

1. **Compute-bound (NEON & AVX2 FMA)**: GEMM reaches **607–745 GFLOP/s** on
   bare-metal Apple M5 (with all five `Mat2 1024^2` `NN/NT/TN/TT` and fused
   `beta=1` paths converging within ~2% at `719–734 GFLOP/s` best) and
   `140–255 GFLOP/s` across 2–4 core x86-64/ARM64 CI runners because `packA`
   (`<= 12 KB`) remains L1D-resident, `packB` (`<= 4 MB`) fits shared L2/SLC,
   dedicated SIMD `packA`/`packB` eliminate transpose stalls, and both NEON
   `8x12` (29/32 vector regs) and AVX2 `6x16` (15/16 YMM regs, single-step under
   MSVC to prevent scheduler spills) execute with zero stack spills.
2. **DRAM-bandwidth-bound (architecture-aware NT streaming & layout
   flattening)**:
   - At `>= MAT2_EW_NT_MIN_WORK` (`2^23` = 8M floats / 32 MB/buf), pure-write
     1-D kernels (`add`, `scale`, `fill`, `clear`, plus non-Apple `copy` via
     `MAT2_EW_COPY_NT_MIN_WORK`) issue 32-byte NEON `stnp q, q` (multi-threaded
     ARM64) or AVX2 `_mm256_stream_ps` + `_mm_sfence()` (x86-64) to bypass DRAM
     write-allocate RFO. On M5 at 64 MB/buf, this lifts `fill` to **146.2 GB/s**
     (`Mat2 4096^2`) / **155.7 GB/s** (`Mat3 [64,512^2]`), brings out-of-place
     `add` (~138 GB/s) to parity with `add inplace` / `axpy` (~136–138 GB/s),
     and lifts `add bcast B[1]` to **142.8 GB/s**; on Linux ARM64 Neoverse-N2,
     `fill` reaches **179.2 GB/s**, and on x86-64 `add` reaches **83–86%** of
     `add inplace`.
   - Below `32 MB/buf` (e.g., `2048^2` = 16 MB/buf), 1-D kernels remain on
     normal write-allocate stores so operands stay L2/SLC-hot (`add inplace`
     `244.3 GB/s`, `axpy` `256.8 GB/s`, `copy` `189.6 GB/s` on M5).
   - Disjoint 2-D `copy transpose` keeps `MAT2_TRANSPOSE_NT_MIN_WORK = 2^22`
     (4M floats = 16 MB/buf) uniformly across all platforms (since 2-buffer
     strided transpose already evicts L2/L3 at 16 MB/buf), reaching **97.4 GB/s**
     (`Mat2 4096^2`), **110.2 GB/s** (`Mat3 [64,512^2]`), and **168.6 GB/s**
     (`Mat2 2048^2`) on M5 while keeping smaller matrices L2-warm.
   - Non-packed 3-D tensors gate NT with `MAT2_EW_SLICE_NT_MIN_ELEMS = 4096` so
     tiny padded or broadcast slices avoid per-slice alignment-peel and `sfence`
     overhead, while packed 3-D tensors flatten across batches into a single 1-D
     NT stream (`Mat3 [65536, 16, 8]`: `add` **145.1 GB/s**, `fill` **151.2
     GB/s** best). Unifying `min_chunk = (cols >= 128 ? 1 : 16)` and compact
     1-D flattening likewise saturate bandwidth on extreme aspect ratios
     (`Mat2 [8, 262144]` up to **364.7 GB/s**; `Mat2 [262144, 7]` up to
     **379.7 GB/s**).
3. **Callback & transcendental compute-bound**: Sequential `init` (indirect
   function call per element) and `map sigmoid` (`1 / (1 + expf(-x))` latency)
   are bottlenecked by single-core instruction throughput rather than memory.
   Dispatching across the shared thread pool (`initMat{2,3}Parallel`,
   `mapMat{2,3}Parallel`) unlocks **5.3x–6.7x** speedups at 64 MB/buf (up to
   **7.2x** on `2048^2` `init parallel`).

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

| Binary | Source | Coverage Highlights |
|---|---|---|
| `bin/test_internal` | `tests/test_internal.c` | Private invariants (`internal.h`, `gemm_kernel.h`): overflow-safe `mat2_ceil_div_u32` / `mat2_round_up_u64` at `UINT32_MAX`; direct unit tests for `mat2GemmSelectArch()`'s `pack_a` / `pack_b` (and generic fallbacks) using exact `pad = 0` `malloc()` sources, `NAN`-filled arbitrary-stride gaps, and sentinel-prefilled `dst` zero-padding verification across all `mr`/`nr`/`kc`/`alpha` edge remainders; `mat2GemmAcquirePackB` stack fast path (`MATMUL_STACK_PACKB_FLOATS = 4096`), 64-byte aligned heap allocation, deterministic OOM/overflow fallback into `stack_buf` (full and tiny 128-float `stack_cap`), and degenerate `K == 0` / `NR == 0` safety. |
| `bin/test_mat` | `tests/test_mat.c` | 14 GEMM shapes (zero dims, `1x1`, microkernel edge remainders, up to `391x403x275`) plus an exact `pad = 0` AVX2 `6x16`/`K`-unroll boundary suite (incl. `C^T` Edge and `K = 389` multi-`pc`) across `NN/NT/TN/TT`, transposed `C`/`D`, fused `D`, in-place `D == C`, `test_gemm2_same_view_degenerate` (`rows == 1` / `cols == 1` / `1x1` mismatched-stride `mat2SameView` aliasing), `alpha == 0` / `beta == 0` NaN guards, padding sentinels, and arbitrary double-non-1 strides (inline + MT). Higham precision suite: multi-`K`-block (`pc > 0`: `K = 405, 805`), multi-`N`-block streaming (`jc > 0`: `N = 2800 > nc_block ~ 2724`), large magnitudes (`±1e3`, `±1e5`), positive `O(K)` growth, cancellation, mixed dynamic range, near-underflow, bit-exact integers, non-aligned `521 x 527 x 519` `NT/TN/TT` sampled checks, and `1024 x 1024 x 1024` GEMM (384 sampled exact-double checks). Elementwise, `fill`/`init`/`initParallel`, `map`/`mapParallel`, `subMat2` composition, `test_large_nt_streaming2` (`>= 8M` `2051 x 4099` compact `+4B`/`+16B` misaligned, padded `N+5`, and wide-short `4 x 2.1M` NT `fill`/`clear`/`add`/`copy`/`scale` with qNaN/`-0.0f` & sentinel checks), `test_ew2_wide_and_tall_flat` (wide-short `8 x 131072` compact/padded `min_chunk=1` and compact tall-skinny `131072x5`/`131072x7`/`65537x9` 1-D flattening for `addInPlace`/`axpy`/in-place `scale`), `copyMat2`/`copySubMat2` (disjoint, `pad = 0` tight `1..65` SIMD transpose edges, MT odd/skinny transposes, `2048 x 2048` (`4M >= MAT2_TRANSPOSE_NT_MIN_WORK`) misaligned `+16B`/`+4B` true NT transpose paths across all platforms, IEEE-754 special bits & quiet NaN payloads, all 8-direction + 1-step overlap shifts, packed `memmove`, MT in-place square transpose at `768`/`769`, temp-snapshot overlaps). `test_env_num_threads_parsing` (strict `MAT2_NUM_THREADS` invalid/overflow/whitespace parsing) + pool teardown/rebuild (`2 -> 4 -> 1 -> 3 -> auto`), and 6-thread concurrent reentrancy stress (including disjoint & in-place transpose). |
| `bin/test_mat3` | `tests/test_mat3.c` | Zero-copy views (`sliceMat3`, `transposeMat3`, all 6 `permuteMat3` axis permutations, chained `subMat3`). All 3 batched GEMM modes: Mode 1 (`B->batch == 1` broadcast, `K = 420 > MATMUL_KC`), Mode 2 (batch-parallel, `K = 280 > MAT3_BATCH_KC = 256` & `N = 400 > MAT3_BATCH_NC = 384`), Mode 3 (intra-slice parallel: few large batches `[2, 265, 277, 263]` and `slice_saturates >= 2^27` at `[3, 512, 512, 512]` with `threads = 2`), plus exact `pad = 0` Mode 1 / Mode 2 AVX2 `6x16` boundary shapes (`NN/NT/TN/TT`, `C^T`, `alpha != 1`, multi-`pc`) and `test_gemm3_same_view_degenerate` (`batch == 1` / `rows == 1` / `cols == 1` / `1x1x1` mismatched-stride `mat3SameView` aliasing). Arbitrary permuted GEMM (`permuteMat3(2, 0, 1)`), `alpha == 0` NaN guards, Higham precision tests (large magnitudes, positive growth, cancellation, bit-exact integers). 3-D elementwise & `map` with `batch == 1` broadcast, `fill`/`init`/`initParallel`, `test_large_nt_streaming3` (`>= 8M` `[32, 513, 515]` compact `+4B`/`+16B` misaligned and padded `rpad=5, bpad=7` NT `fill`/`clear`/`add`/`scale`/`copy` including `B[1]`/`D[1]` broadcast), `test_large_batch_packed_nt3` (`[65536, 16, 9]` `9.44M >= 8M` packed cross-batch 1-D flattening + NT across all pure-write & in-place ops), `test_small_slice_nonpacked_bcast3` (`[4096, 8, 9]` & `[32768, 16, 17]` `M*N < 4096` non-packed / `B[1]`/`D[1]` broadcast NT floor & flatten guard), `test_wide_short_inplace3` (`[2, 4, 131072]` compact/padded & regular/`B[1]`-broadcast `min_chunk=1` `addInPlace`/`axpy`), `copyMat3`/`copySubMat3` (leading sub-regions, `pad = 0` tight MT non-aligned transpose `[16, 203, 197]`, IEEE-754 special bits & NaN payloads, 3-D directional overlap shifts, all 3 MT dispatch regimes for batched square in-place transpose `[16,197,197]`/`[3,433,433]`/`[2,769,769]`, stack & heap temp-snapshot permute overlaps, single-batch delegation), and 6-thread concurrent reentrancy stress (including disjoint & in-place transpose). |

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

Two workflows under `.github/workflows/` automate multi-platform verification
and observational benchmarking:

- **`.github/workflows/ci.yml`** *(blocking correctness gate; triggers on push
  to `main`, pull requests, and manual `workflow_dispatch`)*:
  - **Formatting**: `clang-format` check pinned to `23.x` (matching the local
    Homebrew toolchain).
  - **Linux x86-64** (GCC & Clang): runtime AVX2/FMA dispatch, static
    `-mavx2 -mfma`, forced-runtime per-TU `MAT2_FORCE_RUNTIME_AVX2`, ASan+UBSan
    (`make sanitize`), and TSan (`make tsan` under `setarch -R`).
  - **Linux ARM64** (`ubuntu-24.04-arm`): GCC NEON tests plus ASan+UBSan and
    TSan.
  - **macOS ARM64**: Apple Clang NEON tests, ASan+UBSan and TSan, and `x86_64`
    cross-compilation checks across all AVX2 dispatch modes.
  - **Windows MSVC x64**: runtime AVX2/FMA dispatch, static `/arch:AVX2`,
    per-TU forced-runtime (`MAT2_FORCE_RUNTIME_AVX2`), and C++17 `extern "C"`
    linkage checks.
  - **Windows MinGW-w64 UCRT64**: native `Makefile` build and test suite.
  - **Benchmark smoke runs**: lightweight executions verifying benchmark
    binaries compile and complete cleanly without asserting throughput bounds.
- **`.github/workflows/bench.yml`** *(non-blocking observational benchmark
  report; triggers on push to `main` and manual `workflow_dispatch` with
  configurable `mat2_gemm_n`, `mat2_ew_n`, `mat3_ew_batch`, `mat3_ew_n`, and
  `iters`)*:
  - Runs across Linux x86-64, Linux ARM64, macOS ARM64, and Windows MSVC,
    captures CPU and compiler metadata, renders results into
    `$GITHUB_STEP_SUMMARY`, and uploads 30-day artifacts.
  - Intentionally observational rather than a hard throughput gate:
    GitHub-hosted shared VMs experience noisy-neighbor contention, varying host
    CPUs, hypervisor scheduling jitter, and fluctuating boost clocks, so strict
    throughput assertions would produce false failures; use dedicated-hardware
    alternating A/B runs (Section 2) for regression gating.

---

## 6. Related Documentation

- [Usage.md](Usage.md) — building, linking, view construction, GEMM,
  elementwise ops, and runtime configuration examples.
- [API.md](API.md) — full public API reference, parameter contracts, and
  aliasing rules for `mat/include/`.
- [Design.md](Design.md) — BLIS 5-loop blocking, SIMD microkernels, epilogue
  fusion, `Mat3` dispatch regimes, thread pool internals, and tuning constants.
