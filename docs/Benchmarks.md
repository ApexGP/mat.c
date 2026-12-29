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
  - **4 bytes/elem** (`fill`, `init`, `init parallel`): 1 write ($4$ B). On
    write-allocate caches without non-temporal stores, physical DRAM traffic for
    pure stores may include read-for-ownership (RFO) fetches; 4 B/elem reports
    useful algorithmic write bandwidth.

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

All baselines below were measured on the same reference platform:

- **Hardware**: Apple M5 (`Mac17,3`), 10 cores (4 Performance + 6 Efficiency)
- **OS / Toolchain**: macOS arm64, Apple Clang `-O3` (`-std=c11 -pthread`)
- **Active Kernels**: Hand-written ARM64 NEON `8x12` GEMM microkernel and 4x
  unrolled NEON elementwise kernels, default 10 threads (`MAT2_NUM_THREADS`
  unset)

### `Mat2` GEMM baselines

| Case | Dimensions (`M x N x K`) | Latency (ms) | Throughput (GFLOP/s) | Primary Bottleneck |
|---|---:|---:|---:|---|
| `mulMat2` (`A * B`) | `1024 x 1024 x 1024` | 2.93–3.45 | 622–732 | Compute-bound (NEON FMA) |
| `mulMat2` (`A^T * B^T`) | `1024 x 1024 x 1024` | ~4.16 | ~517 | Compute + `packA`/`packB` transpose overhead |
| `gemmMat2` (fused `beta=1`) | `1024 x 1024 x 1024` | 2.98–4.18 | 514–720 | Compute-bound FMA + fused `D` read on `pc == 0` |
| `mulMat2` (rectangular) | `1536 x 1152 x 1344` | ~6.77 | ~702 | Compute-bound (NEON FMA, higher arithmetic intensity) |

### `Mat3` batched GEMM baselines

| Case (`bench_mul` label) | Shape `[B, M, N, K]` | Parallel Regime | Latency (ms) | Throughput (GFLOP/s) | Primary Bottleneck |
|---|---|---|---:|---:|---|
| Attention BMM (`[64, 128, 128] x [64,64]`) | `[64, 128, 128, 64]` | Mode 2: batch-parallel | 0.22–0.265 | 506–605 | Compute-bound FMA + short-`K` packing/dispatch |
| Broadcast Linear (`[32, 64, 1024] x W[1]`) | `[32, 64, 1024, 1024]` (`Bb = 1`) | Mode 1: shared `packB` broadcast | 5.8–6.81 | 631–740 | Compute-bound (NEON FMA; `B` packed once) |
| Large (`[3, 1024, 1024] x [3]`) | `[3, 1024, 1024, 1024]` | Mode 3: intra-slice parallel | 8.9–10.39 | 620–723 | Compute-bound (NEON FMA; bounded L2/SLC working set) |

### `Mat2` elementwise, fill, init, copy & map baselines (`4096 x 4096`, 10T)

Working set: $4096 \times 4096 = 16{,}777{,}216$ floats (64 MB per matrix).

| Operation | Traffic (B/elem) | Latency (ms) | Bandwidth (GB/s) | Speedup vs Seq | Primary Bottleneck |
|---|---:|---:|---:|---:|---|
| `add` (`addMat2`) | 12 | 1.61–1.90 | 106–125 | — | DRAM bandwidth |
| `add inplace` (`addMat2InPlace`) | 12 | 1.54–1.60 | 126–131 | — | DRAM bandwidth |
| `axpy` (`axpyMat2`) | 12 | 1.51–1.57 | 129–133 | — | DRAM bandwidth |
| `fill` (`fillMat2`) | 4 | 0.72–0.76 | 89–93 | — | DRAM write-allocate bandwidth |
| `init` (`initMat2`, seq) | 4 | 7.75–7.98 | 8.4–8.7 | 1.0x | Single-core per-element indirect callback |
| `init parallel` (`initMat2Parallel`) | 4 | 1.61–1.87 | 35.9–41.7 | ~4.3–4.8x | Multi-core indirect callback overhead |
| `copy` (`copyMat2`) | 8 | 0.89–1.18 | 114–150 | — | DRAM bandwidth (`memcpy` per row chunk) |
| `copy transpose` (`copyMat2` `A^T`) | 8 | 1.37–1.44 | 93–98 | — | NEON 4x4 register transpose + 128B-aligned non-temporal stores (`stnp`, >= 4M elems; 1.72x vs 32x32 scalar) |
| `map sigmoid` (`mapMat2`, seq) | 8 | 23.73 | 5.66 | 1.0x | Single-core transcendental `expf(-x)` latency |
| `map sigmoid par` (`mapMat2Parallel`) | 8 | 6.42 | 20.9 | 3.7x | Multi-core scalar `expf(-x)` throughput |

> At `2048 x 2048` (16 MB/matrix, partial SLC residency), `copyMat2` transpose
> reaches **0.193–0.201 ms (167–174 GB/s)** vs `0.320–0.390 ms (86–105 GB/s)`
> scalar (1.94x median). At `1024 x 1024` (below `MAT2_TRANSPOSE_NT_MIN_WORK =
> 2^22`), the zero-buffer direct 4x4 NEON path reaches **0.049–0.058 ms
> (145–171 GB/s)** while keeping `dst` L2-warm for immediate reads. Multi-threaded
> NEON in-place square transpose (`copyMat2(&A, &AT)` at `4096 x 4096`) runs in
> **1.51 ms (89.0 GB/s)** vs `9.65 ms (13.9 GB/s)` scalar single-threaded (6.4x).

### `Mat3` elementwise, fill, init, copy & map baselines (`[64, 512, 512]`, 10T)

Working set: $64 \times 512 \times 512 = 16{,}777{,}216$ floats (64 MB per
tensor).

| Operation | Traffic (B/elem) | Latency (ms) | Bandwidth (GB/s) | Speedup vs Seq | Primary Bottleneck |
|---|---:|---:|---:|---:|---|
| `add` (`addMat3`) | 12 | 1.76–1.81 | 111–114 | — | DRAM bandwidth |
| `add inplace` (`addMat3InPlace`) | 12 | 1.53–1.57 | 128–132 | — | DRAM bandwidth |
| `axpy` (`axpyMat3`) | 12 | 1.51–1.69 | 119–134 | — | DRAM bandwidth |
| `add bcast B[1]` (`addMat3`, `Bb=1`) | 8 | 1.15–1.18 | 113–117 | — | DRAM bandwidth (`B[0]` cached in L2/SLC) |
| `fill` (`fillMat3`) | 4 | 0.66–0.68 | 99–102 | — | DRAM write-allocate bandwidth |
| `init` (`initMat3`, seq) | 4 | 11.63–11.67 | 5.8 | 1.0x | Single-core 3-D indirect callback |
| `init parallel` (`initMat3Parallel`) | 4 | 1.51 | 44.4 | 7.7x | Multi-core indirect callback overhead |
| `copy` (`copyMat3`) | 8 | 0.91–0.97 | 138–148 | — | DRAM bandwidth (single flat contiguous `memcpy` chunks) |
| `copy transpose` (`copyMat3` `A^T`) | 8 | 1.22–1.31 | 102–110 | — | Batch-parallel NEON 4x4 transpose + 128B-aligned non-temporal stores (`stnp`; 1.46x vs 32x32 scalar) |
| `map sigmoid` (`mapMat3`, seq) | 8 | 23.59 | 5.69 | 1.0x | Single-core transcendental `expf(-x)` latency |
| `map sigmoid par` (`mapMat3Parallel`) | 8 | 4.13 | 32.5 | 5.7x | Multi-core scalar `expf(-x)` throughput |

> Batch-parallel NEON in-place square transpose (`copyMat3(&A, &AT)` at
> `[64, 512, 512]`) runs in **1.31 ms (102.4 GB/s)** vs `4.89 ms (27.4 GB/s)`
> scalar single-threaded (3.7x).

### Multi-platform CI observational snapshots (`7d3e4c8`)

The table below summarizes verified multi-platform snapshots from GitHub Actions
`Benchmarks` (Run `#52533248384`, `mat2_gemm_n=1024`, `mat2_ew_n=2048`,
`mat3_ew=[64, 512, 512]`, `iters=5`). Treat cloud VM numbers as **observational**
(host CPU SKU, boost clocks, and tenant noise vary across runs); use bare-metal
alternating A/B tests (Section 2) for strict regression gating.

| Platform (CPU / Threads / Compiler) | `Mat2 1024^2` GEMM (GFLOP/s) | `Mat3` GEMM: BMM128 / BMM256 / Linear / Large (GFLOP/s) | `Mat2 2048^2` `copy` / `copy^T` (GB/s) | `Mat3 [64,512^2]` `copy` / `copy^T` (GB/s) |
|---|---:|---:|---:|---:|
| **Linux x86-64** (EPYC 9V74, 4T, GCC 15.2) | 202.9–208.3 | 154.2 / 213.0 / 214.7 / 203.1 | 168.3 / 43.6 | 40.5 / 28.4 |
| **Windows MSVC** (EPYC 9V74, 2P/2T, MSVC 19.52) | 182.0–207.3 | 94.1 / 157.2 / 163.0 / 186.3 | 57.3 / 49.2 | 56.3 / 29.0 |
| **Linux ARM64** (Neoverse-N2, 4T, GCC 13.3) | 179.2–182.4 | 153.1 / 160.3 / 171.4 / 179.9 | 168.9 / 77.0 | 143.2 / 73.8 |
| **macOS ARM64 VM** (Apple M1 VM, 3T, Clang 21) | 226.4–236.7 | 202.8 / 215.6 / 261.8 / 235.8 | 59.3 / 41.5 | 57.8 / 38.9 |

Key cross-platform optimization milestones confirmed on CI hardware:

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

1. **Compute-bound (NEON & AVX2 FMA)**: GEMM reaches 506–740 GFLOP/s on bare-metal
   Apple M5 and 180–255 GFLOP/s across 2–4 core x86-64/ARM64 CI runners because
   `packA` (`<= 12 KB`) remains L1D-resident, `packB` (`<= 4 MB`) fits shared
   L2/SLC, dedicated SIMD `packA`/`packB` eliminate transpose stalls, and both
   NEON `8x12` (29/32 vector regs) and AVX2 `6x16` (15/16 YMM regs, single-step
   under MSVC to prevent scheduler spills) execute with zero stack spills.
2. **DRAM-bandwidth-bound**: Contiguous SIMD `add`, `addInPlace`, `axpy`,
   `add bcast B[1]`, and `copy` saturate ~106–150 GB/s effective bandwidth on
   M5. `fill` reports ~89–102 GB/s useful write traffic because write-allocate
   caches incur extra read-for-ownership (RFO) traffic on cold lines. `copy
   transpose` reaches **~93–110 GB/s** (`~68–76%` of sequential `copy` on M5,
   and 46–61% on x86-64/Neoverse-N2) by pairing 4x4 NEON / 8x8 AVX2 register
   transposes with cache-line-aligned non-temporal stores (`stnp` /
   `_mm256_stream_ps` + `_mm_sfence()`) at `>= MAT2_TRANSPOSE_NT_MIN_WORK`
   (`2^22` elements = 16 MB/buffer), while keeping smaller matrices on normal
   stores for L2 readback locality.
3. **Callback & transcendental compute-bound**: Sequential `init` (indirect
   function call per element) and `map sigmoid` (`1 / (1 + expf(-x))` latency)
   are bottlenecked by single-core instruction throughput rather than memory.
   Dispatching across the shared thread pool (`initMat{2,3}Parallel`,
   `mapMat{2,3}Parallel`) unlocks 3.7x–7.7x speedups.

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
| `bin/test_mat` | `tests/test_mat.c` | 14 GEMM shapes (zero dims, `1x1`, microkernel edge remainders, up to `391x403x275`) plus an exact `pad = 0` AVX2 `6x16`/`K`-unroll boundary suite (incl. `C^T` Edge and `K = 389` multi-`pc`) across `NN/NT/TN/TT`, transposed `C`/`D`, fused `D`, in-place `D == C`, `alpha == 0` / `beta == 0` NaN guards, padding sentinels, and arbitrary double-non-1 strides (inline + MT). Higham precision suite: multi-`K`-block (`pc > 0`: `K = 405, 805`), multi-`N`-block streaming (`jc > 0`: `N = 2800 > nc_block ~ 2724`), large magnitudes (`±1e3`, `±1e5`), positive `O(K)` growth, cancellation, mixed dynamic range, near-underflow, bit-exact integers, non-aligned `521 x 527 x 519` `NT/TN/TT` sampled checks, and `1024 x 1024 x 1024` GEMM (384 sampled exact-double checks). Elementwise, `fill`/`init`/`initParallel`, `map`/`mapParallel`, `subMat2` composition, `copyMat2`/`copySubMat2` (disjoint, `pad = 0` tight `1..65` SIMD transpose edges, MT odd/skinny transposes, `>= 4M` misaligned `+16B`/`+4B` NT transpose paths, IEEE-754 special bits & quiet NaN payloads, all 8-direction + 1-step overlap shifts, packed `memmove`, MT in-place square transpose at `768`/`769`, temp-snapshot overlaps). `MAT2_NUM_THREADS` env + pool teardown/rebuild (`2 -> 4 -> 1 -> 3 -> auto`), and 6-thread concurrent reentrancy stress (including disjoint & in-place transpose). |
| `bin/test_mat3` | `tests/test_mat3.c` | Zero-copy views (`sliceMat3`, `transposeMat3`, all 6 `permuteMat3` axis permutations, chained `subMat3`). All 3 batched GEMM modes: Mode 1 (`B->batch == 1` broadcast, `K = 420 > MATMUL_KC`), Mode 2 (batch-parallel, `K = 280 > MAT3_BATCH_KC = 256` & `N = 400 > MAT3_BATCH_NC = 384`), Mode 3 (intra-slice parallel: few large batches `[2, 265, 277, 263]` and `slice_saturates >= 2^27` at `[3, 512, 512, 512]` with `threads = 2`), plus exact `pad = 0` Mode 1 / Mode 2 AVX2 `6x16` boundary shapes (`NN/NT/TN/TT`, `C^T`, `alpha != 1`, multi-`pc`). Arbitrary permuted GEMM (`permuteMat3(2, 0, 1)`), `alpha == 0` NaN guards, Higham precision tests (large magnitudes, positive growth, cancellation, bit-exact integers). 3-D elementwise & `map` with `batch == 1` broadcast, `fill`/`init`/`initParallel`, `copyMat3`/`copySubMat3` (leading sub-regions, `pad = 0` tight MT non-aligned transpose `[16, 203, 197]`, IEEE-754 special bits & NaN payloads, 3-D directional overlap shifts, all 3 MT dispatch regimes for batched square in-place transpose `[16,197,197]`/`[3,433,433]`/`[2,769,769]`, stack & heap temp-snapshot permute overlaps, single-batch delegation), and 6-thread concurrent reentrancy stress (including disjoint & in-place transpose). |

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
