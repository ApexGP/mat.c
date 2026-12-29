# TODO

## 已完成

### 构建 / 工具链
- [x] Makefile 适配目录结构（根 `main.c` + `mat/src` + `vendor/rng`）
- [x] 头文件统一裸名 + `-I` 路径解析
- [x] `make cdb` 通过 `bear -- $(MAKE) -B all bench $(TEST_BINS)` 生成 `compile_commands.json`（Bear 4.3.1 Windows 使用 wrapper 模式，非 CMake 项目需在 MSYS2 UCRT64 环境执行）；`.cache/clangd/index` 由 clangd 后台索引自动生成
- [x] Windows MinGW 默认 `CC` 回退为 `gcc`（无 `cc.exe`），`make run` 可直接执行，显式 `CC=...` 仍可覆盖
- [x] `make hot` 按平台分支：Windows 使用 `watchexec -c -r -e c,h --shell=none -- $(MAKE) run`（清屏并绕过默认 PowerShell shell），POSIX 保留 `find ... | entr -c $(MAKE) run`
- [x] `mat` 编译为静态库 `lib/libmat.a`（`make lib`），无 rng 依赖（现含 `mul.o`/`utils.o`/`elementwise.o`/`parallel.o`）
- [x] `MAT2_SIMD` 的 `target_clones` 仅限 ELF 目标启用，规避 MinGW PE/COFF 不支持 ifunc 的编译失败
- [x] Windows MinGW 实机完整构建、测试与性能验证通过（性能达到预期）

### 正确性
- [x] 修复 `mat/src/mul.c` 缺失 `<stddef.h>` 的编译错误
- [x] 消除 `-Wsign-compare`；下标 `idx` 改用 `size_t` 防 32 位截断

### 模块化
- [x] 共享设施：`mat/src/internal.h`（`MAT2_SIMD` 多版本宏）、`mat/src/parallel.{c,h}`（通用 pthread 行切分，含内联回退）
- [x] 逐元素算子族：`mat/include/elementwise.h` + `mat/src/elementwise.c`（`addMat2`/`addMat2InPlace`/`axpyMat2`，列连续 SIMD 快路径 + strided 路径，线程阈值 3×2¹⁹ 元素）
- [x] `mul.c` 复用共享 SIMD/线程设施，不再各自维护线程代码

### API / 数据布局
- [x] `mulMat2`/`printMat2` 改为指针传参（输出 `Mat2 *`，输入 `const Mat2 *`）
- [x] `Mat2` 双 stride（`row_stride`/`col_stride`）：支持 padding、子矩阵与零拷贝 `transposeMat2`
- [x] 视图契约：任意正步长均支持（含 `permuteMat3` 切片），输出视图不得存在元素重叠，单位步长走 SIMD 快路径
- [x] 统一矩阵元素初始化与常数填充接口（`utils.h` + `ew_{neon,avx2,scalar}.c` + `mat{2,3}/utils.c`）：
  - `fillMat{2,3}(m, value)`：SIMD（NEON/AVX2/scalar）+ 共享线程池常数填充（保留 `-0.0f`/`NAN` 精确位模式，宽短视图自适应 `min_chunk`），实测 Apple M5 上 `Mat2 4096²` 达 **88.8 GB/s**、`Mat3 [64,512,512]` 达 **99.1 GB/s**；
  - `initMat{2,3}(m, fn, ctx)`：严格单线程行优先确定性回调初始化（安全透传 `Rng *` 等有状态上下文，`libmat.a` 保持零 `vendor/rng` 依赖）；
  - `initMat{2,3}Parallel(m, fn, ctx)`：面向无状态/线程安全回调的并行版本（阈值 `MAT2_INIT_THREAD_MIN_WORK = 2¹⁶`），实测 `Mat2 4096²` 提速 **4.8×**（41.7 GB/s）、`Mat3 [64,512,512]` 提速 **7.7×**（44.4 GB/s）；
  - `main.c`、全部 `benchmark/{mat2,mat3}/*.c` 与 `tests/test_mat{,3}.c` 已统一迁至新接口（`bench_elementwise` 同步纳入 `fill`/`init`/`init parallel` 吞吐测量）。
- [x] 高效矩阵 / 子矩阵复制接口（`utils.h` + `ew_kernel.h` + `mat{2,3}/utils.c`）：
  - 新增 `subMat{2,3}`、`copyMat{2,3}`（支持 `src <= dst` 尺寸约束，仅覆写目标前导/子区域）与 `copySubMat{2,3}`，含无溢出越界防御、零维及 `NULL` 空视图 UBSan 安全保护与精确自复制 O(1) 空操作；
  - 基于 `uintptr_t` 溢出安全字节区间精确判定重叠：不相交路径走多线程批量 `memcpy`、列并行列优先复制、32×32（`tile[32][33]` 防 bank 冲突）缓存分块转置复制；重叠路径按场景无分配处理方阵原地分块转置与同步长方向性 `memmove`，复杂异构重叠走栈/堆快照中转（`<= 1024` 栈上零分配）；Apple M5 实测 `copyMat2 4096²` 达 **113.6 GB/s**（转置 **52.4 GB/s**）、`copyMat3 [64,512,512]` 达 **137.9 GB/s**（转置 **69.9 GB/s**）。
- [x] 逐元素函数映射接口（`elementwise.h` + `mat{2,3}/elementwise.c`）：
  - 新增共享回调类型 `MatMapFn(float x, void *ctx)` 与 `mapMat{2,3}`（严格顺序、支持有状态 `ctx`）/ `mapMat{2,3}Parallel`（阈值 `MAT2_MAP_THREAD_MIN_WORK = 2¹⁶`），`src` 为 `const` 不改动原值（同时支持严格 `dst == src` 原地变换及 `Mat3` 的 `src->batch == 1` 广播）；实测 `sigmoid` 下 `mapMat2Parallel 4096²` 提速 **3.7×**（6.42 ms）、`mapMat3Parallel [64,512,512]` 提速 **5.7×**（4.13 ms）；`Makefile` 基准链接规则补齐 `-lm`。

### 性能
- [x] `-O2` + i-k-j + `restrict` 行指针（512² 约 5.3x）
- [x] 大矩阵分块：块 128、阈值 256（256² 约 +6%，1024² 约 +30%）
- [x] 修复结构体传参导致的向量化丢失（1024² ~340 ms → ~107 ms）
- [x] 内核命名规范化与专用内核分派（`mulMat2RowOrder`/`mulMat2Blocked`/`mulMat2DotPacked` 兜底）
- [x] B^T 面板打包（16×16 分块转置，约 2 MB 缓冲上限）：1024² 下 `A*B^T` 524→106 ms、`A^T*B` 4158→119 ms、`A^T*B^T` 2527→106 ms
- [x] 可读性重构：维度用 `M/N/K`、行区间 `m0/m1`、循环 `i/j/k`；跨距保持展开（`c_row_stride`/`a_col_stride`/`b_col_stride`）
- [x] 转置输出视图：B^T 全量分块转置（≤32 MB）后，C 非列连续时走「行优先临时面板 + 单次散写」（`mulMat2StridedOutput`，OOM 时退回逐元素标量）；1024² 下 B^T→C^T 465→21 ms、A*B→C^T 4457→19 ms
- [x] SIMD：`target_clones("arch=x86-64-v3","default")` 单克隆（AVX2+FMA，运行时选择），单线程 1024² 约 114→88 ms；FMA 使结果与无 FMA 参考有 ≤4e-5 舍入差
- [x] 多线程：pthread 按行切分（阈值 2²⁵ 次乘加，最多 16 线程），1024² 约 12–15 ms、2048² 约 113 ms
- [x] elementwise：列连续 SIMD 快路径 + strided 路径；线程阈值 3×2¹⁹ 元素（1024²/1152² 内联，1280²+ 多线程），4096² `add` 约 5.0 ms
- [x] GEMM epilogue：`gemmMat2(C,A,B,α,D,β)`；D 为不同的行优先视图时把 `C=βD` 初始化并入行内核（无独立 pass），别名/跨步 D 或跨步 C 才用缩放 pass；`mulMat2` 契约写入 `mul.h`
- [x] 线程池复用：`parallel.c` 改为每调用线程一个常驻线程池（TLS + 条件变量同步作业），多次调用只创建一次；并发调用各自独立、`pthread_create` 失败仍内联回退
- [x] 超大 Bᵀ 流式分块：按 pack/scatter 上限流式打包列面板（覆盖 C 转置视图的 temp+scatter），不再整体转置或退化为点积；分配失败才退回 `mulMat2DotPacked`
- [x] 手工 SIMD 微内核 + BLIS 5-loop 分块（`mul.c`/`elementwise.c`）：ARM64 NEON 8×12（24 累加器 + 4×4 NEON 打包转置）与 x86-64 AVX2+FMA 6×16（支持静态及运行时 `target("avx2,fma")` 分派）+ 便携 4×8 回退；`gemmMat2` 全面并入微内核 epilogue（含 `D==C`、转置 `D`/`C`），彻底消除 32 MB 临时缓冲与额外 pass；Apple M5 上 1024² 达 ~4.4 ms（~485 GFLOP/s，较原版 17–59 ms 提速 4–10x），2048² 从 ~390 ms（44 GFLOP/s）降至 ~43–74 ms（230–400 GFLOP/s），4096² `axpy` 达 1.64 ms（122.5 GB/s）
- [x] 跨平台共享线程池（`parallel.c`）：POSIX（macOS QoS 提示 + Linux）与 Windows 原生（`SRWLOCK`/`CONDITION_VARIABLE`/`_beginthreadex`）抽象；全局共享单例池 + 调用线程直接参与计算 + 原子动态分块（适配 ARM 大小核异构消除尾延迟）+ `seq_cst` 短时自旋/条件变量双阶段唤醒 + `atexit` 清理 + `mat2SetNumThreads`/`mat2GetNumThreads`/`MAT2_NUM_THREADS` 可配置规模；并发调用者无锁抢占失败内联回退
- [x] 目录分层重构（防单文件膨胀，面向 Mat3/MatN 扩展）：拆分 `mat/src/runtime/`（`platform.h` + `parallel.{h,c}`）、`mat/src/kernels/`（可复用 `gemm_{neon,avx2,scalar}.c` 与 1D `ew_{neon,avx2,scalar}.c`）、`mat/src/mat2/`（`utils.c`/`mul.c`/`elementwise.c`）
- [x] GEMM 二次调优：Makefile 升级 `-O3`、`KC=384` + 自适应 `NC`（`packB` 上限 4 MB，常规矩阵单次 `jc` 覆盖且 `A` 仅打包一次，外层 barrier 大减）+ NEON 4 步展开软件预取；Apple M5 上 `1024²` 达 **3.45 ms (~622 GFLOP/s)**、`1536×1152×1344` 达 **6.77 ms (~702 GFLOP/s)**，反超 `Avafly/optimize-gemm`（+14.9% best / +24.6% avg）
- [x] 测试套件正式入库：`tests/test_mat.c` + 独立 `make test` 目标（与 `make bench` 解耦），覆盖零维、奇异非对齐形状、全转置/padding、`D==C`/`D^T`/`C^T`、NaN 防护、动态切换线程数、6 线程并发重入，已通过 `-O3`/`-Wpedantic`、ASan+UBSan、TSan 及 `x86_64` 交叉编译与 `clang-format` 检查
- [x] `Mat3` 3-D 批量矩阵/张量实现（零重复复用 `runtime/` 与 `kernels/`）：
  - 公开 API 扩展现有头文件：`utils.h`（`Mat3`、`printMat3`、`sliceMat3`、`transposeMat3`、`permuteMat3`）、`mul.h`（`mulMat3`/`gemmMat3`，支持 `A`/`B`/`D` 的 `batch=1` 广播与任意轴置换视图）、`elementwise.h`（`addMat3`/`addMat3InPlace`/`axpyMat3` 含 `batch=1` 广播）。
  - `mat/src/mat3/mul.c` 三模式自适应并行：广播权重 `B` 单次打包 + `(batch, row_strip)` 全核并行（`[32,64,1024]×W[1]` 达 **631 GFLOP/s**）、中小切片多批次零内部屏障 Batch 并行（Attention `[64,128,128]×64` 达 **506 GFLOP/s**，`MAT3_BATCH_NC=384`）、大切片（`>= MAT3_INTRA_SLICE_MIN_WORK = 2^27` / ~512³）或少批次切换 Slice 内全核并行（消除 `32×1024³` 下 L2 击穿与 E-core 粗粒度拖尾，耗时从 152–361 ms 剧烈抖动优化至稳定 **114–146 ms / 602 GFLOP/s**）。
  - `mat/src/mat3/elementwise.c` 扁平 `B*M` 行并行（`[64,512,512]` `addMat3InPlace` 达 **133 GB/s**）。
  - 新增 `tests/test_mat3.c`（全 6 种轴置换、三模式 GEMM、广播、非连续 permute GEMM、padding 哨兵、NaN 防护、并发重入，通过 `-O3`/`-Wpedantic`/ASan+UBSan/TSan/`x86_64` 交叉编译）与规范分目录 `benchmark/{mat2,mat3}/bench_{mul,elementwise}.c`。
- [x] 代码质量审查修复：统一 `mat2/` 与 `mat3/` 调优常量、`packB` 面板打包/分配回退与 strided 逐行辅助函数；抽离 `mat2Clear`/`mat2Scale` 消除 `mat3/mul.c` 借道 `gemmMat2(alpha=0)`；修复 NEON `Full` 微核 `c`/`d` `restrict` UB 及冷路径 `MAT2_NOINLINE` 拆分（移除驱动层 `#if MAT2_HAVE_NEON`，实测无回退：`mat2/bench_mul 1024` 达 **731.9 GFLOP/s**、`mat2/bench_elementwise 4096` `axpy` 达 **132.3 GB/s**、`mat3/bench_mul` Linear 达 **739.8 GFLOP/s**、`mat3/bench_elementwise` 达 **141.1 GB/s**）；修复 OOM 回退 `kc_block`/`nc_block` 夹紧与零除防护；所有 `uint32_t` 上取整/步进与线程池切片改为无溢出计算；`mat2GetNumThreads` 返回实际已创建线程数；统一头文件保护宏（`MAT2_UTILS_H`/`MAT2_MUL_H`）、对齐 stride 契约文档、补齐任意步长哨兵测试、线程创建返回值校验与 `benchmark/mat2` warmup。
- [x] Windows / MSVC 专项优化与线程池缓存行对齐：
  - `platform.h`：将 MSVC 原子加载/release 存储由 `_InterlockedOr`/`_InterlockedExchange` 改为非锁 `__iso_volatile_load32`/`__iso_volatile_store32` + 平台屏障（`clang-cl` 放行至 `__atomic_*`，ARM64 relaxed RMW 用 `_InterlockedExchangeAdd_nf`）；新增 `mat2_load_rlx` 优化 `parallel.c` 自旋轮询；Windows `mat2_detect_cores` 改用 `GetLogicalProcessorInformationEx` 统计跨处理器组物理核数；`mat2_worker_qos_hint` 动态加载 `SetThreadInformation` 关闭 Win11 EcoQoS 节流。
  - `internal.h` / `gemm_avx2.c` / `ew_avx2.c`：修复 MSVC `/arch:AVX2` 未定义 `__FMA__` 导致的静态分支失效；为纯 MSVC x64 开启基于 `__cpuid`/`__cpuidex`/`_xgetbv(0)` 的运行时 AVX2+FMA 分派。
  - `parallel.c`：新增 `MAT2_CACHELINE`（ARM64 128 字节 / 其余 64 字节），`Mat2Pool` 按缓存行对齐分配并拆分 `sleeping_workers`/`caller_waiting`/`stop` 独立占行，消除 Apple Silicon 128B 缓存行下的伪共享。
- [x] 严格 C11、契约防错与测试覆盖完善：
  - `mat2/`、`mat3/` 入口补齐 `<assert.h>` 维度与广播断言（`permuteMat3` 同步加越界防错返回），`mul.h` 明确禁止 `C`/`D` 部分重叠与广播 `D` 别名。
  - `internal.h` 在 C11（macOS >= 10.15 / Linux）改用标准 `aligned_alloc` 解除 `-std=c11` 对 `_POSIX_C_SOURCE` 的依赖；新增跨平台计时头 `vendor/timer/timer.h` 替换 `main.c` 与 4 个 benchmark 的 `clock_gettime`；`Makefile` 升级 `-std=c11 -Wpedantic`（Linux 自动附 `-D_POSIX_C_SOURCE=200809L`）、默认按 CPU 核数自动并行编译（`JOBS` / `-j` 可覆盖，`clean` 同行自动禁用防竞态）并新增并行对象化 `make sanitize` / `make tsan`；`docs/usage.md` 补充 Windows（MSVC / clang-cl / MinGW）构建指南。
  - `tests/test_mat.c` 补齐多线程任意步长 GEMM/EW + 哨兵校验、`MAT2_NUM_THREADS` 环境变量与线程池多次重建测试；新增 `tests/test_internal.c` 覆盖 `mat2GemmAcquirePackB` OOM 栈回退与边界。
- [x] C++ 互操作支持：`mat/include/{utils,mul,elementwise}.h` 与 `vendor/rng/rng.h` 补齐 `#ifdef __cplusplus extern "C"` 包裹，并通过 `c++ -std=c++17 -Wpedantic` 链接 `lib/libmat.a` 实测。

### RNG
- [x] 状态封装为 `Rng` 结构体（`rng_seed`/`rng_u`/`rng_f` 按引用传参），删除废弃 xorshift
- [x] `rng_f` 取高 24 位乘 2⁻²⁴，输出 [0,1) 且精确可表示

### 测试
- [x] `main.c` 已知值/黄金值断言版本（后被基准版取代）
- [x] `main.c` 基准：`CLOCK_MONOTONIC` 计时，取 `BATCH` 次最优单次耗时（ms）
- [x] stride/转置测试：小/大矩阵、`A*B^T`、`A^T*B`、`A^T*B^T`、转置输出视图，`maxdiff=0`、padding 完好
- [x] 线程化正确性：384³ 普通 / `A*B^T`（超过线程阈值）、`A*B^T` 写转置输出视图
- [x] 独立验证通过：ASan/TSan（克隆关闭绕过 IFUNC 限制）、malloc 失败回退、超大面板拆分、零维边界、转置 C 边界、25 次线程结果按位一致
- [x] elementwise 测试：连续/padding、转置 C、转置 A、原地加、axpy（FMA 容差）、1536² 多线程，全部通过
- [x] gemm/流式/线程池测试：α/β 组合、D==C、D^T、C^T、超大 Bᵀ（36 MB）流式、池复用计数、并发重入，全部通过
- [x] 大数值与多块累加精度测试（`tests/test_mat.c`、`tests/test_mat3.c`）：引入 Higham 逐元素后向误差界，覆盖 `±1e3`/`±1e5` 大数值、全正 `[500,1500]` 线性累加、大幅正负抵消、跨量级混合、`1e-18` 极小数、可精确表示大整数按位零误差校验，以及原未覆盖的多 `pc` 块（`K > 384` / `K > 256`）、多 `jc` 流式分块（`N = 2800` / `N = 400`）、全秩 `1024³` 与 `Mat3` Mode 3 `slice_saturates >= 2²⁷`（`[3,512,512]`）路径，连同 `fillMat*`/`initMat*`/`initMat*Parallel` 单元测试与 6 线程并发重入测试已全量通过 `-O3`/`-Wpedantic`、ASan+UBSan、TSan、`x86_64` 交叉编译与 C++17 链接校验
- [x] 复制与映射全边界测试（`tests/test_mat.c`、`tests/test_mat3.c`）：覆盖 `subMat*`/`copyMat*`/`copySubMat*` 零维与 `NULL` 空视图、`src < dst` 哨兵保护、IEEE-754 位模式（`-0.0f`/`NAN`/次正规）、全布局大矩阵多线程复制、8 方向同矩阵重叠偏移、未使用尾部重叠、方阵原地转置与矩形/异步长/轴置换栈堆快照重叠；覆盖 `mapMat*`/`mapMat*Parallel` 的 `z0 = sigmoid(a0)` 源矩阵 `memcmp` 不可变性、`ctx` 传参、广播、顺序遍历、原地变换、`subMat{2,3}` 与 `mul`/`gemm`/`add`/`axpy`/`map`/`fill`/`init` 视图组合（含转置与 `permuteMat3` 嵌套）外围哨兵保护，以及 6 线程并发重入，全部通过 `-O3`/`-Wpedantic`/ASan+UBSan/TSan/`x86_64` 交叉编译与 C++17 链接校验
- [x] 文档体系完善（`README.md` + `docs/{Usage,API,Design,Benchmarks}.md`）：扩充工具链指南、零拷贝视图组合说明与 5 套 C11/C++17 实战 Cookbook（全部示例代码经 `-std=c11`/`-std=c++17 -Wpedantic` 语法校验）、补齐全部 34 个公开函数与 13 个编译宏的完整 `API.md`、深度架构与并发原理 `Design.md`，以及 Apple M5 性能基线与 Higham 数值精度/QA 指南 `Benchmarks.md`

## 待办

### 功能
- [ ] 新增 MatN 时直接新建 `mat/src/matn/` 目录，零重复复用 `runtime/` 与 `kernels/`

### 性能
- [ ] 探索 Apple Silicon AMX / SME 或 ARMv8.2+ 点积/矩阵扩展（如需进一步突破 NEON 峰值）
- [ ] 多并发外层调用者高竞争场景下，可将内联回退扩展为共享工作队列

### 工程
- [ ] 在 Windows MSVC 环境实机跑一次完整构建与测试（源码已实现 `_WIN32` / MSVC 原生线程、原子与运行时 AVX2+FMA 适配；MinGW 已验证通过）
- 注：POSIX 平台静态库使用者链接时需加 `-pthread`；全局共享线程池通过 `atexit` 释放
