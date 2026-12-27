rebulid the project to add rely: cmake -S . -B build
build and compile the project: cmake --build build
execute the project: ./build/operators/gemm/sgemm/bench_sgemm

## Advanced kernel experiment

`kernels/advance_kernel.cu` experiments with Ampere BF16 Tensor Cores. It splits
each FP32 input into a BF16 high part and a BF16 residual, then accumulates
three matrix products. The low-part times low-part product is omitted, so this
is an approximate FP32 result and must be checked against the benchmark's
error threshold. The target is compiled for sm86.

For M=1024, N=512, K=2048 on an RTX 3070 Ti Laptop GPU, two runs measured
49.73–53.61% of cuBLAS (0.4529–0.4709 ms for this kernel) with maximum
relative error 2.74e-4. The original asynchronous kernel was faster in both
runs. These runs also showed cuBLAS time changing from 0.2252 to 0.2525 ms,
so performance ratios should be compared under controlled clocks. The 98%
goal remains open.

### Shared memory layout comparison

`launch_sgemm_advance` remains the baseline. `launch_sgemm_advance_padded`
uses the same 64×64×32 tile, BF16 decomposition, WMMA products and FP32
accumulation order. Only the shared layout and the assignment of A rows to
loading threads change.

- The shared A and B row strides are 40 and 72 BF16 values. This spreads
  consecutive 16-byte row segments across the eight groups of four banks.
- A warp stages two A rows four rows apart. Their starting banks differ
  by 16, so the two half-warps can store their BF16 pairs without overlap.
- C uses 72 floats per row in the same scratch space. Shared memory grows
  from 16 to 19 KiB per block.

Build and run from the repository root. The benchmark checks finite output
and bitwise equality before timing all thirteen BF16x3 entries. The original
CPU reference gate therefore covers all thirteen at the default size.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target bench_sgemm -j
bin=build/operators/gemm/sgemm/bench_sgemm
"$bin"
ncu --clock-control none --kernel-name-base function -k 'regex:advance_bf16x3.*kernel' \
    --launch-count 13 --metrics launch__registers_per_thread,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum \
    "$bin"
```

On an RTX 3070 Ti Laptop (sm_86, CUDA 13.2), the default 1024×512×2048 case
measured 0.472 vs 0.316 ms in the project benchmark. A separate 31-round
interleaved run measured medians of 0.512 vs 0.347 ms. Clocks were unlocked.
NCU recorded 17,825,792 load and 49,152 store bank conflicts for the original,
and zero of each for the padded kernel on that shape. Larger or irregular
shapes can still show nonzero counts. Padding preserves the original accuracy
limitations, including errors above the 5e-4 threshold for some long-K or
normally distributed inputs.

### Double-buffered BF16x3

`launch_sgemm_advance_pipeline` keeps the original BF16 split and WMMA order.
Two padded 64×64×16 stages use 21 KiB per block. The 64×64×32 Padded baseline
uses 19 KiB for one stage. Reusing the scratch space for the 72-stride FP32
output keeps the epilogue out of the shared-memory budget.

On full tiles, each thread prefetches FP32 pairs into registers, works on the
current stage and splits the prefetched data into the other stage. One block
barrier per iteration protects both publication and reuse. For edge tiles, the
launcher selects vector or scalar loads independently for A and B. This path
prefetches an extra tile ahead when available. K=0 produces a zero matrix.

On the same GPU, a 31-round interleaved comparison at M=1024, N=512, K=2048
measured 0.347 ms for Padded and 0.314 ms for Pipeline (1.11×). The compiled
full-tile kernel uses 79 registers per thread, up from 56. Nsight Compute
reported long-scoreboard stalls dropping from 22.2% to 2.4% and barrier stalls
rising from 7.8% to 17.5%. The 2048-square case was effectively tied. Clocks
were unlocked. This experiment changes both K tile size and scheduling.
The layout and scheduling changes preserve the original numerical limits.

### BF16x3 barrier scheduling

`launch_sgemm_advance_barrier` keeps both 64×64×16 stages and the BF16x3
reduction order. Four warps each own a 32×32 output tile. Every warp reads
the current operands into registers and writes its part of the next stage
before the block barrier. After the barrier it prefetches the following
tile and computes with the saved operands. Each iteration still has one
barrier to protect both publication and reuse.

On the same sm_86 GPU, 31 randomized rounds with unlocked clocks gave
these median times. Speedup is Pipeline time divided by Barrier time.

| M × N × K | Pipeline (ms) | Barrier (ms) | Speedup |
| --- | ---: | ---: | ---: |
| 1024 × 512 × 2048 | 0.3136 | 0.2431 | 1.29× |
| 2048 × 2048 × 2048 | 2.4115 | 1.9537 | 1.23× |
| 1024 × 513 × 2048 | 0.4009 | 0.4247 | 0.94× |
| 256 × 256 × 256 | 0.0160 | 0.0209 | 0.77× |

On the first shape, NCU measured barrier stalls falling from 17.49% to
4.02% and tensor pipe activity rising from 33.05% to 41.41%. Registers
per thread doubled from 79 to 158, achieved occupancy fell from 41.49%
to 23.20%, and long scoreboard stalls rose from 2.37% to 19.84%.
Both variants produced bitwise identical results on 163 inputs. Both
exceeded the existing error threshold on the same five stress cases.

### BF16x3 register pressure and long scoreboard stalls

`launch_sgemm_advance_prefetch` keeps Barrier's four warps and two padded
64×64×16 stages. It splits the pending inputs before loading the current
operands with `ldmatrix`. It issues the following prefetch before the block
barrier. Each warp computes with `mma.sync.m16n8k16` and writes FP32 pairs
directly from the accumulators on full, aligned tiles. The launcher checks
A and B separately for aligned float4 loads and C for float2 stores. The
guarded path zero-fills input tails and uses bounded scalar output stores.

On the RTX 3070 Ti Laptop, the full-tile path used 128 registers per
thread, down from 158. Guarded paths used 140–142. No local memory or
stack allocation was reported. Each block still uses 21 KiB of shared
memory. At 1024×512×2048, NCU measured long scoreboard stalls falling
from 18.70% to 0.74%, barrier stalls rising from 4.17% to 9.56% and
achieved occupancy falling from 23.22% to 18.86%.

| M × N × K | Barrier (ms) | Prefetch (ms) | Speedup |
| --- | ---: | ---: | ---: |
| 1024 × 512 × 2048 | 0.24561 | 0.23962 | 1.025× |
| 2048 × 2048 × 2048 | 1.97507 | 1.81760 | 1.087× |
| 256 × 256 × 256 | 0.02089 | 0.01163 | 1.796× |
| 1024 × 513 × 2048 | 0.41923 | 0.30065 | 1.394× |
| 1024 × 512 × 2049 | 0.26249 | 0.27491 | 0.955× |

These are medians of 31 interleaved rounds with unlocked clocks. A second
run also measured 1.025× at the default size. The fixed-order project
benchmark measured 0.958× in one run. Both kernels matched bitwise in
259 comparisons including 96 input and output alignment tests. Both
exceeded the existing error threshold on the same five inputs.

### BF16x3 warp specialization

`launch_sgemm_advance_warp_specialized` is a separate benchmark entry.
Warp 0 loads and splits the FP32 inputs. Warps 1–4 each compute one 32×32
output quadrant using the same reduction order as Prefetch. Each of the
two 64×64×16 stages has one named ready barrier and one free barrier.
All 160 threads participate. The producer waits only before overwriting a
slot. Consumers release it after loading their operands, before MMA.
The first two loads need no free signal, and the last two stages need no
release. K=0 skips the pipeline and writes zeros.

The benchmark checks WS against Prefetch bitwise before timing. The speedup columns divide the baseline time
by each entry's time. The cuBLAS column expresses that ratio in percent.

In a separate 31-round randomized comparison on an RTX 3070 Ti Laptop
(sm_86, CUDA 13.2, unlocked clocks), median times for 1024×512×2048 were
0.2265 ms for cuBLAS, 0.2396 ms for Prefetch and 0.3732 ms for WS.
WS achieved 60.68% of cuBLAS throughput. Across 14 shapes WS never beat
Prefetch. At the default size registers rose from 128 to 168 per thread,
ptxas reported spills and NCU measured barrier stalls rising from 9.35%
to 29.08%. Prefetch and WS matched bitwise in 260 comparisons, including
five inputs where both exceeded the existing accuracy threshold.

### Four-warp staggered prefetch

`launch_sgemm_advance_staggered` shares the tile code in
`kernels/advance_prefetch.cu` with Prefetch. Each of the four warps loads
and splits inputs, computes a 32×32 output tile and writes its results.
Warps 0 and 2 issue high-product MMA before the next register prefetch.
Warps 1 and 3 reverse that order. The pairs swap on each K step. A common
block barrier protects the two shared buffers before both residual products
are accumulated. This controls instruction order within each warp. The
hardware determines the actual overlap between warps.

On the same sm_86 GPU, a 31-round interleaved run at 1024×512×2048 gave
0.22886 ms for cuBLAS, 0.24218 ms for Prefetch and 0.24713 ms for Staggered.
NCU measured barrier stalls falling from 9.65% to 2.66%, short scoreboard
stalls rising from 0.82% to 3.41% and registers increasing from 128 to 140.
Neither kernel spilled. The aligned Staggered kernel targets three resident
blocks per SM to allow for longer operand lifetimes. A separate control
with this launch bound and the original schedule beat Staggered on all
four aligned shapes tested. The two production variants matched bitwise
on 260 inputs and exceeded the reference threshold on the same five.

### BF16x3 register blocking and split reuse

Three independent launchers in `kernels/advance_prefetch.cu` share the
Prefetch pipeline. The original Prefetch and Staggered specializations
retain the same machine code on sm_86 with CUDA 13.2.

| Launcher suffix | NCU blocked_kernel ID | CTA | Input fragments per warp tile | Registers/thread | Shared KiB |
|---|---:|---|---:|---:|---:|
| prefetch | separate kernel | 64×64 | 8 | 128 | 21 |
| fragments | 2 | 64×64 | 6 | 126 | 21 |
| split | 3 | 128×64 | 8 | 128 | 33 |
| combined | 4 | 128×64 | 6 | 124 | 33 |

`launch_sgemm_advance_fragments` keeps the 2×2 register block of 16×16
outputs. It consumes Al×Bh before recycling the two Al slots for Bl,
keeping both high operands live. The correction order is unchanged.
`launch_sgemm_advance_split` shares B across four warp rows, halving
the number of B splits on aligned tiles. The default case executes
25,165,824 packed conversions compared with 33,554,432 in Prefetch.
`launch_sgemm_advance_combined` enables both changes.

Two randomized 31-round CUDA event runs on the RTX 3070 Ti Laptop gave
these pooled medians. Clocks were unlocked. Ratios above one are faster.

| M × N × K | cuBLAS ms | Prefetch ms | Fragments × | Split × | Combined × |
|---|---:|---:|---:|---:|---:|
| 1024×512×2048 | 0.22391 | 0.23691 | 0.998 | 0.795 | 0.795 |
| 512³ | 0.03512 | 0.03653 | 1.028 | 1.077 | 1.075 |
| 1024³ | 0.23932 | 0.24051 | 1.003 | 1.033 | 1.033 |
| 2048³ | 1.92512 | 1.88006 | 0.998 | 0.975 | 0.974 |
| 4096³ | 15.12245 | 15.70560 | 0.988 | 0.974 | 0.997 |

The larger tile makes load balance sensitive to the grid size. At N=128
and K=2048, increasing M from 2944 to 3072 raised the Split grid from 46
to 48 blocks on 46 SMs. Its speed relative to Prefetch fell from 1.085×
to 0.795×. Keep the launchers independent.

For the default Prefetch launch, NCU measured 34.4 dense BF16 TFLOP/s
against a 41.9 TFLOP/s dense Tensor Core ceiling. DRAM and L2 traffic
implied ceilings of 107.7 and 82.2 TFLOP/s. Math Pipe Throttle accounted
for 63.55% of active warp cycles, with 99.38% of those stall samples at
HMMA. Fixed-latency Wait accounted for 13.44%. Use the non-sparse BF16
operation counter for this roofline. It includes three products and tile
padding, while the benchmark reports effective SGEMM work of 2MNK.

All three variants matched Prefetch bitwise on 260 cases each. The same
five Gaussian or long-K cases failed the 5e-4 scaled error gate against
the FP64 reference for all four kernels. The default case passed.

### BF16x3 MMA scheduling

`launch_sgemm_advance_mma` keeps Prefetch's four warps, 64×64×16 tile,
two shared stages, and reduction order. It starts the first warp-tile
row of Al×Bh before loading the following FP32 inputs. Independent main
products separate residual updates in the source. In the sm_86 steady
loop, four of the 24 HMMA instructions move before the global loads.
Both aligned kernels use 128 registers per thread and 21 KiB per CTA.

Two 31-round randomized trials on the RTX 3070 Ti Laptop with unlocked
clocks measured pooled medians of 0.25071 ms for Prefetch, 0.24286 ms
for MMA and 0.23721 ms for cuBLAS at 1024×512×2048. MMA won all 62 pairs.
It improved 12 of 14 median times, with regressions at 1024×513×2048
and 1024×516×2048. The benchmark keeps both entries independent.

Default-shape NCU Wait dropped from 13.44% to 11.25% and Barrier from
9.45% to 7.14%. Math Pipe Throttle rose from 63.29% to 67.24% while
dense BF16 throughput increased from 81.82% to 84.74% of peak. The new
schedule improved throughput despite persistent HMMA contention.
All 260 outputs matched Prefetch bitwise, including the same five
failures against the FP64 reference described above.

### BF16x3 N-tail scheduling

`launch_sgemm_advance_tail` launches one kernel on the caller's stream.
It keeps the MMA path for aligned N, incomplete M or K tiles, K=0 and
unaligned A. For N-only tails, interior CTAs keep the full 64×64 MMA
schedule. The last CTA column uses the following warp layouts.

| N mod 64 | Computed edge | Warp output | Grid x direction | Schedule |
|---|---|---|---|---|
| 1–16 | 64×16 | 16×16 | M | MMA |
| 17–32 | 64×32 | 16×32 | M | MMA |
| 33–48 | 64×48 | 16×48 | M | MMA |
| 49–63 | 64×64 | 32×32 | N | guarded Prefetch |

All four warps participate in both shared-memory stages and barriers.
B loads and C stores fall back to scalar accesses for incompatible
strides or pointer alignments. The dispatch table includes six N-tail comparisons
against MMA after the default table. The aligned Tail row reuses MMA.

On the RTX 3070 Ti Laptop with M=1024 and K=2048, two randomized 31-round
runs gave 1.317× over MMA at N=513 and 1.293× at N=516. The median speedup
over N=513 through 575 was 1.179×. At remainders 49–63 the original
Prefetch was faster than Tail in this sweep. At M=512, N=516, K=2048,
Tail was 1.3% slower than MMA. GPU clocks were unlocked.

At N=513, NCU counted 1,622,016 HMMA instructions versus 1,769,472 in
MMA and 11.21M versus 14.97M total warp instructions. Registers rose
from 140 to 147 with no spills. The schedule preserved bitwise equality
with MMA and Prefetch on 1,165 test cases including all N remainders.
Five cases exceeded the same FP64 reference threshold as before.

### Shape-aware BF16x3 dispatch

`launch_sgemm_advance_auto` in `kernels/advance_dispatch.cpp` enqueues
one existing kernel on the supplied stream and returns its name. The
full table includes Auto. A second table compares Auto to four candidates
and cuBLAS using seven shuffled rounds per shape. The last two columns
are 100 times the cuBLAS or fastest candidate time divided by Auto time.

```cpp
using namespace cuda_op_lab::sgemm;
const char* selected = launch_sgemm_advance_auto(a, b, c, m, n, k, stream);
```

The default path uses no timing events or synchronization. It estimates
the maximum number of 64×64 CTAs per SM from the grid and device SM count.
Split doubles the M extent and warp count per block. Even CTA counts favor
Split when M is divisible by 128 and K can amortize the extra work. Tail
usually wins for partial N tiles with complete M and K tiles. For wide
edges and mixed tails the selector also considers Prefetch. MMA covers
short reductions and poorly balanced Split grids. These rules were
calibrated on an RTX 3070 Ti Laptop with 46 SMs. They cannot guarantee
the fastest kernel on every input or GPU.

For recurring shapes, optionally call `tune_sgemm_advance_auto(a, b, c,
m, n, k, stream)` once before the regular launch loop and check its
`cudaError_t` result. It writes C repeatedly, synchronizes stream events,
and keeps the lowest median of five rotated measurements. Inputs must
remain valid and separate from C. Call it outside CUDA Graph capture.
Tail is skipped when it aliases MMA. The thread-local cache holds up to
64 distinct shape and pointer-alignment keys for the current device.
It uses FIFO replacement and resets on an observed device change. The
regular Auto call works during capture and the graph records the chosen
kernel. Replaying the graph does not re-evaluate the shape.

In a 238-shape sweep on sm_86 with unlocked clocks, default Auto delivered
at least 99% of the best throughput among the four direct launchers on
228 shapes. Its geometric mean throughput was 99.72% of the fastest
candidate and 93.71% of cuBLAS. For 1024×512×2048, Auto selected MMA
and reached 97.56% of cuBLAS. The 1024×513×2048 and 1024×516×2048 cases
selected Tail and reached 114.07% and 118.88% respectively. The BF16x3
approximation has the same accuracy limitations as the direct launchers.
