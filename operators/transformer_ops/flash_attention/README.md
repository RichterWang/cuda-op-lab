# Flash Attention

Forward self-attention with BF16 inputs and output, FP32 accumulation, and head dimensions 64 and 128. The project targets sm_86 (RTX 3070 Ti Laptop).

The operator computes `O = softmax(Q K^T / sqrt(d)) V` with an optional causal mask,
for shapes `[batch, heads, seq_len, head_dim]`.

## What this directory is testing

Attention is the first operator here that is not memory bound. `stable_softmax` and
`rms_norm` both had a hard bandwidth ceiling and the whole exercise was closing the
gap to it. Attention has `O(N^2 d)` arithmetic against `O(N d)` of input, so the
arithmetic intensity grows with sequence length and the bottleneck moves.

That changes what a version has to prove. Removing bytes is no longer automatically
a win, and the benchmark reports TFLOPS, algorithmic HBM traffic, and speedup
side by side so a version that cut traffic while losing wall time cannot hide.

## Versions

| version | idea | status |
|---|---|---|
| `v0_unfused` | three kernels, `S = QK^T` materialized to DRAM | baseline |
| `v1_fused_row` | one block per query row, online softmax, `S` never exists | slower than v0 — see below |
| `v2a_tiled_pipelined` | eight query rows reuse a K/V tile, asynchronous K staging | original `flash_attention_v2` target and launcher |
| `v2b_tiled_pipelined` | packed V reads and swizzled shared memory | full and lite |
| `v3_tensorcore` | BF16 Tensor Core QK and PV, 64 queries per block, online softmax | full and lite |
| `v3b_tensorcore` | launch-bounds experiment to change register pressure and occupancy | lite only |

V3 rounds the softmax weights to BF16 for the second matrix product. It uses
64 K/V rows per tile for D=64 and 32 for D=128. The same row-scale ULP limit
applies to all six kernels. The [ablation experiments](ablation/README.md)
isolate V access patterns and the K pipeline in the V2 family.

## Build and run

Run these commands from the CUDA Op Lab root with the CUDA toolkit on PATH.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target bench_flash_attention bench_flash_attention_lite profile_flash_attention_v0 profile_flash_attention_v2
ctest --test-dir build -R '^flash_attention_' --output-on-failure
bin=build/operators/transformer_ops/flash_attention
"$bin/bench_flash_attention_lite"
"$bin/bench_flash_attention" results/raw/flash_attention
```

- CTest runs Lite and the V0 profiling check. Lite compares six kernels with a
  CPU FP64 reference at N=1,31,32,33,63,64,65,129,256 for both head dimensions
  and both masks. Non-finite values or errors above 2 BF16 ULP at the row scale
  fail the test. It also times six representative workloads.
- The full benchmark checks N=256 against the reference, then measures five
  kernels on 60 workloads (B=1,2,4, H=8, N=128,512,1024,2048,4096, both head
  dimensions and masks). It checks every timed output for NaN or Inf. Each
  measurement uses five warmups and 30 samples. The optional output directory
  defaults to `results/raw/flash_attention` relative to the current directory.
  Runs replace `accuracy.csv`, `raw_timings.csv` and `summary.csv` there.
- The V0 workspace uses `4 * B * H * N * N` bytes, up to 2 GiB on the full
  grid. Check the summary status for skipped allocations. Speedups use V0 on
  the same shape. HBM traffic is an algorithmic estimate.

## Profiling

```bash
bin=build/operators/transformer_ops/flash_attention
"$bin/profile_flash_attention_v0" --check
"$bin/profile_flash_attention_v0" 2 8 2048 64 0 30 5
"$bin/profile_flash_attention_v2" 1 8 2048 128 1
```

The first five shape arguments are B, H, N, D and causal (0 or 1).
V0 separately times QK, softmax and PV using CUDA events. Its optional trailing
arguments select samples and warmups. The check compares the instrumented
copy with the original V0 on a non-default stream. Use `--ncu` before the
shape for a launch without events. V2 launches only V2a, once by default,
with an optional iteration count after the shape.

Configure with `-DFA_V3_DEBUG_DUMP=ON` to inspect the first V3 tile via
`v3_dump_{q,k,s,p}.bin`. This synchronizes the launcher and is off by default.

## Original V0 and V1 measurements

```
head_dim=64:   block=128  tile_n=64  shared=33808B  regs=48  local=0B  blocks/SM=2
head_dim=128:  block=128  tile_n=32  shared=34064B  regs=48  local=0B  blocks/SM=2
```

| shape | causal | v0 ms | v1 ms | v0 TFLOPS | v1 TFLOPS | speedup |
|---|---|---|---|---|---|---|
| b4 h8 n512 d64 | no | 6.06 | 12.48 | 0.35 | 0.17 | 0.49x |
| b4 h8 n512 d64 | yes | 2.96 | 4.87 | 0.36 | 0.22 | 0.61x |
| b2 h8 n2048 d64 | no | 37.89 | 75.93 | 0.45 | 0.23 | 0.50x |
| b2 h8 n2048 d64 | yes | 23.10 | 37.79 | 0.37 | 0.23 | 0.61x |
| b1 h8 n2048 d128 | yes | 22.17 | 41.48 | 0.39 | 0.21 | 0.53x |
| b1 h8 n4096 d64 | yes | 50.18 | 74.93 | 0.34 | 0.23 | 0.67x |

Accuracy: all kernels within 0.5 bf16 ULP at the row scale.

## v1 is slower than v0, and the reason is not the traffic

This is the useful result in the directory so far, so it is worth stating plainly
rather than burying it.

v1 does exactly what the flash attention paper describes: it never materializes the
score matrix. On paper that removes `5 N^2` fp32 words of DRAM traffic per
(batch, head). It is still 0.49–0.67x of the baseline at every shape measured.

The reason is that **neither kernel was ever bandwidth bound at these shapes.** Both
sit between 0.2 and 0.45 TFLOPS on a card that will do roughly an order of magnitude
more. Removing DRAM traffic cannot buy anything when DRAM was not the constraint —
v1 traded a non-bottleneck for two real ones:

- **Occupancy.** The K and V tiles are held in fp32, 33 KB per block, which caps
  residency at 2 blocks per SM: 256 of 1536 available threads, about 17%. There is
  not enough work in flight to cover shared-memory and `exp()` latency.
- **No query reuse.** Each block loads the whole K/V sequence to serve one query
  row. A loaded tile feeds one dot product and one weighted add, then is discarded,
  and the next block loads the same slab again. The `HBM GB` column shows this
  directly: 17.2 GB for v1 against 1.36 GB for v0 at `n2048 d64` dense.

V2 addresses both by sharing each loaded K/V tile across eight query rows.

The fused algorithm is not wrong. The claim it makes — that fusion removes the
`O(N^2)` intermediate — is true and the benchmark confirms the traffic reduction.
What v1 establishes is that the traffic reduction alone is not where the speedup
comes from on this hardware at these shapes. Fusion is what makes the reuse
*possible*; the reuse is what makes it *fast*. v1 exists to separate those two
claims, which is why it stays in the tree instead of being replaced in place.

## Two things that were measurement bugs, not kernel bugs

Both were caught by numbers that did not make sense, and both are worth recording
because the wrong conclusion was available and cheap.

**A 32-way bank conflict, read as an algorithmic limit.** The score loop reads
`k_tile[tid][dim]`. With a row stride of `HeadDim` floats and `HeadDim` a multiple
of 32, the bank index reduces to `dim % 32` — every lane in the warp hits the same
bank, on every one of the `HeadDim` iterations. Padding the stride by one float
made v1 go from 0.31–0.43x to 0.49–0.67x. The remaining gap is the real algorithmic
problem; without the padding fix, roughly a third of it would have been
misattributed to the algorithm.

**ULP measured per element, on an output that cancels.** The first accuracy check
normalized each element's error by that element's own magnitude, which is the right
question for `rms_norm` (output is `x * g / rms`, same order as its input) and the
wrong one here. Attention output is a convex combination of zero-mean V rows, so it
cancels: an element can land near zero while every term producing it was order 1,
and the achievable absolute error is set by the terms, not the result.

The tell was that the *unfused baseline* reported 7.0 ULP at `head_dim=128` while
the fused kernel reported 1.0 on the same input. Two implementations sharing no
arithmetic do not disagree by 7x because one has a bug that spares the other. The
metric was reading cancellation. Normalizing by the row's largest element — the
scale the row's arithmetic actually operated at — puts both under 0.5 ULP.
