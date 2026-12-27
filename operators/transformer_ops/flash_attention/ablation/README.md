# Attention ablation experiments

- `a_overall`: V0, V2a and V2b end-to-end comparison; the implementations live in [kernels](../kernels).
- `b_v_access`: V2a, B01, B10 and V2b; B01/B10 are independent V load/layout controls.
- `c_v2a_pipeline`: V2a K synchronous single-buffer, asynchronous single-buffer and asynchronous double-buffer controls.
- `d_v2b_pipeline`: V2b K asynchronous single-buffer versus the existing double-buffer pipeline. V shared-memory layout and packed loads are retained. Buffering and prefetch schedules change together.

Build this optional target explicitly from the repository root. The executable
runs FP64 reference checks for eight variants before timing. Its arguments
select the number of samples and calls per sample. Use at least two samples
for quartiles.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target ablation_experiments -j4
op=operators/transformer_ops/flash_attention
build/"$op"/ablation/ablation_experiments 30 1
python3 "$op/ablation/summarize.py"
```

Timing, correctness and summary files go under
`results/raw/flash_attention/ablation/` relative to the working directory.
Rerunning an experiment overwrites its CSV files. The correctness sweep
covers 14 sequence lengths through 256, two head dimensions, both masks
and five input patterns.

For Nsight Compute, run the following commands individually from the same
directory. The scripts use `ncu` on PATH and the `build` directory by default.
Set `NCU_BIN` or `BUILD_DIR` to override those paths.

```bash
op=operators/transformer_ops/flash_attention
bash "$op/ablation/profile.sh"
bash "$op/ablation/profile_metrics.sh"
bash "$op/ablation/d_v2b_pipeline/profile.sh"
python3 "$op/ablation/d_v2b_pipeline/summarize_ncu.py"
```
