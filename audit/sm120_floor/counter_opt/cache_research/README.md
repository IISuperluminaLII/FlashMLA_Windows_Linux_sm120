# SM120 dense training on the RTX PRO 6000

**2 January 2027, Ubuntu on WSL.** Keep **11/9** for normal BF16 training. Both variables can stay unset. Choose **0/0** to reproduce the legacy reduction order. Set both before launching the Python process. The [usage notes](../../../../README.md#sm120-dense-training-tiers) include shell commands. Changing the tier leaves raw MMA enabled.

**Keep raw MMA enabled.** Setting both `*_MMA` switches to zero reaches a separate fallback. The [four-case rerun](../results/cache_research/checked_mmaoff.json) produced finite values, but the [independent fallback check](../results/cache_research/checked_mmaoff_fp64.txt) failed 24/24 unequal-length FP64 cases. With one query and two keys at equal scores, dV was [0.5, 0] instead of [0.5, 0.5]. This existing fault remains outside the 11/9 and 0/0 tier paths.

The production changes in this follow-up affect only SM120 launch and buffer handling. The arithmetic in the attention kernels stays intact. The [historical S2 measurements](../README.md) used the same dense source files as the supplied 18321a7 snapshot. All nine source hashes matched that snapshot in the [S2 recheck](../results/cache_research/recheck_S2.txt).

## Final WSL checks and timings

One visible RTX PRO 6000 Blackwell Workstation Edition, UUID `GPU-8458a740-0aea-740f-c13c-18b24003ad3b`, compute capability 12.0, 188 SMs, 128 MiB L2 and a 600 W limit. CUDA 13.0 on driver 621.40, PyTorch 2.13.0+cu130 in the 150BLLM environment. The [final build](../results/cache_research/checked_build.txt) compiled the two dense translation units sequentially with an 8 GiB RAM cap and reused the seven unchanged objects from the private 18321a7 build. GPU checks ran one at a time with a 16 GiB process-group cap, no swap, and [Windows and WSL memory reserves](../../guard.py).

| Extension SHA-256 prefix | Meaning |
|---|---|
| `4d1a950a` | Installed 11-13 control, untouched |
| `d6357655` | Supplied 18321a7 WSL snapshot |
| `9b14e4e0` | Intermediate build labeled `final` in the logs. Used for the upstream suite |
| `e977e7bd` | Final build labeled `checked`, including the immediate CUDA error check after TMA forward |

The [binary comparison](../results/cache_research/kernels.txt) verifies the final source files against the two rebuilt translation units and compares SM120 machine code section by section. All **86 forward and 95 backward executable sections** match 18321a7 exactly in both builds. Host launch logic and buffer staging changed. The [adapted upstream runs](../results/cache_research/final_author.txt) passed [18 dense cases](../results/cache_research/author/author.txt), [16 grouped forward cases](../results/cache_research/author/author_gqa.txt) and [eight 8K references](../results/cache_research/author/ref8k.txt). The large reference splits independent heads to limit memory use.

The [timing harness](vapor.py) captured forward and backward together using the supplied Vapor cases, the same tensors, stream and Python interface, and 11/9 on all three builds. It warmed up each graph, shuffled the three builds in each round, and discarded the first three rounds. Each of the 21 measured CUDA-event samples averaged five replays, or two for full rows. The percentages below compare [median attention times](../results/cache_research/checked_timing.txt) with the installed control. They exclude the rest of the model and optimizer.

| Vapor layout | Installed ms | 18321a7 ms | Final ms | Time saved vs installed |
|---|---:|---:|---:|---:|
| 2 × 16K mixed | 2.7067 | 2.3849 | 2.3866 | 11.83% |
| 2 × 16K short | 1.4523 | 1.0028 | 0.9982 | 31.27% |
| 2 × 16K full | 16.8070 | 16.1323 | 16.1464 | 3.93% |
| 8 × 4K mixed | 1.8957 | 1.5884 | 1.5897 | 16.14% |
| 2 × 16K peaky | 2.7343 | 2.4134 | 2.4137 | 11.73% |

The final build won 105/105 samples against installed. The corresponding medians were within 0.5% of 18321a7 in every case. These ordinary-workload improvements came from changes already on the branch.

A separate [padding stress test](../results/cache_research/checked_padding.txt) isolates the new compact-map bound. Three documents of lengths 65, 63 and 128 use only 256 tokens. With 512, 4,096 and 65,536 reserved document slots, the final build saved 6.06%, 74.31% and 93.73% relative to 18321a7. The largest case fell from 2.040 to 0.128 ms, winning 31/31 pairs. Such extreme padding is outside the five standard Vapor layouts.

The [final dQ replay](../results/cache_research/checked_repeat.txt) found 919 changed entries out of 50,331,648 on mixed rows against installed, relative L2 4.02e-6. Repeating the same final graph 12 times gave a median 4.27e-6 and a maximum 4.54e-6. Its error against FP64 was 0.002474. The [fixed-length recheck](../results/cache_research/checked_fixed.txt) wrote all dK and dV rows.

## Dispatch and edge cases

The [final profiler trace](../results/cache_research/checked_default.txt) confirms that unset and 11/9 select the same kernels. Both widths passed the independent overrides as well. The [offline verifier](evidence.py) checks the [run summary](../results/cache_research/verified.txt) from the saved samples. Both configurations passed 133 dense regressions, 24 unequal-length FP64 checks, eight launch and output-buffer cases, and all five input layouts. See the [11/9](../results/cache_research/checked_unset_layouts.txt) and [0/0](../results/cache_research/checked_legacy_layouts.txt) layout logs.

On the [44 supplied fixtures](../results/cache_research/checked_compare.txt), the new default matched explicit 11/9 on 18321a7 for output, LSE, dK and dV wherever present. On the first eager call, dQ differed in 20 cases. The 0/0 build reproduced all tensor hashes across both eager calls and graph replay on 44 cases, including the offset-by-two-bytes case missing from the earlier legacy comparison. All 43 shared cases matched explicit 0/0 on 18321a7. The [input manifest](../results/cache_research/fixtures.sha256) identifies the original scripts and saved comparisons.

- [Forward](../../../../csrc/sm120/prefill/dense/fmha_cutlass_fwd_sm120.cu) selects 11 and [backward](../../../../csrc/sm120/prefill/dense/fmha_cutlass_bwd_sm120.cu) selects 9 by default. The [fresh-process profiler test](../../../../tests/sm120_tier_defaults.py) failed as expected on an [intermediate 0/0 build](../results/cache_research/red_119.txt). It checks both 128/128 and 192/128, the explicit tiers, and each direction alone. Grouped forward retains its own tier 11 specialization. Backward expects equal head counts.
- The [old installed binary](../results/cache_research/fixed.txt) left the last 256 dK and dV rows of **each** 512-token sequence unwritten when batch was two and fixed-length mode was selected. We initialized the gradient buffers to NaNs to make this visible. Its relative dQ error was 0.23783. The fix already in 18321a7 covers both sequences and reduced that error to 0.00247 against FP64. Variable-length mode was unaffected in this test.
- The existing [SM120 input handling](../../../../csrc/sm120/prefill/dense/sm120_dense_layout.h) accepts directly addressable strides for tensor maps and copies unsupported views into aligned contiguous storage. One BF16 element of offset misaligns the input by two bytes. The [layout test](layouts.py) exercises the five original audit fixtures, repacks gradients into Q, K and V and compares with contiguous copies and independent FP64 attention. The installed control's misaligned access was excluded from our rerun.
- Separately, the low-level API allowed caller-supplied output views that the kernel could not address. The [row-major LSE regression](../results/cache_research/red_buffers.txt) exposed overlapping writes. Custom output and LSE buffers now receive a same-stream copy from correctly laid-out scratch when needed. The ordinary public API supplies the expected storage and skips that copy.
- The [launch regression](../results/cache_research/red_grid.txt) passed at 65,535 singleton sequences and failed at 65,536. The [planner](../../../../csrc/sm120/prefill/dense/fmha_fwd_mma_sm120.cuh) now uses the compact map when a rectangular launch would exceed grid.z. Explicitly disabling compaction for that case raises a descriptive error. Every scheduled nonempty tile accounts for at least one distinct token, so the compact map also needs at most one entry per token. This reduces excess work when many more boundary slots than tokens are reserved. The [test](../../../../tests/sm120_dense_limits.py) covers 65,535 through 65,537 at both widths plus caller-owned buffers. Signed unit inputs make the zero-gradient reference exact. An [earlier random-input probe](../results/cache_research/red_batch.txt) had roundoff up to 3.21e-6 even below the grid limit. That residual was separate from the launch failure.

## What changed in dQ

The audit's dQ differences are reproducible at 11/9. The [backward kernel](../../../../csrc/sm120/prefill/dense/fmha_bwd_mma_sm120.cuh) sums contributions from different KV tiles into FP32 scratch. Which block finishes first can change the order of additions and sometimes the final BF16 rounding. With a causal mask, the first 64 query rows can use only the first KV tile. The second 64 rows have at most two contributions. Every differing dQ value in our [four replay cases](../results/cache_research/dqcmp.txt) was at local row 128 or later.

Here are 12 consecutive graph replay comparisons per build, each with 50,331,648 dQ entries. Relative L2 means the norm of the vector difference divided by the reference norm. The cross-build column is one comparison on the same input. The two repeat columns show median within-build variation.

| Vapor batch | Installed vs 18321a7 | Installed repeat | 18321a7 repeat |
|---|---:|---:|---:|
| Two mixed rows | 4.31e-6 | 4.10e-6 | 4.60e-6 |
| Two short-document rows | 8.50e-7 | 9.36e-7 | 4.75e-7 |
| Two full 16K rows | 1.31e-5 | 1.12e-5 | 1.24e-5 |
| Recreated soak input 1858 | 1.07e-5 | 9.72e-6 | 1.02e-5 |

Both libraries measured about 0.002474 relative dQ error on mixed rows and 0.002574 on short rows against FP64. Full-length rows were checked against each other only. These samples show some variation in repeatability. A single pair cannot establish a systematic bias.

The supplied soak summary counted 6,000 installed-to-branch comparisons and a separate 2,000 installed repeats. Its 7.36e-5 and 1.94e-5 maxima compare the lengths of per-head 256-token gradient chunks, using the larger length as denominator. They use different sample counts and do not directly measure the norm of the gradient difference. We checked the supplied scripts and replayed the reported peak input. We did not repeat that whole soak.

An [experimental permutation](../dqprobe_bwd.py) interleaved KV tiles at different strides. Stride eight reduced the [median number of changed entries](../results/cache_research/schedule.txt) from 1,047.5 to 12 on mixed documents, but [forward plus backward](../results/cache_research/schedule_time.txt) rose from 2.328 to 4.573 ms. Full 16K rows still had a median 1,393 differing entries. No permutation was added to production.

## Cache and tensor activity

We ran Nsight Compute on the forward kernel with application replay, no cache flush and no clock override. Each measurement followed five warmups of the same input. Three captures varied the order of eight builds or settings. Each capture contained 32 measured launches over six profiler passes. The [summary](summary.py) checks the ordinal mapping, GPU, exact output and LSE comparisons, and identical dynamic tensor instruction counts. See the [medians](../results/cache_research/counters.txt), [capture 1](../results/cache_research/capture1.csv), [capture 2](../results/cache_research/capture2.csv) and [capture 3](../results/cache_research/capture3.csv). These cache conditions differ from kernel replay with flushed caches. NVIDIA describes [application replay and cache control](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#application-replay).

L2 hit rate counts sectors. Read hit rate excludes writes. L2 throughput and tensor activity are percentages of their respective sustained peaks over elapsed cycles. DRAM reads are MiB per profiled kernel. The first three rows share a four-row mixed-document input with eight heads and 4,096 tokens per row. The uniform case has two 4,096-token rows and 128 heads.

| Workload and setting | L2 hit | Read hit | L2 throughput | DRAM reads | Tensor activity |
|---|---:|---:|---:|---:|---:|
| Mixed S2 | 59.89% | 60.20% | 29.62% | 126.77 | 43.93% |
| Mixed streaming Q + retained KV + descriptor prefetch | 86.44% | 84.87% | 31.05% | 48.23 | 45.48% |
| Mixed async Q + smaller last transfer | 56.05% | 59.52% | 30.27% | 126.77 | 46.57% |
| Uniform S2 | 89.05% | 89.98% | 34.29% | 1,096.11 | 83.88% |
| Uniform async Q | 89.13% | 90.00% | 34.63% | 1,094.73 | 85.23% |
| Uniform cache hints + descriptor prefetch | 89.33% | 90.35% | 34.28% | 1,056.37 | 83.57% |

All timing claims below use separate, shuffled CUDA-event samples. Profiling time is excluded. A positive percentage is a reduction in the median elapsed time.

- [Q staging](../qopt1_fwd.py) tested 16-byte [asynchronous copies](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async), cache operators and load orders. The rolled streaming loads saved [4.35% on mixed rows](../results/cache_research/qopt1_f_3197.txt) and cost 6.28% on the 64-token workload. The 128-head tensor activity improvement translated to just 0.33% less forward time.
- [Partial transfers](../qopt2_fwd.py) use 64-row K and V tensor maps for a final partial tile when at most 64 rows remain. On 64-token documents L2 traffic fell from 485.50 to 326.56 MiB and DRAM reads stayed at 256.01 MiB. The read hit rate fell from 38.52% to 0.15% because the kernel stopped requesting data that would have hit L2. [Short and mixed forward](../results/cache_research/qopt2_f_8227.txt) improved by 2.41–4.85% with mode 11. [Training](../results/cache_research/qopt2_fb_7641.txt) improved by only 0.04–0.63% on those four cases. An earlier run with possible concurrent activity was excluded.
- [Cache policy](../qopt3_fwd.py) tested retaining K/V in L2, streaming Q and prefetching the tensor-map descriptors separately and together. Mode 7 saved [7.32% in mixed four-row forward](../results/cache_research/qopt3_f_5817.txt), cost 0.52% at eight rows and cost 4.72% on 64-token documents. It lost 0.02–0.46% on all five [Vapor training medians](../results/cache_research/cache_train.txt). Those small losses do not establish a statistically significant slowdown in every case. They provide no consistent training advantage.
- With 32,768 actual Vapor tokens, smaller transfers and async Q saved [1.01–3.82% of forward](../results/cache_research/cache_forward.txt) on the four packed cases. Combined time ranged from a 0.19% loss to a 1.04% saving across all five, including full rows. None of these prototypes was promoted. There is no additional tuning variable.

## Precision and scope

The upstream [dense reference test](https://github.com/deepseek-ai/FlashMLA/blob/7f55c7151acfeaacfd610c022aaa26f836c9fac1/tests/test_fmha_sm100.py#L115-L137) checks dQ numerically and disables the bit-repeatability assertion for dQ. It requires repeatable output, LSE, dK and dV. Its dense implementation targets SM100. SM90 does not provide a second equivalent dense training kernel in this upstream version.

SM120 keeps BF16 operands and FP32 accumulation. Existing implementation differences matter. The [SM100 forward](https://github.com/deepseek-ai/FlashMLA/blob/7f55c7151acfeaacfd610c022aaa26f836c9fac1/csrc/sm100/prefill/dense/collective/sm100_fmha_mla_fwd_mainloop_tma_warpspecialized.hpp#L550-L632) updates the row maximum each tile. SM120 tier 11 defers small rescalings. The [SM100 backward](https://github.com/deepseek-ai/FlashMLA/blob/7f55c7151acfeaacfd610c022aaa26f836c9fac1/csrc/sm100/prefill/dense/kernel/sm100_fmha_bwd_mla_kernel_tma_warpspecialized.hpp#L1212-L1233) quantizes dS before applying the scale in [dQ conversion](https://github.com/deepseek-ai/FlashMLA/blob/7f55c7151acfeaacfd610c022aaa26f836c9fac1/csrc/sm100/prefill/dense/kernel/fmha_kernel_bwd_convert.hpp#L119). SM120 scales dS before BF16 conversion. These tests establish agreement within the measured tolerances. They cannot establish bitwise equivalence or performance parity across devices.

[Precision checks](../results/cache_research/precision.txt) covered S2 and 12 private forward variants at two scales, 18 boundary lengths, poisoned neighboring documents, and scores just below and above the rescale threshold. The checked variants kept O, LSE, dK and dV identical to S2 and bounded dQ differences. A higher counter is possible on this card, but none of these experiments establishes a silicon floor.

## Reproducing the checks

Start in the checkout root under Ubuntu WSL. The archived binaries live under `$HOME/fmla_floor_870f366/counter_opt`. The source and CUDA objects for the original comparison live in `$HOME/fmla_tony_18321a7`. The supplied fixtures and previous hashes are under `../../tmp/session_tools`. They remain in place. The [build helper](relink.py) uses the snapshot's compiler flags, the current SM120 source files and a private destination. The [test driver](verify.sh) pins the workstation card by UUID. Tests in `tests/` do not require the external fixtures.

```bash
source env_sm120.sh
W="$FMLA_ROOT/audit/sm120_floor/counter_opt/cache_research"
out=$(mktemp -d "$HOME/fmla-repeat.XXXXXXXX")
bash "$W/verify.sh" "$out" dispatch tests training fixtures author
"$PY" "$W/summary.py" "$W/../results/cache_research" capture1 capture2 capture3
```

The [counter commands](profile.sh) target the retained S2 and experimental builds. Three different launch orders are recorded in the capture logs. In the earlier logs the stage `zero` denotes a build whose **default** was 0/0. Runs explicitly labeled `TIERS 11 9` set those values on every build, including that intermediate one. The shipped dispatchers use 11/9 when the variables are absent.
