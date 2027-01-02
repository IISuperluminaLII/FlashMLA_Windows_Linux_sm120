# SM120 dense attention on the RTX PRO 6000 Blackwell

**Follow-up** — [11/9 defaults, dQ repeatability, packed inputs and L2 experiments](counter_opt/cache_research/README.md) covers the later WSL checks, including the two SM120 boundary fixes since S2.

**Current working tree, 2 January 2027.** The [S2 counter-guided results](counter_opt/README.md) supersede the V14 timing and resource figures below. On the same WSL card the two updated SM120 headers recovered the 128-head forward loss. S2 saved 4.07–4.18% there and 20.26–21.52% on mixed-document forward plus backward compared with the installed control. The compiled MLA layer saved 8.37%. Full-model speed remains unresolved. The live installation remains unchanged.

## Earlier V14 results

**Follow-up on 2 January 2027.** The [main-branch audit comparison](MAIN_AUDIT_COMPARISON.md) includes the new [hardware counters](results/counters/medians.txt), a [uniform forward control](results/counters/uniform_timing.txt) and [independent correctness probes](results/counters/routes/). V14 default and split MMA each passed 24/24 unequal-length FP64 checks. The forced fallback failed all 24. Dense decode and sparse prefill still have empty-row sentinel errors.

On this machine the candidate cut **15.50–16.39%** off the elapsed time for mixed-document attention and **52.33–57.57%** for 64-token documents, including backward. The [candidate](results/v14/binaries.txt) won 418 of 420 paired comparisons across the ten standard workloads. The smallest median win in that set was 1.67% at 128 heads, where forward alone regressed by 0.15–0.27%.

The largest measured gains were on [uneven 128-head sequences](results/v14/wide.txt), which took **61.31–71.60% less time** at the author’s 4,096 and 8,192 settings. The compiled 150BLLM MLA layer took **6.25% less time**. The full-model timing was inconclusive. These results establish a faster implementation for these workloads. They cannot establish a universal hardware floor. No other GPU was used.

## Hardware and method

Ubuntu WSL, Python 3.12.3 in 150BLLM, PyTorch 2.13.0+cu130, CUDA 13.0, driver 621.40. The process saw a single RTX PRO 6000 Blackwell Workstation Edition selected by UUID. The configured power limit was 600 W. The [device record](results/device.txt), [extension hashes](results/v14/binaries.txt) and [source hashes](results/v14/sources.sha256) identify the comparison. The installed `.so` was kept intact. The comparison used the 150BLLM settings, including forward 11, backward 9 and compact grids. The private extension uses its defaults. The tested binary is in `$HOME/fmla_floor_870f366/v14/flash_mla/` in WSL. Rebuild from these working sources to use the changes in a regular installation. The main benchmark loads both binaries into the same process through [duo.py](../sm120_author_870f366/duo.py). There is no new tuning switch.

The [paired benchmark](../sm120_author_870f366/automatic.py) captures separate CUDA graphs with the same input tensors and upstream gradient. It shuffles replay order and records CUDA-event time per replay. Each run measures 21 pairs after warmup. Each timing is an average of 2–12 replays depending on the shape. The repeat starts a new process with the same seeds. Positive percentages mean less elapsed time, calculated as 100 × (1 − candidate median / installed median). Times below are forward plus backward. Dimensions are batch × tokens per row × query heads. Q and K are BF16 with width 192, V has width 128, and attention is causal.

| Workload | Installed ms | Candidate ms | Saved | Repeat saved | Wins across both runs |
|---|---:|---:|---:|---:|---:|
| Mixed 4×4096×8 | 0.73836 | 0.62393 | 15.50% | 15.52% | 42/42 |
| Mixed 8×4096×8 | 1.50102 | 1.25581 | 16.34% | 16.39% | 42/42 |
| 64-token docs 4×4096×8 | 0.69133 | 0.29365 | 57.52% | 57.57% | 42/42 |
| 64-token docs 8×4096×8 | 1.43762 | 0.68486 | 52.36% | 52.33% | 42/42 |
| 1,536 slots 4×4096×8 | 0.90758 | 0.34026 | 62.51% | 62.49% | 42/42 |
| Uniform 4×4096×8 | 2.36661 | 2.18754 | 7.57% | 7.82% | 42/42 |
| Uniform 8×4096×8 | 4.62909 | 4.42020 | 4.51% | 4.45% | 42/42 |
| Uniform 16×1024×8 | 0.80527 | 0.77472 | 3.79% | 3.83% | 42/42 |
| Uniform 4×1024×22 | 0.54329 | 0.50063 | 7.85% | 7.84% | 42/42 |
| Uniform 2×4096×128 | 18.78221 | 18.46784 | 1.67% | 1.83% | 40/42 |

Mixed rows have document lengths 700, 500, 400, 300, 196, 1000, 600, 300 and 100 with 96 boundary slots per row. Short rows have 64 documents of 64 tokens. The 1,536-slot stress test adds 1,280 empty slots to 256 real documents. The graphs for mixed inputs also replayed reversed document boundaries, including interior zero-length documents. All 24 accuracy checks gave bitwise-identical output, log-sum-exp, dK and dV against the installed control. The maximum relative L2 error in dQ was 1.12 × 10⁻⁵ or less. dQ reductions can vary in order.

[First run](results/v14/automatic.txt), [repeat](results/v14/repeat.txt) and [recomputed summary](results/v14/summary.txt) include separate forward results. The [first](results/v14/automatic_power.csv) and [second](results/v14/repeat_power.csv) power traces sampled the whole comparison at 200 ms intervals. Median board power at reported utilization ≥90% was 596.98 and 596.84 W. These readings cover both extensions.

## Packed batches with many heads

In a compact grid, launching every head of a tile together exposed a large performance loss on the author's unequal-length 128-head workloads. The [group-size sweep](results/final/v13_width_guard.txt) compared groups of 1–64 heads with the previous implementation using all heads. At 192/128 and a 4,096-token mean, groups of eight reduced causal forward plus backward from 62.0545 to 21.8301 ms in that experiment. At eight heads, splitting into groups of one increased time from 1.3762 to 1.5458 ms.

The final launcher uses groups of eight for compact forward and dK/dV when there are at least 32 query heads, the groups divide evenly and the CUDA grid fits. Each group still visits the original tile map. Zeroing and conversion keep the original one-dimensional indexing. There is no CPU read of lengths or user-selected mode.

[Paired timings against the installed control](results/v14/wide.txt) use the [author's length distribution](wide.py), two sequences, seed 0, full BF16 gradients and the author's softmax scale. For the 4,096 case, Q lengths are 3,719 and 4,162, and KV lengths are 5,527 and 4,162. Each row is the median of eleven randomized pairs of CUDA graph replays after warmup. D is the Q/K width. V is 128 throughout. All measurements in this table use 128 heads.

| Mean length | D | Causal | Installed ms | Candidate ms | Saved | Paired wins |
|---|---:|:---:|---:|---:|---:|---:|
| 4,096 | 192 | Yes | 62.441 | 21.766 | 65.14% | 11/11 |
| 4,096 | 192 | No | 122.260 | 34.718 | 71.60% | 11/11 |
| 4,096 | 128 | Yes | 43.042 | 16.653 | 61.31% | 11/11 |
| 4,096 | 128 | No | 86.794 | 26.201 | 69.81% | 11/11 |
| 8,192 | 192 | Yes | 263.894 | 84.915 | 67.82% | 11/11 |
| 8,192 | 192 | No | 495.730 | 149.881 | 69.77% | 11/11 |
| 8,192 | 128 | Yes | 187.440 | 61.915 | 66.97% | 11/11 |
| 8,192 | 128 | No | 353.801 | 104.517 | 70.46% | 11/11 |

The candidate won all 88 training pairs in the table and all 88 forward-only pairs. For all 12 unequal-length cases in the log, output, LSE, dK and dV matched the installed control bitwise. The largest relative L2 difference in dQ was 1.81 × 10⁻⁵ or less. Four additional causal cases saved 18.99% at 64 heads and 2,048 tokens, 41.37% at 128 heads and 1,024 tokens, 6.71% at 32 heads and 4,096 tokens, and 1.21% at eight heads and 4,096 tokens. These measurements include all changes relative to the installed baseline. Differences between the two schedules are consistent with improved data reuse. The [subsequent profile](results/counters/medians.txt) found a 28.88% to 96.32% increase in L2 hit rate for the main backward kernel at 4,096 causal 192/128.

## Rotating packed batches

The [rotating benchmark](rotating.py) uses eight distinct input allocations and independently generated lengths per shape, rotating their order every round. Synthetic lengths range from 64 to 1,200 tokens with a shorter final remainder allowed. The candidate won all 25 pairs for both shapes. [Recorded medians](results/v14/rotating.txt) were 0.8310 → 0.6750 ms at 4×4096×8 (18.78% less time) and 1.8027 → 1.3912 ms at 8×4096×8 (22.83% less time). These layouts differ from the fixed mixed rows above, so the difference between benchmarks cannot be attributed exclusively to caching.

## 150BLLM end to end

The [compiled MLA layer](results/v14/layer.txt) improved from 2.1840 to 2.0475 ms, **6.25% less time**, and won 21/21 paired rounds. Each timing averaged ten replays. Both captures used the same layer, weights, inputs and gradient. Sequence IDs changed between rounds. The relative output error was zero at all three sampled checks and the largest reported relative gradient difference was 0.000154. The [layer driver](../sm120_author_870f366/layer.py) includes packed boundary creation and all layer parameter gradients.

The [full model](results/v14/model.txt) is the 2,192,825,296-parameter Numbat configuration. It uses six MLA modules in the 24-layer backbone and one more in the multi-token prediction block. The [driver](model.py) creates synthetic weights on the selected GPU to stay inside the host RAM cap. It runs eager forward, loss and backward with synthetic packed IDs, resetting the RNG for each member of a randomized triple. No training job, optimizer step or checkpoint I/O is included. An initial [WSL file read failure](results/v14/layer_import_error.txt) occurred before the first layer run. The retry succeeded without permission changes.

All seven attention modules contributed nine parameter gradients each. For every batch, the driver compares all 63 tensors after the timed region. For one module, the relative difference is the L2 norm of all its gradient differences divided by the L2 norm of its installed gradients. A second installed pass provides a control for run-to-run variation.

All 16 triples produced identical reported losses. After three warmups the medians were 839.47 ms installed, 843.52 ms candidate and 842.34 ms installed again. The candidate won 8/13 pairs. The median of the paired savings was 4.78 ms and the median absolute difference between installed passes was 13.96 ms. The difference of the individual medians has the opposite sign to the median of paired savings. **The full-model timing is inconclusive.**

| Relative gradient difference | Candidate vs installed | Installed repeat vs installed |
|---|---:|---:|
| Largest module median across 16 batches | 0.859% | 0.877% |
| Largest single module difference | 1.125% | 1.212% |
| Median for the first sampled weight matrix | 0.916% | 0.920% |

The measured variation is comparable to the control. These checks cannot establish training convergence. The [host memory log](results/final/v14_model_guard.txt) peaked at 2,598 MiB for the model group, and PyTorch reported 49,441 MiB peak GPU allocation. An earlier CPU-initialized model attempt hit the 16 GiB host cap and was stopped before measurements.

## Implementation and decisions

The author's SM100 dense training code supplies the tiling order, sequence-contiguous statistics and grouped-query convention. The SM120 implementation retains the public API, causal alignment and softmax math. SM120 uses warp-level MMA and TMA within its own shared-memory budget. The [source comparison](results/candidate/preserved.txt) covers all 14 SM90 files, 55 SM100 files, the SM120 decode and sparse trees, and the previously modified CUTLASS header. The [earlier port notes](../sm120_author_870f366/REPORT.md) identify the source counterparts. The historical patch there predates this work and should not be reapplied.

- The [forward kernel](../../csrc/sm120/prefill/dense/fmha_fwd_mma_sm120.cuh) scans boundaries on device, uses the physical KV head count, and skips 16-key strips hidden from all 16 query rows of a warp. All warps still release the pipeline stages. Partial tiles isolate adjacent documents even when adjacent values contain NaNs or infinities.
- The [backward kernel](../../csrc/sm120/prefill/dense/fmha_bwd_mma_sm120.cuh) uses the saved statistics directly. For eligible packed causal self-attention, one 64-key block owns all contributions to the first 64 query rows. Those rows go directly to BF16 dQ. Other rows use the existing FP32 reductions. Matching boundary pointers are required. The remaining packed tiles are converted in reverse order to favor recent writes. The forward and backward launchers accept aligned packed views and materialize incompatible layouts only as needed.
- The [shared wrapper](../../flash_mla/flash_mla_interface.py) checks SM120 extension capabilities before deferring scratch sizing to the launcher. The installed binary retains the old allocation and layout behavior. Grouped-query backward remains unsupported as in the author's interface.
- [Memory measurements](results/v14/memory.txt) show that the mixed 8×4096×8 forward peak fell from 97.01 to 65.01 MiB and backward from 738.48 to 449.02 MiB. These are incremental peaks of allocated PyTorch GPU memory for each call including its results. They exclude the already allocated input tensors and do not measure total model memory.
- [The width sweep](results/v4.txt) exposed a 17.83 to 43.37 ms regression when all 128 heads were grouped together. That experiment covered rectangular backward grids. The rectangular optimization stays within 8–32 heads, separately from the compact scheduling change above. The [packed-view experiment](results/v6_views.txt) compared against a corrected copy-based build. The [causal sweep](results/final/v7_v6_final_guard.txt), [store sweep](results/final/v8_v7_store_guard.txt) and [comparison of conversion order to the earlier build](results/final/v9_v7_final_guard.txt) show the incremental changes. The selected conversion order won 17/17 on each mixed workload. The 22-head uniform comparison slowed by 1.32% relative to that intermediate candidate, while the paired installed comparison above improved by over 7%. The earlier [direct-write](results/v1.txt) and [instruction-order](results/v2.txt) experiments include discarded alternatives.

## Correctness

The tests ran in Ubuntu WSL on the same single GPU. These suites overlap. Each row describes a separate check on the selected GPU.

| Check | Earlier result | Final build |
|---|---|---|
| Fixed batches with sentinel gradients | [1/6](results/red_fixed.txt) | [6/6](results/v14/fixed.txt) |
| Grouped-query forward | [2/36](results/red_grouped.txt) | [36/36](results/v14/grouped.txt) |
| Isolation between documents | [8/48](results/red_isolate.txt) | [48/48](results/v14/isolated.txt) |
| Packed QKV, KV and sliced inputs | [0/6](results/red_views.txt) | [6/6](results/v14/green_views.txt) |
| Strided cumulative lengths | [0/4](results/final/red_boundaries_guard.txt) | All four in [133/133 regressions](results/v14/suite.txt) |
| Empty batches or keys | [CUDA invalid argument](results/red_empty.txt) | [6/6](results/v14/empty.txt) |
| Forced fallback | [Nonfinite rows and an explicit failure](results/red_worker.txt) | Passed [the original cases](results/v14/fallback_worker.txt). Failed [unequal-length causal checks](results/counters/routes/audit_forced.txt). |

The earlier controls span multiple build stages. The installed fixed-length backward divided a per-sequence length by batch size twice. At 8×4096 it left 3,584 rows of dK and dV unwritten per sequence. Strided packed inputs and cumulative lengths were read as if contiguous. A masked zero probability also cannot suppress a nonfinite value read from another document. [Regression tests](../../tests/sm120_dense_regressions.py) cover these failures and compare against a per-document PyTorch reference or an equivalent contiguous layout.

The candidate passed [44 SDPA](results/v14/test_accuracy_vs_sdpa.txt), [126 adversarial](results/v14/test_adversarial_accuracy.txt), [17 backward tail](results/v14/test_bwd_cfg9_tma_tail.txt), [28 dK/dV identity](results/v14/test_bwd_cfg4_dkdv_identity.txt), [fixed-boundary](results/v14/default_worker.txt) and [21 cross-layout](results/v14/cross.txt) checks. The [large-offset test](results/final/v14_offsets_guard.txt) exercises 3,222,798,336-element Q/K and 2,148,532,224-element V tensors and compares six documents straddling the 32-bit limit with individual launches. It uses 48.15 GiB of GPU memory and less than 1 GiB of host RAM in the test scope.

The [upstream dense harness](results/v14/author.txt) completed 18/18 runs, including two model shapes. The upstream code disables its numerical check for eight of those runs at 8,192 tokens. [Separate reference checks](results/v14/ref8k.txt) passed all eight using the same seed and tolerances, computing the reference eight independent heads at a time and launching the full 128-head kernel. Across those eight comparisons the largest relative L2 error was 0.211% for output, 6.84 × 10⁻⁸ for LSE and 0.271% for any input gradient. As a separate performance check, the upstream harness reported 348 TFLOP/s forward and 279 TFLOP/s backward for its causal 8,192-token variable-length 192/128 case. This harness reports separate calls. Its timing method differs from the paired graph replays. The [grouped harness](results/v14/author_gqa.txt) passed 16/16 cases.

The unchanged paths passed [34 sparse decode](results/v14/_diag_sparse_decode.txt), [5 extended decode](results/v14/_diag_sparse_decode_ext.txt), [24 sparse forward](results/v14/_diag_sparse_red.txt), [6 sparse backward](results/v14/_diag_sparse_bwd_redgreen.txt), [16 dense decode](results/v14/_diag_dense_decode_perf.txt) and 37 cases each for [FP8 tier 5](results/v14/fp8_5.txt) and [tier 6](results/v14/fp8_6.txt).

On the final build, Compute Sanitizer reported zero errors on [memory](results/v14/memcheck.txt) and [synchronization](results/v14/synccheck.txt) checks for the [targeted cases](sanitize.py). The [initialization](results/v14/initcheck.txt) and [race checks](results/v14/racecheck.txt) also returned zero errors and zero reported hazards. All four tools ran six cases including repeated tile reuse, asymmetric boundaries and grouped-query forward. The runs include PyTorch input creation as well as attention.

The first three cases reproduced shared-memory reports in the installed control under [CUDA 13.0](results/candidate/race_orig_130.txt) and [13.2](results/candidate/race_orig_132.txt). The earlier candidate reported [23 hazards](results/candidate/race_v9_132.txt). Instrumented and on-disk instruction offsets can differ. The [Compute Sanitizer release notes](https://docs.nvidia.com/compute-sanitizer/ReleaseNotes/index.html) also document past false positives involving barriers. These reports were treated as unresolved until the revised code passed the same checks. The [instruction inventory](results/candidate/race_sites_v9.txt) showed the same number of asynchronous statistics-copy sites as the reported writer sites per backward specialization. The revised TMA kernel fetches the statistics directly into registers and only counts TMA transactions on its completion barrier. The forward kernel orders all reads of a previous V tile before an ordinary shared-memory tail clear on a reused stage.

This took the original cases to [zero hazards](results/candidate/race_v10_132.txt). The wider test then [identified seven hazards](results/v10/racecheck.txt) in a 128-wide noncausal backward case. For that single-buffered dO path there is now a block barrier before writing a reused partial tail. A [second implementation](results/final/v11_v10_final_guard.txt) staged statistics through the existing block barriers. It saved 0.35–0.97% on the 64-token inputs but lost 0.52–0.68% on mixed inputs and 0.74–1.65% on uniform inputs. The selected approach keeps one implementation of statistics loading across these inputs. The reports were resolved without disabling any race checks. The reports alone cannot establish whether the older binaries returned corrupted data.

## How close to the hardware limit?

[The actual device properties](results/candidate/device.txt) give 188 SMs and 102,400 bytes of shared memory per SM. [A separate launch probe](results/candidate/optin.txt) wrote 101,376 dynamic shared bytes in one block, verified the last byte and confirmed that requesting one more byte failed. This is 99 KiB usable per block on this card.

[Profiler traces](results/v14/trace.txt) show that the packed 192/128 forward kernel reserves 83,008 bytes and the main backward kernel 82,464 bytes. Both launch 256 threads. The two kernels use 242 and 244 registers per thread respectively. Shared memory alone therefore limits these kernels to one resident block per SM. [Compiler output](results/v14/ptxas.txt) reports zero register spill loads or stores for the measured specializations, with an 8-byte stack frame. The [instruction counts](results/v14/sass.txt) are static code counts. They cannot measure time stalled or the actual number of executed instructions.

In the mixed 4×4096×8 graph, the main backward kernel took 351.0 µs versus 135.0 µs forward and 52.2 µs for final dQ conversion. In the 8×4096×8 uniform graph, the corresponding times were 2,945.2 µs, 969.6 µs and 177.0 µs. These are per-launch medians from the profile, separate from the paired timings. The uniform case achieved about 277–280 effective TFLOP/s across forward and backward. The calculation counts valid causal pairs times 2 × (4 × 192 + 3 × 128), including the recomputed QK product. It excludes masked and padded work, softmax, data movement and synchronization.

On this same GPU, [large BF16 matmul and device copy](results/candidate/calibration.txt) sustained 365.25 TFLOP/s and 1.469 TB/s respectively. In the [instruction dependency probe](results/candidate/mma_ilp_map.txt), with eight warps per SM, one independent accumulator reached 416.8 TFLOP/s and 16 reached 541.9 TFLOP/s. These are short synthetic instruction tests, with two four-warp blocks per SM.

The [sustained mixed-instruction probe](results/candidate/power_mix.txt) reported 532.6 TFLOP/s at 2,766 MHz for pure MMA. Adding matrix loads, shared stores and L2-resident reductions gave 381.6 TFLOP/s at 2,029 MHz. Moving the reduction stream through DRAM yielded 90.1 TFLOP/s at 2,829 MHz. These observations demonstrate sensitivity to data locality and instruction mix. None of these synthetic rates is an attainable bound for the complete attention operation.

An [earlier Nsight Compute attempt](results/candidate/ncu.txt) returned `ERR_NVGPUCTRPERM`. After the user enabled access, [three runs on both builds](MAIN_AUDIT_COMPARISON.md#new-on-card-evidence-after-counter-access-was-enabled) measured L2 and DRAM traffic, stalls, bank conflicts, occupancy and pipeline utilization. The board often reached its configured power limit. Neither this observation nor the counters establish optimal scheduling. No timing comparison to SM90 or SM100 hardware was made.

## Reproduction

Run in Ubuntu WSL from the FlashMLA checkout. The [replay script](replay.sh) copies the current sources and the local CUTLASS headers to a private build, uses two compiler jobs and four NVCC threads, and leaves the installed extension alone. The paired control must be the original extension whose hash is recorded above. Set `ORIGINAL_MLA` to its directory containing `flash_mla/` if it has moved. The 150BLLM parent checkout is needed for layer and model tests.

```bash
bash audit/sm120_floor/replay.sh checks offsets bench rotate wide model author sanitizers hazards other hardware
```

The [per-phase memory summary](results/v14/memory_guard.txt) shows a minimum of 46,922 MiB free on Windows during final build and validation. The [compiler memory log](results/v14/build_memory.txt) shows a 7,247 MiB peak for the final incremental build. The [validation driver](validate.sh) runs groups sequentially. The [RAM guard](guard.py) enforces a 16 GiB scope with no swap, requires 40 GiB of free Windows memory at startup and checks for 24 GiB free on Windows and 16 GiB available in WSL during execution. It uses the WSL user systemd instance and Windows PowerShell. The `author` group reads the two SHA-256-checked original test files from `$HOME/fmla_author_870f366` or `AUTHOR_TESTS`. The pinned revision is `7f55c7151acfeaacfd610c022aaa26f836c9fac1`. The `hardware` probes are optional. The [verification log](results/v14/verified.txt) recomputes the main paired results. Run [summarize.py](summarize.py) and [verify.py](verify.py) with the result directory to recompute timings and check the logs. Earlier experiments and failed controls are retained separately from the final candidate measurements.
