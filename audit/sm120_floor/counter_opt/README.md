# Counter-guided SM120 dense training on the RTX PRO 6000

The [follow-up measurements](cache_research/README.md) cover 11/9 dispatch, the installed control's fixed-length failure, dQ repeatability and the cache experiments. The S2 hashes below identify the original run before the later SM120 launch and buffer fixes.

**2 January 2027 • Ubuntu WSL • BF16.** The S2 kernels in this checkout recovered the uniform 128-head forward loss and cut mixed-document training time again. The measurements support these changes on this machine. They do not prove a hardware minimum or performance parity with another architecture.

## What changed

- [Forward](../../../csrc/sm120/prefill/dense/fmha_fwd_mma_sm120.cuh) now starts the first asynchronous K tile while threads stage Q on the causal equal-head 192/128 path. K and Q occupy disjoint space. V waits until the block finishes reading Q and then reuses that space. Wide rectangular grids visit all query tiles of a head group together. The group is 32 heads at 16–32 query tiles and 16 above that through 65,535, for head counts divisible by 32. Packed causal tiles combine the diagonal and tail limits and skip rescaling a zero accumulator on the first tile.
- [Backward](../../../csrc/sm120/prefill/dense/fmha_bwd_mma_sm120.cuh) transfers each Q or dO tile with one rank-4 TMA box. It keeps the BF16 chunk order, 128-byte swizzle, transaction byte counts and gradient formulas. The main CFG9 path computes the row-wise dot product of O and dO before clearing the dQ accumulator. It clears the compact map in reverse order so the first reductions follow the most recent clears.
- For non-direct CFG9 dQ scratch, the old prefix loop walked earlier documents from each block. The new base in rows is `BM * floor((cu_q[b] + b * (BM - 1)) / BM)` or a uniform pitch `b * BM * ceil(max_sq / BM)`, selected once per call from the smaller allocation bound. For a document of length L the first expression advances by at least `BM * floor((L + BM - 1) / BM)`. Both formulas therefore fit all padded tiles without overlap. Evaluating at the final boundary gives the existing capacity bound. The clear, accumulation and conversion kernels agree on the layout. Direct writes retain their separate layout.
- The Python API, dispatch defaults, attention masking semantics, SM90, SM100 and CUTLASS were left alone. There is no tuning variable to set. The only changed production files relative to the [V14 source manifest](../results/v14/sources.sha256) are the two SM120 headers in the [S2 manifest](results/s2/sources.sha256). Private experiments under this directory do not enter the extension.

## How to read the timings

Every CUDA test used the [RTX PRO 6000 Blackwell Workstation Edition](../results/device.txt) selected by UUID `GPU-8458a740-0aea-740f-c13c-18b24003ad3b`, compute capability 12.0, 188 SMs, 600 W limit, driver 621.40. Python 3.12.3 in 150BLLM, PyTorch 2.13.0+cu130 and CUDA 13.0. The [hashes](results/s2/binaries.txt) distinguish three binaries.

| Build | Role |
|---|---|
| Installed `4d1a950a` | Live 150BLLM control with the model's CFG11 forward, CFG9 backward and compact grids |
| V14 `e79562c8` | Previous working-tree implementation before this round, automatic settings |
| S2 `0a6a6f18` | Private candidate matching the patched headers, automatic settings |

Time saved is 100 × (1 − median candidate / median control). Each pair uses the same inputs and CUDA stream. [Installed comparisons](../../sm120_author_870f366/automatic.py) and [V14 comparisons](bench.py) shuffle CUDA graph replay order after warmup. A sample averages 2–12 replays using CUDA events. Two runs of 21 pairs per case use the same workload seed against installed. Two V14 training comparisons use seeds 570 and 9481. The [full model](../model.py) uses synchronized wall time with randomized order. Counter replay times are excluded from every speed claim. The board ran at its normal power and clock settings. The [timing summary](results/s2/summary.txt) shows busy median power of 599.60 and 599.32 W and median SM clocks of 2,205 and 2,220 MHz across the paired tests. Those samples mix both builds.

## Results against the live installation

B × sequence length × query heads, Q/K width 192, V width 128. Each time column gives the first run's median milliseconds. The range covers both runs. [First run](results/s2/automatic.txt) · [repeat](results/s2/repeat.txt) · [all ten cases](results/s2/summary.txt).

| Workload | Phase | Installed ms | S2 ms | Time saved |
|---|---|---:|---:|---:|
| Uniform 2×4096×128 | Forward | 4.22707 | 4.05486 | 4.07–4.18% |
| Uniform 2×4096×128 | Forward + backward | 19.27424 | 18.75968 | 2.67–2.69% |
| Uniform 4×1024×22 | Forward + backward | 0.54770 | 0.49090 | 10.24–10.37% |
| Uniform 8×4096×8 | Forward + backward | 4.72700 | 4.41242 | 6.57–6.66% |
| Mixed 4×4096×8 | Forward + backward | 0.74138 | 0.58187 | 21.47–21.52% |
| Mixed 8×4096×8 | Forward + backward | 1.51029 | 1.20429 | 20.26–20.27% |
| 64-token docs 4×4096×8 | Forward + backward | 0.69186 | 0.29607 | 57.19–57.21% |
| 64-token docs 8×4096×8 | Forward + backward | 1.43870 | 0.68144 | 52.63–52.67% |

S2 won 420/420 standard forward pairs and 420/420 forward-plus-backward pairs. The [rotating packed inputs](results/s2/rotating.txt) won 25/25 pairs at each batch size, saving 23.92% at four rows and 26.18% at eight. The eight [uneven 128-head cases at 4K and 8K](results/s2/wide.txt) saved 61.33–71.02% across both mask modes and Q/K widths 128 and 192. At 8 heads the separate 4K uneven case saved just 0.47% with 8/11 wins. Do not transfer the large 128-head improvement to the training shape.

## Incremental results against V14

The [first](results/s2/trial_stats.txt) and [second](results/s2/confirm_stats.txt) paired sweeps isolate what changed in this round. Each file includes median and p95 elapsed times, median paired savings and median absolute deviation. Positive values mean time saved. [Forward-only](results/s2/forward_stats.txt) and [wide grid](results/s2/widegrid_stats.txt) runs each found about 3.9% lower forward time at 2×4096×128. At 1×8192×128 the wide run saved 4.20%.

| Forward + backward | First | Second |
|---|---:|---:|
| Mixed 4×4096×8 | 6.89% | 6.69% |
| Mixed 8×4096×8 | 4.56% | 4.38% |
| Random documents 4×4096×8 | 6.51% | 6.26% |
| Uniform 4×1024×22 | 2.82% | 2.89% |
| Uniform 8×4096×8 | 2.04% | 2.05% |
| Uniform 2×4096×128 | 0.90% | 0.64% |
| Unequal lengths, 128 heads | 0.19% | 0.15% |
| 64-token docs 4×4096×8 | −0.07% | −0.08% |
| 64-token docs 8×4096×8 | −1.12% | 1.11% |

The mixed row is nine documents of lengths 700, 500, 400, 300, 196, 1000, 600, 300 and 100. The normal packed workload shares a single boundary tensor and pads to 96 slots per row. Separate [stress runs](results/s2/gaps_stats.txt) and [repeats](results/s2/gaps2_stats.txt) used independent Q and KV boundary tensors. Placing 375 empty slots after each nine-document group saved 18.94–18.98% at four rows and 30.19–31.19% at eight rows. Placing all 1,500 empty slots first saved 36.02–36.30% at four rows. These artificial layouts expose the old prefix scan. Unequal timing here uses the default scale, while the wide test and the unequal Nsight case use the author's scale of 1/√292.

### Short documents and backward-only checks

The [five extra seeds](results/s2/optimization_checks.txt) each used 31 paired runs. Median time saved across those seeds was −0.63% at four rows and −0.69% at eight rows for the 64-token documents. The [raw 1973](results/s2_prep1973_guard.txt), [7654](results/s2_prep7654_guard.txt), [4441](results/s2_prep4441_guard.txt), [2173](results/s2_prep2173_guard.txt) and [5273](results/s2_prep5273_guard.txt) logs include all samples.

The [capture-order control](results/s2/short_control.txt) created two graphs per binary and rotated their positions in eight groups with 31 timed rounds each. Within a group the two capture medians are averaged for each build. Four rows favored V14 in all eight groups with a median penalty of **0.175%** for S2. Eight rows favored S2 in six groups with median savings of **0.160%**. Median absolute differences between duplicate captures of one build were 0.45–0.55% at four rows and 0.66–0.71% at eight. The penalty at four rows is small but consistent. The eight-row effect is sensitive to capture order. [Raw samples](results/s2_short_guard.txt) · [analysis](short_control.py).

[Backward-only first run](results/s2/backward1931_stats.txt) and [repeat](results/s2/backward5501_stats.txt) used a retained forward graph. Mixed four-row backward saved 5.06% in both runs. Uniform 128-head backward alone cost 0.05–0.14% more than V14 and unequal 128-head backward cost 0.20–0.24% more. This is a small, reproducible tradeoff in exchange for lower total attention time. No shape-specific legacy implementation was added.

### Retesting the original 128-head loss

The [V14 control](../results/counters/uniform_timing.txt) had a 0.1405% median forward overhead across six seeds with a duplicate installed graph. The [same test on S2](results/s2/uniform_summary.txt) reduced time by 3.76–4.03% across those seeds, with a median saving of 3.84% and 246/246 wins. The installed duplicate won 121/246 against the first installed capture and its median paired overhead was 0.0058%. [Raw timings](results/s2_uniform_guard.txt) show exact output and LSE for all six seeds. This test rotates capture position, times four replays per sample and uses a separate 41-pair design from the standard suite.

## 150BLLM integration

The [compiled Numbat MLA layer](results/s2/layer.txt) used 4×4096×8 packed synthetic inputs and the direct token-major route. Median time fell from 2.18579 to 2.00292 ms, a saving of **8.37%** with 21/21 paired wins. The [initial attempt](results/s2/first_model_attempt/layer.txt) stopped on a WSL source-file read error before measurement. The file was readable on retry, with matching Windows and WSL hashes. The model source was unchanged.

The [full eager model](results/s2/model.txt) used synthetic weights and batches, 2,192,825,296 parameters, 24 backbone layers, seven MLA modules including the multi-token prediction module, and no optimizer step, checkpoint I/O or input pipeline. Each batch ran the installed extension twice and S2 once with the same RNG state. Loss values matched exactly for all 16 triples. The maximum relative gradient difference aggregated per MLA module was 1.031% for S2 versus 1.082% between the two installed runs. This is a comparison with observed run-to-run variation, not bitwise gradient equality.

Excluding the first three batches, the installed, S2 and second installed medians were 931.00, 955.32 and 911.45 ms. S2 won 5/13 and the median paired difference was **7.06 ms slower**. The two installed runs differed by a median absolute 38.56 ms. A full-model speedup is unproven.

The [instrumented rerun](results/s2/events.txt) placed [CUDA events](model_events.py) around each of the seven forward and seven backward calls per model step. It also timed the Python interface, which includes tensor layout preparation. This run replaced a log lost to a [driver error](results/s2/driver_error/events.txt). Events were allocated before the run and read after it finished. All figures below sum across the seven modules per batch and exclude three warmup batches.

| Scope | Installed ms | S2 ms | Installed repeat ms | Time saved | S2 wins |
|---|---:|---:|---:|---:|---:|
| Native forward calls | 1.62998 | 1.41328 | 1.56659 | 13.30% | 12/13 |
| Native backward calls | 4.41206 | 3.55859 | 4.39744 | 19.34% | 13/13 |
| Native combined | 6.04205 | 4.97187 | 5.94189 | 17.71% | 13/13 |
| Interface combined | 6.51069 | 5.33958 | 6.55565 | 17.99% | 13/13 |

The interface saving had a paired median of 1.051 ms compared with 0.140 ms of installed repeat variation. The instrumented full step was again slower at the paired median, by 11.83 ms with 14.28 ms of installed repeat variation and 5/13 wins. Both runs favor installed at the full-step median. The timing evidence supports a gain inside FlashMLA and cannot rule out a full-step regression. The approximately one millisecond saved represents only about 0.12% of a full step.

## What the hardware counters show

[Median counters](results/counters/medians.txt) come from three independent captures per build and workload. [Nsight Compute](../profile_counters.sh) profiled one forward and one main backward launch after five warmups. The [parser](counters.py) checks UUID, extension hash, kernel identity, settings, grid and raw byte units. V14 used [fresh captures](results/counters/1/) plus [earlier run 2](../results/counters/run2/) and [run 3](../results/counters/run3/) for the original three shapes. The scattered controls and all S2 runs use [capture 1](results/counters/1/), [2](results/counters/2/) and [3](results/counters/3/). The profiler left clocks and caches uncontrolled and warned of variation. Counter medians describe work and stalls. Each row uses a separate launch, so differences between percentages cannot be summed as savings in elapsed time.

| Main kernel | Metric | V14 | S2 |
|---|---|---:|---:|
| Uniform 2×4096×128 forward | DRAM read MiB | 1,344.14 | 1,068.41 |
| | L2 sector hit rate | 86.47% | 89.29% |
| | Tensor pipe activity | 81.47% | 83.92% |
| | Math pipe throttle | 44.04% | 39.71% |
| Uniform backward | Barrier stalls | 11.00% | 5.26% |
| | Math pipe throttle | 29.69% | 34.00% |
| | Tensor pipe activity | 72.73% | 70.82% |
| Mixed 4×4096×8 forward | Tensor pipe activity | 44.26% | 46.91% |
| Mixed backward | Tensor pipe activity | 49.02% | 51.07% |
| | Barrier stalls | 7.04% | 5.37% |
| | Long scoreboard stalls | 23.81% | 25.19% |
| Scattered 4×4096×8 backward | Long scoreboard stalls | 35.82% | 26.93% |
| | Tensor pipe activity | 30.48% | 45.28% |

Tensor activity uses peak sustained elapsed cycles. Stall ratios divide stalled active-warp samples by total active-warp samples. The uniform forward grid changed from (128,32,2) to (1024,4,2), retaining 8,192 blocks. Total L2 traffic stayed close at 11,277 and 11,321 MiB, while DRAM reads fell 20.5%. The mixed backward grid stayed at 5,072 blocks, with about 240 MiB read in both builds. This points to a different mechanism there. The standalone main-kernel profile cannot attribute the full improvement across a training step.

[Disassembly](results/s2/sass.txt) of the causal 192/128 direct backward specialization shows 15 → 6 static UTMALDG sites and 15 → 6 CALL sites. HMMA remained at 208. These counts describe compiled code. The dynamic counts also depend on the loop trip count. [V14](../results/v14/trace.txt) and [S2](results/s2/trace.txt) traces show 242 → 247 registers per thread and 83,008 → 99,392 shared bytes for packed forward. Packed backward remained at 244 registers and 82,464 bytes. Both run 256 threads per block. [Forward compiler log](results/s1_build_guard.txt) · [backward compiler log](results/s2_build_guard.txt). The 13 CFG11 and 10 CFG9 TMA entries checked have zero compiler-reported spill stores and loads. Other diagnostic and legacy entries do spill.

### Supporting kernels and the short-batch limit

A [second set of captures](results/step/medians.txt) covers the two main kernels plus delta, dQ clearing and final conversion in the same profile. On mixed inputs delta read 64.01 MiB in both builds. The S2 store read 86.26 MiB and reached 92.2% of peak sustained DRAM throughput. The measured gain from changing preprocessing order does not establish that it reduced the number of DRAM bytes.

With eight rows of 64-token documents, S2 forward and backward reached 85.92% and 81.50% of peak sustained DRAM throughput, but tensor activity was only 6.70% and 13.74%. Delta read 128.01 MiB at 93.60%. Every dQ row was written directly, so the clear and store kernels moved almost zero DRAM bytes. Both still launched 8,192 blocks to inspect a mostly empty tile map. Their [trace durations](results/s2/trace.txt) were 4.83 and 7.58 µs. Suppressing those launches based on the host's maximum sequence length would be incorrect here. That maximum is 4,096, and the actual lengths can change between graph replays. These launches and memory traffic remain concrete targets for further work.

### Why the hardware floor remains open

The [on-card probe](../results/candidate/optin.txt) measured 101,376 usable dynamic shared bytes per block and [102,400 bytes per SM](../results/candidate/device.txt). The new forward path leaves 1,984 bytes below that block limit. Either main kernel still consumes more than half the per-SM shared budget, which rules out two such blocks simultaneously. Uniform active-warp occupancy stayed near 16.5%. The uniform forward LSU shared-store conflict counter rose from 0 to 689,532. Mixed forward rose from 0 to 80,120. Uniform backward still has about 52 million shared-load conflicts. Counts alone do not determine serialized cycles. More arithmetic-pipeline pressure in uniform backward, low eligible warps per cycle, memory dependencies in packed work and residual launches on short batches all leave room for a different kernel design. Neither a 600 W limit nor a high tensor activity reading establishes a lower bound on elapsed time.

## Correctness and controls

The [layout test](layout_checks.py) passed [1,184,768 interval checks](results/s2/layout.txt), ten large-capacity checks and the inverse mapping checks for wide grids. It covers every low-bit combination of query offset and sequence index for 32- and 64-row tiles through four tiles of document length.

The [standard verifier](results/s2/verified.txt) passed. The retained [earlier failing controls](../README.md#correctness) cover fixed-length gradients, grouped queries, document isolation, views and non-contiguous boundaries. S2 passed [6/6 fixed](results/s2/fixed.txt), [36/36 grouped](results/s2/grouped.txt), [48/48 isolation](results/s2/isolated.txt), [6/6 views](results/s2/green_views.txt) and [133/133 dense regressions](results/s2/suite.txt). These cases had already been repaired in earlier work. Other checks include the following.

- [44 SDPA](results/s2/test_accuracy_vs_sdpa.txt), [126 adversarial](results/s2/test_adversarial_accuracy.txt), [17 TMA tail](results/s2/test_bwd_cfg9_tma_tail.txt) and [28 dK/dV identity cases](results/s2/test_bwd_cfg4_dkdv_identity.txt) passed. The [large-offset test](results/s2/offsets.txt) crossed 32-bit element offsets.
- The [author driver](results/s2/author_driver.txt) checked the original test-file hashes. Its adapted [18 dense](results/s2/author.txt), [16 grouped-query](results/s2/author_gqa.txt) and [eight 8K references](results/s2/ref8k.txt) passed on the selected SM120. The [independent audit probes](results/s2/dense_fp64.txt) passed 24/24 unequal-length FP64 comparisons on automatic dispatch. The other [decode, sparse and FP8 smoke tests](results/s2/other_driver.txt) also passed.
- [54/54 tensor-map checks](results/rank4_extended_guard.txt) compared 3D and 4D BF16 staging for two dimensions, three tile heights, three layouts and three addresses including tails. The [focused cases](results/s2/paths.txt) and [shared boundary replay](results/s2/shared.txt) passed 37 numerical checks and nine CUDA graph replays. The latter rotates through mixed, all-direct and mixed documents in the same buffers. The tests include 63, 64 and 65 rows, empty slots across scan segments and changes of head scheduling at 16 and 32 query tiles.
- A [first singleton test on V14](results/v14_extended_paths_guard.txt) failed because it divided a residual by a near-zero reference. With one token, output equals V, dV equals dO and dQ and dK are mathematically zero. [The focused test](check_paths.py) requires the first two equalities exactly and absolute error ≤ 1e−6 for the zero gradients. The largest absolute residual was 3.33e−8 on both [V14](results/v14_singleton_paths_guard.txt) and S2. Existing numerical thresholds were left intact.
- Compute Sanitizer ran six targeted cases per tool with [zero memory errors](results/s2/memcheck.txt), [zero initialization errors](results/s2/initcheck.txt), [zero synchronization errors](results/s2/synccheck.txt) and [zero races or warnings](results/s2/racecheck.txt). These results apply to the cases exercised.
- Against the installed extension, the standard graph checks require exact equality for output, LSE, dK and dV. Maximum relative dQ difference was 1.17e−5 in the ten-workload suite. Floating-point reduction order can change dQ. The [older audit](../MAIN_AUDIT_COMPARISON.md) also identified forced-fallback and sparse/decode issues. This dense performance pass leaves those paths out of scope.

## How the choices were tested

| Trial | Evidence and decision |
|---|---|
| [Mask and softmax](results/f1_guard.txt) | The combined mask and initial rescale skip saved 1.22% on mixed forward. Extra inactive-warp skips cost 2.03% there. |
| [First TMA transfer](results/f2_first_guard.txt) | Starting K early saved 3.53% on mixed and 1.45% on short. Starting V early cost 1.80% on short. |
| [Head grouping](results/f2_width_guard.txt) and [combined sweep](results/f3_wide_guard.txt) | Span 32 saved 3.78% at 4K, but cost 0.10% at 8K. Span 16 saved 4.00% at 8K. |
| [Backward variants](results/b1_guard.txt) | Mask changes, barrier changes and wider reduction packing gave inconsistent results. Extra reduction packing cost 0.64% on uniform 128 heads. |
| [Tensor maps](results/t1_bwd_guard.txt) | Rank 4 helped backward in isolation. [Forward](results/t1_fwd_guard.txt) lost time on mixed and short inputs, so it keeps rank 3. |
| [Workspace offsets](results/p1_gaps_guard.txt) | Constant-time addressing targets padded slot scans. The benefit depends strongly on where the empty slots occur. |
| [Preprocessing order and thread counts](results/b2_sweep_guard.txt) | With the integrated kernels, moving delta earlier and reversing compact clears together saved 6.72% and 4.49% on four and eight mixed rows. Other launch widths did not consistently improve the result. |

## Reproduction on this workstation

The [build helper](build.py) compiled private CUDA objects against the retained V14 source and linked unchanged objects from that same build. S2 reuses the S1 forward object. Both forward headers are identical. The backward translation unit includes the same forward header. The installed extension was never replaced. Compiler jobs were limited to two. GPU groups ran serially under the [guard](../guard.py) with a 16 GiB systemd scope, swap disabled, 40 GiB free Windows memory required at startup, 24 GiB free Windows and 16 GiB available WSL enforced during work. The [audit verification](results/s2/optimization_checks.txt) includes measured memory bounds.

To build the current checkout in an isolated WSL directory and repeat the standard checks against the installed binary, run from the FlashMLA root. The author tests require the two pinned source files described in the [base instructions](../README.md#reproduction).

```bash
bash audit/sm120_floor/replay.sh checks offsets bench rotate wide model author sanitizers hazards other
```

The following commands recompute the recorded evidence without running a GPU workload. The S2 source check uses the retained 18321a7 snapshot with the original line endings.

```bash
source env_sm120.sh
R="$FMLA_ROOT/audit/sm120_floor"
U="$R/counter_opt"
T="$U/results"
"$PY" "$R/verify.py" "$T/s2"
"$PY" "$U/layout_checks.py"
"$PY" "$U/counters.py" "$T/counters" s2
"$PY" "$U/counters.py" "$T/step" s2 step
"$PY" "$R/uniform_summary.py" "$T/s2_uniform_guard.txt"
"$PY" "$U/short_control.py" "$T/s2_short_guard.txt"
"$PY" "$U/verify_results.py" --source "$HOME/fmla_tony_18321a7"
```

The extra profiling scripts require the retained private V14 and S2 builds under `$HOME/fmla_floor_870f366`. For fresh measurements use a new results directory so the original data is preserved.

```bash
out=$(mktemp -d "$HOME/fmla-counters.XXXXXXXX")
bash "$U/validation.sh" s2 "$out" paths shared trial confirm gaps gaps2 widegrid forward events backward prep uniform_repeat short_control
bash "$U/profile.sh" s2 "$out/counters"
bash "$U/profile_step.sh" s2 "$out/step"
```
