# CUDA optimization for batched retrieval

## Experiment and verification

The [notebook](../notebooks/gpu_term_project.ipynb) and [T4 archive](rag-walkthrough-20261202T064011946753Z.zip) record run `20261202T064011946753Z` on a Tesla T4 with CUDA 13.0.88. The run uses 100,000 L2-normalized FP32 chunks, 1,024 dimensions, top-10 and B ∈ {1, 4, 16, 64}. Each workload uses the same corpus and query prefix. The focused stage benchmarks use B=1 and 16, while scorer selection and the final evaluation use all four. The final pass has **140 timed trials** and **20 matched CPU/GPU selection comparisons**. All **24 Nsight captures** succeeded, covering four scoring kernels and two selection kernels at each batch size. The six CUDA build hashes match the archived source files.

Variants rotate after two warm-ups and report medians from five timed trials. GPU scoring uses CUDA events. The host retrieval clock includes query upload, scoring, output transfer and top-k. Corpus upload and result validation sit outside the timer. Nsight launches measure device behavior separately. The exact retrieval tests start with prepared synthetic vectors.

The full run matched the CPU's ordered top ten for every tested query in all four batches. Maximum absolute error was **2.31×10⁻⁷**. The four boundary fixtures checked scores against FP64 (largest error **1.47×10⁻⁷**) and covered exact ties and partial blocks. The GPU selection paths also checked the returned IDs and scores against host top-k on the same scorer, including the smaller-ID tie break. These checks account for the different FP32 accumulation orders highlighted in Week 7.

## 1. CPU baseline → Naive CUDA

One query examines 100,000×1,024 = 102.4 million dimension pairs. B=16 performs about 2×16×100,000×1,024 = **3.277 GFLOP**. V0 retrieved B=1 in **137.40 ms** and B=16 in **2,380.87 ms**. Scoring accounts for about **99.8%** at both points. CPU throughput barely changes, from 7.28 to 6.72 queries/s. This motivated parallelizing independent scores before changing selection.

V1 uses the flat-grid mapping from Week 2, with one thread per score and a tail bounds check. With 256 threads, each block contains eight warps. B=16 needs 6,250 blocks. In the matched V1 comparison, CPU → GPU score time changes from **136.14 to 6.09 ms** at B=1 and **2,190.09 to 146.66 ms** at B=16. B=16 retrieval changes from **2,194.16 to 152.54 ms**.

Each lane walks one chunk and accumulates in a single dependency chain. From the source, adjacent lanes on the same query read `E[i×D+j]` and `E[(i+1)×D+j]`. The chunk-side address difference is 1,024×4 = **4,096 bytes**. The profiler measures the resulting traffic rather than the address stride. The four profiles show only about **130–147 GB/s**, roughly **41–46%** of T4's 320.06 GB/s reference. At B=16, **99% achieved occupancy** accompanies only **0.080 eligible warps/scheduler/active cycle**. These patterns motivate two separate experiments, one for access and reduction and one for data reuse.

## 2. Naive → Warp

As in Weeks 7 and 9, one warp shares a reduction. Lanes read adjacent dimensions rather than different chunks, accumulate 1,024/32 = **32 products per lane**, and combine partial sums with five shuffles. Eight warps produce eight scores per block. In the focused Warp comparison, Naive → Warp is **7.27 → 1.56 ms** at B=1 and **146.16 → 24.70 ms** at B=16. The B=16 improvement is **5.92×**.

Nsight shows **310–312 GB/s** in all four batches, about **97–98%** of the reference. DRAM traffic falls from about **12.2–13.4 KB** to **4.82–4.84 KB per score**. At B=16 specifically, traffic drops from **13,332 to 4,821 bytes per score**. Achieved occupancy drops to **95.8%** while eligible warps rise to **0.744**. Layout and per-lane work both changed. The measurements support better memory access and scheduling, while the near-peak bandwidth suggests reducing bytes per score is the stronger next opportunity.

The address calculation predicts that neighboring lanes read chunk values 4,096 bytes apart in Naive and four bytes apart in Warp. The workload and score count stay fixed. At B=16, DRAM bytes per score fall by **13,332/4,821 ≈ 2.77×** and achieved bandwidth rises by **312.37/145.60 ≈ 2.15×**. In Nsight, time equals bytes transferred divided by achieved bandwidth, so those factors reproduce the **5.93×** replay ratio (146.51/24.69 ms). This calculation is an accounting check on the profiler data. The unprofiled focused benchmark independently shows **5.92×**. The two changes in instruction mapping explain why the result should not be treated as an isolated measurement of coalescing.

As in the Week 10 cache exercise, use hit rate with the traffic and timing results. At B=16, L1 hit rate falls from **78.0% to 50.1%** even as Warp moves fewer bytes per score and finishes sooner. A hit rate is a fraction of that kernel's requests.

## 3. Naive → Shared Memory Tiling

This branch keeps **one thread per score** and reuses operands among scores. In a full 16×16 tile each query value serves 16 chunk scores and each chunk value serves 16 query scores. The reuse counts follow from the shared-memory indexing. Nsight reports the total DRAM traffic for the launch. Weeks 3 and 5 motivate the two-dimensional output tile. Week 6 motivates cooperative loads, safe boundary padding and barriers. Without reuse, the logical count is 4(2D+1) = **8,196 B/score**. For Q×C outputs with one load of each operand per full block tile, the model is 4D(1/Q+1/C)+4. At Q=C=16 it gives **516 B/score**. That square tile minimizes the model for 256 outputs of equally wide operands. It uses **2,112 shared bytes** including a one-column chunk padding, following Week 9's bank-mapping technique. The experiment has no unpadded variant or direct bank-conflict count, so it does not quantify a padding speedup.

At B=16 Tiling scores in **5.29 ms** in its focused benchmark versus Warp at **24.61 ms** and Naive at **145.60 ms**. Its B=16 replay transfers about **0.82 GB**, or **513 B/score**. Across B=1, 4, 16 and 64, its measured traffic drops from **8,143 to 2,040 to 513 to 512 B/score**, with bandwidth near **90–93 GB/s**. The first two batches use only one and four query rows of the tile. B=16 fills one tile and B=64 fills four. The B=1 kernel still pays the block barriers for each dimension step and loses to Warp. This explains why a smaller query tile is worth testing.

The logical model assumes one load of each useful operand per block and one write per score. At B=16 the full tile estimate of **516 B/score** and measured **513 B/score** differ by about **0.5%**. At B=4 only four query rows are valid. Using Q=4 and C=16 gives 4×1,024×(1/4+1/16)+4 = **1,284 logical B/score**, compared with **2,040 DRAM B/score** measured. The model excludes extra memory transactions, cache behavior and instruction costs. These aggregate counters do not identify which of those effects accounts for the difference, so the model should be used to reason about reuse, with Nsight used to check the actual byte count.

## 4. Warp and Tiling → Combined

Combined uses eight warps with one chunk per warp and four query accumulators per lane. Its query tile takes **512 shared bytes** per block. B=4 fills this tile. At B=4 the measured traffic is **1,558 B/score** for Combined, **2,040** for Tiling and **4,825** for Warp. In the dedicated scoring pass those designs run in **2.25, 5.53 and 6.19 ms**, respectively. At B=64 the mapping processes a chunk over **16 groups of four queries**, compared with **four groups of sixteen** for Tiling. The larger amount of repeated data is a plausible cost when B fills both tiles.

At B=16 Combined needs **29 registers per thread** vs **41** for Tiling and both have about 99% achieved occupancy. As in the Week 6 shared-memory lab, both kernels synchronize before threads read or reuse the tile. At B=16 the profile shows a higher barrier stall ratio for Combined and a higher long-scoreboard ratio for Tiling. These are the two stall categories covered in Week 10. In this project the ratios describe waiting relative to issued instructions, so they are not percentages of runtime. At B=64 Combined moves approximately **1,553 B/score** at **233 GB/s**, compared to **512 B/score** at **90 GB/s** for Tiling. The extra traffic outweighs the bandwidth advantage. The two versions change mapping and tile shape together, so this comparison cannot isolate either factor.

### Why B=4 is the winning point for Combined

For a full Combined tile the logical estimate is 4×1,024×(1/4+1/8)+4 = **1,540 B/score**. Nsight reports **1,558 B/score** at B=4, about 1.2% above the estimate, and roughly **1,554 B/score** at B=16 and 64. Once four query rows are active, increasing B mainly adds groups. It does not increase chunk reuse within each group.

| B | Valid rows per query tile, Combined / Tiling | Relevant challenger | Measured DRAM B/score, Combined / challenger | Scorer-sweep ms, Combined / challenger |
|---:|---|---|---:|---:|
| 1 | 1 of 4 / 1 of 16 | Warp | 6,171 / 4,842 | 2.16 / 1.55 |
| 4 | 4 of 4 / 4 of 16 | Tiling | 1,558 / 2,040 | 2.25 / 5.53 |
| 16 | 4 of 4 / 16 of 16 | Tiling | 1,554 / 513 | 9.84 / 7.83 |
| 64 | 4 of 4 / 16 of 16 | Tiling | 1,553 / 512 | 33.00 / 16.35 |

- **B=1.** Three of the four accumulator rows receive zero query values. The loop and barriers still execute, while Warp can handle the single query without a block-wide shared tile. Combined moves **1.27× more DRAM bytes per score** and obtains **0.77× the bandwidth** of Warp. Nsight takes **2.60 vs 1.56 ms**, and the ordinary scorer comparison also favors Warp.
- **B=4.** All Combined rows contribute. Compared with Warp, Combined moves **3.10× fewer bytes per score** while sustaining about **74%** of Warp's bandwidth. Compared with Tiling, Combined moves **1.31× fewer bytes per score** and sustains **2.50× the bandwidth**. The Nsight times are **2.70 vs 6.19 ms** against Warp and **2.70 vs 8.84 ms** against Tiling. The ordinary benchmark also favors Combined, by **2.75×** and **2.46×**, respectively. A simple logical reuse count would instead put Tiling at 1,284 B/score versus Combined at 1,540. The opposite ordering in measured DRAM traffic shows why logical bytes and occupied query rows alone cannot pick the winner.
- **B=16 and 64.** Both tiles are full. Tiling can use each chunk value for 16 queries in a block, while Combined can use it for four. At B=64 the profiles show **3.03× more bytes per score** for Combined and **2.59× higher bandwidth**. The quotient gives **1.17× higher Nsight time** (42.72 vs 36.44 ms). The ordinary scorer sweep measures **2.02× higher time** (33.00 vs 16.35 ms). Use the replay counters to explain traffic and the ordinary benchmark to report speedup, as in the Week 10 profiling exercise.

Combined still improves on Warp in the ordinary benchmark by **2.50× at B=16** and **2.98× at B=64**. Tiling gains more at those two points. The claim is that Combined wins at B=4 **among the batches tested**. Within the interval from B=4 to 16, the crossover remains unmeasured.

## 5. Scorer selection, DRAM and Roofline

Median score time in the dedicated scorer-selection pass, in ms.

| B | CPU | Naive | Warp | Tiling | Combined | cuBLAS | Selected custom scorer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 133.64 | 6.46 | 1.55 | 6.05 | 2.16 | 1.65 | Warp |
| 4 | 538.12 | 36.90 | 6.19 | 5.53 | 2.25 | 2.83 | Combined |
| 16 | 2,177.13 | 139.41 | 24.62 | 7.83 | 9.84 | 2.41 | Tiling |
| 64 | 8,724.21 | 441.08 | 98.25 | 16.35 | 33.00 | 3.40 | Tiling |

Warp wins at B=1, Combined wins at B=4 and Tiling wins at B=16 and 64 among the custom scorers. B=4 and 16 establish a change in winner without locating the crossover. cuBLAS scores fastest at B=16 and 64. The notebook keeps it as an external SGEMM reference with CPU selection. The same scorer can have different medians across the focused stage, scorer selection and final passes. For example, at B=16 the three Tiling scoring medians were **5.29, 7.83 and 9.17 ms**. Use the matched results for each comparison.

Scoring-kernel counters from separate Nsight launches are below. Eligible warps are per scheduler per active cycle. Measured traffic is bandwidth multiplied by the corresponding profile duration. Effective bandwidth in the scorer table uses the one-pass model 4(ND+BD+BN) divided by the benchmark time. At B=16 Tiling, that is **416.07 MB / 7.83 ms ≈ 53.15 GB/s**. The profiler instead measures about **89.60 GB/s** and transfers approximately **821 MB**.

| Scorer | B | Nsight ms | DRAM GB/s | DRAM B/score | FLOP/B | Useful GFLOP/s | Occ. % | Eligible warps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive | 1 | 9.39 | 129.7 | 12,183 | 0.168 | 21.8 | 86.1 | 0.072 |
| Warp | 1 | 1.56 | 310.3 | 4,842 | 0.423 | 131.2 | 95.5 | 0.739 |
| Tiling | 1 | 8.76 | 93.0 | 8,143 | 0.252 | 23.4 | 99.0 | 0.802 |
| Combined | 1 | 2.60 | 237.6 | 6,171 | 0.332 | 78.9 | 98.2 | 1.200 |
| Naive | 4 | 36.89 | 141.3 | 13,036 | 0.157 | 22.2 | 96.5 | 0.079 |
| Warp | 4 | 6.19 | 312.0 | 4,825 | 0.424 | 132.4 | 95.8 | 0.728 |
| Tiling | 4 | 8.84 | 92.3 | 2,040 | 1.004 | 92.7 | 99.0 | 0.798 |
| Combined | 4 | 2.70 | 230.5 | 1,558 | 1.314 | 303.0 | 98.3 | 1.142 |
| Naive | 16 | 146.51 | 145.6 | 13,332 | 0.154 | 22.4 | 99.0 | 0.080 |
| Warp | 16 | 24.69 | 312.4 | 4,821 | 0.425 | 132.7 | 95.8 | 0.744 |
| Tiling | 16 | 9.17 | 89.6 | 513 | 3.990 | 357.5 | 99.1 | 0.790 |
| Combined | 16 | 10.71 | 232.3 | 1,554 | 1.318 | 306.1 | 98.5 | 1.147 |
| Naive | 64 | 584.61 | 147.1 | 13,438 | 0.152 | 22.4 | 99.5 | 0.080 |
| Warp | 64 | 98.74 | 312.4 | 4,820 | 0.425 | 132.7 | 95.8 | 0.741 |
| Tiling | 64 | 36.44 | 90.0 | 513 | 3.996 | 359.7 | 99.7 | 0.795 |
| Combined | 64 | 42.72 | 232.7 | 1,553 | 1.319 | 306.8 | 98.6 | 1.148 |

As in Weeks 5, 6 and 9, compute intensity from the traffic the model intends to represent. At B=16 Tiling, 3.277 GFLOP / 0.821 GB ≈ **3.99 FLOP/B**, giving a bandwidth roof of **1,277 GFLOP/s**. Useful throughput reaches about **358 GFLOP/s**, or 28% of its own roof. Warp achieves **133 of 136 GFLOP/s** at **0.425 FLOP/B**. All 16 measured scorer points fall below T4's theoretical ridge of **8,100/320.06 ≈ 25.3 FLOP/B**. A point far below the roof, such as Tiling, can still spend cycles on scheduling, instructions and synchronization.

Week 4's occupancy calculation uses eight warps/block and a 32-warps/SM limit, giving at most four resident blocks and **100% theoretical occupancy** for these launches. The launch counters confirm the four-block warp limit. The four scorers use **26, 42, 41 and 29 registers per thread**, and **0, 0, 2,112 and 512 shared bytes per block**, respectively.  Achieved occupancy reports the fraction of resident warp slots used on the SM. Eligible warps count warps ready to issue per scheduler per active cycle. At B=16, Naive → Warp reduces achieved occupancy from 99.0% to 95.8% while eligible warps increase from 0.080 to 0.744. V3 Combined provides a second check. At the same batch, its achieved occupancy is 98.5% versus 99.1% for Tiling, while eligible warps are 1.147 versus 0.790. Combined still takes 10.71 ms in the replay versus 9.17 ms for Tiling. At that point, its 3.03× DRAM bytes per score outweigh its 2.59× bandwidth advantage. The scheduler metrics describe readiness, and the memory counters explain why more ready warps alone do not guarantee faster scoring.

### Check that the winner survives timing variation

In the scorer-selection pass, the chosen custom scorer was fastest in **5 of 5 trials at each batch size** when comparing the variants that shared each trial index. This holds even when timings fluctuate. At B=16, Tiling ranges from **6.08 to 9.18 ms**, compared with Combined at **9.11 to 10.71 ms**. The ranges overlap across trials, but Tiling wins each within-trial comparison. At B=64, their ranges are **14.09–30.41 ms** and **32.98–36.10 ms**, respectively. The measured policy describes the four batch sizes in this run.

## 6. Retrieval bottleneck and GPU top-k

The stage shares below are from the selected **CPU-top-k path in the scorer-selection pass**. Each share is a median of per-trial fractions. Individual medians can sum differently from the median combined share. The Amdahl bound is 1/(1−f), where f is the measured combined selection and transfer fraction. It assumes both costs disappear while all others stay fixed.

| B | Score % | H2D % | CPU top-k % | D2H % | Top-k + D2H % | Amdahl bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 79.7 | 0.6 | 12.7 | 7.0 | 19.7 | 1.25× |
| 4 | 60.3 | 0.5 | 26.1 | 12.7 | 39.2 | 1.64× |
| 16 | 52.5 | 0.3 | 34.3 | 12.0 | 47.2 | 1.89× |
| 64 | 41.8 | 0.2 | 42.5 | 15.0 | 57.9 | 2.38× |

Scoring dominates B=1, while CPU selection becomes a substantial cost as the batch grows. At B=64 the two targeted steps represent about 58% of retrieval, which yields a **2.38×** ideal bound for the selection pass. Following the Week 8 pipeline timing approach, the benchmark measures H2D and D2H separately. The two transfers have very different workloads. The resident corpus avoids re-uploading it, leaving the full score matrix as the large output.

V4 keeps the chosen scorer. The local kernel selects ten entries per 1,024-score partition with 256 threads, four scores per thread. Each query produces **98 × 10 = 980 candidates**, which fit in the merge block's **1,024-entry** capacity. The two-stage reduction follows Week 7. A candidate excluded by its partition already has ten better entries using the same score-and-ID comparator. This preserves exact top-k. A score and a 32-bit ID use eight bytes, reducing the transfer from 4BN to 8BK for a **5,000× payload reduction** at every batch.

| B | Local blocks | Merge blocks | Local Nsight ms | Merge Nsight ms | Full output → top-10 payload |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 98 | 1 | 0.043 | 0.035 | 0.4 MB → 80 B |
| 4 | 392 | 4 | 0.124 | 0.035 | 1.6 MB → 320 B |
| 16 | 1568 | 16 | 0.437 | 0.035 | 6.4 MB → 1,280 B |
| 64 | 6272 | 64 | 1.676 | 0.039 | 25.6 MB → 5,120 B |

Local work grows from 98 to 6,272 blocks across the four batches and is the dominant GPU selection kernel at B=64. Merge has 1 to 64 blocks and stays close to 0.035–0.039 ms in the replay. Its low achieved occupancy at small B is consistent with a small grid. B=64 local selection reaches 98.5% achieved occupancy while merge is near 40.2%. These are separate kernel-profile durations. The host top-k interval also includes launch and synchronization costs.

## 7. Final benchmark and interpretation

Median end-to-end latency in ms from the final pass.

| B | CPU | Naive | Warp | Tiling | Combined | GPU top-k | cuBLAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 133.06 | 6.60 | 1.96 | 6.06 | 2.53 | 1.65 | 2.08 |
| 4 | 542.55 | 38.52 | 7.66 | 6.71 | 3.64 | 2.34 | 4.31 |
| 16 | 2,173.20 | 152.09 | 30.38 | 15.00 | 16.44 | 9.73 | 9.04 |
| 64 | 8,694.34 | 464.47 | 120.72 | 53.00 | 58.88 | 16.43 | 25.75 |

Matched selection results from the same pass. The paired speedup is the median of five CPU/GPU ratios. The speedup vs V0 divides the two displayed end-to-end medians.

| B | Scorer | CPU top-k path ms | GPU top-k path ms | Paired speedup | Queries/s | Amortized ms/query | Speedup vs V0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Warp | 1.956 | 1.648 | 1.18× | 607 | 1.648 | 80.8× |
| 4 | Combined | 3.642 | 2.344 | 1.56× | 1,707 | 0.586 | 231.5× |
| 16 | Tiling | 14.999 | 9.735 | 1.60× | 1,644 | 0.608 | 223.2× |
| 64 | Tiling | 52.999 | 16.432 | 2.29× | 3,895 | 0.257 | 529.1× |

The GPU selection path wins each paired batch. At B=1 the full output already transfers quickly, so the gain is modest. At B=4 selection and copying account for more of the original path. At B=16 the larger workload lifts batch latency and slightly lowers throughput compared with B=4. At B=64 selection falls from **17.19 to 0.74 ms** and output transfer from **6.05 to 0.020 ms** in the final benchmark. The remaining GPU path is dominated by scoring.

At B=64 the two retrieval medians give **53.00/16.43 ≈ 3.23×**. The matched **2.29×** summarizes the five pairs, with ratios ranging from **2.11× to 3.48×**. The Amdahl estimate above uses a different pass. Timing variation includes both CPU selection and scorer latency, so it is inappropriate to compare a ratio of separate medians directly with that bound. The batch-selected path reaches **3,895 queries/s** at B=64, and its 0.257 ms/query is amortized throughput cost. An individual query in that batch still waits about 16.43 ms.

cuBLAS is faster at scoring B=16 and 64 in the final pass. It also has lower end-to-end latency at B=16, **9.04 vs 9.73 ms**. At B=64 the custom GPU selection path delivers **16.43 vs 25.75 ms** for cuBLAS with CPU selection. An end-to-end comparison with identical selection would require a cuBLAS + GPU top-k path.

### A scoring advantage can be absorbed downstream

At B=64 cuBLAS scores in **3.40 ms**, about **4.58× faster** than the chosen custom scoring kernel inside the GPU selection path (**15.57 ms**). Its CPU top-k and D2H together account for a median **86.2%** of retrieval time, versus **4.7%** for GPU selection and D2H in the custom path. This accounts for the reversal in whole-path order at B=64. At B=16 the scoring gap is large enough that cuBLAS with CPU top-k still wins end to end. A matched GPU top-k ablation for cuBLAS would be required to compare scoring implementations with the same selection path.

## Lab concepts in the project

| Lab | How the concept applies here |
|---|---|
| Week 2 — Flat-grid indexing and memory transfers | V1 maps a flattened query–chunk pair to a thread and checks the tail; the driver separates input transfer, compute and output transfer. |
| Week 3 — Two-dimensional grids and row-major addressing | Tiling maps query and chunk indices to two block dimensions. The cuBLAS reference evaluates the same score matrix from row-major buffers. |
| Week 4 — Hardware limits, occupancy and SIMT | The 256-thread block fits eight warps; launch limits, achieved occupancy and eligible warps explain different aspects of utilization. Boundary guards and inactive tile rows are different sources of unused work. |
| Week 5 — Tiled matmul and arithmetic intensity | Operand reuse increases useful FLOP/byte and moves the Roofline point right. Nondivisible fixture sizes check tail handling. |
| Week 6 — Cooperative loads, barriers and cache-aware traffic | The shared tiles require synchronization before reading or overwriting them. The distinct logical and measured byte counts avoid treating every load as a DRAM transaction. |
| Week 7 — Parallel reductions and numerical verification | Warp partial sums change the FP32 reduction order. Hierarchical top-k performs local and final reductions. FP64 fixtures, tolerances and exact ordered IDs check different failure modes. |
| Week 8 — Event timing, transfers and dependencies | CUDA events time scoring and selection kernels while the host clock measures the complete path. The corpus stays resident and output payload shrinks. The reported times are for the serial path. |
| Week 9 — Progressive optimization, coalescing, padding and shuffles | Naive → Warp improves lane access, Tiling reuses padded operands, and Combined tests both techniques with a different query tile. The all-batch plots show the conditions under which each design wins. |
| Week 10 — Interpreting profiler and debugger evidence | Nsight Compute supplies kernel traffic, occupancy, scheduler and stall metrics. Stage timing comes from the benchmark. This project used Nsight Compute to check the scoring and selection kernels. |

Lab sources are [Week 2 vector addition](../../../week-2/lab/vector_add.cu), [Week 3 2D grid exercise](../../../week-3/lab/66070501043.cu), [Week 4](../../../week-4/lab/send/report.md), [Week 5](../../../week-5/lab/send/report.md), [Week 6](../../../week-6/lab/send/report.md), [Week 7](../../../week-7/lab/send/report.md), [Week 8](../../../week-8/lab/send/report.md), [Week 9](../../../week-9/lab/send/report.md) and [Week 10](../../../week-10/lab/send/report.md).

## Scope and reproduced artifacts

Block size, tile shape and top-k partition size can change memory traffic, GPU resource use and runtime. Within this project's scope, we held those values fixed and used the measurements to explain the bottlenecks on T4. A parameter sweep could change the relative performance or the scorer selected for a given batch. The reported results apply to the configurations tested.

The policy covers four measured batch sizes on one T4 session. This benchmark tests numerical correctness and retrieval speed over synthetic vectors. It does not measure relevance on documents, embedding generation or language-model output. The GPU merge has a 1,024-candidate limit per query. The scorer-choice pass and the final paired pass reuse the same synthetic workload, so the final result checks the choice under a second timing pass within the same run.

Use the archived `scoring_summary.csv` for policy choices, `final/all_trials.csv` and `paired_topk_trials.csv` for timings, `final/agreement.csv` for validation, `all_batch_profiles.csv` for counters and `profile_status.json` for individual captures. The archive also contains the stage-by-stage CSVs and the runtime, retrieval breakdown and Roofline plots.
