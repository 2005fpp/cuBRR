# CUDA for Batched RAG Retrieval

## What we do

Find the ten highest-scoring chunks for each query. The pipeline scores all query–chunk pairs using dot products of normalized FP32 vectors, then returns the top scores and chunk IDs.

| Version | Scoring | Top-k |
|---|---|---|
| V0 | CPU sequential | CPU |
| V1 | Naive CUDA, one thread per score | CPU |
| V2.1 | One warp per score with shuffle reduction | CPU |
| V2.2 | Shared-memory tiling | CPU |
| V3 | Warp scoring with a smaller query tile | CPU |
| V4 | Fastest measured custom scorer for each batch size | GPU, local selection then merge |
| cuBLAS | FP32 SGEMM reference | CPU |

## Why we do it

The notebook follows the bottleneck from CPU scoring to GPU memory access and data reuse. After selecting a scorer, it measures the cost of returning the full score matrix and selecting on the CPU. V4 keeps selection on the GPU and returns only the ten scores and IDs per query.

## Reproduce the results

1. Upload [gpu_term_project.ipynb](notebooks/gpu_term_project.ipynb) to Colab and select a **T4 GPU** runtime.
2. Keep `QUICK_CHECK = False` and `RUN_PROFILE = True`. Choose **Runtime → Run all**.
3. Save the ZIP downloaded by the final cell. Use `QUICK_CHECK = True` for a small smoke test or `RUN_PROFILE = False` if Nsight counters are unavailable.

The full run uses **100,000 chunks, 1,024 dimensions, B = 1, 4, 16, 64 and K = 10**. The focused benchmarks use B=1 and 16. The selection and final passes benchmark all four batches. Each full configuration has two warm-ups and five timed trials. Nsight profiles four scorers and both top-k kernels at every batch size.

## Results

The [saved T4 run](outputs/rag-walkthrough-20261202T064011946753Z.zip) contains **140 final trials, 20 matched top-k comparisons and 24 Nsight captures**. All four batches matched the CPU's ordered top ten. The largest absolute score error was **2.31×10⁻⁷**.

Warp was the fastest custom scorer at B=1, Combined at B=4, and Tiling at B=16 and 64. At B=64, moving top-k to the GPU gave a **2.29× median paired speedup** on the same scorer and reduced the copied payload from **25.6 MB to 5.12 KB**. The [optimization report](outputs/optimization_report.md) explains the measurements, Roofline and lessons from the labs.

| Archive files | What they show |
|---|---|
| `results/scoring_summary.csv`, `results/scoring_policy.json` | Scorer medians and policy |
| `results/final/all_trials.csv`, `results/summary.csv` | Final timings, throughput and speedup |
| `results/paired_topk_trials.csv`, `results/final/agreement.csv` | Matched selection trials and correctness |
| `results/all_batch_profiles.csv`, `results/profile_status.json` | Kernel counters and capture status |
| `results/runtime.png`, `results/retrieval_breakdown.png`, `results/all_batch_roofline.png` | Final results figures |

The measurements cover exact retrieval from synthetic vectors with the GPU corpus already resident.

## Contributors

| Contributor | Responsibilities |
|---|---|
| **66070501043 - Phoorin Chinphuad** | CUDA scoring, cuBLAS, profiling and analysis |
| **66070501038 - Phanthach Jiamjaruschot** | Test data, CPU baseline, GPU top-k, validation and Colab benchmarks |
