# CUDA for Batched RAG Retrieval

## What we do

We build and test a CUDA pipeline that finds the **10 highest scoring chunks for each query**. Each query and chunk is a normalized FP32 vector. The pipeline scores every chunk with a dot product, then returns the top 10 scores and chunk IDs.

| Version | How it scores | Where it picks the top 10 |
|---|---|---|
| V0 | One CPU thread | CPU |
| V1 | One GPU thread per query-chunk pair | CPU |
| V2 | One GPU warp per pair, with a shuffle reduction | CPU |
| V3 | Shared memory tiles that let queries reuse chunk data | CPU |
| V4 | Warp reduction with query tiling | CPU |
| V5 | The same scoring kernel as V4 | GPU, in two steps |
| cuBLAS | NVIDIA SGEMM, used as a library reference | CPU |

## Why we do it

Scoring many queries against the same chunks gives the GPU a lot of independent work. We test whether reading nearby memory addresses in a warp and reusing data in shared memory make scoring faster as the batch grows.

We also measure the full retrieval time. A faster scoring kernel can leave a lot of time in copying scores back to the CPU and picking the best results. V5 picks the top scores for each partition, merges those results on the GPU, and sends only the final scores and IDs to the CPU.

## How to reproduce the results

1. Upload [gpu_term_project.ipynb](notebooks/gpu_term_project.ipynb) to Google Colab.
2. Select **Runtime -> Change runtime type -> T4 GPU**.
3. Keep `QUICK_CHECK = False` and `RUN_PROFILE = True` in the first setup cell. Select **Runtime -> Run all**. The notebook generates its own inputs and builds the CUDA code. The full run takes several minutes.
4. Save the ZIP offered by the last cell. For a quick check, set `QUICK_CHECK = True`. If Colab blocks access to GPU counters, set `RUN_PROFILE = False` to collect the benchmark and correctness results.

The full run uses **100,000 chunks, 1,024 dimensions, batch sizes 1/4/16/64, and top-10 results**. The seed is 393. Each of the 28 configurations has 2 warm-up runs and 5 timed trials. GPU scoring time covers the kernel. Retrieval time also covers data transfers and selection, starting with query vectors ready on the host.

The [saved T4 results ZIP](outputs/rag-full-20261128T101110084185Z.zip) contains:

| File in the ZIP | What to look for |
|---|---|
| `results/summary.csv` and `results/runtime.png` | Median times and plots |
| `results/all_trials.csv` | All 140 timed trials |
| `results/correctness.csv` and `results/agreement.csv` | Score checks and top-10 agreement with the CPU |
| `results/v4_vs_v5.csv` | Selection time, bytes copied, and total retrieval time |
| `results/profiles/` and `results/environment.json` | Nsight Compute results and run settings |

## What we found

All GPU versions matched the CPU's ordered top 10 for every query tested. In the saved T4 run, V2 was the fastest custom scorer at batch 1. At batch 64, V3 was faster than V4 (**14.90 ms vs. 32.92 ms**), consistent with V3 reusing each chunk across more queries per tile.

At batch 64, V5 reduced median retrieval time from **56.52 ms to 33.90 ms** compared with V4, a **1.67x paired speedup**. The bytes copied back fell from **25.6 MB to 5.12 KB** per batch. V4 and V5 share the same scoring kernel, so this comparison shows the gain from moving selection to the GPU and copying fewer results.

These results cover retrieval speed and correctness on synthetic vectors. They do not measure search quality on real documents or the time spent creating embeddings and generating answers.

## Contributors

| Contributor | Responsibilities |
|---|---|
| **66070501043 - Phoorin Chinphaud** | CUDA scoring (V1–V4), cuBLAS, profiling, and analysis |
| **66070501038 - Phanthach Jiamjaruschot** | Test data, CPU baseline (V0), GPU top-k (V5), validation, and Colab benchmarks |
