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

## Requirements

- Google Colab with a **Tesla T4 GPU** for comparison with the saved benchmark.
- A CUDA Toolkit with `nvcc` and cuBLAS, a C++17-capable `g++` for the CPU baseline, and Python with NumPy, pandas, Matplotlib, and IPython. The saved run used CUDA 13.0.88, Python 3.13.16, and NumPy 2.4.6. See `results/environment.json` in the archive for the recorded environment.
- NVIDIA Nsight Compute (`ncu`) and access to GPU performance counters to reproduce profiling.

## Build and run

1. Upload [gpu_term_project.ipynb](notebooks/gpu_term_project.ipynb) to Colab and select a **T4 GPU** runtime.
2. Keep `QUICK_CHECK = False` and `RUN_PROFILE = True`. Choose **Runtime → Run all**.
3. Save the ZIP downloaded by the final cell. It contains the generated CUDA sources, build commands, benchmark CSVs, plots, and profiling reports.

The notebook generates the source files, compiles them, and runs the checks and benchmarks in order. For a smoke test, set `QUICK_CHECK = True`. For a full benchmark without hardware counters, leave `QUICK_CHECK = False` and set `RUN_PROFILE = False`.

To rebuild the CPU baseline and final CUDA executable from the extracted archive on a T4, run these commands from the archive root.

```bash
g++ -x c++ -O3 -std=c++17 builds/v0/retrieval.cu -o builds/v0/retrieval
nvcc -lineinfo -arch=sm_75 -O3 -std=c++17 builds/final/retrieval.cu -o builds/final/retrieval -lcublas
```

The archive lists the command for each stage in `results/build_*.json`. Use the notebook to generate the inputs and run the full benchmark.

## Inputs and verification

The notebook generates L2-normalized FP32 query and chunk vectors from a standard normal distribution with NumPy. It uses seed `393` for the corpus and `394` for the queries. Each version uses the same corpus and the same query prefix for each batch. No dataset download is needed.

The full run uses **100,000 chunks, 1,024 dimensions, B = 1, 4, 16, 64 and K = 10**. The focused benchmarks use B=1 and 16. The selection and final passes benchmark all four batches. Each full configuration has two warm-ups and five timed trials. Nsight profiles four scorers and both top-k kernels at every batch size.

The notebook checks scores against the reference with absolute tolerance `1e-5` and relative tolerance `1e-4`. In `results/final/agreement.csv`, every `*_strict_topk_agreement` value should be `1.0`, meaning the ordered top-10 IDs match the CPU reference for every query. Compare your benchmark medians with `results/summary.csv` and look for `Captured` in `results/all_batch_profile_status.json` when profiling is enabled.

## Results

The [saved T4 run](outputs/rag-walkthrough-20261202T064011946753Z.zip) contains **140 final trials, 20 matched top-k comparisons and 24 Nsight captures**. All four batches matched the CPU's ordered top ten. The largest absolute score error was **2.31×10⁻⁷**.

Warp was the fastest custom scorer at B=1, Combined at B=4, and Tiling at B=16 and 64. At B=64, moving top-k to the GPU gave a **2.29× median paired speedup** on the same scorer and reduced the copied payload from **25.6 MB to 5.12 KB**. The [optimization report](outputs/optimization_report.md) explains the measurements, Roofline and lessons from the labs.

| Archive files | What they show |
|---|---|
| `results/scoring_summary.csv`, `results/scoring_policy.json` | Scorer medians and policy |
| `results/final/all_trials.csv`, `results/summary.csv` | Final timings, throughput and speedup |
| `results/paired_topk_trials.csv`, `results/final/agreement.csv` | Matched selection trials and correctness |
| `results/all_batch_profiles.csv`, `results/all_batch_profile_status.json`, `results/profiles/` | Kernel counters, capture status, and raw Nsight Compute reports |
| `results/runtime.png`, `results/retrieval_breakdown.png`, `results/all_batch_roofline.png` | Final results figures |

The measurements cover exact retrieval from synthetic vectors with the GPU corpus already resident.

## Credits

- NVIDIA CUDA Toolkit for compilation and the CUDA runtime, cuBLAS for the SGEMM reference, and Nsight Compute for kernel profiling.
- Google Colab for the run environment, NumPy for input generation and numerical checks, pandas for result tables, and Matplotlib for plots.
- CPE393 GPU Programming labs for the coalescing, shared-memory tiling, warp reduction, and Roofline methods used in the analysis.

## Contributors

| Contributor | Responsibilities |
|---|---|
| **66070501043 - Phoorin Chinphuad** | CUDA scoring, cuBLAS, profiling and analysis |
| **66070501038 - Phanthach Jiamjaruschot** | Test data, CPU baseline, GPU top-k, validation and Colab benchmarks |
