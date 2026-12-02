# Reproducing the project

## Environment

Use Python 3.11+ and a GNU-compatible C++17/OpenMP compiler on Linux. `requirements.txt` contains supported dependency ranges; `requirements-tested.txt` contains the local CPU/MPI versions. The separately captured Colab GPU environment is in `results/final/colab/environment.json`. No patient data or external dataset download is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-tested.txt
make all
make mpi        # optional, needs Open MPI headers and libraries
make reproduce
```

On this host, MPI was built with `make mpi MPI_RUNTIME_ONLY=1` because only Open MPI 5.0.7 runtime libraries were present. The runtime-only compatibility declarations are specific to Open MPI/libmpi.so.40. Standard development headers are the recommended path elsewhere.

`make reproduce` replaces current results and generated documentation. Preserve a copy before comparing runs. It executes tests, CPU/policy experiments, optional MPI experiments, CUDA availability/benchmarks, the manufactured policy counterexample, figures, documentation and repository verification.

## Saved measurements

| File | Contents |
| --- | --- |
| `results/final/cpu_raw.csv` | Every timed CPU reconstruction |
| `results/final/cpu_summary.csv` | Median, quartiles, speedup, dtype, array bytes and accuracy |
| `results/final/adaptive_raw.csv` | Policy routes, probe/refinement work and tolerance violations per call |
| `results/final/adaptive_summary.csv` | Policy summaries and fallback counts |
| `results/final/policy_baseline_raw.csv`, `policy_baseline_summary.csv` | Interleaved uniform FP64/FP32 baselines for each policy-study phantom |
| `results/final/quality_vs_views.csv` | Phantom RMSE/PSNR and numerical error at each view count |
| `results/final/mpi_raw.csv`, `mpi_summary.csv` | MPI native and process-helper timing scopes |
| `results/final/environment.json` | Versions, CPU visibility, seeds, exact phantom parameters and experiment settings |
| `results/final/policy_counterexample.json` | Manufactured case demonstrating the policy's limitation |
| `results/final/test_status.json` | Actual local test counts and reasons for skips |
| `results/final/cuda_status.json`, `mpi_status.json` | Executed/unrun backend status |
| `results/final/cuda_raw.csv`, `cuda_summary.csv` | GPU calls and independently checkable aggregates |
| `results/final/colab/` | Supplied console capture, recorded environment, test outcomes and single-call metrics |

## Other checks

```bash
make test
python3 scripts/validate_inputs.py
python3 scripts/check_repository.py
python3 scripts/run_experiments.py --quick --output tmp/smoke-results
```

The quick run uses smaller inputs and fewer repetitions; its output directory should be separate from the saved final benchmark. Full input NPZ hashes are under `data/generated/manifest.json`. Numerical phantom generation is deterministic. Compressed archive hashes describe saved bytes and may change when regenerated even if arrays are identical.

## GPU reproduction

Install the CuPy wheel matching your CUDA toolkit and driver. Run `python3 scripts/benchmark_cuda.py --require` before making GPU performance claims. It compiles the kernels through NVRTC, validates output against CPU FP64, warms each mode, then records event and transfer-inclusive wall times. Default CUDA setup/JIT initialization is outside warm measurement scope. Do not treat the CPU host mapping harness as GPU validation.

## Reusing the source on GitHub

Place the contents of the `parallel-ct` directory at the root of your repository. README image and document links are relative and work from that root. The CI definitions are included under `.github/workflows/`. Configure your own Git identity and remote, then commit and push normally. This deliverable does not create a remote repository or invent a GitHub URL.
