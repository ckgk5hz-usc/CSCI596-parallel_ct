# GPU validation and precision results

The GPU data were supplied as a Google Colab console capture. The complete benchmark JSON and test transcript were parsed from it, and all six recorded source hashes match this repository. This import is distinct from execution on the local CPU/MPI machine. The [capture](../results/final/colab/console_capture.txt), [environment](../results/final/colab/environment.json), [test outcomes](../results/final/colab/test_status.json), and [benchmark JSON](../results/final/cuda_status.json) retain that provenance.

## Captured environment

| Field | Captured value |
| --- | --- |
| gpu | Tesla T4 |
| cupy | 14.0.1 |
| cuda_toolkit | 13.0.88 |
| nvidia_driver | 580.82.07 |
| python_major_minor | 3.13 |
| numpy | 2.4.6 |
| scipy | 1.16.3 |

The console prints a session clock without a timezone. No precise UTC execution timestamp is inferred. The Python patch version, CPU model and dedicated CPU allocation were not captured.

## Repeated benchmark

The workload is 512 x 512 pixels and 360 views, with 5 measured calls per mode. The six mode orders are shuffled within each repetition. Total times are warm transfer-inclusive host wall times, including filtering, allocation, launches, synchronization and output download. Context and reconstruction-kernel JIT setup occur before the timed calls.

| Mode | Warm total median | IQR | Speedup vs GPU FP64 | Max error vs CPU FP64 |
| --- | --- | --- | --- | --- |
| fp64 | 23.08 ms | 22.88-23.12 ms | 1.00x | 1.87e-14 |
| fp32 | 3.54 ms | 3.48-3.69 ms | 6.51x | 2.18e-05 |
| kahan32 | 3.57 ms | 3.46-3.87 ms | 6.46x | 2.18e-05 |
| mixed | 4.73 ms | 4.70-4.87 ms | 4.88x | 2.18e-05 |
| sampled | 25.69 ms | 25.62-39.99 ms | 0.90x | 7.84e-07 |
| auto | 24.80 ms | 24.79-38.60 ms | 0.93x | 1.87e-14 |

![GPU timing and numerical error](figures/cuda.png)

Full FP32 takes 3.54 ms versus 23.08 ms for GPU FP64, a 6.51x precision speedup on the same device. Maximum FP32 error against the same-session CPU FP64 reference is 2.176e-05. GPU FP64 differs from that reference by 1.865e-14. These are numerical comparisons for the supplied synthetic phantom, not clinical quality conclusions.

The IQR and all raw calls are preserved. Early calls are slower than later calls in this capture; the median does not imply steady or exclusive GPU scheduling.

## Selective precision

At tolerance 1e-06, sampled refinement recomputes 98.14% of pixels in FP64. It has zero recorded tolerance violations and maximum error 7.839e-07, but takes 25.69 ms. Uniform FP64 is faster in this case. The auto route selects uniform FP64 in 5/5 calls and takes 24.80 ms after paying for its probes. These results expose the policy's overhead.

## Test outcomes

| Environment | Passed | Skipped | Interpretation |
| --- | --- | --- | --- |
| Local CPU/MPI host | 33 | 2 | GPU tests skipped on that host |
| Colab Tesla T4 | 34 | 1 | Both CUDA tests passed; optional MPI executable absent |

The suites are separate runs on separate hosts. Their passed counts must not be added and presented as one test run. The Colab log explicitly records successful FP64/FP32 device agreement and partial-tile refinement tests.

## Single invocation versus repeated timings

The separate CLI reconstruction reports 50.02 ms total, with 42.22 ms in filtering. It is a separate invocation rather than the five-call benchmark median. Use the repeated benchmark median for the warm comparison; keep the individual CLI result in its own record.

## Remaining comparison

No same-session Colab CPU timing study was supplied. The earlier CPU/MPI timings came from another host, so dividing them by these GPU times would not isolate GPU acceleration. A CPU/GPU speedup requires matched workloads and complete timing scopes collected in the same Colab session. The FP64-to-FP32 GPU comparison above is already supported.

To reproduce the import from the packaged capture, run `python3 scripts/import_colab_run.py --input results/final/colab/console_capture.txt`, then regenerate figures and documents. `make reproduce` runs new measurements and may replace imported GPU status with `not_run` on a machine without CUDA; preserve the supplied evidence before comparing a new run.
