# Critical review

The audited repository passes 33 local tests, with 2 optional hardware tests skipped. The separate Colab Tesla T4 run reports 34 passed and 1 MPI test skipped. Both CUDA hardware tests passed. These are separate hosts, not a single combined test-suite run. CPU and MPI numerical results are supported by the supplied synthetic experiments. The project remains a study of idealized 2D parallel-beam reconstruction; its evidence does not establish clinical performance or a literature-wide first method.

## Defects and weaknesses corrected

| Finding | Correction | Verification |
| --- | --- | --- |
| Refinement IDs were converted to int32 before validation. Fractional IDs could be truncated, and a large integer such as 2^32 could wrap to another tile. | Validate integer type, range and uniqueness before conversion. | Regression cases cover fractional, duplicate, negative, NaN, oversized and wrapping IDs. |
| NaN error metrics could bypass a comparison such as `error > tolerance`, and unequal image shapes could broadcast silently. | Require finite real images of identical nonempty shape before computing metrics. CUDA also rejects non-finite output. | Regression checks cover NaN, infinity, complex values, empty arrays and broadcastable mismatches. The malformed-metric regressions run locally; regular device outputs are covered by the separate CUDA hardware tests. |
| Complex projection or angle arrays could lose imaginary values during conversion. | Reject complex arrays at dataset and native-wrapper boundaries. Require the documented real FP32/FP64 dataset schema. | A complex-sinogram regression and direct-wrapper validation checks pass. |
| The older native wrapper allowed non-finite spacing to reach C++ coordinate/index arithmetic. | Validate spacing, image size and thread count before the native call. | NaN/infinite-spacing regressions pass. |
| NumPy could append `.npz` to an output path while the CLI reported a different filename. | Require the exact `.npz` extension before writing reconstruction or converted input files. | CLI checks reject missing and uppercase extensions without leaving files. |
| Policy configurations were timed in fixed order, without repeated uniform baselines for every test phantom. | Shuffle the six policy settings and two uniform baselines together within every phantom/repetition. Report matched baseline medians, quartiles and policy speedups. | 120 policy calls and 40 interleaved baseline calls are retained. Every repetition contains each configuration once. |
| The repository checker did not recompute MPI tables or verify all quartiles/speedup ratios. | Recompute CPU, policy, baseline and MPI aggregates from raw rows; require unique repetitions and source hashes. MPI settings are shuffled as well. | 300 CPU and 36 MPI measurements pass aggregate and provenance checks. |
| A failed optional-backend benchmark could leave an earlier success status looking current. | MPI marks an active/interrupted run before measuring. CUDA records running/failed states and validates every measured output when hardware is available. | The repository checker rejects incomplete backend states. Device test status is documented separately from the local CPU/MPI suite. |
| The pipeline diagram did not state that MPI supports only uniform FP64/FP32. | Label backend mode support directly in the diagram. | The README support table, CLI restrictions and diagram agree. |

The timing study was rerun after the input and benchmark corrections. The 60 CPU size/mode/thread configurations preserve the earlier numerical errors, output dtypes and main-array counts exactly. Updated timings replace the previous snapshot; timing changes are not presented as a new algorithmic optimization.

## Claims that remain limited

- **Precision benefit:** the saved FP32 path uses half the bytes for the working sinogram, filtered projections and image. This is not a peak-process-memory measurement. The benchmark retains an FP64 source dataset, and selective reconstruction retains both precisions.
- **CPU scaling:** the fastest tested FP32 setting at 512 x 512 gives 4.46x over serial FP64 in this run. Precision alone gives 1.10x. The host is shared and has no established exclusive-core allocation; these are observed medians, not portable speedup guarantees.
- **Selective precision:** all recorded head/random-ellipse tolerance settings have zero final violating pixels. Finite probes still cannot certify unsampled pixels. The manufactured counterexample has 35 violations at tolerance 1e-6. Matched baselines show that selection overhead can outweigh saved FP64 work.
- **Research contribution:** sampled tile selection, parallel refinement and the runtime gate are the course extension. FBP, GPU tomography and lower-precision reconstruction already have prior work. The references identify overlap rather than certify first-of-its-kind novelty.
- **CUDA:** Compiled, validated and measured on Tesla T4. The GPU observations cover the recorded phantom and device; same-session CPU timings have not been supplied for a CPU/GPU speedup comparison.
- **Data and scanner scope:** inputs are analytical, noise-free parallel-beam phantoms. Fan-beam, cone-beam, helical acquisition, 3D volumes, detector calibration, measurement noise and clinical validation are outside the implemented experiment.
- **CI:** the workflow and action versions were inspected, but no remote GitHub Actions run is claimed.

## Evidence and reproduction

The [results](RESULTS.md) contain the matched comparisons. The [methodology](METHODOLOGY.md) defines the geometry, normalization, precision and timing scopes. The [previous-work review](RELATED_WORK.md) links primary sources. The [proposal](RESEARCH_PROPOSAL.md) contains the five required sections and separates expected outcomes from measurements.

Run `make test`, `python3 scripts/validate_inputs.py`, and `python3 scripts/check_repository.py --numerical` for numerical and result checks. `make reproduce` replaces the current measurements and regenerates the figures, documentation and presentation. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for optional MPI/CUDA setup and timing details.
