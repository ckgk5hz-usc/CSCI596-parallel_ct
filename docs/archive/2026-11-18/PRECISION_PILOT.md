# Selective-precision CPU pilot

## Purpose and implementation

This experiment tests whether the proposed precision-selection path is
implementable and exposes its costs. It does not establish a new algorithmic
result or a GPU speedup. `src/precision_backproject.cpp` implements uniform
FP64, uniform FP32, and a tracked FP32 pass followed by full FP64 recomputation
of selected tiles. Output pixels always occupy float64 arrays so the interface
and returned-array footprint are the same.

All modes use identical float64 ramp-filtered projections as their starting
input. FP32 modes convert the filtered data and trigonometric coefficients
inside their timed setup. FP32 coordinates, interpolation, accumulation, and
final scaling use FP32 arithmetic. The selective path retains the original
float64 filtered data for recomputation. This deliberately isolates numerical
backprojection precision; no lower-precision FFT is implemented.

The indicator combines a detector-gradient term with coordinate-rounding and
interpolation-rounding estimates, plus a summation term proportional to
`gamma_m * sum(abs(contribution))`, where `gamma_m = m*u/(1-m*u)` and `u` is
the FP32 unit roundoff. A tile is selected if any of its indicators exceeds
the requested absolute tolerance. The FP64 reference is used only afterward
to evaluate the decision, not by the selector.

The coordinate factor 12 is an uncalibrated heuristic. The local slope window
is not a global Lipschitz bound, and all sources of floating-point error are
not rigorously bounded. Consequently, this is an indicator, not a certified
error estimate. Exact full-precision comparisons in this small pilot cannot
establish a general guarantee.

## Protocol

Two normalized synthetic phantom types, each at 128 x 128 and 256 x 256;
360 views; 16 x 16 tiles; one requested and actual CPU thread. The second
phantom contains thin rotated ellipses and was used as a stress check, not a
clinical validation set. All ellipse parameters and run settings are recorded
in `results/precision_pilot.json`.

Each input has six configurations: uniform FP64, uniform FP32, and selective
execution at tolerances 1e-3, 1e-4, 1e-5, and 1e-6. Every configuration is
warmed once, followed by five shuffled-order measured rounds, for 120 measured
runs. Timings include wrapper checks, array allocation, conversion, native
setup, error-indicator work, tile selection, and recomputation. They exclude
the common ramp filter, data generation, disk I/O, quality evaluation, and
plotting. Compilation disables fast-math and contraction for this new library.
The host is shared; these are preliminary CPU timings.

## Results for the 256 x 256 head phantom

| Configuration | Median time | Max absolute difference from FP64 | Pixels recomputed |
| --- | ---: | ---: | ---: |
| Uniform FP64 | 123.88 ms | 0 | 0% |
| Uniform FP32 | 118.14 ms | 6.86e-6 | 0% |
| Selective, tolerance 1e-3 | 238.80 ms | 6.86e-6 | 0% |
| Selective, tolerance 1e-4 | 307.78 ms | 4.99e-7 | 58.6% |
| Selective, tolerance 1e-5 | 359.24 ms | 0 | 100% |
| Selective, tolerance 1e-6 | 361.16 ms | 0 | 100% |

Across the four inputs and four selective tolerances, no final pixel violated
its requested tolerance relative to the FP64 reference. Repeated runs use
identical inputs, so they assess timing spread rather than independent
correctness evidence. There are only 16 distinct selective input/tolerance
combinations.

The indicator is too conservative: plain FP32 already meets the 1e-4 and 1e-5
tolerances on the head phantom, yet many or all pixels are recomputed. The
indicator pass alone is expensive even when no tiles are selected. At 1e-6,
the selective path recomputes the entire image. There is no measured selective
speed advantage. The FP32-vs-FP64 error is also much smaller than the original
phantom reconstruction error; no clinical improvement follows from reducing
this numerical difference.

## Implication for the proposal

The remaining research work is to make the indicator cheaper and less
conservative while measuring missed-error frequency on held-out phantoms.
Compare a slope-aware policy with accumulation-only and simple fixed policies,
and compare against pairwise/compensated accumulation before attributing a
benefit to selective precision. A GPU implementation should use a compact
queue of selected tiles and report selection, launch, transfer, and refinement
costs. The CPU prototype currently scans the tile decision grid; it does not
implement GPU queue compaction.

A candidate decision model is
`T_selective = T32 + T_indicator + T_selection + f*T64`, with measured setup
and transfer costs added for the intended execution scenario. The fraction
`f` is the fraction of output pixels recomputed. This is an approximate model
to validate, not a measured GPU prediction. If the predicted selective cost
exceeds the measured full-FP64 baseline, prefer uniform FP64 execution. GPU
performance and model accuracy remain open questions.

For that routing decision to save work, it must be made before the complete
tracked FP32 pass, using cheap input summaries and calibrated hardware timings.
It must not use the offline FP64 error map or a hindsight-optimal tile count.
Include the cost of those summaries and any sampling in the timing. If a
fallback occurs late, report all work already spent before the fallback.

## Reproduction and tests

Run `make test` and `make precision-pilot`. Thirteen tests currently pass: the
eight original physical/numerical checks and five new checks for FP64 agreement,
full refinement including partial edge tiles, no-refinement FP32 preservation,
mixed-mask routing, and invalid-tolerance rejection.

The pilot creates `precision_pilot.json`, `precision_summary.csv`,
`precision_timings_raw.csv`, and `figures/precision_pilot.png`. The original
CPU feasibility results are preserved separately. CUDA has not been implemented
or tested, and no precision-policy novelty claim has been verified.
