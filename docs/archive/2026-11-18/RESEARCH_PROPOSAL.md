# Error-Guided Selective Precision for Parallel CT Backprojection

Aditya Subramanian | CSCI596 | November 18, 2026

## 1. Goal

Develop and evaluate a method that chooses numerical precision for image tiles during parallel 2D CT backprojection. The aim is to use inexpensive FP32 computation where it is sufficiently accurate and selectively recompute tiles in FP64, while accounting for the cost of that decision. Numerical accuracy will be measured against a uniform-FP64 reference for the same discrete reconstruction.

## 2. Specific objectives

1. Design a low-cost error indicator using detector-value slopes and accumulation behavior; measure how often it misses tiles exceeding a requested numerical tolerance.

2. Map selected tiles to a parallel refinement queue. Use cheap input summaries and a calibrated runtime model to choose selective execution or uniform FP64 before paying for the full indicator pass.

3. Compare accuracy and total execution time with uniform FP32, uniform FP64, simpler selection rules, and alternative summation methods on separate development and test phantoms.

## 3. Current knowledge and proposed extension

Lower precision in CT is established: Maass et al. studied half-precision representation [1], and Nourazar and Goossens used mixed-precision Tensor Cores for iterative CT [2]. Liu et al. analyzed interpolation precision in GPU projection operators [3]. TomocuPy combines low-precision reconstruction with an optimized processing pipeline [4]. Summation-error analysis provides an additional numerical foundation [5].

The proposed extension to parallel image decomposition is a numerical-risk-based tile assignment coupled to a runtime decision. The research question is whether local interpolation sensitivity and accumulation information can select enough of the necessary FP64 work without costing more than they save. The indicator, threshold policy, and runtime model are the proposed project contributions. A literature-wide claim of originality has not been established.

## 4. Techniques to be used

Use analytical ellipse phantoms and a shared ramp filter to hold the reconstruction model fixed. Develop the selector in C++/OpenMP, then investigate CUDA kernels and a compact queue of selected tiles. Replace the CPU prototype's expensive per-pixel FP64 indicator bookkeeping with cheaper arithmetic or precomputed tile summaries. Compare accumulation-only and slope-aware indicators; include pairwise or compensated accumulation as competing approaches. The initial indicator is heuristic; a summation term alone does not bound all interpolation and coordinate errors.

## Evaluation plan

Evaluate image sizes 128-1024, multiple view counts, tile sizes 8/16/32, and numerical tolerances from 1e-7 to 1e-4 on normalized inputs. Separate phantom families used for policy development from those used for testing. Record maximum numerical error, missed-error frequency, fraction recomputed, and repeated runtime. Measure filtering, selection, refinement, allocation, and CPU-GPU transfers separately and together; compare baselines with identical inputs and timing scope.

## 5. Expected results

The hypothesis is that selective precision can improve runtime at matched numerical accuracy when the indicator is cheap and only a small fraction of pixels needs FP64. Expected outputs are a specified indicator and policy, a parallel prototype, and an empirical map of where the method helps or fails. Speedup is not guaranteed: highly conservative estimates, widespread refinement, or data movement may remove the benefit. No clinical image-quality or dose-reduction claim is proposed.

## Preliminary work and remaining challenge

A CPU proof of concept already runs, and all 13 tests pass. The new experiment contains 120 timing runs across two phantom types and two image sizes. For the 256 x 256 head phantom, the table reports one actual CPU thread, 360 views, and five repetitions. Timing includes setup, selection, and recomputation, but excludes the common filter.

| Mode | Median time | Max error vs FP64 |
| --- | ---: | ---: |
| FP64 | 123.88 ms | 0 |
| FP32 | 118.14 ms | 6.86e-06 |
| Selective, tolerance 1e-4 | 307.78 ms | 4.99e-07 |

At tolerance 1e-4, plain FP32 already meets the target, yet the selector recomputes 58.6% of pixels. At 1e-6 it recomputes every tile (361.16 ms). No final tolerance violations occurred in the 16 distinct selective input/tolerance cases. This does not prove a bound. The current method is slower; improving the indicator and decision cost is the research task. CUDA is not yet implemented.

## References

[1] C. Maass, M. Baer, and M. Kachelriess. CT image reconstruction with half precision floating-point values. Medical Physics 38 Suppl. 1, S95 (2011). [10.1118/1.3528218](https://doi.org/10.1118/1.3528218)

[2] M. Nourazar and B. Goossens. Accelerating iterative CT reconstruction algorithms using Tensor Cores. J. Real-Time Image Processing 18, 1979-1991 (2021). [10.1007/s11554-020-01069-5](https://doi.org/10.1007/s11554-020-01069-5)

[3] R. Liu et al. GPU-based Branchless Distance-Driven Projection and Backprojection. IEEE Trans. Computational Imaging 3(4), 617-632 (2017). [10.1109/TCI.2017.2675705](https://doi.org/10.1109/TCI.2017.2675705)

[4] V. Nikitin. TomocuPy - efficient GPU-based tomographic reconstruction with asynchronous data processing. J. Synchrotron Radiation 30, 179-191 (2023). [10.1107/S1600577522010311](https://doi.org/10.1107/S1600577522010311)

[5] N. J. Higham. The Accuracy of Floating Point Summation. SIAM J. Scientific Computing 14(4), 783-799 (1993). [10.1137/0914050](https://doi.org/10.1137/0914050)
