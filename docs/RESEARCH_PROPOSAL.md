# Sampled Precision Selection for Parallel CT Reconstruction

Aditya Subramanian | CSCI596 | November 2026

This proposal states the research question behind the completed extension. Expected results are hypotheses; measured outcomes are reported in [RESULTS.md](RESULTS.md).

## Goal

Test whether choosing numerical precision for small image patches can reduce the cost of parallel filtered backprojection (FBP). The aim is to retain FP32 where it is sufficiently accurate and recompute selected patches in FP64, while including the cost of making that decision.

## Specific objectives

1. Implement matching FP64 and FP32 paths with the same geometry, filter, interpolation and image scale. Compare ordinary FP32, compensated summation and FP64 accumulation.
2. Compare FP32 and FP64 at nine positions per tile, then assign flagged tiles to a parallel FP64 refinement queue.
3. Use probe timings and flagged area to choose selective reconstruction or uniform FP64. Include probing, conversion, allocation and refinement in total runtime.
4. Measure numerical error, missed tolerances, array storage and repeated runtime on a development phantom and separate random-ellipse test phantoms. Identify both useful and unsuccessful cases.

## Current state of knowledge and previous work

FBP and parallel image decomposition are established techniques. Kak and Slaney describe the reconstruction theory; ASTRA provides GPU tomography operators. Maass, Baer and Kachelriess studied low-precision CT representation. Nourazar and Goossens used mixed-precision Tensor Cores for iterative CT. Liu et al. examined GPU projection operators and interpolation precision, while Nikitin's TomocuPy combines low precision with efficient data movement. Higham's summation analysis motivates the compensated-accumulation comparison.

The course extension combines sampled tile decisions, a refinement queue and a runtime fallback within this FBP implementation. It tests whether inexpensive local checks save useful FP64 work. A literature-wide first-method claim has not been established. Full citations and the relationship of each work to this project are in [RELATED_WORK.md](RELATED_WORK.md).

## Techniques to be used

Generate noise-free parallel-beam projections analytically from continuous ellipse phantoms, and sample each phantom independently for image-quality evaluation. Use a precision-preserving FFT ramp filter and C++ pixel-driven backprojection. Assign independent rows to OpenMP threads and row slabs to MPI ranks. Provide CUDA source with one output pixel per thread and refinement tiles per block.

For selection, retain FP64-filtered projections and an FP32 copy. Compare the two backprojection precisions at each tile's corners, edge midpoints and center. Flag a tile when its largest sampled difference, multiplied by a fixed safety factor, exceeds the tolerance. Probe timings estimate the remaining selective and uniform costs. The selector receives no full FP64 reference image.

Evaluate widths 128, 256 and 512 with 360 views for the main timing study. Use five CPU repetitions and record actual thread counts. Shuffle uniform baselines and policy settings together on each test phantom. Test tolerances from 1e-7 to 1e-5, report numerical and reconstruction errors separately, and include a manufactured missed-error case. Finite sampling provides an empirical indicator, not a certified error bound.

## Expected results

FP32 should halve storage for the main numerical arrays, and independent pixel ownership should allow useful CPU parallelism. Selective precision may help when few tiles need FP64 and probing is cheap. Tight tolerances or widespread refinement may favor uniform FP64. The expected outputs are reproducible baselines, an executable tile policy, raw measurements and an explanation of where the method helps or fails. No fixed speedup or clinical benefit is assumed.

## Status at submission

CPU, MPI and the tile policy are implemented and evaluated. The supplied Colab Tesla T4 run compiled the CUDA kernels and passed both device tests; its complete suite reports 34 passed and one MPI test skipped. GPU FP32 takes 3.54 ms versus 23.08 ms for GPU FP64 at 512 x 512 and 360 views. The counterexample demonstrates the limit of sentinel sampling. See [RESULTS.md](RESULTS.md), [COLAB_GPU_RESULTS.md](COLAB_GPU_RESULTS.md) and the [initial proposal](archive/2026-11-18/RESEARCH_PROPOSAL.md) for evidence and context.

## Remaining work and schedule

GPU validation is complete for the recorded case. Allow one further working session to collect matched CPU timings in Colab, and one to analyze CPU/GPU ratios and update the comparison. These are effort estimates. More GPU sizes, phantoms and devices, or adaptation to another reconstruction operator, would require separate validation.
