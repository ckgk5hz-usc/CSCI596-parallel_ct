# Parallel CT Reconstruction

Aditya Subramanian, CSCI596, November 2026

## 1. Parallel CT Reconstruction

Speaker notes: CT reconstruction combines measurements taken from many angles. Repeating the calculation for every pixel makes it a useful parallel-computing problem. This project asks how much work can be saved with 32-bit numbers and several CPU cores, and whether selective 64-bit recomputation is worthwhile. The headline combines precision reduction and threading; it is not the effect of precision alone.

## 2. Question and scope

Speaker notes: A phantom is an artificial object whose correct image is known. The input is a table of simulated X-ray line integrals, called a sinogram. It is generated directly from ellipses rather than from an already reconstructed DICOM image. The same data and geometry are used for every execution path so that numerical and timing differences have a clear comparison.

## 3. Previous work

Speaker notes: FBP, GPU tomography and lower-precision reconstruction already have substantial prior work. The course extension here is a local tile-selection rule combined with parallel refinement and a timing-based fallback. The project evaluates that rule and its limits; it does not establish a literature-wide first. Primary sources: https://slaney.org/pct/pct-toc.html ; https://doi.org/10.1364/OE.24.025129 ; https://doi.org/10.1118/1.3528218 ; https://doi.org/10.1007/s11554-020-01069-5 ; https://doi.org/10.1109/TCI.2017.2675705 ; https://doi.org/10.1107/S1600577522010311 . Published toolbox speedups are not matched baselines here.

## 4. Reconstruction method

![Reconstruction method](../docs/figures/methodology.svg)

Speaker notes: Filtered backprojection has two main steps. First, a ramp filter adjusts each projection in the frequency domain. Second, each output pixel gathers an interpolated contribution from every angle. The contributions are summed and scaled by pi divided by the number of views. The known phantom provides a separate image-quality reference, while the serial FP64 calculation provides the numerical reference.

## 5. Parallel decomposition

![Parallel decomposition](../docs/figures/parallel_mapping.svg)

Speaker notes: Each pixel owns its angle sum, so different workers can reconstruct different pixels without updating a shared accumulator. OpenMP assigns rows to threads in one process. MPI assigns row slabs to separate processes and gathers the finished rows. Both preserve the angle order within a pixel and match serial values within each precision mode. CUDA uses the shared pixel expression and was compiled and validated on the separately recorded Tesla T4 session.

## 6. FP64 to FP32 reduction

Speaker notes: FP64 stores a number in eight bytes; FP32 uses four. The full FP32 path keeps filtering, interpolation, accumulation and saved output in single precision. Kahan accumulation compensates for some summation error; the mixed mode accumulates in FP64. Neither can undo earlier coordinate rounding. The reported memory reduction covers three main arrays, not the complete Python process, and the selective paths retain both precisions.

## 7. CPU precision and thread results

![CPU precision and thread results](../docs/figures/scaling.png)

Speaker notes: At 512 pixels per dimension, serial FP64 is 464.54 ms and serial FP32 is 420.68 ms. The fastest measured FP32 configuration is 104.25 ms with 8 actual OpenMP threads. Timings include in-memory filtering and wrapper work. This is a shared host.

## 8. GPU precision results

![GPU precision results](../docs/figures/cuda.png)

Speaker notes: On Tesla T4, 512 x 512 and 360 views, warm FP64 takes 23.08 ms and FP32 takes 3.54 ms. This is 6.51x for precision reduction on the same GPU, including transfers, not a CPU/GPU speedup. Maximum FP32 error versus the same-session CPU FP64 reference is 2.176e-05. All 30 measured calls are preserved. The recorded source hashes match this repository.

## 9. Numerical error and image quality

![Numerical error and image quality](../docs/figures/precision.png)

Speaker notes: Maximum full-FP32 numerical error at 512 x 512 is 1.644e-05 versus serial FP64. Error against the phantom is larger because the reconstruction is discretized. Those metrics answer different questions.

## 10. MPI communication and startup

![MPI communication and startup](../docs/figures/mpi.png)

Speaker notes: The left panel includes broadcast, local computation and gathering. The right panel adds filtering, temporary files and process startup. Same-precision MPI outputs match serial exactly in the recorded experiments.

## 11. Sampled precision and runtime fallback

![Sampled precision and runtime fallback](../docs/figures/precision_policy.svg)

Speaker notes: A tile is a small rectangular patch of the image. Nine sentinel positions, at its corners, edge midpoints and center, are calculated in both precisions. Large sampled differences flag the tile for FP64 recomputation. Before the full FP32 pass, a timing estimate can choose uniform FP64 instead. Probing and decision costs remain in total runtime. This is a heuristic decision, not an error certificate.

## 12. Policy results and a counterexample

Speaker notes: Uniform FP64 and FP32 baselines were interleaved with policy settings in shuffled order on each phantom. Speedup below one means slower. Probe overhead and widespread refinement limit gains; a small apparent win on this shared host is not a general performance guarantee. The counterexample is an operator input designed to expose sparse sampling, not a patient scan or a claim about clinical error frequency.

## 13. Findings and next comparison

Speaker notes: GPU kernels now compile and both reported CUDA hardware tests pass. CPU/MPI validation and GPU validation were executed on separate hosts; their test counts are not one combined suite run. The GPU precision comparison is valid because FP64 and FP32 were measured on the same T4. A CPU/GPU acceleration ratio still needs same-session CPU timings. The complete console capture, source hashes, raw calls and independent summaries are included in the repository.
