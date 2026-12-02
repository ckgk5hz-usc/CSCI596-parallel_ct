# Previous work and project contribution

Primary sources were checked during the project. The table identifies overlap; it is not an exhaustive novelty certification. No third-party reconstruction toolbox was used to produce the measured timing baselines.

| Work | Relevant established result | Relationship to this project |
| --- | --- | --- |
| Kak and Slaney, *Principles of Computerized Tomographic Imaging* (1988; SIAM 2001). [Author-hosted book](https://slaney.org/pct/pct-toc.html) | Theory of projections, Fourier reconstruction and FBP. | Foundation of the reconstruction algorithm. |
| van Aarle et al., *Fast and flexible X-ray tomography using the ASTRA toolbox*, Optics Express 24, 25129-25147 (2016). [DOI](https://doi.org/10.1364/OE.24.025129), [official FBP CUDA documentation](https://astra-toolbox.com/docs/algs/FBP_CUDA.html) | Established GPU projection and reconstruction primitives. | GPU FBP is established; this small implementation is not claimed to beat ASTRA. |
| Maass, Baer and Kachelriess, *CT image reconstruction with half precision floating-point values*, Medical Physics 38 Suppl. 1, S95 (2011). [DOI](https://doi.org/10.1118/1.3528218) | Lower-precision CT representations and accuracy effects. | Precision reduction alone is not a new research idea. The abstract was available; publisher full text was not accessible during the review. |
| Nourazar and Goossens, *Accelerating iterative CT reconstruction algorithms using Tensor Cores*, J. Real-Time Image Processing 18, 1979-1991 (2021). [Paper](https://link.springer.com/article/10.1007/s11554-020-01069-5) | Mixed-precision matrix operations and data organization for iterative CT. | Our direct pixel-driven FBP uses local precision decisions rather than a system-matrix Tensor Core approach. |
| Liu et al., *GPU-based Branchless Distance-Driven Projection and Backprojection*, IEEE TCI 3(4), 617-632 (2017). [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC5761753/), [DOI](https://doi.org/10.1109/TCI.2017.2675705) | GPU operator optimization and interpolation precision analysis. | Coordinate/interpolation error must be separated from summation error. |
| Nikitin, *TomocuPy: efficient GPU-based tomographic reconstruction with asynchronous data processing*, J. Synchrotron Radiation 30, 179-191 (2023). [Paper](https://journals.iucr.org/s/issues/2023/01/00/mo5264/index.html) | Low-precision tomography and overlapped full-pipeline processing. | Motivates honest measurement of data movement and complete execution costs. |
| Higham, *The Accuracy of Floating Point Summation*, SIAM J. Scientific Computing 14, 783-799 (1993). [Author paper](https://nhigham.com/wp-content/uploads/2023/10/high93s.pdf), [DOI](https://doi.org/10.1137/0914050) | Analysis of summation error and alternative summation methods. | Basis for compensated/mixed accumulation comparisons; it does not supply a bound on every CT interpolation stage. |
| NVIDIA, [Floating Point and IEEE 754](https://docs.nvidia.com/cuda/floating-point/index.html) | Effects of arithmetic ordering, precision and fused operations. | CPU/GPU comparisons require stated compiler and precision settings. |
| SciPy, [FFT documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.fft.html) | FFTs in single and double precision. | The full FP32 filter uses a precision-preserving FFT API. |

## What this project adds

The repository implements matched precision paths and parallel decompositions, preserves the raw observations, and adds an executable sampled tile-selection policy with a runtime gate. It evaluates that policy on development/test phantoms and records a manufactured input that exposes its lack of a general error guarantee.

The extension is a course-project contribution. FBP, GPU tomography, lower precision, compensated summation and selective numerical work all have substantial prior art. A literature-wide claim that this particular combination is the first has not been established. Comparisons against full toolboxes would require matching their geometry, filter, normalization, precision and timing scope; their published speedups are not direct baselines here.
