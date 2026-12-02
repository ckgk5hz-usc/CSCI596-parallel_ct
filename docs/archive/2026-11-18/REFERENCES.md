# References and prior work

For the current selective-precision proposal, see the additional primary-source
comparison and novelty boundaries in `RELATED_WORK.md`.

Primary sources checked on November 18, 2026. The implementations in this
package were written for this project; ASTRA and TIGRE were reviewed as related
work, not installed or used as measured baselines. No source excerpts, figures,
or third-party reconstruction code are redistributed here.

| ID | Source | Why it matters |
| --- | --- | --- |
| 1 | A. C. Kak and Malcolm Slaney, *Principles of Computerized Tomographic Imaging*, IEEE Press, 1988; SIAM edition, 2001. [Author-hosted contents](https://slaney.org/pct/pct-toc.html) | Chapter 3 covers line integrals, the Fourier slice theorem, and reconstruction from parallel projections. |
| 2 | W. van Aarle et al., "Fast and flexible X-ray tomography using the ASTRA toolbox," *Optics Express* 24(22), 25129-25147, 2016. DOI: [10.1364/OE.24.025129](https://doi.org/10.1364/OE.24.025129). [Official toolbox](https://astra-toolbox.com/) | Established GPU tomography and flexible projection/reconstruction primitives; prevents an unsupported novelty claim. |
| 3 | A. Biguri, M. Dosanjh, S. Hancock, and M. Soleimani, "TIGRE: a MATLAB-GPU toolbox for CBCT image reconstruction," *Biomedical Physics & Engineering Express* 2(5), 2016. [Authors' CERN repository](https://github.com/CERN/TIGRE) | Existing GPU reconstruction software using CUDA with Python/MATLAB interfaces. |
| 4 | J. Leuschner, M. Schmidt, D. O. Baguer, and P. Maass, "LoDoPaB-CT, a benchmark dataset for low-dose computed tomography reconstruction," *Scientific Data* 8, 109, 2021. DOI: [10.1038/s41597-021-00893-z](https://doi.org/10.1038/s41597-021-00893-z) | CT-derived images with simulated low-dose parallel-beam measurements; explains the distinction from measured raw scanner projections. |
| 5 | J. Leuschner, M. Schmidt, and D. Otero Baguer, *LoDoPaB-CT Dataset*, version 1.0.0. [Zenodo record](https://zenodo.org/records/3384092), DOI: [10.5281/zenodo.3384092](https://doi.org/10.5281/zenodo.3384092) | File listing, archive sizes, HDF5 layout, and access metadata. Metadata checked; sample pixels not validated here. |
| 6 | NVIDIA, *CUDA Programming Guide*, section 2.5, Asynchronous Execution. [Official documentation](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html) | CUDA events and synchronization for meaningful kernel timing. |
| 7 | USC Center for Advanced Research Computing, [Running Jobs](https://www.carc.usc.edu/user-guides/hpc-systems/using-our-hpc-systems/running-jobs) and [GPU Programming](https://www.carc.usc.edu/user-guides/advanced-hpc-programming/gpu-programming) | Slurm allocation and GPU requests for the next measurement stage. |

## How to position the project

FBP is the established method [1]. ASTRA and TIGRE already provide powerful GPU
implementations [2,3]. The course contribution is a transparent implementation,
controlled parallel decomposition, reproducible tests, and an honest performance
analysis. A comparison against a toolbox is an optional extension and requires
matched geometry, normalization, precision, and timing scope.

## Course source

The user-supplied `FinalNote.pdf` was read for the course's written
report/repository, presentation, narrative, and project-planning requirements.
It is not copied into the code archive.
