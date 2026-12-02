# Project plan

Status update: the project is now following the research-proposal direction in
`RESEARCH_PROPOSAL.md`. This earlier plan and the original planning PDF are
retained as the CPU foundation milestone. The current precision prototype,
its limitations, and revised objectives are documented in `PRECISION_PILOT.md`.

Working title: Parallel 2D CT Reconstruction with OpenMP and CUDA

Course: CSCI596. Student: Aditya Subramanian. Planning date: November 18, 2026.

## Decision: pursue this project

The CPU version already reconstructs readable synthetic images and passes
physical and numerical checks. Its workload is large enough to measure on
ordinary CPUs, and independent output pixels provide a straightforward
parallel decomposition. This connects medical imaging with the course's
parallel computing and visualization themes.

The project is an implementation and performance study of an established
algorithm. GPU tomography is established prior work, including ASTRA and TIGRE
[2,3]. A defensible contribution is a small, understandable implementation and
a reproducible explanation of speed, accuracy, and overhead on available
hardware. There is no basis yet for claiming a new algorithm, a clinical
improvement, or a speed advantage over those toolboxes.

## Plain-language explanation

A CT projection gives the total attenuation measured along many X-ray paths
from one direction. A sinogram stores these measurements for several angles.
Filtered backprojection first filters each projection, then combines its
contribution at each image pixel to recover the image. Each pixel can be
calculated independently, which makes the backprojection suitable for
parallel execution. Kak and Slaney provide the underlying theory [1].

## Research question and expected story

How much can CPU threads and a GPU reduce reconstruction time while computing
the same 2D filtered-backprojection result, and where does overhead limit the
benefit?

1. Problem: backprojection requires work across pixels and angles.
2. Approach: keep geometry, data, interpolation, filter, and precision fixed
   while changing the execution backend.
3. Preliminary finding: four requested OpenMP threads give 2.17x backprojection
   speedup at 512 x 512 on the local shared host.
4. Implication to investigate: compare calculation speedup with complete
   in-memory reconstruction speedup, then measure GPU transfer overhead.

## Scope and current status

| Component | Status | Evidence or remaining work |
| --- | --- | --- |
| Custom ellipse phantom and analytical sinogram | Complete | Three serialized NPZ datasets, reopened and validated |
| NumPy reference | Complete | Independent interpolation implementation |
| Serial C++ and OpenMP | Complete | Same pixel arithmetic; tests and warm-up agreement checks |
| CPU feasibility benchmark | Complete | 84 measured runs, 7 repetitions per configuration |
| Sparse-view visualization | Complete | 30, 90, 180, and 360 evenly spaced views |
| Reserved-node CPU scaling | Pending | Repeat with allocation, affinity, actual team size, and uncertainty |
| CUDA | Pending | Implement, compile, test, and time on a GPU node |
| External dataset comparison | Optional | LoDoPaB requires its own geometry and scaling adapter |
| Final report, repository publication, and presentation | Pending | Use final measured results; no public repository has been created |

Minimum final scope: serial C++, OpenMP, a validated CUDA baseline when GPU
access is available, reproducible input generation, numerical agreement,
thread scaling, image-size scaling, and clear visualizations. If GPU access
cannot be obtained, complete the CPU study and clearly narrow the final title
and claims. Do not substitute an estimated GPU speedup.

## Preliminary abstract

CT reconstruction combines measurements from many angles, making
backprojection computationally expensive as image resolution increases. This
project studies parallel 2D filtered backprojection using a reproducible
synthetic dataset and matching serial C++ and OpenMP implementations. In a
shared-host CPU pilot, four requested OpenMP threads reduced 512 x 512
backprojection time from 510.12 ms to 234.85 ms, a 2.17x speedup, while the
serial implementation agreed with the NumPy reference to approximately
3.01e-14 maximum absolute difference. Complete in-memory reconstruction
improved by 2.14x. The next stage will evaluate reserved-node scaling and a
CUDA implementation, separating GPU calculation from data movement. The goal
is to explain when parallel execution reduces reconstruction time while
preserving the same numerical result.

## Ten planning questions

| Question | Answer |
| --- | --- |
| 1. Main goal? | Compare serial CPU, threaded CPU, and GPU execution of the same 2D reconstruction. |
| 2. Tangible benefit? | A reproducible benchmark and a clear account of when parallelism saves time. |
| 3. Technical difficulties? | Matching coordinates and intensity scaling; interpolation; numerical precision; fair timing; transfer costs. |
| 4. Approach? | Analytical ellipse projections, a shared ramp filter, independent pixel accumulators, then controlled backend comparisons. |
| 5. Why is it achievable? | The CPU reconstruction works, input files are readable, and correctness checks already pass. |
| 6. Critical technology or novelty? | The critical work is implementation and measurement. FBP and GPU tomography are established; no algorithmic novelty is claimed. |
| 7. Other uses? | A teaching example and a starting point for repeated reconstructions or iterative methods. |
| 8. Success measures? | Numerical agreement, RMSE/PSNR, repeated timings, speedup/efficiency, and a reproducible run. No speedup is guaranteed in advance. |
| 9. Completed so far? | Three datasets, serial/OpenMP code, eight passing tests, CPU timings, sparse-view images, and references. |
| 10. Remaining schedule? | Four stages below; the course due date has not been supplied. |

## Remaining schedule

These are effort estimates, not calendar deadlines.

| Stage | Work | Completion evidence | Estimated sessions |
| --- | --- | --- | ---: |
| 1 | Reserved-node CPU benchmark at 1/2/4/8 threads and 128/256/512/1024 sizes | Environment and allocation record, actual thread counts, raw CSV, spread/error bars | 1 |
| 2 | CUDA baseline with one thread per output pixel | Compilation log, GPU model, backend agreement, memory checks | 1-2 |
| 3 | Repeat CPU/GPU timing; compare kernel and complete reconstruction; add sparse-view timings | Raw repeated runs, fair baselines, precision notes, image/error figures | 1-2 |
| 4 | Final report, repository cleanup, presentation rehearsal | Report and slides with final figures, accurate status, reproducible instructions | 1-2 |

## Course deliverables

The supplied final-project slides require a written report/repository and a
presentation, permit programming or proposal projects, and emphasize a
problem/finding/implication narrative. For this programming project, the final
report should cover the algorithm, decomposition, validation, experiment
design, measured results, limitations, and individual contribution. The
current package is the planning and CPU feasibility milestone.

Reference numbers refer to `REFERENCES.md`.
