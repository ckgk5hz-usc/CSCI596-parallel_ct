# Related work for the selective-precision proposal

Search and primary-source checks: November 18, 2026. This is a focused comparison,
not an exhaustive novelty certification. Search strings included computed
tomography with mixed/adaptive precision, backprojection with numerical error
estimation or selective precision, and tiled mixed-precision CT.

| ID | Prior work | Established contribution relevant here | Relation to this proposal |
| --- | --- | --- | --- |
| R1 | C. Maass, M. Baer, and M. Kachelriess, "CT image reconstruction with half precision floating-point values," *Medical Physics* 38 Suppl. 1, S95, 2011. [DOI](https://doi.org/10.1118/1.3528218); [PubMed abstract](https://pubmed.ncbi.nlm.nih.gov/21978122/) | Studies lower-precision CT data representation and its accuracy effects. | Reduced precision in CT is already established. The abstract was checked; the full publisher text was not accessible. |
| R2 | M. Nourazar and B. Goossens, "Accelerating iterative CT reconstruction algorithms using Tensor Cores," *Journal of Real-Time Image Processing* 18, 1979-1991, 2021. [Paper](https://link.springer.com/article/10.1007/s11554-020-01069-5) | Mixed-precision matrix operations, data organization, and geometry symmetry for iterative CT. | GPU mixed precision is established. Our proposed direct pixel-driven FBP study focuses on choosing and scheduling tiles for recomputation. |
| R3 | R. Liu, L. Fu, B. De Man, and H. Yu, "GPU-based Branchless Distance-Driven Projection and Backprojection," *IEEE Transactions on Computational Imaging* 3(4), 617-632, 2017. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC5761753/); [DOI](https://doi.org/10.1109/TCI.2017.2675705) | Parallel branchless operators and analysis of interpolation precision loss. | Interpolation accuracy and its interaction with GPU performance must be included in our indicator and baselines. |
| R4 | V. Nikitin, "TomocuPy - efficient GPU-based tomographic reconstruction with asynchronous data processing," *Journal of Synchrotron Radiation* 30, 179-191, 2023. [Paper](https://journals.iucr.org/s/issues/2023/01/00/mo5264/index.html); [DOI](https://doi.org/10.1107/S1600577522010311) | Low-precision reconstruction with overlapped transfers, computation, and I/O. | Pipeline acceleration is established; report all costs needed to evaluate our selective policy. |
| R5 | N. J. Higham, "The Accuracy of Floating Point Summation," *SIAM Journal on Scientific Computing* 14(4), 783-799, 1993. [Author-hosted paper](https://nhigham.com/wp-content/uploads/2023/10/high93s.pdf); [DOI](https://doi.org/10.1137/0914050) | Analysis and comparison of summation error and alternative summation methods. | Supports studying accumulation error; a summation estimate alone does not cover coordinate and interpolation error. |

## Proposed extension and novelty boundary

The proposed course extension combines a detector-slope and accumulation-error
indicator, a tile-level precision decision, and a runtime-aware choice between
selective and uniform FP64 backprojection. Its research question is whether
that decision can be cheap and discriminating enough to improve total runtime
at a specified numerical tolerance. The indicator and decision policy must be
specified, evaluated, and compared with simpler alternatives.

These sources establish substantial overlap in the underlying ingredients.
They do not by themselves establish that the exact proposed policy is new.
Describe it as a proposed extension, without a "first" or literature-wide
novelty claim. Continue citation tracing for spatially adaptive numerical
precision and selective recomputation before asserting broader originality.

The current CPU indicator uses a local detector-slope window, an uncalibrated
constant of 12 in its coordinate-error term, and a standard-shaped accumulation
term. It is a heuristic prototype, not a newly proved error bound. No novelty
claim should be made for that formula on the basis of the pilot.
