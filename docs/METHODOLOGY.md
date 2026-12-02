# Methodology

## Geometry and forward data

The image has `N x N` pixel centers in the square `[-1,1] x [-1,1]`. Array rows increase downward. Coordinates are

$$x_j=(j-(N-1)/2)\Delta x,\qquad y_i=((N-1)/2-i)\Delta x,\qquad\Delta x=2/N.$$

Angles are `theta_k = k pi/M`, with no duplicated endpoint. The centered detector spacing is `Delta s = Delta x`. The detector count `D = 2 ceil(sqrt(2)/Delta x)+1` covers the square's projected extent.

For an ellipse of amplitude `A`, semiaxes `a,b`, center `(x0,y0)` and rotation `phi`, define

$$r_\theta^2=a^2\cos^2(\theta-\phi)+b^2\sin^2(\theta-\phi),\qquad s_0=x_0\cos\theta+y_0\sin\theta.$$

Its exact continuous line integral is

$$p_\theta(s)=\frac{2Aab}{r_\theta}\sqrt{\max(1-((s-s_0)/r_\theta)^2,0)}.$$

The simulator sums ellipse contributions. It samples the image independently at pixel centers, so forward data are not generated using the reconstruction interpolation kernel.

## Ramp filter and inverse calculation

Each projection is zero-padded to the next power of two at least `2D`. With spatial frequency measured in cycles per coordinate unit,

$$q_\theta=\mathcal F^{-1}\{|f|\mathcal F[p_\theta]\}.$$

The implementation keeps the original detector interval after inversion. Linear interpolation of `q` is evaluated at

$$u_{ijk}=\frac{x_j\cos\theta_k+y_i\sin\theta_k}{\Delta s}+\frac{D-1}{2}.$$

Outside the detector interval the contribution is zero. The reconstructed image is

$$\hat I_{ij}=\frac{\pi}{M}\sum_{k=0}^{M-1}\operatorname{lerp}(q_k,u_{ijk}).$$

Uniform-disk amplitude and chord-length tests verify the normalization, rather than fitting an output scale. The method assumes uniform full 180-degree parallel-beam coverage. Fan-beam, cone-beam and helical data need different geometry and weighting.

## Precision paths

The full FP32 path converts projection data before filtering. `scipy.fft` retains complex64/float32 FFT arrays. The ramp, inverse FFT, trigonometric coefficients, coordinates, interpolation, accumulation and final image are FP32. The FP64 path performs the corresponding numerical stages in FP64.

`kahan32` adds compensated accumulation. `mixed` stores/filter/interpolates in FP32 but accumulates into FP64. These variants isolate accumulation from errors introduced earlier in the pipeline. Mixed precision is not automatically more accurate at every pixel because coordinate and interpolation errors remain.

The selective paths share an FP64 filter, retain an FP32 projection copy, and return an FP64 container containing a mixture of retained FP32 values and FP64 recomputations. Their storage requirements differ from the uniform paths.

## Parallel work

OpenMP uses static row scheduling for complete images and a dynamic compact tile queue for refinement. A pixel's angle sum is local and has the same ordering as serial code. MPI replicates projections, distributes disjoint row ranges, and uses Gatherv to assemble results. CUDA uniform kernels map flattened pixel indices to threads; selected refinement tiles map to blocks. The shared header holds the pixel arithmetic.

## Sampled selection and runtime gate

For every tile, compare FP32 and FP64 evaluations at its corners, edge midpoints and center. Mark the whole tile if `max_sample_error * safety > tolerance`. The default safety factor is 8; it is a fixed heuristic, not a confidence level. No full FP64 reference image is computed by the selector.

Let `f` be the flagged pixel fraction. Extrapolate complete FP32/FP64 compute costs from the timed probes. The approximate remaining selective cost is `T32 + f*T64`. The auto route chooses uniform FP64 if this is at least `0.95*T64`, or if tolerance is zero. Probe and decision costs are already incurred and remain in the measured total; they are not removed from results. The gate runs before the full FP32 image pass.

The CUDA implementation compacts selected IDs on the device. The CPU implementation uses a NumPy ID array and dynamic OpenMP scheduling. The gate is a timing heuristic, and shared-host timer noise can change its choice between repetitions.

## Why this is not an error bound

Finite sentinel samples cannot rule out a larger error between sampled locations. A manufactured filtered-projection operator input gives zero sampled difference but a maximum full-image difference of 2.491e-06, including 35 pixels above `1e-6`. The exact input and measured result are in `results/final/policy_counterexample.json` and `scripts/verify_policy_limit.py`. This is an operator-level stress case, not a physical scan.

The benchmark phantoms provide empirical accuracy observations. A certified method would need bounds covering all interpolation cells and floating-point stages, or full verification that changes the cost. This implementation makes neither guarantee.

## Metrics and timing

Numerical error uses the serial FP64 result as a discrete reference: maximum absolute difference, RMSE and relative L2 error. Phantom quality uses the sampled analytical image, with PSNR data range `max(truth)-min(truth)`. These metrics answer different questions.

CPU total time includes input checks, conversion, filtering, output allocation, backprojection and policy work. Library loading, data generation, I/O and plotting are excluded. FFT workers are held at one; the explicit OpenMP team controls backprojection parallelism.

MPI native time includes distribution, computation and gathering. Its helper time additionally includes filtering, process startup and temporary files. CUDA event times cover GPU operations; transfer-inclusive host wall time includes filtering, allocation, launches, synchronization and downloads after context/JIT warm-up. Execution status and available measurements are reported in [RESULTS.md](RESULTS.md).
