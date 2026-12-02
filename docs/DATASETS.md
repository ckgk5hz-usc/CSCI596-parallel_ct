# Datasets

The repository uses custom analytical ellipse phantoms, with arbitrary coordinate and attenuation units. They are synthetic objects rather than patient scans or the standard Shepp-Logan phantom. `data/config/ellipse_head.json` records the eight additive ellipses.

## Packaged inputs

| Image | Views | Sinogram shape | Files |
| --- | --- | --- | --- |
| 128 x 128 | 360 | 360 x 183 | `ellipse_head_128_360.npz`, `ellipse_head_128_360_fp32.npz` |
| 256 x 256 | 360 | 360 x 365 | `ellipse_head_256_360.npz`, `ellipse_head_256_360_fp32.npz` |
| 512 x 512 | 360 | 360 x 727 | `ellipse_head_512_360.npz`, `ellipse_head_512_360_fp32.npz` |

The original files use FP64. The matching FP32 files quantize floating-point arrays without intensity rescaling. `manifest.json` and `precision_manifest.json` record full byte hashes, dimensions and dtypes. The precision manifest also records maximum sinogram quantization error. Every file was reopened using `allow_pickle=False` and verified.

## NPZ schema

| Key | Meaning |
| --- | --- |
| `image` | Sampled ground-truth image, rows downward |
| `sinogram` | Continuous-ellipse line integrals in `[angle, detector]` order |
| `angles` | Uniform angles in radians over `[0, pi)` |
| `detectors` | Centered detector coordinates |
| `pixel_spacing`, `detector_spacing` | Positive scalar spacings |
| `ellipses` | Amplitude, semiaxes, center coordinates, rotation in degrees |
| `geometry` | String `2d_parallel_beam` |
| `data_kind` | String `synthetic_analytic_line_integrals` |

Geometry validation accounts for the rounding of FP32 coordinates while checking full angular coverage, array dimensions, centering and spacing. The field of view remains `[-1,1]` in each image direction. A generic reconstructed DICOM image is not a substitute for a projection sinogram.

## Experiment phantoms

The final head phantom is normalized to a unit sampled range. The policy experiment also uses fixed random ellipse phantoms with seeds 17, 29 and 41. Their complete parameters are stored in `results/final/environment.json`. The fixed policy safety factor was not tuned on those test phantoms. Sparse-view experiments select evenly spaced rows from the same 360-view sinogram.

The forward model has no detector blur, scatter, noise or scanner-motion effects. Its purpose is reproducible numerical and performance evaluation. No patient images are included. The manufactured policy counterexample is a separate filtered-projection operator input and is labeled accordingly.

## Commands

```bash
python3 scripts/validate_inputs.py
python3 scripts/convert_precision.py --bundled
python3 scripts/convert_precision.py --input data/generated/ellipse_head_256_360.npz --output output/input_fp32.npz --precision fp32
```

The converter reports the error caused by narrowing the stored data. It cannot restore discarded FP64 bits when converting an FP32 file back to FP64.
