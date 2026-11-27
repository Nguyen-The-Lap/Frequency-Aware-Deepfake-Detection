# Frequency threshold analysis

The prior values `low=0.12` and `high=0.35` are undocumented initial hyperparameters. There is no reference or derivation in this repository establishing them as optimal or generally validated.

## Current mathematical convention

For the 2-D orthonormal DCT-II, coefficient `(u,v)` is formed using the cosine basis with DC scale `sqrt(1/N)` and other scales `sqrt(2/N)`. Each DCT bin coordinate is `u/(N-1)` and `v/(N-1)`, so the axes range from zero (DC) to one (highest DCT bin, conventionally Nyquist). Radial coordinate is `r=sqrt(x²+y²)/sqrt(2)`. The three hard masks are `r < low`, `low <= r < high`, and `r >= high`; hence thresholds refer to the fraction of the Nyquist-corner radius, not cycles per pixel and not an image-resolution-specific pixel radius.

For FFT, the shifted signed bins are scaled to approximately `[-1,1)` per axis, then use the same corner normalization. The FFT spectrum is inverse transformed per mask to real spatial components. DCT components currently remain coefficient-domain tensors. Thus the model input semantics differ between DCT and FFT and cross-method comparisons are not perfectly matched representations.

Masks are hard, non-learnable, mutually exclusive and exhaustive (every coefficient belongs to one band). Summing masked DCT coefficients reconstructs the full coefficient tensor exactly; an inverse DCT would reconstruct the input. The current CNN consumes the three masked coefficient tensors concatenated by channel. It does not inverse-transform the DCT components.

Threshold values are nominally resolution independent under this normalization. Their discrete mask occupancy changes with resolution, and the `N=1` coordinate is defined as zero. A future study should report actual coefficient counts/energy per band for the chosen resolution. The corrected coordinate convention changes behavior compared with earlier checkpoints; retrain checkpoints for this code.

## Validation plan

Use identical source-group splits and seeds to compare candidate pairs `0.08/0.25`, `0.10/0.30`, `0.12/0.35`, `0.15/0.40`, `0.20/0.50`. Choose from validation metrics and stability only. Do not inspect test outcomes during selection. Report per-band energy as well as video-level classification metrics. No threshold experiment has been run and no candidate is claimed superior.
