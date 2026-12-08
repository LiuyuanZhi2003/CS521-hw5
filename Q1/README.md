# CS521 HW5 Problem 1 — starter-based implementation

This version keeps the original ResNet-18 inference script essentially intact and adds two original explanation methods in `explanation_methods.py`.

## Install dependencies

```bash
pip install torch torchvision numpy pillow scikit-image scikit-learn scipy matplotlib
```

## Files

Put the original 5 assigned images into `imagenet_samples/` next to the two scripts. Both formats work:

- **Five individual files:** `imagenet_samples/mountain_bike.jpeg`, etc.
- **One folder per class:** `imagenet_samples/mountain_bike/...`. The sorted third image in each folder is chosen, matching the starter's intention to use image index `[2]`. If fewer than 3 images exist, the first is used.

## Run

```bash
python imagenet_resnet_infer.py
```

Outputs in `results/`:
- `*.png`: input, signed LIME explanation, SmoothGrad explanation; the first image also shows plain gradient
- `*_scores.npz`: region labels, LIME coefficients, SmoothGrad heatmap, and per-region SmoothGrad scores
- `rank_correlations.csv`: superpixel counts, method settings, Kendall tau-b, Spearman rho, top-five overlap

**LIME:** SLIC target 64 (actual count may differ); 2048 perturbed masks; cosine distance to all-visible mask; kernel `exp(-0.5 * (distance/0.25)**2)`; Ridge regression with alpha 1.0. Hidden superpixels are replaced with their own RGB mean. The response is the ResNet-18 predicted-class **logit**.

**SmoothGrad:** 64 Gaussian-noisy copies with sigma 0.10 measured in 0-to-1 RGB coordinates before normalization. Average the signed predicted-class logit gradients, then take their RGB L2 magnitude.

**Comparison:** rank superpixels by absolute LIME coefficient and sum of SmoothGrad magnitude within that superpixel. The LIME plot retains coefficient signs (red increases / blue decreases the class score). Report these definitions alongside rank correlations.

Do not mix correlations from different image files, different sampling seeds, or different mask/noise definitions. The existing prior report's numerical values only apply to its exact five image inputs and settings; rerun this script on the final assigned images before submitting figures and numerical values.
