import csv
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as transforms
from scipy.stats import kendalltau, spearmanr
from skimage.segmentation import slic
from sklearn.linear_model import Ridge

N_SUPERPIXELS = 64
N_LIME = 2048
KERNEL_WIDTH = 0.25
RIDGE_ALPHA = 1.0
N_SMOOTH = 64
NOISE_STD = 0.10
BATCH_SIZE = 32

MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)


def lime(model, img, seg, idx, rng):
    device = img.device
    n = int(seg.max()) + 1
    masks = rng.integers(0, 2, size=(N_LIME, n)).astype(bool)
    masks[0] = True

    seg_tensor = torch.as_tensor(seg, device=device)
    base = img.clone()
    for i in range(n):
        region = seg_tensor == i
        base[:, region] = img[:, region].mean(dim=1, keepdim=True)

    scores = []
    with torch.no_grad():
        for i in range(0, N_LIME, BATCH_SIZE):
            visible = torch.as_tensor(
                masks[i:i + BATCH_SIZE], device=device
            )[:, seg_tensor].unsqueeze(1)
            batch = torch.where(visible, img, base)
            scores.extend(model(normalize(batch))[:, idx].cpu().tolist())

    dist = 1 - np.sqrt(masks.mean(axis=1))
    weights = np.exp(-0.5 * (dist / KERNEL_WIDTH) ** 2)
    reg = Ridge(alpha=RIDGE_ALPHA)
    reg.fit(masks.astype(float), scores, sample_weight=weights)
    r2 = reg.score(masks.astype(float), scores, sample_weight=weights)
    return reg.coef_, r2


def gradient(model, imgs, idx):
    imgs = imgs.detach().requires_grad_(True)
    score = model(normalize(imgs))[:, idx].sum()
    return torch.autograd.grad(score, imgs)[0].detach()


def smoothgrad(model, img, idx, rng):
    total = torch.zeros_like(img)
    for i in range(0, N_SMOOTH, BATCH_SIZE):
        n = min(BATCH_SIZE, N_SMOOTH - i)
        noise = rng.normal(0, NOISE_STD, (n, *img.shape))
        noise = torch.as_tensor(noise, dtype=img.dtype, device=img.device)
        total += gradient(model, img.unsqueeze(0) + noise, idx).sum(dim=0)
    return (total / N_SMOOTH).norm(dim=0).cpu().numpy()


def plot_explanations(rgb, seg, coef, smooth, plain, path):
    n = 4 if plain is not None else 3
    fig, axes = plt.subplots(1, n, figsize=(n * 3.8, 3.4))

    axes[0].imshow(rgb)
    axes[0].set_title('Original')

    axes[1].imshow(rgb)
    limit = max(np.abs(coef).max(), 1e-12)
    axes[1].imshow(coef[seg], cmap='RdBu_r',
                   vmin=-limit, vmax=limit, alpha=0.65)
    axes[1].set_title('LIME (red = positive)')

    axes[2].imshow(rgb)
    axes[2].imshow(smooth, cmap='inferno', alpha=0.75)
    axes[2].set_title('SmoothGrad')

    if plain is not None:
        axes[3].imshow(rgb)
        axes[3].imshow(plain, cmap='inferno', alpha=0.75)
        axes[3].set_title('Plain gradient')

    for ax in axes:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def explain_image(model, input_tensor, predicted_idx, image_name, sample_index):
    os.makedirs('results', exist_ok=True)
    device = next(model.parameters()).device
    img = (input_tensor * STD + MEAN).clamp(0, 1).to(device)
    rgb = img.permute(1, 2, 0).cpu().numpy()

    seg = slic(rgb, n_segments=N_SUPERPIXELS,
               compactness=10, sigma=1, start_label=0,
               enforce_connectivity=True)
    _, inverse = np.unique(seg, return_inverse=True)
    seg = inverse.reshape(seg.shape)

    coef, r2 = lime(
        model, img, seg, predicted_idx,
        np.random.default_rng([521, sample_index, 0])
    )
    smooth = smoothgrad(
        model, img, predicted_idx,
        np.random.default_rng([521, sample_index, 1])
    )

    plain = None
    if sample_index == 0:
        plain = gradient(model, img.unsqueeze(0), predicted_idx)[0]
        plain = plain.norm(dim=0).cpu().numpy()

    lime_scores = np.abs(coef)
    smooth_scores = np.bincount(
        seg.ravel(), weights=smooth.ravel(), minlength=len(coef)
    )
    tau = kendalltau(lime_scores, smooth_scores).statistic
    rho = spearmanr(lime_scores, smooth_scores).statistic
    top5 = len(set(np.argsort(lime_scores)[-5:]) &
               set(np.argsort(smooth_scores)[-5:]))

    name = os.path.splitext(os.path.basename(image_name))[0]
    plot_explanations(rgb, seg, coef, smooth, plain,
                      os.path.join('results', f'{name}.png'))
    np.savez_compressed(
        os.path.join('results', f'{name}_scores.npz'),
        segments=seg,
        lime_coefficients=coef,
        smoothgrad=smooth,
        smoothgrad_sums=smooth_scores
    )
    print(f'  superpixels={len(coef)}, LIME R2={r2:.3f}, '
          f'Kendall tau={tau:.3f}, Spearman rho={rho:.3f}')
    return dict(
        image=name,
        superpixels=len(coef),
        lime_samples=N_LIME,
        kernel_width=KERNEL_WIDTH,
        ridge_alpha=RIDGE_ALPHA,
        lime_r2=r2,
        smoothgrad_samples=N_SMOOTH,
        noise_std=NOISE_STD,
        kendall_tau=tau,
        spearman_rho=rho,
        top5_overlap=top5
    )


def save_summary(rows):
    if rows:
        with open('results/rank_correlations.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
