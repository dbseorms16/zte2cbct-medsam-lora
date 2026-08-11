"""Training objective.

`loss_triplet` is the loss used for every reported configuration (baseline,
LoRA (10, 11), LoRA (8-11)). It is byte-identical in the two original training
scripts and was factored out here without any change in behaviour.

Original source: `train_0918.py` / `train_0918_lora_3ch.py`.

L_total = w_rec * L1 + w_ssim * (1 - SSIM_ROI) + w_grad * L_sobel + w_tvz * TV_z

with the center slice weighted twice as heavily as its two neighbours.
"""

import torch
import torch.nn.functional as F
from pytorch_msssim import ssim as ssim_torch


def _gaussian_kernel2d(ks=11, sigma=1.5, channels=1, device='cpu', dtype=torch.float32):
    ax = torch.arange(ks, device=device, dtype=dtype) - (ks - 1) / 2
    g1 = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g1 = g1 / g1.sum()
    g2 = (g1[:, None] * g1[None, :])
    g2 = g2 / g2.sum()
    return g2.expand(channels, 1, ks, ks).contiguous()


def _circular_mask(h, w, radius=None, center=None, device='cpu', dtype=torch.float32):
    if center is None:
        cy, cx = h // 2, w // 2
    else:
        cy, cx = center
    if radius is None:
        radius = min(h, w) // 2
    yy = torch.arange(h, device=device).view(-1, 1)
    xx = torch.arange(w, device=device).view(1, -1)
    m = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (radius ** 2)
    return m.to(dtype)


def masked_ssim01(a01, b01, mask01, ks=11, sigma=1.5, K1=0.01, K2=0.03, eps=1e-8):
    """Per-image SSIM restricted to a mask.

    a01, b01: (N, 1, H, W) in [0, 1];  mask01: (N, 1, H, W) in [0, 1]
    returns:  (N,)
    """
    assert a01.shape == b01.shape and a01.dim() == 4 and a01.size(1) == 1
    N, C, H, W = a01.shape
    a = a01.clamp(0, 1).contiguous().float()
    b = b01.clamp(0, 1).contiguous().float()
    m = mask01.clamp(0, 1).contiguous().float().expand_as(a)

    pad = ks // 2
    w = _gaussian_kernel2d(ks, sigma, channels=C, device=a.device, dtype=a.dtype)

    mw = F.conv2d(m, w, padding=pad, groups=C).clamp_min(eps)
    mean_a = F.conv2d(a * m, w, padding=pad, groups=C) / mw
    mean_b = F.conv2d(b * m, w, padding=pad, groups=C) / mw

    Ex2 = F.conv2d((a * a) * m, w, padding=pad, groups=C) / mw
    Ey2 = F.conv2d((b * b) * m, w, padding=pad, groups=C) / mw
    Exy = F.conv2d((a * b) * m, w, padding=pad, groups=C) / mw

    var_a = (Ex2 - mean_a * mean_a).clamp_min(0.0)
    var_b = (Ey2 - mean_b * mean_b).clamp_min(0.0)
    cov_ab = Exy - mean_a * mean_b

    L = 1.0
    C1 = (K1 * L) ** 2
    C2 = (K2 * L) ** 2

    ssim_map = ((2 * mean_a * mean_b + C1) * (2 * cov_ab + C2)) / \
               ((mean_a * mean_a + mean_b * mean_b + C1) * (var_a + var_b + C2) + eps)
    num = (ssim_map * mw).view(N, -1).sum(dim=1)
    den = mw.view(N, -1).sum(dim=1).clamp_min(eps)
    return (num / den)


def to01_from_scale(x, label_scale, hu_min=-1000., hu_max=2000.):
    if label_scale == 'sigmoid':
        return x.clamp(0, 1)
    if label_scale == 'tanh':
        return ((x + 1.0) * 0.5).clamp(0, 1)
    return ((x - hu_min) / (hu_max - hu_min)).clamp(0, 1)


def sobel_grad(x):
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    return gx, gy


def loss_triplet(
    pred3, y3,               # [B, 3, H, W], channel order: (z-1, z, z+1)
    itr=None,
    label_scale='tanh',
    hu_min=-1000.0, hu_max=2000.0,
    w_rec=1.0, w_ssim=0.2, w_grad=0.1,
    w_tvz=0.02,                     # mild smoothing along z
    center_weight=(1.0, 2.0, 1.0),  # center slice weighted higher
    use_circular_mask_for_ssim=True
):
    # --- match scales ---
    if label_scale == 'tanh':
        pred_scale = pred3.tanh()
        y_scale = y3.clamp(-1, 1)
    elif label_scale == 'sigmoid':
        pred_scale = pred3.sigmoid()
        y_scale = y3.clamp(0, 1)
    else:
        pred_scale = pred3
        y_scale = y3

    pred01 = to01_from_scale(pred_scale, label_scale, hu_min, hu_max)
    y01 = to01_from_scale(y_scale, label_scale, hu_min, hu_max)

    # --- per-channel L1 / gradient / SSIM ---
    B, C, H, W = pred3.shape
    assert C == 3, "loss_triplet expects [B, 3, H, W]."

    cw = torch.tensor(center_weight, device=pred3.device, dtype=pred3.dtype).view(1, 3, 1, 1)

    # L1
    L1_map = (pred3 - y3).abs()
    L_rec = (L1_map * cw).mean()

    # Sobel gradient L1, computed per channel then weighted
    def grad_loss(a, b):
        gx_a, gy_a = sobel_grad(a)
        gx_b, gy_b = sobel_grad(b)
        return (gx_a - gx_b).abs().mean() + (gy_a - gy_b).abs().mean()

    L_grad = 0.0
    for k in range(3):
        L_grad += cw[:, k].mean() * grad_loss(pred3[:, k:k + 1], y3[:, k:k + 1])
    L_grad = L_grad / cw.sum()

    # SSIM, optionally restricted to a circular field-of-view ROI
    if use_circular_mask_for_ssim:
        circ = _circular_mask(H, W, radius=min(H, W) // 2, device=pred01.device, dtype=pred01.dtype)
        circ = circ.unsqueeze(0).unsqueeze(0).expand(B, 1, H, W)
        L_ssim = 0.0
        for k in range(3):
            sim_k = masked_ssim01(pred01[:, k:k + 1], y01[:, k:k + 1], circ, ks=11, sigma=1.5)  # (B,)
            L_ssim += cw[:, k].mean() * (1.0 - sim_k.mean())
        L_ssim = L_ssim / cw.sum()
    else:
        L_ssim = 0.0
        for k in range(3):
            sim_k = ssim_torch(pred01[:, k:k + 1], y01[:, k:k + 1], data_range=1.0,
                               size_average=True, nonnegative_ssim=True)
            L_ssim += cw[:, k].mean() * (1.0 - sim_k)
        L_ssim = L_ssim / cw.sum()

    # TV along z: discourage abrupt changes inside the 3-slice window
    L_tvz = (pred3[:, 1] - pred3[:, 0]).abs().mean() + (pred3[:, 2] - pred3[:, 1]).abs().mean()

    total = w_rec * L_rec + w_ssim * L_ssim + w_grad * L_grad + w_tvz * L_tvz
    logs = {
        'L_rec': float(L_rec), 'L_ssim': float(L_ssim),
        'L_grad': float(L_grad), 'L_tvz': float(L_tvz)
    }
    return total, logs
