"""Shared training/evaluation helpers: DDP utilities, the metric pass, slice
visualisation, and the polynomial LR schedule.

Original source: `train_0918.py` / `train_0918_lora_3ch.py`. The metric code is
identical in both scripts and is reproduced unchanged. One documented
difference: the LoRA script wrote channel 0 of the prediction to the preview
BMPs while the baseline script wrote channel 1; both computed every metric on
channel 1 (the center slice). The release uses channel 1 everywhere. This only
affects the preview images, never a reported number.
"""

import os

import numpy as np
import torch
import torch.distributed as dist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

from losses import _circular_mask


# ------------------------- DDP utils -------------------------
def is_dist_avail_and_initialized():
    return dist.is_available() and dist.is_initialized()


def is_main_process():
    return (not is_dist_avail_and_initialized()) or dist.get_rank() == 0


def setup_ddp():
    if not is_dist_avail_and_initialized():
        dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])  # set by torchrun
    torch.cuda.set_device(local_rank)
    return local_rank


def unwrap_ddp(m):
    return m.module if hasattr(m, "module") else m


# ------------------------- misc -------------------------
def mae_cal(img1, img2):
    return np.mean(np.abs(img1.astype(np.float64) - img2.astype(np.float64)))


def _to_np(img: torch.Tensor):
    img = img.detach().float().cpu()
    if img.dim() == 3:
        if img.size(0) == 1:
            img = img[0]              # (H, W)
        else:
            img = img.permute(1, 2, 0)  # (H, W, C)
    return img.numpy()


def poly_schedule(optimizer, epoch, max_epochs, init_lr, power=0.9):
    lr_now = round(init_lr * pow(1 - (epoch / max_epochs), power), 8)
    for pg in optimizer.param_groups:
        base = pg.get('base_lr', pg['lr'])
        scale = lr_now / init_lr if init_lr > 0 else 1.0
        pg['lr'] = round(base * scale, 8)
    return lr_now


def get_n_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if is_main_process():
        print(f"Model parameters: {total:,} (trainable: {trainable:,})")


def load_state_dict_flexible(model, ckpt_path, strict=True):
    """Load a checkpoint, tolerating the `module.` prefix left by DDP."""
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    new_state = {}
    for k, v in state.items():
        nk = k.replace('module.', '')
        new_state[nk] = v
    missing, unexpected = model.load_state_dict(new_state, strict=strict)
    if strict and (len(missing) > 0 or len(unexpected) > 0) and is_main_process():
        print(f"[WARN] Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")
    return model


# ------------------------- visualisation -------------------------
def visualize_batch(mr_tensor, ct_tensor, pred_tensor, save_dir, fname,
                    label_scale='tanh', apply_circular_mask=True):
    """Save the predicted center slice as an 8-bit grayscale BMP."""
    os.makedirs(save_dir, exist_ok=True)

    pred = pred_tensor[0, 1]

    if label_scale == 'tanh':
        pred01 = ((pred.tanh() + 1.0) * 0.5)
    elif label_scale == 'sigmoid':
        pred01 = pred.sigmoid()
    else:
        pred01 = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)

    if apply_circular_mask:
        H, W = pred01.shape[-2], pred01.shape[-1]
        circ = _circular_mask(H, W, radius=min(H, W) // 2,
                              device=pred01.device, dtype=pred01.dtype)
        pred01 = pred01 * circ

    stem = os.path.splitext(os.path.basename(fname[0]))[0]  # e.g. "mr_01_z042"
    parts = stem.split('_')
    out_name = f"{parts[1]}CT{parts[-1]}.bmp"
    plt.imsave(os.path.join(save_dir, out_name), pred01.detach().cpu().numpy(), cmap='gray')
    plt.close()


# ------------------------- evaluation -------------------------
@torch.no_grad()
def evaluate_and_save(model, test_loader, device, save_dir, epoch,
                      label_scale='tanh', hu_min=-1000.0, hu_max=2000.0,
                      save_vis=True, max_vis=4):
    """RMSE / MAE / PSNR / SSIM on the center slice of every triplet.

    RMSE is reported on the network's own [-1, 1] label scale; MAE, PSNR and
    SSIM are computed after mapping to the 0-255 display scale, matching the
    numbers reported in the paper.
    """
    model.eval()

    def to01(x):
        if label_scale == 'tanh':
            return ((x + 1.0) * 0.5).clamp(0, 1)
        elif label_scale == 'sigmoid':
            return x.clamp(0, 1)
        else:
            return ((x - hu_min) / (hu_max - hu_min)).clamp(0, 1)

    rmse_list, mae_list, psnr_list, ssim_list = [], [], [], []
    bar = tqdm(test_loader, desc=f"[Eval @ epoch {epoch}]", leave=False, disable=not is_main_process())

    viz_dir = os.path.join(save_dir, "viz")
    if save_vis and is_main_process():
        os.makedirs(viz_dir, exist_ok=True)

    for index, batch in enumerate(bar):
        if len(batch) == 3:
            x, y, fname = batch
        else:
            x, y, _, fname = batch
        x, y = x.to(device), y.to(device)

        pred = model(x)

        pred_c = pred[:, 1:2]  # [B, 1, H, W] center slice
        y_c = y[:, 1:2]

        if is_main_process() and save_vis and index < max_vis:
            visualize_batch(x, y, pred, viz_dir, fname, label_scale=label_scale)

        # RMSE on the label scale
        diff = (pred_c - y_c)
        mse_b = diff.pow(2).mean(dim=[1, 2, 3])
        rmse_b = torch.sqrt(mse_b)

        # MAE / PSNR / SSIM on [0, 255]
        p255 = (to01(pred_c) * 255.0).clamp(0, 255)
        y255 = (to01(y_c) * 255.0).clamp(0, 255)

        mae_b = mae_cal(p255.cpu().numpy().astype(np.float32),
                        y255.cpu().numpy().astype(np.float32))
        B = pred_c.shape[0]
        _ps, _ss = [], []
        for b in range(B):
            y_np = _to_np(y255[b]).astype(np.float32)
            p_np = _to_np(p255[b]).astype(np.float32)
            _ps.append(psnr(y_np, p_np, data_range=255))
            _ss.append(ssim(y_np, p_np, data_range=255, win_size=11,
                            gaussian_weights=True, sigma=1.5, K1=0.01, K2=0.03))

        rmse_list.append(rmse_b.detach().cpu())
        mae_list.append(torch.tensor(mae_b))
        psnr_list.append(torch.tensor(_ps))
        ssim_list.append(torch.tensor(_ss))

    rmse = torch.cat(rmse_list).mean().item()
    mae = torch.stack(mae_list).mean().item()
    psnr_m = torch.cat(psnr_list).mean().item()
    ssim_m = torch.cat(ssim_list).mean().item()

    if is_main_process():
        print(f"\n[TEST] Epoch {epoch} - RMSE({label_scale}): {rmse:.4f}, "
              f"MAE(0-255): {mae:.4f}, PSNR(dB): {psnr_m:.2f}, SSIM: {ssim_m:.4f}")

    return {"rmse": rmse, "mae": mae, "psnr": psnr_m, "ssim": ssim_m}
