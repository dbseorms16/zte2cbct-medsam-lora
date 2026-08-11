"""Frozen MedSAM (SAM ViT-B) encoder with selective LoRA adaptation and a
multilevel skip-fusion decoder.

This is the model used for the LoRA (10, 11) and LoRA (8-11) configurations
reported in the paper. Only the LoRA factors and the decoder are trained; every
original encoder weight stays frozen.

Original source: `medsam_decoding_0816.py` (`model0816`). Code is unchanged;
comments were translated from Korean to English for release.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from segment_anything import sam_model_registry


# -------------------------------------------------------------------
# LoRA: frozen base Linear + trainable low-rank delta
# -------------------------------------------------------------------
class LoRALinear(nn.Module):
    """y = W x + scale * B(A(x))

    - base: the original nn.Linear (frozen)
    - only A and B are trained
    """

    def __init__(self, base_linear: nn.Linear, r=8, alpha=16, dropout=0.0):
        super().__init__()
        assert isinstance(base_linear, nn.Linear)
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False

        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = int(r)
        self.scaling = float(alpha) / max(1, int(r))
        self.drop = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()

        if self.r > 0:
            self.A = nn.Linear(self.in_features, self.r, bias=False)
            self.B = nn.Linear(self.r, self.out_features, bias=False)
            nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.B.weight)
        else:
            self.A = None
            self.B = None

    def forward(self, x):
        y = self.base(x)
        if self.r > 0:
            z = self.B(self.A(self.drop(x))) * self.scaling
            return y + z
        return y


def _wrap_linear_attr(module, attr, r=8, alpha=16, dropout=0.0, verbose=True):
    """Replace `module.<attr>` with a LoRALinear if it is an nn.Linear."""
    if not hasattr(module, attr):
        return False
    lin = getattr(module, attr)
    if isinstance(lin, nn.Linear):
        lora = LoRALinear(lin, r=r, alpha=alpha, dropout=dropout)
        setattr(module, attr, lora)
        if verbose:
            print(f"[LoRA] wrapped {module.__class__.__name__}.{attr} "
                  f"(out={lin.out_features}, in={lin.in_features}, r={r}, alpha={alpha})")
        return True
    return False


def inject_lora_into_medsam_encoder(image_encoder, layers=(10, 11),
                                    r=8, alpha=16, dropout=0.0, verbose=True):
    """Inject LoRA into the selected `image_encoder.blocks[i]`.

    IMPORTANT — adaptation is attention-only in practice. The `mlp.fc1` lookup
    below assumes timm-style naming, but SAM's `MLPBlock` names its layers
    `lin1` / `lin2`, so that call never matches and silently does nothing. Every
    reported configuration therefore adapts `attn.qkv` and `attn.proj` only:
    36,864 trainable LoRA parameters per block at r=8 (24,576 for qkv +
    12,288 for proj), i.e. 73,728 for LoRA (10, 11) and 147,456 for LoRA (8-11).

    This is left as it was so the released code matches the code that produced
    the reported results and the released checkpoints. Changing 'fc1' to 'lin1'
    would extend LoRA to the MLP and change the model.
    """
    for i in layers:
        blk = image_encoder.blocks[i]
        attn = getattr(blk, "attn", None)
        mlp = getattr(blk, "mlp", None)

        if attn is not None:
            # qkv is usually fused into a single Linear
            wrapped = _wrap_linear_attr(attn, 'qkv', r, alpha, dropout, verbose)
            if not wrapped:
                # rare case: separate q/k/v projections
                _wrap_linear_attr(attn, 'q', r, alpha, dropout, verbose)
                _wrap_linear_attr(attn, 'k', r, alpha, dropout, verbose)
                _wrap_linear_attr(attn, 'v', r, alpha, dropout, verbose)
            _wrap_linear_attr(attn, 'proj', r, alpha, dropout, verbose)

        if mlp is not None:
            # No-op on SAM's MLPBlock (its layers are `lin1` / `lin2`).
            # See the docstring above before changing this.
            _wrap_linear_attr(mlp, 'fc1', r, alpha, dropout, verbose)


# -------------------------------------------------------------------
# Lightweight decoder (PixelShuffle + ResBlock)
# -------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.gn1 = nn.GroupNorm(16, c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)
        self.gn2 = nn.GroupNorm(16, c)
        self.act = nn.GELU()

    def forward(self, x):
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.act(h + x)


class UpPS(nn.Module):
    """PixelShuffle upsampling by x2."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out * 4, 3, padding=1)
        self.ps = nn.PixelShuffle(2)
        self.proj = nn.Conv2d(c_out, c_out, 1)

    def forward(self, x):
        x = self.ps(self.conv(x))
        return self.proj(x)


class ImageDecoderLite(nn.Module):
    """Slim the token features (in_ch=768) down to `mid` (=256), then upsample
    32 -> 64 -> 128 -> 256 -> 512 while fusing the encoder skips.
    """

    def __init__(self, in_ch=768, mid=256, out_ch=1, out_act='tanh'):
        super().__init__()
        # skip channel reduction (768 -> 256)
        self.p0 = nn.Conv2d(in_ch, mid, 1)   # block_0
        self.p2 = nn.Conv2d(in_ch, mid, 1)   # block_2
        self.p9 = nn.Conv2d(in_ch, mid, 1)   # block_9
        self.p11 = nn.Conv2d(in_ch, mid, 1)  # block_11

        self.up3 = UpPS(mid, mid)            # 32 -> 64
        self.dec3 = ResBlock(mid)

        self.up2 = UpPS(mid + mid, mid)      # + skip
        self.dec2 = ResBlock(mid)

        self.up1 = UpPS(mid + mid, mid)
        self.dec1 = ResBlock(mid)

        self.up0 = UpPS(mid + mid, mid)
        self.dec0 = ResBlock(mid)

        head = [
            nn.Conv2d(mid, mid // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(mid // 2, out_ch, 3, padding=1),
        ]
        if out_act == 'tanh':
            head.append(nn.Tanh())
        elif out_act == 'sigmoid':
            head.append(nn.Sigmoid())
        else:
            head.append(nn.Identity())
        self.head = nn.Sequential(*head)

    def forward(self, h0, h2, h9, h11):
        # 768 -> mid
        h0, h2, h9, h11 = self.p0(h0), self.p2(h2), self.p9(h9), self.p11(h11)

        def align_skip(s, ref):
            # bilinear-resize the skip to the spatial size of `ref`
            if s.shape[-2:] != ref.shape[-2:]:
                s = F.interpolate(s, size=ref.shape[-2:], mode='bilinear', align_corners=False)
            return s

        # h11 : 32x32 -> up3 : 64x64
        z = self.dec3(self.up3(h11))

        # concat with h9 -> up2 : 64x64 -> 128x128
        z = torch.cat([z, align_skip(h9, z)], dim=1)
        z = self.dec2(self.up2(z))

        # concat with h2 -> up1 : 128x128 -> 256x256
        z = torch.cat([z, align_skip(h2, z)], dim=1)
        z = self.dec1(self.up1(z))

        # concat with h0 -> up0 : 256x256 -> 512x512
        z = torch.cat([z, align_skip(h0, z)], dim=1)
        z = self.dec0(self.up0(z))

        return self.head(z)


# -------------------------------------------------------------------
# Main model
# -------------------------------------------------------------------
class MedSAMLoRA(nn.Module):
    """Frozen SAM ViT-B encoder + selective LoRA on the top blocks + lightweight decoder.

    - input : (B, 3, 512, 512)   (SAM patch size 16 -> 32x32 token grid)
    - output: (B, out_ch, 512, 512)

    Setting `use_lora=False` (or `lora_layers=()`) gives the same architecture
    with no adapted encoder parameters at all.
    """

    def __init__(self,
                 checkpoint_path='checkpoints/medsam_vit_b.pth',
                 out_act='tanh',
                 use_lora=True,
                 lora_layers=(10, 11),
                 lora_r=8,
                 lora_alpha=16,
                 lora_dropout=0.0,
                 verbose=True,
                 out_ch=1):
        super().__init__()

        # 1) load the SAM/MedSAM encoder
        sam_model = sam_model_registry['vit_b'](checkpoint=checkpoint_path)  # loaded on CPU
        self.image_encoder = sam_model.image_encoder
        self.patch_embed = self.image_encoder.patch_embed
        self.blocks = self.image_encoder.blocks  # timm transformer blocks

        # 2) freeze the encoder
        for p in self.image_encoder.parameters():
            p.requires_grad = False

        # 3) optionally inject LoRA into the selected (top) blocks
        self.use_lora = bool(use_lora)
        if self.use_lora:
            inject_lora_into_medsam_encoder(
                self.image_encoder,
                layers=lora_layers,
                r=lora_r, alpha=lora_alpha, dropout=lora_dropout, verbose=verbose
            )

        # 4) decoder
        self.extract_layers = [0, 2, 9, 11]
        self.decoder = ImageDecoderLite(in_ch=768, mid=256, out_act=out_act, out_ch=out_ch)

    # convenience: separate LoRA / decoder parameter groups
    def lora_parameters(self):
        for n, p in self.named_parameters():
            if ('.A.weight' in n) or ('.B.weight' in n):
                yield p

    def decoder_parameters(self):
        # everything trainable that is not LoRA
        for n, p in self.named_parameters():
            if p.requires_grad and ('.A.weight' not in n) and ('.B.weight' not in n):
                yield p

    def forward(self, x):
        """x: (B, 3, 512, 512).

        The SAM image encoder works on (B, H', W', C) tokens. patch_embed and
        the blocks are frozen; gradients only flow through the LoRA branches.
        """
        x = self.patch_embed(x)  # (B, H', W', C)
        feats = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i in self.extract_layers:
                feats.append(x)  # (B, H', W', C)
        # to (B, C, H', W')
        feats = [f.permute(0, 3, 1, 2).contiguous() for f in feats]
        # order: block_0, block_2, block_9, block_11
        return self.decoder(*feats)


# Backwards-compatible alias matching the checkpoint-producing code.
model0816 = MedSAMLoRA
