"""Non-adapted baseline: fully frozen MedSAM (SAM ViT-B) encoder with a
skip-fusion decoder trained from scratch. No LoRA, no encoder adaptation.

This is the "non-adapted baseline" configuration reported in the paper.

Original source: `medsam_decoding_0918.py` (`model0918`). Changes for release:
the MedSAM checkpoint path and the output channel count are constructor
arguments instead of hardcoded values, the unconditional `.cuda()` call was
removed (the caller moves the model with `.to(device)`), and two dead debug
helpers that referenced undefined symbols were deleted. Comments were
translated from Korean to English. The network itself is unchanged.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from segment_anything import sam_model_registry


class MaskUnitAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=channels, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        B, C, H, W = x.size()
        x = x.flatten(2).permute(0, 2, 1)  # [B, H*W, C]
        x_norm = self.norm(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        return attn_out.permute(0, 2, 1).reshape(B, C, H, W)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.merge = nn.Conv2d(in_channels + skip_channels, in_channels, kernel_size=1)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, z, h):
        z = self.upsample(z)
        if h is not None:
            if z.shape[-2:] != h.shape[-2:]:
                h = F.interpolate(h, size=z.shape[-2:], mode='bilinear', align_corners=False)
            z = torch.cat([z, h], dim=1)
        z = self.merge(z)
        z = self.conv(z)
        return z


class ImageDecoder(nn.Module):
    def __init__(self, base_channels=768, out_ch=3, out_act='identity'):
        super().__init__()
        self.decoder3 = DecoderBlock(in_channels=base_channels, skip_channels=base_channels)
        self.decoder2 = DecoderBlock(in_channels=base_channels, skip_channels=base_channels)
        self.decoder1 = DecoderBlock(in_channels=base_channels, skip_channels=base_channels)

        self.conv_final = nn.Conv2d(base_channels, out_ch, kernel_size=3, padding=1)
        self.upsample_final = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

        if out_act == 'sigmoid':
            self.out_act = nn.Sigmoid()
        elif out_act == 'tanh':
            self.out_act = nn.Tanh()
        else:
            self.out_act = nn.Identity()  # default

        # zero bias to avoid an immediately saturated output
        nn.init.zeros_(self.conv_final.bias)

    def forward(self, h1, h2, h3, h4):
        z = self.decoder3(h4, h3)
        z = self.decoder2(z, h2)
        z = self.decoder1(z, h1)
        z = self.upsample_final(z)
        out = self.out_act(self.conv_final(z))
        return out


class MedSAMBaseline(nn.Module):
    """Frozen MedSAM encoder + skip-fusion decoder, with no encoder adaptation."""

    def __init__(self,
                 checkpoint_path='checkpoints/medsam_vit_b.pth',
                 out_act='tanh',
                 out_ch=3):
        super().__init__()
        sam_model = sam_model_registry['vit_b'](checkpoint=checkpoint_path)
        self.encoder_blocks = sam_model.image_encoder.blocks
        self.patch_embed = sam_model.image_encoder.patch_embed
        self.decoder = ImageDecoder(base_channels=768, out_ch=out_ch, out_act=out_act)

        self.extract_layers = [0, 2, 9, 11]

        for p in self.encoder_blocks.parameters():
            p.requires_grad = False
        for p in self.patch_embed.parameters():
            p.requires_grad = False
        self.encoder_blocks.eval()
        self.patch_embed.eval()

    def forward(self, x):
        with torch.no_grad():
            x = self.patch_embed(x)  # (B, H', W', C)
            features = []
            for i, block in enumerate(self.encoder_blocks):
                x = block(x)
                if i in self.extract_layers:
                    features.append(x)

        features = [f.permute(0, 3, 1, 2).contiguous() for f in features]  # (B, C, H', W')
        return self.decoder(*features)  # h1=block0, h2=block2, h3=block9, h4=block11


# Backwards-compatible alias matching the checkpoint-producing code.
model0918 = MedSAMBaseline
