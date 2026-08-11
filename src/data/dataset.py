"""Paired ZTE-MRI / CBCT slice dataset.

Original source: `datasets_0918.py` (`MRCT_TripletDataset`). The class is
unchanged; unused imports were removed and comments translated to English.

Expected on-disk layout (one PyTorch tensor per 2-D slice)::

    <mr_dir>/mr_<subject:02d>_z<index>.pt     # (H, W) uint8-valued float tensor
    <ct_dir>/ct_<subject:02d>_z<index>.pt     # (H, W) uint8-valued float tensor

Each item stacks three consecutive slices (z-1, z, z+1) along the channel axis
for both modalities, giving a (3, H, W) MRI input and a (3, H, W) CBCT target.
The triplet never crosses a subject boundary. Intensities are stored on a 0-255
scale and mapped to [-1, 1] here; see the README for the caveat about what that
scale does and does not represent.
"""

import glob
import os
from pathlib import Path

import torch
from torch.utils.data import Dataset


def get_pt_paths(root_dir, prefix, sample_ids):
    """Collect `{prefix}_XX_*.pt` files under `root_dir` for the given subject ids.

    Example: prefix='mr' -> mr_01_z000.pt, mr_01_z001.pt, ...
    """
    paths = []
    for sid in sorted(sample_ids):
        pat = os.path.join(root_dir, f"{prefix}_{sid:02d}_*.pt")
        paths.extend(sorted(glob.glob(pat)))
    return paths


class MRCT_TripletDataset(Dataset):
    """- input  MRI: previous / center / next slice stacked as channels -> (3, H, W)
    - target CBCT: previous / center / next slice stacked as channels -> (3, H, W)

    Metrics are always computed on the center channel only.
    """

    def __init__(
        self,
        pt_mr_dir: str,
        pt_ct_dir: str,
        sample,          # list of subject ids, e.g. [1, 2, 3, ...]
        transform=None,
    ):
        self.mr_dir = pt_mr_dir
        self.ct_dir = pt_ct_dir
        self.transform = transform

        # collect slice paths
        self.mr_paths = sorted(get_pt_paths(pt_mr_dir, "mr", sample))
        self.ct_paths = sorted(get_pt_paths(pt_ct_dir, "ct", sample))

        # keep only indices whose neighbours belong to the same subject
        def subject_key(p):  # "mr_01_z123.pt" -> "mr_01"
            return "_".join(os.path.basename(p).split("_")[:2])

        self.valid_indices = []
        for i in range(1, len(self.mr_paths) - 1):
            if subject_key(self.mr_paths[i - 1]) == subject_key(self.mr_paths[i]) == subject_key(self.mr_paths[i + 1]):
                self.valid_indices.append(i)

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        center_idx = self.valid_indices[idx]

        # MRI triplet, each (H, W)
        mr_prev = torch.load(self.mr_paths[center_idx - 1]).float()
        mr_curr = torch.load(self.mr_paths[center_idx]).float()
        mr_next = torch.load(self.mr_paths[center_idx + 1]).float()

        # stack -> (3, H, W), scale to [-1, 1]
        mr_stack = torch.stack([mr_prev, mr_curr, mr_next], dim=0)
        mr_stack = mr_stack / 255.0
        mr_stack = mr_stack * 2.0 - 1.0

        # CBCT triplet
        ct_prev = torch.load(self.ct_paths[center_idx - 1]).float()
        ct_curr = torch.load(self.ct_paths[center_idx]).float()
        ct_next = torch.load(self.ct_paths[center_idx + 1]).float()

        ct_stack = torch.stack([ct_prev, ct_curr, ct_next], dim=0)
        ct_stack = ct_stack / 255.0
        ct_stack = ct_stack * 2.0 - 1.0

        # NOTE: a spatial transform would have to be applied identically to MRI
        # and CBCT. Slices are already resampled to 512x512 during preprocessing,
        # so transform=None was used for every reported experiment.
        if self.transform:
            mr_stack = self.transform(mr_stack)
            ct_stack = self.transform(ct_stack)

        fname = Path(self.mr_paths[center_idx]).stem
        return mr_stack, ct_stack, fname
