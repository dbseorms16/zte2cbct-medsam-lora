"""Held-out evaluation on the five test patients.

Reproduces the `--test_only` path of the original training scripts: each test
subject is evaluated separately, per-subject RMSE / MAE / PSNR / SSIM are
written to a CSV, and a mean row is appended. Predicted center slices are saved
as 8-bit BMPs under `<out_dir>/<exp_name>/viz`.

Single-process; no torchrun needed::

    python src/evaluate.py --arch lora --lora_layers 10,11 \
        --pre_trained logs/lora_10_11/best_model.pt --exp_name lora_10_11_test

ASSD of maxillofacial bone and the expert ratings reported in the paper were
produced outside this repository and are not covered by this script.
"""

import argparse
import os
import sys

import pandas as pd
import torch
from torch.utils.data import DataLoader, SequentialSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.dataset import MRCT_TripletDataset
from engine import evaluate_and_save
from models.medsam_baseline import MedSAMBaseline
from models.medsam_lora import MedSAMLoRA

TEST_SUBJECTS = [1, 4, 15, 19, 23]


def build_model(args, device):
    if args.arch == 'baseline':
        return MedSAMBaseline(
            checkpoint_path=args.checkpoint_path, out_act='identity', out_ch=3,
        ).to(device)
    lora_layers = tuple(int(v) for v in args.lora_layers.split(',') if v.strip() != '')
    return MedSAMLoRA(
        checkpoint_path=args.checkpoint_path,
        out_act='identity',
        use_lora=len(lora_layers) > 0,
        lora_layers=lora_layers,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        out_ch=3,
    ).to(device)


def run(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[TEST] Using device: {device}")

    save_dir = os.path.join(args.out_dir, args.exp_name)
    os.makedirs(save_dir, exist_ok=True)

    assert args.pre_trained and os.path.isfile(args.pre_trained), \
        "--pre_trained must point at a trained checkpoint."

    subjects = [int(s) for s in args.subjects.split(',')] if args.subjects else TEST_SUBJECTS
    results = []

    for sid in subjects:
        test_set = MRCT_TripletDataset(args.mr_dir, args.ct_dir, [sid], transform=None)
        test_loader = DataLoader(test_set, batch_size=1, sampler=SequentialSampler(test_set),
                                 num_workers=args.num_workers, pin_memory=torch.cuda.is_available())

        model = build_model(args, device)
        state = torch.load(args.pre_trained, map_location="cpu")
        model.load_state_dict(state, strict=True)
        print(f"[TEST] subject {sid}: loaded {args.pre_trained} ({len(test_set)} slices)")

        metrics = evaluate_and_save(
            model, test_loader, device, save_dir, epoch=0,
            label_scale='tanh', hu_min=-1000.0, hu_max=2000.0, max_vis=args.max_vis)

        results.append({
            "sample_id": sid,
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "psnr": metrics["psnr"],
            "ssim": metrics["ssim"],
        })

    df = pd.DataFrame(results)
    df = pd.concat([df, pd.DataFrame([{
        "sample_id": "mean",
        "rmse": df["rmse"].mean(),
        "mae": df["mae"].mean(),
        "psnr": df["psnr"].mean(),
        "ssim": df["ssim"].mean(),
    }])], ignore_index=True)

    csv_path = os.path.join(save_dir, "test_results.csv")
    df.to_csv(csv_path, index=False, float_format="%.4f")
    print(f"[TEST] wrote {csv_path}")
    print(df.to_string(index=False))


def build_parser():
    parser = argparse.ArgumentParser(description="Held-out evaluation")
    parser.add_argument('--arch', choices=['lora', 'baseline'], default='lora')
    parser.add_argument('--exp_name', type=str, default='lora_10_11_test')
    parser.add_argument('--out_dir', type=str, default='logs')
    parser.add_argument('--mr_dir', type=str, default='dataset/train/mri_pt')
    parser.add_argument('--ct_dir', type=str, default='dataset/train/ct_pt')
    parser.add_argument('--subjects', type=str, default=None,
                        help='comma-separated subject ids; defaults to the five test patients')
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--max_vis', type=int, default=500)

    parser.add_argument('--checkpoint_path', type=str, default='checkpoints/medsam_vit_b.pth')
    parser.add_argument('--pre_trained', type=str, required=True)
    parser.add_argument('--lora_layers', type=str, default='10,11')
    parser.add_argument('--lora_r', type=int, default=8)
    parser.add_argument('--lora_alpha', type=int, default=16)
    parser.add_argument('--lora_dropout', type=float, default=0.0)
    return parser


if __name__ == '__main__':
    run(build_parser().parse_args())
