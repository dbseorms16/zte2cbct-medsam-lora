"""DDP training entry point for every configuration reported in the paper.

    --arch baseline            non-adapted baseline (frozen encoder, decoder only)
    --arch lora --lora_layers 10,11    LoRA (10, 11)
    --arch lora --lora_layers 8,9,10,11 LoRA (8-11)

Original sources: `train_0918.py` (baseline) and `train_0918_lora_3ch.py`
(LoRA). The two scripts shared an identical loss, LR schedule, early-stopping
rule, validation cadence and checkpointing policy; they differed only in which
model they built and in how the optimizer was grouped. They are merged here
behind `--arch`, so this file reproduces either run without behavioural change.

Two documented cleanups relative to the originals:
  * the Telegram helper with its embedded bot token is replaced by the
    environment-variable notifier in `notify.py`;
  * the baseline script performed validation and checkpoint writes on every DDP
    rank (all ranks produced identical files); this version keeps the LoRA
    script's rank-0 guard.

Launch with torchrun, e.g.::

    torchrun --nproc_per_node=2 src/train.py --arch lora --lora_layers 10,11 \
        --exp_name lora_10_11 --mr_dir dataset/train/mri_pt --ct_dir dataset/train/ct_pt
"""

import argparse
import os
import sys

import pandas as pd
import torch
import torch.distributed as dist
from torch import optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.dataset import MRCT_TripletDataset
from engine import (evaluate_and_save, get_n_params, is_dist_avail_and_initialized,
                    is_main_process, load_state_dict_flexible, poly_schedule,
                    setup_ddp, unwrap_ddp)
from losses import loss_triplet
from models.medsam_baseline import MedSAMBaseline
from models.medsam_lora import MedSAMLoRA
from notify import notify

# Patient-level split used for every reported experiment.
# NOTE: subject 1 appears both here as the in-training validation subject and in
# the held-out test list of `evaluate.py`. See the README ("Known limitations").
TRAIN_SUBJECTS = [2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 20, 21]
VAL_SUBJECTS = [1]


def build_model(args, device):
    if args.arch == 'baseline':
        model = MedSAMBaseline(
            checkpoint_path=args.checkpoint_path,
            out_act='identity',
            out_ch=3,
        ).to(device)
    else:
        lora_layers = tuple(int(v) for v in args.lora_layers.split(',') if v.strip() != '')
        model = MedSAMLoRA(
            checkpoint_path=args.checkpoint_path,
            out_act='identity',
            use_lora=len(lora_layers) > 0,
            lora_layers=lora_layers,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            out_ch=3,
        ).to(device)
    return model


def build_optimizer(args, base_model):
    """LoRA runs use two parameter groups with separate learning rates and weight
    decay; the baseline uses a single group (it has no LoRA parameters)."""
    if args.arch == 'lora' and hasattr(base_model, 'lora_parameters'):
        dec_params = list(base_model.decoder_parameters())
        lora_params = list(base_model.lora_parameters())
        if is_main_process():
            print(f"[OPT] decoder params: {sum(p.numel() for p in dec_params):,} | "
                  f"lora params: {sum(p.numel() for p in lora_params):,}")
        return optim.AdamW([
            {"params": dec_params, "lr": args.lr, "weight_decay": 1e-5, "base_lr": args.lr},
            {"params": lora_params, "lr": args.lora_lr, "weight_decay": 0.0, "base_lr": args.lora_lr},
        ], amsgrad=True)
    return optim.AdamW(base_model.parameters(), lr=args.lr, weight_decay=1e-5, amsgrad=True)


def train(args):
    best_loss_world_es = float('inf')
    epochs_no_improve = 0

    local_rank = setup_ddp()
    device = torch.device(f"cuda:{local_rank}")
    if is_main_process():
        print(f"Using device: {device}")

    save_dir = os.path.join(args.out_dir, args.exp_name)
    if is_main_process():
        os.makedirs(save_dir, exist_ok=True)

    train_set = MRCT_TripletDataset(args.mr_dir, args.ct_dir, TRAIN_SUBJECTS, transform=None)
    train_sampler = DistributedSampler(train_set, num_replicas=dist.get_world_size(),
                                       rank=dist.get_rank(), shuffle=True, drop_last=False)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=train_sampler,
                              num_workers=args.num_workers, pin_memory=True)

    val_set = MRCT_TripletDataset(args.mr_dir, args.ct_dir, VAL_SUBJECTS, transform=None)
    val_loader = DataLoader(val_set, batch_size=1, sampler=SequentialSampler(val_set),
                            num_workers=args.num_workers, pin_memory=True)

    base_net = build_model(args, device)
    if args.pre_trained:
        load_state_dict_flexible(base_net, args.pre_trained, strict=True)
        if is_main_process():
            print(f"{args.pre_trained} loaded")

    get_n_params(base_net)

    model = DDP(base_net, device_ids=[local_rank], output_device=local_rank,
                find_unused_parameters=False)
    base_model = unwrap_ddp(model)

    optimizer = build_optimizer(args, base_model)

    csv_log = []
    best_score = float('inf')
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_sampler.set_epoch(epoch)
        local_sum = 0.0
        local_count = 0

        pbar = tqdm(train_loader, desc=f"Train e{epoch}", disable=not is_main_process())
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(pbar, start=1):
            x, y, fname = batch
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            pred = model(x)
            loss, loss_dict = loss_triplet(
                pred, y, itr=global_step + 1,
                label_scale='tanh',
                hu_min=-1000, hu_max=2000,
                w_rec=1.0, w_ssim=0.2, w_grad=0.1,
                w_tvz=0.02,
                center_weight=(1.0, 2.0, 1.0),
                use_circular_mask_for_ssim=True
            )
            (loss / args.grad_accum).backward()

            if (step % args.grad_accum) == 0:
                torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            local_sum += float(loss.item())
            local_count += 1
            global_step += 1
            if is_main_process():
                pbar.set_postfix(loss=float(loss.item()))

        # world-averaged epoch loss
        with torch.no_grad():
            t = torch.tensor([local_sum, local_count], device=device)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            avg_loss_world = (t[0] / t[1]).item() if t[1] > 0 else float('nan')

        # polynomial LR decay, stepped per epoch
        lr_now = poly_schedule(optimizer, epoch, args.epochs, args.lr, power=0.9)

        if is_main_process():
            print(f"Epoch {epoch}/{args.epochs} | Avg Loss(world): {avg_loss_world:.6f} | lr={lr_now:.2e}")

        improved = (best_loss_world_es - avg_loss_world) > args.es_min_delta
        if improved:
            best_loss_world_es = avg_loss_world
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        do_val = (epoch % args.val_every == 0)
        do_vis = (epoch % args.viz_every == 0)
        save_vis = (do_val and do_vis)

        row = {"epoch": epoch, "loss_world": avg_loss_world, "lr": lr_now}

        if do_val and is_main_process():
            metrics = evaluate_and_save(
                base_model, val_loader, device, save_dir, epoch,
                label_scale='tanh', hu_min=-1000.0, hu_max=2000.0,
                save_vis=save_vis, max_vis=args.max_vis
            )
            rmse, mae = metrics["rmse"], metrics["mae"]
            score = rmse + mae

            row.update({
                "rmse": rmse, "mae": mae, "psnr": metrics["psnr"], "ssim": metrics["ssim"],
                "hu_min": -1000.0, "hu_max": 2000.0,
            })
            row.update({k: loss_dict[k] for k in ("L_rec", "L_ssim", "L_grad", "L_tvz")
                        if k in loss_dict})

            if (epoch % args.ckpt_every == 0):
                torch.save(base_model.state_dict(), os.path.join(save_dir, "latest_model.pt"))
            if score < best_score:
                best_score = score
                torch.save(base_model.state_dict(), os.path.join(save_dir, "best_model.pt"))
                print(f"Best model updated (score={score:.4f})")
        elif is_main_process():
            if (epoch % args.ckpt_every == 0):
                torch.save(base_model.state_dict(), os.path.join(save_dir, "latest_model.pt"))

        if is_main_process():
            csv_log.append(row)
            pd.DataFrame(csv_log).to_csv(os.path.join(save_dir, "train_log.csv"), index=False)

        # early stopping, decided on rank 0 and broadcast
        should_stop = False
        if is_main_process() and (epochs_no_improve >= args.es_patience):
            should_stop = True
            if args.es_save_ckpt:
                torch.save(base_model.state_dict(), os.path.join(save_dir, "earlystop_model.pt"))
            notify(f"[EARLY STOP] exp={args.exp_name} | epoch={epoch} | "
                   f"avg_loss_world={avg_loss_world:.6f} | best={best_loss_world_es:.6f} | "
                   f"no_improve_for={epochs_no_improve} epochs")

        stop_tensor = torch.tensor(1 if should_stop else 0, device=device)
        if is_dist_avail_and_initialized():
            dist.broadcast(stop_tensor, src=0)
        if stop_tensor.item() == 1:
            if is_main_process():
                print(f"[EarlyStop] Stop training at epoch {epoch} "
                      f"(no improvement for {epochs_no_improve} epochs).")
            dist.barrier()
            break

        dist.barrier()

    if is_main_process():
        print("Training finished.")
        notify(f"{args.exp_name} training finished")


def build_parser():
    parser = argparse.ArgumentParser(description="ZTE-MRI to CBCT synthesis training")
    parser.add_argument('--arch', choices=['lora', 'baseline'], default='lora',
                        help="'lora' = frozen encoder + selective LoRA; "
                             "'baseline' = frozen encoder, decoder only")
    parser.add_argument('--exp_name', type=str, default='lora_10_11')
    parser.add_argument('--out_dir', type=str, default='logs')

    # data
    parser.add_argument('--mr_dir', type=str, default='dataset/train/mri_pt')
    parser.add_argument('--ct_dir', type=str, default='dataset/train/ct_pt')

    # optimisation (defaults are the values used for the reported runs;
    # the baseline runs used --batch_size 8, the LoRA runs --batch_size 7)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--batch_size', type=int, default=7)
    parser.add_argument('--grad_accum', type=int, default=1)
    parser.add_argument('--lr', type=float, default=2.5e-4, help='decoder learning rate')
    parser.add_argument('--num_workers', type=int, default=16)

    # logging / validation cadence
    parser.add_argument('--viz_every', type=int, default=10)
    parser.add_argument('--max_vis', type=int, default=10)
    parser.add_argument('--val_every', type=int, default=5)
    parser.add_argument('--ckpt_every', type=int, default=1)

    # MedSAM / LoRA
    parser.add_argument('--checkpoint_path', type=str, default='checkpoints/medsam_vit_b.pth')
    parser.add_argument('--pre_trained', type=str, default=None)
    parser.add_argument('--lora_layers', type=str, default='10,11',
                        help='comma-separated encoder block indices, e.g. "10,11" or "8,9,10,11"')
    parser.add_argument('--lora_r', type=int, default=8)
    parser.add_argument('--lora_alpha', type=int, default=16)
    parser.add_argument('--lora_dropout', type=float, default=0.0)
    parser.add_argument('--lora_lr', type=float, default=5e-5, help='LoRA-only learning rate')

    # early stopping
    parser.add_argument('--es_patience', type=int, default=10,
                        help='epochs without improvement before stopping')
    parser.add_argument('--es_min_delta', type=float, default=1e-4,
                        help='minimum loss decrease counted as an improvement')
    parser.add_argument('--es_save_ckpt', action='store_true',
                        help='save a checkpoint when early stopping triggers')
    return parser


if __name__ == '__main__':
    train(build_parser().parse_args())
