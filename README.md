# CBCT-like image synthesis from ZTE-MRI with a frozen MedSAM encoder and selective LoRA

Reference implementation for the study *"Prior-guided synthesis of CBCT-like images from
zero-echo-time MRI of the maxillofacial region"* (exploratory feasibility study, 26 patients).

A frozen [MedSAM](https://github.com/bowang-lab/MedSAM) ViT-B encoder is combined with a
multilevel skip-fusion decoder. Low-rank adaptation (LoRA) is injected into a selected subset of
the top encoder blocks; every original encoder weight stays frozen. Three configurations are
reported:

| Configuration | Flags | Trainable parameters |
| --- | --- | --- |
| Non-adapted baseline | `--arch baseline` | 35,417,091 (decoder only) |
| LoRA (10, 11) | `--arch lora --lora_layers 10,11` | 22,666,755 (22,593,027 decoder + 73,728 LoRA) |
| LoRA (8–11) | `--arch lora --lora_layers 8,9,10,11` | 22,740,483 (22,593,027 decoder + 147,456 LoRA) |

Counts are measured, not estimated. Note that the baseline's decoder is a different, larger
network than the LoRA runs' decoder — see *Known limitations*.

## Method summary

- **Encoder** — SAM ViT-B initialised from the public MedSAM checkpoint, fully frozen. Input is
  a 512×512 three-channel stack (slice *z−1*, *z*, *z+1*), giving a 32×32 token grid.
- **LoRA** — for each selected block, `attn.qkv` and `attn.proj` are wrapped as
  `W x + (α/r)·B(A(x))` with `r = 8`, `α = 16`, `dropout = 0`. `B` is zero-initialised, so the
  adapted encoder starts out numerically identical to the frozen one. **Adaptation is
  attention-only**: the code also attempts to wrap `mlp.fc1`, but SAM's `MLPBlock` names its
  layers `lin1`/`lin2`, so that call silently matches nothing. The measured LoRA parameter
  counts above confirm this (36,864 per block = 24,576 for `qkv` + 12,288 for `proj`, with no
  MLP contribution). The behaviour is preserved as-is so that the code matches the released
  checkpoints; describe the method as attention-only LoRA.
- **Decoder** — features from blocks {0, 2, 9, 11} are projected to 256 channels and fused
  through four PixelShuffle ×2 stages (32→64→128→256→512) with residual GroupNorm/GELU blocks.
- **Objective** — `1.0·L1 + 0.2·(1 − SSIM_ROI) + 0.1·L_sobel + 0.02·TV_z`, computed per slice of
  the output triplet with the center slice weighted 2× and SSIM restricted to a circular
  field-of-view mask.
- **Optimisation** — AdamW (`amsgrad`), decoder LR 2.5e-4 and LoRA LR 5e-5 in separate parameter
  groups, polynomial decay (power 0.9) stepped per epoch, gradient clipping at norm 1.0, up to
  500 epochs with early stopping after 10 epochs without improvement. Trained with `torchrun`
  DDP on 2 GPUs.

## Repository layout

```
src/
  models/medsam_lora.py      frozen encoder + selective LoRA + skip-fusion decoder
  models/medsam_baseline.py  frozen encoder + skip-fusion decoder (no adaptation)
  data/dataset.py            paired ZTE-MRI / CBCT slice-triplet dataset
  losses.py                  the training objective
  engine.py                  DDP helpers, metric pass, visualisation, LR schedule
  train.py                   training entry point (all three configurations)
  evaluate.py                held-out evaluation on the five test patients
  notify.py                  optional, environment-configured notifications
scripts/run_all.sh           train + evaluate all three configurations
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install git+https://github.com/facebookresearch/segment-anything.git

# MedSAM ViT-B weights (see the MedSAM repository for the download link)
mkdir -p checkpoints && cp /path/to/medsam_vit_b.pth checkpoints/
```

## Data

Patient ZTE-MRI and CBCT images cannot be redistributed (see *Data availability* below). The
code expects each 2-D slice as a separate PyTorch tensor:

```
dataset/train/mri_pt/mr_<subject:02d>_z<index>.pt   # (H, W) float tensor, values in 0-255
dataset/train/ct_pt/ct_<subject:02d>_z<index>.pt    # (H, W) float tensor, values in 0-255
```

`MRCT_TripletDataset` stacks three consecutive slices per modality and maps them to `[-1, 1]`.
Triplets never cross a subject boundary. The patient split used for every reported run is
hardcoded in `src/train.py` and `src/evaluate.py`:

- train: subjects 2, 5–14, 16–18, 20, 21 (16 patients)
- validation during training: subject 1
- held-out test: subjects 1, 4, 15, 19, 23 (5 patients)

The DICOM→`.pt` preprocessing (registration, resampling to 512×512, intensity windowing) was run
as a separate, study-specific step and is **not** part of this release.

## Running

```bash
# LoRA (10, 11) — the configuration with the most favourable image-similarity metrics
torchrun --nproc_per_node=2 src/train.py \
    --arch lora --lora_layers 10,11 --exp_name lora_10_11 --batch_size 7

python src/evaluate.py \
    --arch lora --lora_layers 10,11 --exp_name lora_10_11_test \
    --pre_trained logs/lora_10_11/best_model.pt
```

`scripts/run_all.sh` runs all three configurations end to end. Evaluation writes per-subject
RMSE / MAE / PSNR / SSIM plus a mean row to `logs/<exp_name>/test_results.csv`, and predicted
center slices to `logs/<exp_name>/viz`.

## Metrics

`evaluate.py` covers the image-similarity metrics only:

- **RMSE** on the network's `[-1, 1]` label scale,
- **MAE / PSNR / SSIM** after mapping to the 0–255 display scale (`data_range=255`, 11×11
  Gaussian window, σ = 1.5, K1 = 0.01, K2 = 0.03),

all computed on the **center slice** of each predicted triplet.

The **ASSD** of maxillofacial bone and the **expert ratings** of artifact, noise and resolution
reported in the paper were produced outside this repository and are not reproducible from this
code.

## Known limitations

These affect how the released code and the reported numbers should be read.

1. **Subject 1 is both the in-training validation subject and one of the five test subjects.**
   `best_model.pt` is selected on subject 1, so that subject's test metrics are optimistically
   biased. The remaining four test subjects were never used for model selection.
2. **The baseline and the LoRA configurations do not share a decoder.** `--arch baseline`
   fuses skips with bilinear upsampling and 768-channel convolutions, while `--arch lora` uses
   the lighter 256-channel PixelShuffle/ResBlock decoder. The baseline-versus-LoRA comparison
   therefore reflects both the encoder adaptation and the decoder design. For a controlled
   ablation of LoRA alone, run the identical architecture with adaptation switched off:
   `--arch lora --lora_layers ""`.
3. **Intensities are on a 0–255 display scale, not Hounsfield units.** The preprocessed slices
   are 8-bit windowed images, so `hu_min` / `hu_max` in the code are a fixed affine convention
   used for scaling and do not recover true HU values. RMSE, PSNR and SSIM are unaffected as
   relative comparisons; absolute HU-based claims are not supported by this pipeline.
4. **LoRA was applied to attention only, not to the MLP.** See the Method summary. If the
   manuscript states that the feed-forward block was adapted, it does not match what ran.
5. **Five test patients.** Every finding is exploratory; the study reports no statistically
   significant post-hoc pairwise difference after multiplicity correction.

## Differences from the code that produced the reported results

The released code is the study code with the following documented changes, none of which alter
training or evaluation behaviour:

- The baseline (`train_0918.py`) and LoRA (`train_0918_lora_3ch.py`) training scripts were merged
  into `src/train.py` behind `--arch`. They already shared an identical loss, LR schedule,
  early-stopping rule, validation cadence and checkpointing policy, and differed only in the
  model they built and how the optimizer was grouped.
- A Telegram notification helper that carried a hardcoded bot token was removed and replaced by
  `src/notify.py`, which is opt-in via `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID`.
- Data directories, the MedSAM checkpoint path and the output channel count became command-line
  or constructor arguments instead of hardcoded values.
- The baseline script ran validation and wrote checkpoints on every DDP rank (all ranks produced
  identical files); the release keeps the LoRA script's rank-0 guard.
- The LoRA script wrote channel 0 of the prediction to its preview BMPs while the baseline wrote
  channel 1; both computed every metric on channel 1. The release uses channel 1 throughout.
  Preview images only — no reported number is affected.
- Dead debug helpers referencing undefined symbols were deleted, unused imports removed, and
  Korean comments translated to English.

## Data availability

The ZTE-MRI and CBCT images are retrospectively collected patient data and cannot be shared
publicly. Requests are subject to institutional review board approval and a data use agreement;
contact the corresponding author.

## Model weights

Trained checkpoints are available from the corresponding author on reasonable request.

## Citation

<!-- Replace with the final citation once the paper is published. -->

```bibtex
@article{TODO,
  title   = {},
  author  = {},
  journal = {},
  year    = {}
}
```

## License

See [LICENSE](LICENSE). The MedSAM checkpoint and the `segment_anything` package are covered by
their own licenses.
