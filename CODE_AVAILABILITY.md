# Statements for the manuscript

Replace `<REPO_URL>` with the public repository URL once it is created, and confirm the wording
against the target journal's author instructions.

## Code availability

> The source code for model training and evaluation is publicly available at `<REPO_URL>`. The
> repository contains the model definition (frozen MedSAM encoder with selective low-rank
> adaptation and the multilevel skip-fusion decoder), the training objective, and the evaluation
> script for RMSE, PSNR and SSIM, together with the configurations for the non-adapted baseline,
> LoRA (10, 11) and LoRA (8–11). Trained model weights are available from the corresponding
> author on reasonable request. The image preprocessing pipeline, the average symmetric surface
> distance analysis, and the expert-rating protocol are described in the Methods and are not
> included in the repository.

### Shorter variant

> The source code is publicly available at `<REPO_URL>`. Trained model weights are available from
> the corresponding author on reasonable request.

## Data availability

> The ZTE-MRI and CBCT images analysed in this study are retrospectively collected patient data
> and are not publicly available. De-identified data may be made available from the corresponding
> author on reasonable request, subject to institutional review board approval and a data use
> agreement.

## Before making the repository public — checklist

- [ ] Fill in the copyright holder in `LICENSE`, or choose a different license.
- [ ] Fill in the citation block in `README.md`.
- [ ] Confirm which run corresponds to the manuscript's "non-adapted baseline"
      (see *Known limitations*, item 2, in `README.md`).
- [ ] Check that the Methods section describes LoRA as **attention-only** (`attn.qkv`,
      `attn.proj`) and does not claim adaptation of the feed-forward block
      (see *Known limitations*, item 4, in `README.md`).
- [ ] Confirm no patient data, DICOM file, checkpoint or identifying path is committed
      (`.gitignore` already excludes `dataset/`, `checkpoints/`, `logs/`, `*.pt`, `*.pth`).
- [ ] Revoke and rotate the Telegram bot token that appears in the original working tree
      (`workspace/scripts/misc/telegram.py`) — it must never reach a public repository.
