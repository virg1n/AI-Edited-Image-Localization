# CS4487 — AI-Edited Image Localization

The diffusion ablation trains three SegFormer-B0 models on one fixed
4,500-train / 500-validation split:

| Run | Inputs |
| --- | --- |
| A | RGB |
| B | RGB and Stable Diffusion 1.5 VAE reconstruction error |
| C | The inputs from B and one-step latent denoising error |

The models use the same initialization, split, resolution, and training
schedule. Both error maps are computed together once and cached. The VAE map is
mean absolute RGB reconstruction error. The denoiser map is mean squared noise
prediction error across latent channels, with a log transform. The frozen
denoiser uses one reproducible noise draw per image at timestep 200 and the same
conditioning text for every image. This is a lightweight adaptation of
[AEROBLADE](https://openaccess.thecvf.com/content/CVPR2024/papers/Ricker_AEROBLADE_Training-Free_Detection_of_Latent_Diffusion_Images_Using_Autoencoder_Reconstruction_CVPR_2024_paper.pdf)
and [LaRE²](https://openaccess.thecvf.com/content/CVPR2024/papers/Luo_LaRE2_Latent_Reconstruction_Error_Based_Method_for_Diffusion-Generated_Image_Detection_CVPR_2024_paper.pdf).

## Prepare the v100 workspace

After copying the source files to `/public/$USER/Alima_diffusion`,
run the following in an SSH session on `v100`. Use a Python 3.10+ environment
with CUDA PyTorch and the matching torchvision already installed. When a new
environment is needed, an example using the official CUDA 11.8 wheels is:

```bash
cd "/public/$USER/Alima_diffusion"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-diffusion.txt
```

Copy or unpack the course dataset yourself before running the launcher.
The dataset directory defaults to `/public/$USER/Alima_diffusion/data`.
Its expected layout is:

```text
data/
  train.csv              # ID, width, height, annotation; 5000 labeled rows
  train/images/*.webp    # filename stem matches ID
```

The launcher also recognizes `data/student_package_webp`. Pass a different data
directory as the first positional argument if the course archive is unpacked
elsewhere. Set `PUBLIC_DIR` to use a different workspace under `/public`.
The first run needs access to the default Hugging Face weights,
or set `SD_WEIGHTS` and `SEGFORMER_WEIGHTS` to compatible local snapshots.
Allow roughly 10 GB for the 512px caches, weights, and checkpoints, in addition
to the dataset and Python environment. The disk cache is reused on subsequent runs.

## Run and compare

```bash
# Preflight checks the dataset IDs, imports, and visibility of three GPUs.
bash run_v100.sh --check

# Default: 30 epochs per experiment, all on the same three GPUs.
bash run_v100.sh

# Optional short comparison or restart with the original settings.
EPOCHS=10 bash run_v100.sh
RESUME=1 bash run_v100.sh
```

The launcher uses the first three visible devices with `torchrun` and NCCL.
Use `CUDA_VISIBLE_DEVICES` to select assigned devices when needed. The default
batch size is 8 images per GPU for training and 4 per GPU for map extraction.
`BATCH_PER_GPU` and `MAP_BATCH_PER_GPU` override these. Changing the training
batch size requires a new results directory, which can be supplied as the
second positional argument.

Each run saves `model.pth`, `last.pth`, and `history.json` to its own directory.
The launcher writes `comparison.csv` with the best epoch, chosen threshold,
mean IoU, mean recall, and the competition score for each model. Validation
counts every image exactly once and evaluates the predicted mask at the
original dimensions. It also reports scores for empty masks and edits covering
at most 1% of the image. Epoch and validation times are in the history.
The one-time feature extraction time is recorded in `diffusion-maps.log`.

## Native processing traces

Compare a native SegFormer + Ma warm start with and without an additional
branch for local smoothing, noise, color residuals, and 8-pixel blocking.
The branch starts with a zero output, so both runs start from the same
predictions. The optional ranking loss compares edited and background
patches from the same crop. Both runs evaluate masks at original resolution.

```bash
python probe_processing_traces.py --data "$DATA" --split "$CACHE/split.json"

python train.py --variant segformer-ma --native-data "$DATA" --cache "$CACHE" \
  --warm-start "$BASELINE" --output runs/forensic-control \
  --tile-size 768 --tile-overlap 192 --epochs 6 --lr 0.00003

python train.py --variant segformer-ma --native-data "$DATA" --cache "$CACHE" \
  --warm-start "$BASELINE" --output runs/forensic-traces \
  --tile-size 768 --tile-overlap 192 --epochs 6 --lr 0.00003 \
  --forensic --ranking-weight 0.01
```

`BASELINE` points to the native SegFormer + Ma `model.pth` for the same split
and tile geometry. For inference, pass `forensic=checkpoint["config"].get("forensic", False)`
when constructing `BinarySegFormer`, then load the checkpoint weights.

## Native VAE reconstruction maps

With CUDA PyTorch and the diffusion dependencies installed, generate the
native-pixel error maps once. The extractor runs the frozen SD 1.5 VAE on
overlapping crops and stores a quarter-resolution PNG for each image.

```bash
python native_vae.py --data "$DATA" --split "$CACHE/split.json" --output "$MAPS"
```

Use `--vae-maps "$MAPS"` on a native `segformer-ma` training run.
For a paired comparison, use the same split and `--warm-start` checkpoint in
both runs and pass `--vae-maps` to one of them. The new projection starts at
zero, and the VAE runs separately from SegFormer training. On an 8 GiB GPU,
start with `--batch-size 1 --tile-size 768 --tile-overlap 192 --grad-checkpoint`.
`predict_submission.py` reads the VAE settings from the saved checkpoint and
computes maps for new images. Use `--vae-checkpoint` if the weights moved.
