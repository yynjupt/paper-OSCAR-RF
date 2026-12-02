# OSCAR-RF

PyTorch implementation of **OSCAR-RF: A Rectified Flow-Inspired Framework with a Symmetric Dual-Stream Transformer for Multi-Modal Satellite Image Time Series Reconstruction**.

Yuan Yuan, Ming Zhang, Juncheng Ji, Zeng-Guang Zhou, Ying Yu, and Qingshan Liu

OSCAR-RF reconstructs missing Sentinel-2 observations from the available optical time series and paired Sentinel-1 synthetic aperture radar (SAR) observations. It targets gaps caused by clouds, shadows, and haze.

## Method

- **Rectified Flow-inspired clean-data prediction.** Training interpolates between clean optical data and Gaussian noise, uses the interpolated values in simulated gaps, and minimizes masked squared error against the clean optical target.
- **Symmetric optical-SAR fusion.** The backbone keeps separate optical and SAR streams. Factorized temporal and spatial joint attention updates both streams and exchanges information between them.
- **One forward pass per window.** Inference directly predicts the clean optical sequence and preserves observed pixels. Full-length sequences longer than 15 frames are reconstructed with overlapping temporal windows.

## Installation

The dependencies were checked with Python 3.10.19. Run the commands below from the repository root. For GPU training on Ubuntu, select a matching PyTorch 2.7.0 and TorchVision 0.22.0 build for your accelerator. The example uses CUDA 12.8. [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/#v270)

```bash
conda create -n oscar-rf python=3.10 pip
conda activate oscar-rf
python -m pip install torch==2.7.0 torchvision==0.22.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Prepare PASTIS-R

Download the optical and radar dataset from the [PASTIS-R project](https://github.com/VSainteuf/pastis-benchmark). The PASTIS-R loader also expects cloud masks and a bad-frame index file prepared for reconstruction.

```text
PASTIS-R/
├── metadata.geojson
├── bad_frames.json
├── NORM_S1A_patch.json
├── DATA_S2/
│   └── S2_<patch_id>.npy
├── DATA_S1A/
│   └── S1A_<patch_id>.npy
└── REAL_MASKS/
    └── <patch_id>.npy
```

- Sentinel-2 arrays are shaped `[T, 10, 128, 128]` in the PASTIS-R band order. Sentinel-1 ascending-orbit arrays are shaped `[T_sar, 3, 128, 128]` with VV, VH, and VV/VH channels. Acquisition dates and patch IDs come from `metadata.geojson`. The loader pairs each retained optical frame with the nearest SAR acquisition.
- `REAL_MASKS/<patch_id>.npy` is shaped `[T, 1, 128, 128]` and follows the original Sentinel-2 frame order. Use `0` for clear pixels and positive labels for thick cloud, thin cloud, and cloud shadow. `bad_frames.json` maps patch IDs to zero-based indices of optical frames to exclude.
- Set `data.root` in both the [training config](configs/Template-train-PASTIS.yaml) and the [test config](configs/Template-test-PASTIS.yaml) to the local dataset directory. The templates use folds 1–4 for training and fold 5 for testing.

## Train

```bash
python main.py --train \
  --config configs/Template-train-PASTIS.yaml \
  --gpu_ids 0 --seed 0 --save_top
```

The supplied recipe uses 128 × 128 patches, training windows of up to 15 frames, four attention blocks, a batch size of 6 per GPU, and 3,000 epochs. Outputs are written to `results/YYYY-MM-DD/pastis/` by default. `config.yaml` records the run settings, and `checkpoints/` contains the model and optimizer/scheduler states. `--save_top` selects the checkpoint with the lowest epoch training loss.

## Evaluate a checkpoint

Set `CHECKPOINT` to a compatible model checkpoint from your training run or a released checkpoint.

```bash
CHECKPOINT=/path/to/model_checkpoint.pth
python main_test.py \
  --config configs/Template-test-PASTIS.yaml \
  --resume_model "$CHECKPOINT" --gpu_ids 0 --seed 0
```

The test entry point evaluates retained optical sequences and prints MAE, RMSE, PSNR, SSIM, and SAM. For the paper's reconstruction protocol, read the masked-input results. The artificial mask designates the reconstruction targets, and the real cloud mask excludes contaminated reference pixels. The supplied test config evaluates with EMA weights.


## Pretrained Weights

Download the [OSCAR-RF pretrained weights for PASTIS-R](https://github.com/yynjupt/paper-OSCAR-RF/releases/tag/v1.0.0).

Extract `results.zip` into the repository root (the directory containing
`main_test.py`). The archive contains the model checkpoint and its
corresponding `config.yaml`.


## Implementation

| File | Role |
| --- | --- |
| [`model/RectifiedFlowModel.py`](model/RectifiedFlowModel.py) | Training interpolation, masked clean-data objective, and one-step reconstruction |
| [`model/base/models/MMDiT.py`](model/base/models/MMDiT.py) | Symmetric dual-stream Transformer backbone |
| [`runners/FlowMatchingBasedRunners/RFRunner.py`](runners/FlowMatchingBasedRunners/RFRunner.py) | Sliding-window inference |
| [`datasets/PASTISDataset.py`](datasets/PASTISDataset.py) | PASTIS-R loading, temporal alignment, and masking |

## Citation

```bibtex
@article{YUAN2027797,
  title = {OSCAR-RF: A Rectified Flow-inspired framework with a Symmetric Dual-Stream Transformer for multi-modal satellite image time series reconstruction},
  journal = {ISPRS Journal of Photogrammetry and Remote Sensing},
  volume = {243},
  pages = {797-817},
  year = {2027},
  issn = {0924-2716},
  doi = {https://doi.org/10.1016/j.isprsjprs.2026.11.029},
  url = {https://www.sciencedirect.com/science/article/pii/S092427162600585X},
  author = {Yuan Yuan and Ming Zhang and Juncheng Ji and Zeng-Guang Zhou and Ying Yu and Qingshan Liu},
}
```

## Acknowledgments

The PASTIS-R loader builds on the dataset code by Vivien Sainte Fare Garnot. [PASTIS benchmark](https://github.com/VSainteuf/pastis-benchmark)
