# MID-TransNet

Code for **MID-TransNet: Morphology-Invariance-Driven Transfer Network for underwater defect detection**.

MID-TransNet is implemented on the Ultralytics RT-DETR framework. The released model uses the paper-consistent module names:

- `SOMPM`: Sonar-optical Morphological Perception Module
- `MSAMG`: Multi-Scale Aggregated Morphology Generator, implemented in `ultralytics/nn/extra_modules/block.py`
- `MGFI`: Morphology-Guided Feature Integrator, implemented in `ultralytics/nn/extra_modules/block.py`
- `PCAM`: Polarity-aware Convolution-Attention Mixer, implemented in `ultralytics/nn/extra_modules/transformer.py`
- `PLAM`: Polarity-aware Attention Mechanism, implemented in `ultralytics/nn/extra_modules/transformer.py`
- `SAGF`: Spatially-Aware Gating and Feature Fusion, implemented in `ultralytics/nn/extra_modules/transformer.py`
- `SEU`: Semantic Enhancement Unit, implemented in `ultralytics/nn/extra_modules/block.py`

## Repository Layout

```text
MID-TransNet_GitHub/
  configs/
    USODID_sonar.yaml
    USODID_optical.yaml
  tools/
    cross_modal_distribution_analysis.py
    gradcam_cross_modal.py
    jetson_deploy_benchmark.py
  ultralytics/
    cfg/models/rt-detr/MID-TransNet.yaml
    cfg/models/rt-detr/rtdetr-r18.yaml
    nn/extra_modules/block.py
    nn/extra_modules/transformer.py
  train.py
  val.py
  detect.py
  export.py
  requirements.txt
```

## Installation

```bash
conda create -n mid-transnet python=3.10 -y
conda activate mid-transnet
pip install -r requirements.txt
pip install -e .
```

Install a PyTorch build that matches your CUDA version if the default `pip` command does not fit your system.

## Dataset Format

Prepare USODID or a compatible dataset in YOLO detection format:

```text
USODID/
  sonar/
    images/train, images/val, images/test
    labels/train, labels/val, labels/test
  optical/
    images/train, images/val, images/test
    labels/train, labels/val, labels/test
```

Update `path` in:

- `configs/USODID_sonar.yaml`
- `configs/USODID_optical.yaml`

The class order is `crack`, `spalling`, and `hole`.

## Training

Stage 1: sonar-domain pretraining.

```bash
python train.py \
  --model ultralytics/cfg/models/rt-detr/MID-TransNet.yaml \
  --data configs/USODID_sonar.yaml \
  --epochs 300 \
  --batch 4 \
  --imgsz 640 \
  --device 0 \
  --name mid-transnet-sonar
```

Stage 2: optical-domain retraining initialized from the sonar checkpoint.

```bash
python train.py \
  --model ultralytics/cfg/models/rt-detr/MID-TransNet.yaml \
  --data configs/USODID_optical.yaml \
  --weights runs/train/mid-transnet-sonar/weights/best.pt \
  --epochs 300 \
  --batch 4 \
  --imgsz 640 \
  --device 0 \
  --name mid-transnet-optical
```

The default training settings follow the paper: AdamW optimizer, initial learning rate `1.0e-4`, momentum `0.9`, weight decay `1.0e-4`, deterministic seed `0`, and AMP disabled unless `--amp` is set.

## Evaluation

```bash
python val.py \
  --weights runs/train/mid-transnet-optical/weights/best.pt \
  --data configs/USODID_optical.yaml \
  --split test \
  --imgsz 640 \
  --batch 1 \
  --device 0
```

RT-DETR-R18 baseline:

```bash
python train.py \
  --model ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml \
  --data configs/USODID_optical.yaml \
  --epochs 300 \
  --batch 4 \
  --imgsz 640 \
  --device 0 \
  --name rtdetr-r18-baseline
```

## Inference

```bash
python detect.py \
  --weights runs/train/mid-transnet-optical/weights/best.pt \
  --source path/to/images_or_video \
  --conf 0.25 \
  --imgsz 640 \
  --device 0
```

Outputs are saved under `runs/predict/`.

## Export

```bash
python export.py \
  --weights runs/train/mid-transnet-optical/weights/best.pt \
  --format onnx \
  --imgsz 640 \
  --simplify
```

## Analysis Tools

- `tools/cross_modal_distribution_analysis.py`: feature distribution analysis for sonar-optical representations.
- `tools/gradcam_cross_modal.py`: Grad-CAM visualization for paired sonar-optical examples.
- `tools/jetson_deploy_benchmark.py`: inference latency and FPS profiling.

Run each tool with `--help` to see its arguments.

## Notes

This repository contains code and configuration files. Dataset files and trained checkpoints should be placed locally and passed through the command-line arguments above.

The implementation is based on Ultralytics RT-DETR and follows the AGPL-3.0 license terms of the upstream framework.
