MID-TransNet
============

Code for MID-TransNet: Morphology-Invariance-Driven Transfer Network for underwater defect detection.

Main files:
- Model yaml: ultralytics/cfg/models/rt-detr/MID-TransNet.yaml
- RT-DETR-R18 baseline yaml: ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml
- Training script: train.py
- Evaluation script: val.py
- Inference script: detect.py
- Export script: export.py
- Dataset examples: configs/USODID_sonar.yaml and configs/USODID_optical.yaml

Module names used in the paper:
- SOMPM: Sonar-optical Morphological Perception Module
- MSAMG: Multi-Scale Aggregated Morphology Generator
- MGFI: Morphology-Guided Feature Integrator
- PCAM: Polarity-aware Convolution-Attention Mixer
- PLAM: Polarity-aware Attention Mechanism
- SAGF: Spatially-Aware Gating and Feature Fusion
- SEU: Semantic Enhancement Unit

Installation:

  conda create -n mid-transnet python=3.10 -y
  conda activate mid-transnet
  pip install -r requirements.txt
  pip install -e .

Dataset layout:

  USODID/
    sonar/
      images/train, images/val, images/test
      labels/train, labels/val, labels/test
    optical/
      images/train, images/val, images/test
      labels/train, labels/val, labels/test

Edit the "path" fields in configs/USODID_sonar.yaml and configs/USODID_optical.yaml before running.

Two-stage training:

1. Sonar-domain pretraining:

  python train.py --model ultralytics/cfg/models/rt-detr/MID-TransNet.yaml --data configs/USODID_sonar.yaml --epochs 300 --batch 4 --imgsz 640 --device 0 --name mid-transnet-sonar

2. Optical-domain retraining with the sonar checkpoint:

  python train.py --model ultralytics/cfg/models/rt-detr/MID-TransNet.yaml --data configs/USODID_optical.yaml --weights runs/train/mid-transnet-sonar/weights/best.pt --epochs 300 --batch 4 --imgsz 640 --device 0 --name mid-transnet-optical

Evaluation:

  python val.py --weights runs/train/mid-transnet-optical/weights/best.pt --data configs/USODID_optical.yaml --split test --imgsz 640 --batch 1 --device 0

Inference:

  python detect.py --weights runs/train/mid-transnet-optical/weights/best.pt --source path/to/images_or_video --conf 0.25 --imgsz 640 --device 0

Export:

  python export.py --weights runs/train/mid-transnet-optical/weights/best.pt --format onnx --imgsz 640 --simplify

Notes:
- The class order is crack, spalling, hole.
- Dataset files and trained checkpoints are not bundled in this code package.
- This implementation is based on Ultralytics RT-DETR and follows the AGPL-3.0 license terms of the upstream framework.
