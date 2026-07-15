import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

from ultralytics import RTDETR


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "ultralytics/cfg/models/rt-detr/MID-TransNet.yaml"
DEFAULT_DATA = ROOT / "configs/USODID_optical.yaml"


def parse_args():
    parser = argparse.ArgumentParser(description="Train MID-TransNet.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="model yaml path")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="dataset yaml path")
    parser.add_argument("--weights", default="", help="optional checkpoint for sonar-to-optical transfer")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="", help="CUDA device, e.g. 0, 0,1, or cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default="mid-transnet")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache", action="store_true", help="cache images during training")
    parser.add_argument("--amp", action="store_true", help="enable automatic mixed precision")
    parser.add_argument("--resume", default="", help="path to last.pt for resume training")
    return parser.parse_args()


def main():
    args = parse_args()
    model = RTDETR(args.model)
    if args.weights:
        model.load(args.weights)

    train_kwargs = dict(
        data=args.data,
        cache=args.cache,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        workers=args.workers,
        project=args.project,
        name=args.name,
        optimizer="AdamW",
        lr0=1.0e-4,
        lrf=1.0,
        momentum=0.9,
        weight_decay=1.0e-4,
        cos_lr=False,
        amp=args.amp,
        seed=args.seed,
        deterministic=True,
    )
    if args.device:
        train_kwargs["device"] = args.device
    if args.resume:
        train_kwargs["resume"] = args.resume

    model.train(**train_kwargs)


if __name__ == "__main__":
    main()
