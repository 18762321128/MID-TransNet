import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

from ultralytics import RTDETR


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "configs/USODID_optical.yaml"


def parse_args():
    parser = argparse.ArgumentParser(description="Validate MID-TransNet.")
    parser.add_argument("--weights", required=True, help="trained checkpoint path, e.g. runs/train/mid-transnet/weights/best.pt")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="dataset yaml path")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="", help="CUDA device, e.g. 0 or cpu")
    parser.add_argument("--project", default="runs/val")
    parser.add_argument("--name", default="mid-transnet")
    parser.add_argument("--save-json", action="store_true", help="save COCO-style json if supported by the dataset")
    return parser.parse_args()


def main():
    args = parse_args()
    model = RTDETR(args.weights)
    val_kwargs = dict(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        save_json=args.save_json,
    )
    if args.device:
        val_kwargs["device"] = args.device
    model.val(**val_kwargs)


if __name__ == "__main__":
    main()
