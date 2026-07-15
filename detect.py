import argparse
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

from ultralytics import RTDETR


def parse_args():
    parser = argparse.ArgumentParser(description="Run MID-TransNet inference.")
    parser.add_argument("--weights", required=True, help="trained checkpoint path")
    parser.add_argument("--source", required=True, help="image, directory, video, or stream source")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="", help="CUDA device, e.g. 0 or cpu")
    parser.add_argument("--project", default="runs/predict")
    parser.add_argument("--name", default="mid-transnet")
    parser.add_argument("--line-width", type=int, default=None)
    parser.add_argument("--save-txt", action="store_true")
    parser.add_argument("--save-conf", action="store_true")
    parser.add_argument("--save-crop", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    model = RTDETR(args.weights)
    predict_kwargs = dict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        project=args.project,
        name=args.name,
        save=True,
        save_txt=args.save_txt,
        save_conf=args.save_conf,
        save_crop=args.save_crop,
    )
    if args.device:
        predict_kwargs["device"] = args.device
    if args.line_width is not None:
        predict_kwargs["line_width"] = args.line_width
    model.predict(**predict_kwargs)


if __name__ == "__main__":
    main()
