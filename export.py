import argparse
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

from ultralytics import RTDETR


def parse_args():
    parser = argparse.ArgumentParser(description="Export MID-TransNet.")
    parser.add_argument("--weights", required=True, help="trained checkpoint path")
    parser.add_argument("--format", default="onnx", help="export format: onnx, torchscript, engine, etc.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="", help="CUDA device, e.g. 0 or cpu")
    parser.add_argument("--simplify", action="store_true", help="simplify ONNX graph")
    parser.add_argument("--half", action="store_true", help="export with FP16 where supported")
    parser.add_argument("--opset", type=int, default=None, help="ONNX opset")
    return parser.parse_args()


def main():
    args = parse_args()
    model = RTDETR(args.weights)
    export_kwargs = dict(
        format=args.format,
        imgsz=args.imgsz,
        simplify=args.simplify,
        half=args.half,
    )
    if args.device:
        export_kwargs["device"] = args.device
    if args.opset is not None:
        export_kwargs["opset"] = args.opset
    model.export(**export_kwargs)


if __name__ == "__main__":
    main()
