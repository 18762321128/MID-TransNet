import argparse
import os
import platform
import subprocess
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch

from ultralytics import RTDETR
from ultralytics.nn.tasks import attempt_load_weights
from ultralytics.utils.torch_utils import model_info, select_device


def run_cmd(cmd):
    try:
        out = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, text=True)
        return out.strip()
    except Exception as exc:
        return f"unavailable ({exc})"


def read_text(path):
    try:
        return Path(path).read_text(errors="ignore").strip("\x00\n ")
    except Exception:
        return "unavailable"


def collect_device_info():
    return {
        "platform": platform.platform(),
        "jetson_model": read_text("/proc/device-tree/model"),
        "l4t_release": run_cmd("cat /etc/nv_tegra_release"),
        "nvidia_l4t_core": run_cmd("dpkg-query --show nvidia-l4t-core"),
        "cuda": run_cmd("nvcc --version | tail -n 1"),
        "tensorrt": run_cmd("dpkg-query --show 'libnvinfer*' | head -n 5"),
        "power_mode": run_cmd("nvpmodel -q | head -n 20"),
    }


def load_torch_model(weights, device, half):
    model = attempt_load_weights(weights=weights, device=device)
    model = model.to(device)
    model.fuse()
    model.eval()
    if half:
        model.half()
    return model


def benchmark_torch(weights, device, imgsz, batch, warmup, testtime, half):
    model = load_torch_model(weights, device, half)
    x = torch.randn(batch, 3, imgsz, imgsz, device=device)
    if half:
        x = x.half()

    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()

        times = []
        for _ in range(testtime):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)

    per_image = np.asarray(times, dtype=np.float64) / batch
    n_l, n_p, n_g, flops = model_info(model, verbose=False)
    return {
        "layers": n_l,
        "parameters": n_p,
        "gradients": n_g,
        "gflops": flops,
        "latency_ms_mean": float(per_image.mean() * 1000),
        "latency_ms_std": float(per_image.std() * 1000),
        "fps": float(1.0 / per_image.mean()),
    }


def export_engine(weights, imgsz, half, workspace):
    model = RTDETR(weights)
    return model.export(format="engine", imgsz=imgsz, half=half, simplify=True, workspace=workspace)


def val_backend(weights, data, imgsz, batch, split):
    model = RTDETR(weights)
    result = model.val(data=data, imgsz=imgsz, batch=batch, split=split)
    speed = result.speed
    total = speed["preprocess"] + speed["inference"] + speed["postprocess"]
    return {
        "preprocess_ms": speed["preprocess"],
        "inference_ms": speed["inference"],
        "postprocess_ms": speed["postprocess"],
        "end_to_end_fps": 1000.0 / total if total > 0 else 0.0,
        "inference_fps": 1000.0 / speed["inference"] if speed["inference"] > 0 else 0.0,
    }


def write_report(path, lines):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", default="")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", default="0")
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--testtime", type=int, default=1000)
    parser.add_argument("--split", default="test")
    parser.add_argument("--half", action="store_true", default=True)
    parser.add_argument("--export-engine", action="store_true")
    parser.add_argument("--workspace", type=int, default=4)
    parser.add_argument("--report", default="runs_jetson/jetson_benchmark_report.txt")
    args = parser.parse_args()

    lines = []
    lines.append("=== Jetson device information ===")
    for key, value in collect_device_info().items():
        lines.append(f"{key}: {value}")

    device = select_device(args.device, batch=args.batch)
    lines.append("\n=== PyTorch forward benchmark ===")
    torch_stats = benchmark_torch(
        args.weights, device, args.imgsz, args.batch, args.warmup, args.testtime, args.half
    )
    for key, value in torch_stats.items():
        lines.append(f"{key}: {value}")

    if args.data:
        lines.append("\n=== PyTorch end-to-end validation speed ===")
        for key, value in val_backend(args.weights, args.data, args.imgsz, args.batch, args.split).items():
            lines.append(f"{key}: {value}")

    if args.export_engine:
        lines.append("\n=== TensorRT export ===")
        engine_path = export_engine(args.weights, args.imgsz, args.half, args.workspace)
        lines.append(f"engine_path: {engine_path}")
        if args.data:
            lines.append("\n=== TensorRT end-to-end validation speed ===")
            for key, value in val_backend(str(engine_path), args.data, args.imgsz, args.batch, args.split).items():
                lines.append(f"{key}: {value}")

    write_report(args.report, lines)
    print("\n".join(lines))
    print(f"\nSaved report to {args.report}")


if __name__ == "__main__":
    main()
