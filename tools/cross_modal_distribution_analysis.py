import argparse
import csv
import math
import random
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from ultralytics import RTDETR


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_layers(text):
    layers = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            idx, name = item.split(":", 1)
            layers.append((int(idx), name.strip()))
        else:
            layers.append((int(item), f"layer{item}"))
    return layers


def list_images(root, max_images, seed):
    root = Path(root)
    files = [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS]
    files = sorted(files, key=lambda p: p.as_posix().lower())
    rng = random.Random(seed)
    rng.shuffle(files)
    if max_images and max_images > 0:
        files = files[:max_images]
    return files


def read_yolo_class(image_path, labels_root=None):
    image_path = Path(image_path)
    candidates = []
    if labels_root:
        candidates.append(Path(labels_root) / f"{image_path.stem}.txt")
    parts = list(image_path.parts)
    if "images" in parts:
        idx = parts.index("images")
        parts[idx] = "labels"
        candidates.append(Path(*parts).with_suffix(".txt"))
    if "dimages" in parts:
        idx = parts.index("dimages")
        parts[idx] = "dlabels"
        candidates.append(Path(*parts).with_suffix(".txt"))

    for label_path in candidates:
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                cols = line.strip().split()
                if cols:
                    try:
                        return int(float(cols[0]))
                    except ValueError:
                        return -1
    return -1


def preprocess_image(path, imgsz):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    image = image.astype(np.float32) / 255.0
    image = np.transpose(image, (2, 0, 1))
    return torch.from_numpy(image)


def pooled_feature(output):
    if isinstance(output, (list, tuple)):
        tensors = [x for x in output if torch.is_tensor(x)]
        if not tensors:
            return None
        output = tensors[0]
    if not torch.is_tensor(output):
        return None
    if output.ndim == 4:
        return F.adaptive_avg_pool2d(output, 1).flatten(1)
    if output.ndim == 3:
        return output.mean(dim=1)
    if output.ndim == 2:
        return output
    return output.flatten(1)


class FeatureExtractor:
    def __init__(self, weights, layers, device):
        self.detector = RTDETR(str(weights))
        self.model = self.detector.model.to(device).eval()
        self.layers = layers
        self.device = device
        self.features = {}
        self.handles = []

        modules = self.model.model
        for idx, name in layers:
            if idx < 0 or idx >= len(modules):
                raise ValueError(f"Layer index {idx} is out of range 0-{len(modules) - 1}")
            self.handles.append(modules[idx].register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def fn(_module, _inputs, output):
            feat = pooled_feature(output)
            if feat is not None:
                self.features[name] = feat.detach().cpu()

        return fn

    @torch.no_grad()
    def extract(self, image_paths, imgsz=640, batch_size=8):
        collected = {name: [] for _, name in self.layers}
        valid_paths = []
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            batch = torch.stack([preprocess_image(p, imgsz) for p in batch_paths]).to(self.device)
            self.features = {}
            _ = self.model(batch)
            for _, name in self.layers:
                if name not in self.features:
                    raise RuntimeError(f"No feature captured for layer '{name}'.")
                collected[name].append(self.features[name])
            valid_paths.extend(batch_paths)
        return {k: torch.cat(v, dim=0).numpy() for k, v in collected.items()}, valid_paths

    def close(self):
        for handle in self.handles:
            handle.remove()


def linear_mmd(x, y):
    return float(np.sum((x.mean(axis=0) - y.mean(axis=0)) ** 2))


def rbf_mmd(x, y, max_points=256):
    n = min(len(x), len(y), max_points)
    x = x[:n]
    y = y[:n]
    z = np.vstack([x, y])
    sq = np.sum((z[:, None, :] - z[None, :, :]) ** 2, axis=-1)
    vals = sq[np.triu_indices_from(sq, k=1)]
    sigma2 = np.median(vals[vals > 0])
    if not np.isfinite(sigma2) or sigma2 <= 0:
        sigma2 = 1.0
    kxx = np.exp(-np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=-1) / (2 * sigma2))
    kyy = np.exp(-np.sum((y[:, None, :] - y[None, :, :]) ** 2, axis=-1) / (2 * sigma2))
    kxy = np.exp(-np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1) / (2 * sigma2))
    return float(kxx.mean() + kyy.mean() - 2 * kxy.mean())


def save_tsne(layer_name, sonar, optical, sonar_cls, optical_cls, out_dir, seed):
    x = np.vstack([sonar, optical])
    n = len(x)
    perplexity = max(5, min(30, (n - 1) // 3))
    emb = TSNE(n_components=2, perplexity=perplexity, init="pca", learning_rate="auto", random_state=seed).fit_transform(x)

    domains = np.array(["Sonar"] * len(sonar) + ["Optical"] * len(optical))
    classes = np.array(sonar_cls + optical_cls)

    plt.figure(figsize=(7.2, 5.8), dpi=180)
    markers = {0: "o", 1: "s", 2: "^", 3: "D", -1: "x"}
    colors = {"Sonar": "#1f77b4", "Optical": "#d62728"}
    for domain in ["Sonar", "Optical"]:
        for cls in sorted(set(classes.tolist())):
            mask = (domains == domain) & (classes == cls)
            if not np.any(mask):
                continue
            label = f"{domain}, class {cls}" if cls >= 0 else f"{domain}, unlabeled"
            plt.scatter(
                emb[mask, 0],
                emb[mask, 1],
                s=22,
                c=colors[domain],
                marker=markers.get(int(cls), "o"),
                alpha=0.72,
                linewidths=0.35,
                edgecolors="white",
                label=label,
            )
    plt.title(f"t-SNE feature distribution: {layer_name}")
    plt.xlabel("t-SNE dimension 1")
    plt.ylabel("t-SNE dimension 2")
    plt.grid(True, linestyle="--", linewidth=0.4, alpha=0.35)
    plt.legend(fontsize=7, ncol=2, frameon=True)
    plt.tight_layout()
    path = out_dir / f"tsne_{layer_name}.png"
    plt.savefig(path)
    plt.close()
    return path


def write_latex_table(rows, path):
    with path.open("w", encoding="utf-8") as f:
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{Cross-modal distribution discrepancy measured by MMD. Lower values indicate better sonar-optical feature alignment.}\n")
        f.write("\\label{tab:mmd_distribution_matching}\n")
        f.write("\\begin{tabular}{lcc}\n")
        f.write("\\toprule\n")
        f.write("Feature stage & Linear MMD$\\downarrow$ & RBF MMD$\\downarrow$ \\\\\n")
        f.write("\\midrule\n")
        for row in rows:
            f.write(f"{row['stage']} & {row['linear_mmd']:.6f} & {row['rbf_mmd']:.6f} \\\\\n")
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")


def joint_standardize(sonar, optical):
    merged = np.vstack([sonar, optical])
    merged = StandardScaler().fit_transform(merged)
    return merged[: len(sonar)], merged[len(sonar) :]


def main():
    parser = argparse.ArgumentParser(description="MMD and t-SNE analysis for sonar-optical feature alignment.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--sonar-dir", required=True)
    parser.add_argument("--optical-dir", required=True)
    parser.add_argument("--sonar-labels", default=None)
    parser.add_argument("--optical-labels", default=None)
    parser.add_argument("--out-dir", default="runs_analysis/cross_modal_distribution")
    parser.add_argument("--layers", default="9:Backbone,14:SOMPM,16:PCAM,35:Fusion")
    parser.add_argument("--max-images", type=int, default=120)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    layers = parse_layers(args.layers)
    sonar_paths = list_images(args.sonar_dir, args.max_images, args.seed)
    optical_paths = list_images(args.optical_dir, args.max_images, args.seed)
    n = min(len(sonar_paths), len(optical_paths))
    if n < 5:
        raise RuntimeError("Need at least 5 images from each modality for t-SNE/MMD analysis.")
    sonar_paths = sonar_paths[:n]
    optical_paths = optical_paths[:n]

    print(f"Using {n} sonar images from {args.sonar_dir}")
    print(f"Using {n} optical images from {args.optical_dir}")
    print(f"Layers: {layers}")
    print(f"Device: {args.device}")

    extractor = FeatureExtractor(args.weights, layers, torch.device(args.device))
    try:
        sonar_features, sonar_paths = extractor.extract(sonar_paths, args.imgsz, args.batch)
        optical_features, optical_paths = extractor.extract(optical_paths, args.imgsz, args.batch)
    finally:
        extractor.close()

    sonar_cls = [read_yolo_class(p, args.sonar_labels) for p in sonar_paths]
    optical_cls = [read_yolo_class(p, args.optical_labels) for p in optical_paths]

    rows = []
    for _, name in layers:
        sx, ox = joint_standardize(sonar_features[name], optical_features[name])
        rows.append({"stage": name, "linear_mmd": linear_mmd(sx, ox), "rbf_mmd": rbf_mmd(sx, ox)})
        tsne_path = save_tsne(name, sx, ox, sonar_cls, optical_cls, out_dir, args.seed)
        print(f"Saved {tsne_path}")

    csv_path = out_dir / "mmd_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["stage", "linear_mmd", "rbf_mmd"])
        writer.writeheader()
        writer.writerows(rows)

    tex_path = out_dir / "mmd_table.tex"
    write_latex_table(rows, tex_path)

    np.savez_compressed(
        out_dir / "features_for_reproducibility.npz",
        **{f"sonar_{k}": v for k, v in sonar_features.items()},
        **{f"optical_{k}": v for k, v in optical_features.items()},
    )

    print("\nMMD results")
    print("stage,linear_mmd,rbf_mmd")
    for row in rows:
        print(f"{row['stage']},{row['linear_mmd']:.6f},{row['rbf_mmd']:.6f}")
    print(f"\nSaved CSV: {csv_path}")
    print(f"Saved LaTeX table: {tex_path}")


if __name__ == "__main__":
    main()
