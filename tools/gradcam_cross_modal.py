import argparse
import random
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import RTDETR


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CLASS_NAMES = {0: "crack", 1: "spalling", 2: "hole"}


def list_images(root):
    root = Path(root)
    return sorted([p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS], key=lambda p: p.stem.lower())


def choose_images(sonar_dir, optical_dir, max_pairs, seed, stems=None):
    sonar = list_images(sonar_dir)
    optical = list_images(optical_dir)
    sonar_by_stem = {p.stem: p for p in sonar}
    optical_by_stem = {p.stem: p for p in optical}

    if stems:
        pairs = []
        for stem in stems:
            if stem in sonar_by_stem and stem in optical_by_stem:
                pairs.append((sonar_by_stem[stem], optical_by_stem[stem]))
        return pairs

    common = sorted(set(sonar_by_stem) & set(optical_by_stem))
    rng = random.Random(seed)
    rng.shuffle(common)
    pairs = [(sonar_by_stem[s], optical_by_stem[s]) for s in common[:max_pairs]]

    if len(pairs) < max_pairs:
        rng.shuffle(sonar)
        rng.shuffle(optical)
        existing = {s.stem for s, _ in pairs}
        for s, o in zip(sonar, optical):
            if s.stem in existing:
                continue
            pairs.append((s, o))
            if len(pairs) >= max_pairs:
                break
    return pairs


def read_yolo_class(image_path, labels_root=None):
    label = read_yolo_label(image_path, labels_root)
    return None if label is None else label[0]


def read_yolo_label(image_path, labels_root=None):
    image_path = Path(image_path)
    candidates = []
    if labels_root:
        candidates.append(Path(labels_root) / f"{image_path.stem}.txt")

    parts = list(image_path.parts)
    if "images" in parts:
        idx = parts.index("images")
        parts[idx] = "labels"
        candidates.append(Path(*parts).with_suffix(".txt"))

    for label_path in candidates:
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                cols = line.strip().split()
                if len(cols) >= 5:
                    try:
                        return int(float(cols[0])), [float(v) for v in cols[1:5]]
                    except ValueError:
                        return None
    return None


def xywh_iou(boxes, target_box):
    target = torch.as_tensor(target_box, dtype=boxes.dtype, device=boxes.device).view(1, 4)
    b1_xy1 = boxes[:, :2] - boxes[:, 2:] / 2
    b1_xy2 = boxes[:, :2] + boxes[:, 2:] / 2
    b2_xy1 = target[:, :2] - target[:, 2:] / 2
    b2_xy2 = target[:, :2] + target[:, 2:] / 2
    inter_xy1 = torch.maximum(b1_xy1, b2_xy1)
    inter_xy2 = torch.minimum(b1_xy2, b2_xy2)
    inter = (inter_xy2 - inter_xy1).clamp(min=0).prod(dim=1)
    area1 = boxes[:, 2:].clamp(min=0).prod(dim=1)
    area2 = target[:, 2:].clamp(min=0).prod(dim=1)
    return inter / (area1 + area2 - inter + 1e-7)


def preprocess(path, imgsz):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    return rgb, resized, tensor


def normalize_cam(cam):
    cam = cam - cam.min()
    denom = cam.max()
    if denom > 1e-8:
        cam = cam / denom
    return cam


def overlay_cam(rgb, cam, alpha=0.45):
    cam = cv2.resize(cam, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    heat = np.uint8(255 * normalize_cam(cam))
    heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    overlay = np.uint8((1 - alpha) * rgb + alpha * heat)
    return overlay


def label_to_xyxy(label, shape):
    if label is None:
        return None
    _, (xc, yc, bw, bh) = label
    h, w = shape[:2]
    x1 = int((xc - bw / 2) * w)
    y1 = int((yc - bh / 2) * h)
    x2 = int((xc + bw / 2) * w)
    y2 = int((yc + bh / 2) * h)
    return [max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)]


def draw_box(rgb, label, color=(255, 255, 255)):
    box = label_to_xyxy(label, rgb.shape)
    if box is None:
        return rgb
    out = rgb.copy()
    x1, y1, x2, y2 = box
    thickness = max(2, min(rgb.shape[:2]) // 250)
    cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
    return out


def crop_around_label(rgb, label, pad=1.2):
    box = label_to_xyxy(label, rgb.shape)
    if box is None:
        return rgb
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    bw = max(x2 - x1, 1) * pad
    bh = max(y2 - y1, 1) * pad
    min_w = w * 0.22
    min_h = h * 0.22
    bw = max(bw, min_w)
    bh = max(bh, min_h)
    x1 = int(max(0, cx - bw / 2))
    x2 = int(min(w, cx + bw / 2))
    y1 = int(max(0, cy - bh / 2))
    y2 = int(min(h, cy + bh / 2))
    return rgb[y1:y2, x1:x2]


def resize_panel(rgb, size):
    if size is None:
        return rgb
    return cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR)


class GradCAM:
    def __init__(self, weights, layer_idx, device):
        self.detector = RTDETR(str(weights))
        self.model = self.detector.model.to(device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(True)
        self.device = device
        self.layer_idx = layer_idx
        self.activation = None
        self.gradient = None
        self.handle_fwd = self.model.model[layer_idx].register_forward_hook(self._forward_hook)
        self.handle_bwd = self.model.model[layer_idx].register_full_backward_hook(self._backward_hook)

    def _first_spatial_tensor(self, output):
        if torch.is_tensor(output):
            return output if output.ndim == 4 else None
        if isinstance(output, (list, tuple)):
            for item in output:
                found = self._first_spatial_tensor(item)
                if found is not None:
                    return found
        return None

    def _forward_hook(self, _module, _inputs, output):
        feat = self._first_spatial_tensor(output)
        if feat is None:
            raise RuntimeError(f"Layer {self.layer_idx} did not produce a 4D feature map.")
        self.activation = feat

    def _backward_hook(self, _module, _grad_input, grad_output):
        grad = self._first_spatial_tensor(grad_output)
        self.gradient = grad

    def _target_score(self, output, class_id=None, target_box=None):
        pred = output[0] if isinstance(output, (tuple, list)) else output
        scores = pred[..., 4:]
        if class_id is not None and target_box is not None:
            pred0 = pred[0]
            iou = xywh_iou(pred0[:, :4], target_box)
            idx = int(iou.argmax().detach().cpu())
            return pred0[idx, 4 + class_id], int(class_id)
        if class_id is not None:
            return scores[..., class_id].max(), int(class_id)
        flat_idx = scores.reshape(-1).argmax()
        class_id = int(flat_idx % scores.shape[-1])
        return scores.reshape(-1)[flat_idx], class_id

    def generate(self, image_tensor, class_id=None, target_box=None):
        image_tensor = image_tensor.to(self.device).requires_grad_(True)
        self.model.zero_grad(set_to_none=True)
        self.activation = None
        self.gradient = None
        output = self.model(image_tensor)
        score, pred_class = self._target_score(output, class_id, target_box)
        score.backward(retain_graph=False)
        if self.activation is None or self.gradient is None:
            raise RuntimeError("Failed to collect activation or gradient for Grad-CAM.")
        weights = self.gradient.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activation).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam.squeeze().detach().cpu().numpy()
        return normalize_cam(cam), float(score.detach().cpu()), pred_class

    def close(self):
        self.handle_fwd.remove()
        self.handle_bwd.remove()


def make_grid(items, out_path):
    rows = len(items)
    fig, axes = plt.subplots(rows, 4, figsize=(15.5, 2.7 * rows), dpi=180)
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)
    titles = ["Sonar", "Sonar Grad-CAM", "Optical", "Optical Grad-CAM"]
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=12)
    for r, item in enumerate(items):
        images = [item["sonar_rgb"], item["sonar_overlay"], item["optical_rgb"], item["optical_overlay"]]
        for c, image in enumerate(images):
            axes[r, c].imshow(image)
            axes[r, c].set_aspect("equal")
            axes[r, c].axis("off")
        axes[r, 0].set_ylabel(item["name"], fontsize=10)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate Grad-CAM visualizations for sonar-optical RT-DETR features.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--sonar-dir", required=True)
    parser.add_argument("--optical-dir", required=True)
    parser.add_argument("--out-dir", default="runs_analysis/gradcam_cross_modal")
    parser.add_argument("--layer", type=int, default=35, help="Target feature layer index for Grad-CAM.")
    parser.add_argument("--max-pairs", type=int, default=4)
    parser.add_argument("--stems", default=None, help="Comma-separated image stems to visualize.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--class-id", type=int, default=None)
    parser.add_argument("--class-source", choices=("pred", "label", "label-box"), default="pred")
    parser.add_argument("--sonar-labels", default=None)
    parser.add_argument("--optical-labels", default=None)
    parser.add_argument("--crop-label-pad", type=float, default=0.0)
    parser.add_argument("--draw-label-box", action="store_true")
    parser.add_argument("--panel-size", default=None, help="Resize displayed panels as WIDTHxHEIGHT, e.g. 640x360.")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    panel_size = None
    if args.panel_size:
        w, h = args.panel_size.lower().split("x", 1)
        panel_size = (int(w), int(h))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stems = [s.strip() for s in args.stems.split(",")] if args.stems else None
    pairs = choose_images(args.sonar_dir, args.optical_dir, args.max_pairs, args.seed, stems)
    if not pairs:
        raise RuntimeError("No image pairs found for Grad-CAM.")

    gradcam = GradCAM(args.weights, args.layer, torch.device(args.device))
    rows = []
    try:
        for i, (sonar_path, optical_path) in enumerate(pairs, 1):
            sonar_orig, sonar_resized, sonar_tensor = preprocess(sonar_path, args.imgsz)
            optical_orig, optical_resized, optical_tensor = preprocess(optical_path, args.imgsz)

            target_class = args.class_id
            sonar_box = None
            optical_box = None
            sonar_label_full = read_yolo_label(sonar_path, args.sonar_labels)
            optical_label_full = read_yolo_label(optical_path, args.optical_labels)
            if target_class is None and args.class_source == "label":
                sonar_label = None if sonar_label_full is None else sonar_label_full[0]
                optical_label = None if optical_label_full is None else optical_label_full[0]
                target_class = sonar_label if sonar_label is not None else optical_label
            elif target_class is None and args.class_source == "label-box":
                if sonar_label_full is not None:
                    target_class, sonar_box = sonar_label_full
                if optical_label_full is not None:
                    target_class = target_class if target_class is not None else optical_label_full[0]
                    optical_box = optical_label_full[1]

            sonar_cam, sonar_score, sonar_cls = gradcam.generate(sonar_tensor, target_class, sonar_box)
            optical_cam, optical_score, optical_cls = gradcam.generate(optical_tensor, target_class, optical_box)

            sonar_overlay = overlay_cam(sonar_orig, sonar_cam)
            optical_overlay = overlay_cam(optical_orig, optical_cam)
            if args.draw_label_box:
                sonar_orig = draw_box(sonar_orig, sonar_label_full)
                optical_orig = draw_box(optical_orig, optical_label_full)
                sonar_overlay = draw_box(sonar_overlay, sonar_label_full)
                optical_overlay = draw_box(optical_overlay, optical_label_full)
            if args.crop_label_pad > 0:
                sonar_orig = crop_around_label(sonar_orig, sonar_label_full, args.crop_label_pad)
                sonar_overlay = crop_around_label(sonar_overlay, sonar_label_full, args.crop_label_pad)
                optical_orig = crop_around_label(optical_orig, optical_label_full, args.crop_label_pad)
                optical_overlay = crop_around_label(optical_overlay, optical_label_full, args.crop_label_pad)
            sonar_orig = resize_panel(sonar_orig, panel_size)
            sonar_overlay = resize_panel(sonar_overlay, panel_size)
            optical_orig = resize_panel(optical_orig, panel_size)
            optical_overlay = resize_panel(optical_overlay, panel_size)
            name = sonar_path.stem if sonar_path.stem == optical_path.stem else f"{sonar_path.stem}-{optical_path.stem}"

            cv2.imwrite(str(out_dir / f"{i:02d}_{name}_sonar_gradcam.png"), cv2.cvtColor(sonar_overlay, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(out_dir / f"{i:02d}_{name}_optical_gradcam.png"), cv2.cvtColor(optical_overlay, cv2.COLOR_RGB2BGR))

            rows.append(
                {
                    "name": f"{CLASS_NAMES.get(sonar_cls, 'class ' + str(sonar_cls))}: {name}\nS:{sonar_score:.3f}, O:{optical_score:.3f}",
                    "sonar_rgb": sonar_orig,
                    "sonar_overlay": sonar_overlay,
                    "optical_rgb": optical_orig,
                    "optical_overlay": optical_overlay,
                }
            )
            print(f"{i}: sonar={sonar_path.name} class={sonar_cls} score={sonar_score:.4f}; optical={optical_path.name} class={optical_cls} score={optical_score:.4f}")
    finally:
        gradcam.close()

    grid_path = out_dir / "gradcam_sonar_optical_grid.png"
    make_grid(rows, grid_path)
    print(f"Saved grid: {grid_path}")


if __name__ == "__main__":
    main()
