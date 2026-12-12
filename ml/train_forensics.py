"""
TruthCode v2 — Dual-Branch Forensic Classifier (RGB + Error Level Analysis)
Trains a 3-class model: 0=Authentic, 1=Morphed/Tampered, 2=AI-Generated
Datasets: CASIA v2.0 (Authentic & Tampered) + CIFAKE (Real & AI-Generated)
Exports: truthcode_forensic_v2.onnx + metrics.json
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import random
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageChops, ImageEnhance
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

CLASSES = ["Authentic", "Morphed / Tampered", "AI-Generated"]
IMG_SIZE = 224
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_ela_pil(img: Image.Image, quality: int = 90, scale: float = 15.0) -> Image.Image:
    rgb = img.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    recompressed = Image.open(buf).convert("RGB")
    diff = ImageChops.difference(rgb, recompressed)
    extrema = diff.getextrema()
    max_diff = max([ex[1] for ex in extrema] + [1])
    factor = min(255.0 / max_diff, scale)
    return ImageEnhance.Brightness(diff).enhance(factor)


class ForensicDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, int]], augment: bool = False) -> None:
        self.samples = samples
        self.augment = augment
        self.rgb_tf = transforms.Compose(
            [
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.RandomHorizontalFlip() if augment else transforms.Lambda(lambda x: x),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.ela_tf = transforms.Compose(
            [
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            ela = compute_ela_pil(rgb)
        return self.rgb_tf(rgb), self.ela_tf(ela), torch.tensor(label, dtype=torch.long)


class DualBranchForensicNet(nn.Module):
    """Dual EfficientNet-B0 encoders fusing spatial RGB cues with JPEG ELA residuals."""

    def __init__(self, num_classes: int = 3, pretrained: bool = True) -> None:
        super().__init__()
        self.rgb_backbone = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=0)
        self.ela_backbone = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=0)
        feat_dim = self.rgb_backbone.num_features + self.ela_backbone.num_features
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, rgb: torch.Tensor, ela: torch.Tensor) -> torch.Tensor:
        f_rgb = self.rgb_backbone(rgb)
        f_ela = self.ela_backbone(ela)
        return self.classifier(torch.cat([f_rgb, f_ela], dim=1))


def collect_samples(
    casia_au_dir: Path,
    casia_tp_dir: Path,
    cifake_real_dir: Path,
    cifake_fake_dir: Path,
    max_per_source: int = 3000,
) -> List[Tuple[str, int]]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif"}

    def gather(folder: Path, limit: int) -> List[str]:
        if not folder.exists():
            return []
        files = [str(p) for p in folder.rglob("*") if p.suffix.lower() in exts]
        random.shuffle(files)
        return files[:limit]

    au = gather(casia_au_dir, max_per_source // 2) + gather(cifake_real_dir, max_per_source // 2)
    tp = gather(casia_tp_dir, max_per_source)
    ai = gather(cifake_fake_dir, max_per_source)

    samples = [(p, 0) for p in au] + [(p, 1) for p in tp] + [(p, 2) for p in ai]
    random.shuffle(samples)
    return samples


def train_and_export(
    samples: List[Tuple[str, int]],
    output_dir: Path,
    epochs: int = 5,
    batch_size: int = 64,
    lr: float = 3e-4,
) -> Dict:
    set_seed()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Total samples: {len(samples)} | Batch size: {batch_size}")

    labels = [s[1] for s in samples]
    train_s, temp_s = train_test_split(samples, test_size=0.3, stratify=labels, random_state=SEED)
    temp_labels = [s[1] for s in temp_s]
    val_s, test_s = train_test_split(temp_s, test_size=0.5, stratify=temp_labels, random_state=SEED)

    pin = device.type == "cuda"
    train_loader = DataLoader(ForensicDataset(train_s, augment=True), batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=pin)
    val_loader = DataLoader(ForensicDataset(val_s, augment=False), batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=pin)
    test_loader = DataLoader(ForensicDataset(test_s, augment=False), batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=pin)

    model = DualBranchForensicNet(num_classes=3, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history = []
    best_val_acc = 0.0
    best_ckpt = output_dir / "best_model.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=True)
        for rgb, ela, y in pbar:
            rgb, ela, y = rgb.to(device, non_blocking=True), ela.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(rgb, ela)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += loss.item() * y.size(0)
            tr_correct += (logits.argmax(dim=1) == y).sum().item()
            tr_total += y.size(0)
            pbar.set_postfix(acc=f"{tr_correct / max(1, tr_total):.3f}")
        scheduler.step()

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for rgb, ela, y in val_loader:
                rgb, ela, y = rgb.to(device), ela.to(device), y.to(device)
                logits = model(rgb, ela)
                val_correct += (logits.argmax(dim=1) == y).sum().item()
                val_total += y.size(0)

        tr_acc = tr_correct / max(1, tr_total)
        val_acc = val_correct / max(1, val_total)
        history.append({"epoch": epoch, "train_loss": round(tr_loss / max(1, tr_total), 4), "train_acc": round(tr_acc, 4), "val_acc": round(val_acc, 4)})
        print(f"Epoch {epoch}/{epochs} — train_acc={tr_acc:.4f} val_acc={val_acc:.4f}")
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_ckpt)

    # Evaluate on held-out test set
    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for rgb, ela, y in test_loader:
            logits = model(rgb.to(device), ela.to(device))
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())
            y_true.extend(y.tolist())

    report = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True)
    cm = confusion_matrix(y_true, y_pred).tolist()

    # Export self-contained single-file ONNX (no external .data sidecar)
    import onnx

    model_cpu = model.to("cpu").eval()
    dummy_rgb = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    dummy_ela = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    onnx_path = output_dir / "truthcode_forensic_v2.onnx"
    torch.onnx.export(
        model_cpu,
        (dummy_rgb, dummy_ela),
        str(onnx_path),
        input_names=["rgb", "ela"],
        output_names=["logits"],
        dynamic_axes={"rgb": {0: "batch"}, "ela": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    onnx_model = onnx.load(str(onnx_path), load_external_data=True)
    onnx.save_model(onnx_model, str(onnx_path), save_as_external_data=False)

    metrics = {
        "model_name": "Dual-Branch EfficientNet-B0 (RGB + ELA)",
        "classes": CLASSES,
        "test_samples": len(y_true),
        "accuracy": round(report["accuracy"], 4),
        "macro_f1": round(report["macro avg"]["f1-score"], 4),
        "per_class": {c: {k: round(v, 4) for k, v in report[c].items() if k != "support"} | {"support": int(report[c]["support"])} for c in CLASSES},
        "confusion_matrix": cm,
        "history": history,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Exported ONNX to {onnx_path} and metrics to {output_dir / 'metrics.json'}")
    return metrics
