#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Inference (training-consistent)
- Matches the training pipeline's preprocessing by default (Resize -> ToTensor, no normalization).
- Reconstructs the classifier head with Dropout+Linear (same as training) so checkpoint weights load cleanly.
- Can optionally switch to the HF processor pipeline with --preprocess hf if desired.
- Tries to infer dropout_rate from checkpoint filename pattern used by training:
  e.g., resnet_best_onTEST_adam_lr1e-4_wd0.0_dr0.2_freezeFalse.pth -> dropout_rate=0.2

Update: adds ConvNeXt V2 (facebook/convnextv2-base-22k-224) support, mirroring Combined_TVT convnext_v2 implementation.
"""

import os
import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
import re

from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
)

# ===============================================================
# Paths (update if needed)
# ===============================================================
DATASET_PRESETS: Dict[str, str] = {
    "PLEX":  "/shared/ssd_16T/jimmychen/AIREADI/PLEX_OCTA_CLIP_CLAHE_224/",
    "DREAM": "/shared/ssd_16T/jimmychen/AIREADI/DREAM_OCTA_CLIP_CLAHE_224/",
    "AIREADI_v3": "/shared/ssd_16T/jimmychen/AIREADI/Dataset_AIREADI_v3/enface_sorted/"
}

LABELS_CSV: Dict[str, str] = {
    "PLEX":  "/shared/ssd_16T/jimmychen/AIREADI/PLEX_OCTA_Test_224_CLIP_CLAHE.csv",
    "DREAM": "/shared/ssd_16T/jimmychen/AIREADI/Dream_OCTA_Test_clean_224_CLIP_CLAHE.csv",
    "AIREADI_v3": "/shared/ssd_16T/jimmychen/AIREADI/combined_df_labs_macula6x6.csv"
}

OUTPUT_DIR = "/shared/ssd_16T/jimmychen/AIREADI/External_CLIP_CLAHE_224/"
os.makedirs(OUTPUT_DIR, exist_ok=True)
# ===============================================================

MODEL_PRESETS: Dict[str, str] = {
    "resnet":       "microsoft/resnet-50",
    "efficientnet": "google/efficientnet-b7",
    "vit":          "google/vit-base-patch16-224",
    # NEW: ConvNeXt V2
    "convnextv2":   "facebook/convnextv2-base-22k-224",
}

SIZE_PER_MODEL: Dict[str, int] = {
    # Match training build_transforms: 224 for these models
    "resnet": 224,
    "efficientnet": 224,
    "vit": 224,
    "convnextv2": 224,
}

def infer_dropout_from_checkpoint_path(ckpt_path: Optional[str]) -> float:
    """Infer dropout rate from the training filename pattern: ..._dr{value}_freeze..."""
    if not ckpt_path:
        return 0.0
    name = os.path.basename(ckpt_path)
    m = re.search(r"_dr([0-9.]+)_freeze", name)
    if m:
        try:
            return float(m.group(1))
        except Exception:
            return 0.0
    return 0.0


def load_labels(csv_path: str) -> Dict[str, int]:
    import pandas as pd
    df = pd.read_csv(csv_path)
    # Accept common column variants
    path_col = next((c for c in df.columns if c.lower() == "path" or c.lower()=="filename"), None)
    label_col = next((c for c in df.columns if c.lower() in ["consensus","quality_label","label"]), None)
    if path_col is None or label_col is None:
        raise ValueError(f"Could not find path/label columns in {csv_path}. Found: {list(df.columns)}")
    # Make absolute + name lookup tables
    by_abs = {os.path.abspath(p): int(lbl) for p, lbl in zip(df[path_col], df[label_col])}
    by_name = {os.path.basename(os.path.abspath(p)): int(lbl) for p, lbl in zip(df[path_col], df[label_col])}
    return {"__by_abs__": by_abs, "__by_name__": by_name}


def lookup_label(path: str, by_abs: Dict[str, int], by_name: Dict[str, int]) -> Optional[int]:
    ap = os.path.abspath(path)
    bn = os.path.basename(ap)
    if ap in by_abs:
        return by_abs[ap]
    if bn in by_name:
        return by_name[bn]
    return None


class InferenceFolderDataset(Dataset):
    def __init__(self, paths: List[str], preprocess: str, model_key: str, processor=None, by_abs=None, by_name=None):
        self.paths = paths
        self.preprocess = preprocess
        self.model_key = model_key
        self.processor = processor
        self.by_abs = by_abs or {}
        self.by_name = by_name or {}

        if preprocess == "training":
            size = SIZE_PER_MODEL.get(model_key, 224)
            # TRAINING-CONSISTENT: Resize -> ToTensor (no normalization)
            self.tf = transforms.Compose([
                transforms.Resize((size, size)),
                transforms.ToTensor(),
            ])
        else:
            self.tf = None  # use HF processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        img = Image.open(path).convert("RGB")
        if self.preprocess == "training":
            pixel_values = self.tf(img)  # (C,H,W) float in [0,1], no norm
        else:
            enc = self.processor(img, return_tensors="pt")
            pixel_values = enc["pixel_values"].squeeze(0)
        label = lookup_label(path, self.by_abs, self.by_name)
        return pixel_values, (label if label is not None else -1), path


def build_file_list(root: str, exts: Tuple[str, ...]) -> List[str]:
    out = []
    for p in Path(root).rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            out.append(str(p.resolve()))
    return sorted(out)


def replace_head_with_dropout(model: nn.Module, dropout_rate: float) -> nn.Module:
    """Match training: replace final classifier with Dropout(dropout_rate)+Linear(2)."""
    def _wrap_linear(in_features: int) -> nn.Module:
        return nn.Sequential(nn.Dropout(dropout_rate), nn.Linear(in_features, 2))

    # Common HF fields
    if hasattr(model, "classifier"):
        head = model.classifier
        if isinstance(head, nn.Linear):
            model.classifier = _wrap_linear(head.in_features)
            return model
        if isinstance(head, nn.Sequential):
            # replace the last Linear in the seq with Dropout+Linear
            seq = list(head.children())
            for i in range(len(seq)-1, -1, -1):
                if isinstance(seq[i], nn.Linear):
                    in_feat = seq[i].in_features
                    seq[i] = _wrap_linear(in_feat)
                    model.classifier = nn.Sequential(*seq)
                    return model
        # unrecognized classifier type -> just replace entirely if possible
        in_feat = getattr(head, "in_features", None)
        if isinstance(in_feat, int):
            model.classifier = _wrap_linear(in_feat)
            return model

    # Fallback common names
    for name in ("score", "fc", "head"):
        h = getattr(model, name, None)
        if isinstance(h, nn.Linear):
            setattr(model, name, _wrap_linear(h.in_features))
            return model

    # If we reach here, try best-effort add a small head
    # (this should be rare for the listed model presets)
    return nn.Sequential(model, nn.Dropout(dropout_rate), nn.Linear(1000, 2))


def configure_model(hf_model_id: str, dropout_rate: float) -> nn.Module:
    model = AutoModelForImageClassification.from_pretrained(hf_model_id)
    model = replace_head_with_dropout(model, dropout_rate)
    return model


def main():
    parser = argparse.ArgumentParser(description="Inference (training-consistent) with ConvNeXt V2 support")
    parser.add_argument("--dataset_choice", type=str, choices=["PLEX", "DREAM", "AIREADI_v3"], required=True)
    parser.add_argument("--model", type=str, choices=["resnet", "efficientnet", "vit", "convnextv2"], required=True)
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained state_dict (.pth)")
    parser.add_argument("--preprocess", type=str, choices=["training", "hf"], default="training",
                        help="training: Resize+ToTensor (no norm). hf: AutoImageProcessor normalization/crop.")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--exts", type=str, nargs="+", default=[".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"])
    args = parser.parse_args()

    device = torch.device(args.device)

    # Resolve dataset paths and labels
    root = DATASET_PRESETS[args.dataset_choice]
    labels_csv = LABELS_CSV[args.dataset_choice]
    paths = build_file_list(root, tuple(x.lower() for x in args.exts))

    # Build label lookup
    lbl = load_labels(labels_csv)
    by_abs, by_name = lbl["__by_abs__"], lbl["__by_name__"]

    # Figure model + processor
    hf_model_id = MODEL_PRESETS[args.model]
    # Infer dropout from checkpoint filename, fallback 0.0
    inferred_dr = infer_dropout_from_checkpoint_path(args.checkpoint)
    dropout_rate = inferred_dr if inferred_dr is not None else 0.0

    model = configure_model(hf_model_id, dropout_rate).to(device)

    if args.preprocess == "hf":
        processor = AutoImageProcessor.from_pretrained(hf_model_id)
    else:
        processor = None  # not used in training-style path

    # Load checkpoint strictly now that head matches structure
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if isinstance(state, dict) and any(k.startswith("module.") for k in state.keys()):
            # strip potential DDP prefix
            state = {k.replace("module.", "", 1): v for k, v in state.items()}
        missing, unexpected = model.load_state_dict(state, strict=True)
        # strict=True should not return missing/unexpected; if it does, print diagnostics:
        if missing or unexpected:
            print(f"⚠️ strict=True load had issues. Missing: {missing} | Unexpected: {unexpected}")

    model.eval()

    # Data loader
    ds = InferenceFolderDataset(paths, args.preprocess, args.model, processor, by_abs, by_name)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    # Inference
    all_paths, all_probs, all_preds, all_labels = [], [], [], []
    with torch.no_grad():
        for xb, yb, pb in dl:
            xb = xb.to(device, non_blocking=True)
            out = model(xb)
            logits = out.logits if hasattr(out, "logits") else out
            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = logits.argmax(dim=1)

            all_paths.extend(pb)
            all_probs.extend(probs.detach().cpu().tolist())
            all_preds.extend(preds.detach().cpu().tolist())
            all_labels.extend(yb.detach().cpu().tolist())

    # Output files (include checkpoint basename so hyperparams encoded in filename carry over)
    base = f"{args.dataset_choice}_{args.model}_{args.preprocess}"
    if args.checkpoint:
        base += f"_{os.path.splitext(os.path.basename(args.checkpoint))[0]}"
    raw_path = os.path.join(OUTPUT_DIR, base + "_raw_preds.csv")
    metrics_path = os.path.join(OUTPUT_DIR, base + "_metrics.json")

    import pandas as pd
    raw_df = pd.DataFrame({
        "path": all_paths,
        "Quality_Label": [None if v == -1 else int(v) for v in all_labels],
        "pred": all_preds,
        "prob_class_1": all_probs,
    })
    raw_df.to_csv(raw_path, index=False)
    print(f"✅ Wrote raw predictions: {raw_path}")

    # Metrics JSON (only for labeled rows)
    labeled = raw_df.dropna(subset=["Quality_Label"]).copy()
    metrics = {
        "dataset": args.dataset_choice,
        "hf_model_id": hf_model_id,
        "checkpoint": os.path.basename(args.checkpoint) if args.checkpoint else None,
        "labels_csv": os.path.abspath(labels_csv),
        "n_images": len(raw_df),
        "n_labeled": int(labeled.shape[0]),
        "threshold": 0.5,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "preprocess": args.preprocess,
        "dropout_rate": dropout_rate,
    }

    if labeled.shape[0] > 0:
        from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score
        y_true = labeled["Quality_Label"].astype(int).values
        y_pred = labeled["pred"].astype(int).values
        y_prob = labeled["prob_class_1"].astype(float).values

        try:
            metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
        except Exception:
            metrics["accuracy"] = None
        try:
            metrics["f1"] = float(f1_score(y_true, y_pred))
        except Exception:
            metrics["f1"] = None
        try:
            metrics["auroc"] = float(roc_auc_score(y_true, y_prob))
        except Exception:
            metrics["auroc"] = None
        try:
            metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
        except Exception:
            metrics["pr_auc"] = None
    else:
        metrics.update({"accuracy": None, "f1": None, "auroc": None, "pr_auc": None})

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"✅ Wrote metrics: {metrics_path}")
    print("Done.")


if __name__ == "__main__":
    main()
