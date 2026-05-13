# Combined_TVT_v3_with_ConvNeXtV2.py (adds ConvNeXt V2 option)
# Based on your Combined_TVT_v2.py

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_curve,
    auc,
    f1_score,
    accuracy_score,
)
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    ViTMAEModel,
    ViTImageProcessor,
)
import itertools
import os
import argparse
import json
from typing import List, Dict, Any
import copy
import numpy as np

# ==============================================================
# Manually set your output directories here
# ==============================================================
MODEL_DIR = "/shared/ssd_16T/jimmychen/AIREADI/Models"
VAL_METRICS_DIR = "/shared/ssd_16T/jimmychen/AIREADI/ValMetrics"
TEST_METRICS_DIR = "/shared/ssd_16T/jimmychen/AIREADI/TestMetrics"

# Ensure they exist
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(VAL_METRICS_DIR, exist_ok=True)
os.makedirs(TEST_METRICS_DIR, exist_ok=True)

# ==============================================================
# Helpers
# ==============================================================
def get_logits(model, images: torch.Tensor) -> torch.Tensor:
    """Return raw logits regardless of HF model output wrapper."""
    out = model(images)
    return out.logits if hasattr(out, "logits") else out


class CustomDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        image_path = self.df.loc[idx, "path"]
        label = int(self.df.loc[idx, "Consensus"])  # binary
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)
        return image, label, image_path


class ViTMAEClassifier(nn.Module):
    def __init__(self, backbone, num_classes: int = 2, dropout_rate: float = 0.0):
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(backbone.config.hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(pixel_values=x)
        cls_token = outputs.last_hidden_state[:, 0]
        cls_token = self.dropout(cls_token)
        return self.classifier(cls_token)


def _replace_linear_head(head_module: nn.Module, num_classes: int, dropout_rate: float):
    """Replace a Linear or Sequential(..., Linear) head with Dropout + Linear."""
    if isinstance(head_module, nn.Sequential):
        # Replace last Linear but keep preceding layers
        seq = list(head_module.children())
        # find last Linear
        for i in range(len(seq) - 1, -1, -1):
            if isinstance(seq[i], nn.Linear):
                in_features = seq[i].in_features
                seq[i] = nn.Sequential(nn.Dropout(dropout_rate), nn.Linear(in_features, num_classes))
                return nn.Sequential(*seq)
        # If no Linear found, just append a new head
        return nn.Sequential(*seq, nn.Dropout(dropout_rate), nn.Linear(seq[-1].out_features if hasattr(seq[-1], "out_features") else 768, num_classes))
    elif isinstance(head_module, nn.Linear):
        in_features = head_module.in_features
        return nn.Sequential(nn.Dropout(dropout_rate), nn.Linear(in_features, num_classes))
    else:
        # Unknown structure; try to wrap it
        out_feats = getattr(head_module, "out_features", 768)
        return nn.Sequential(head_module, nn.Dropout(dropout_rate), nn.Linear(out_feats, num_classes))


def load_model(model_key: str, device: torch.device, dropout_rate: float = 0.0):
    """Create model + processor with our binary head."""
    if model_key == "vit-mae":
        backbone = ViTMAEModel.from_pretrained("facebook/vit-mae-base")
        model = ViTMAEClassifier(backbone, dropout_rate=dropout_rate)
        processor = ViTImageProcessor.from_pretrained("facebook/vit-mae-base")
    else:
        hf_map = {
            "resnet": "microsoft/resnet-50",
            "efficientnet": "google/efficientnet-b7",
            "vit": "google/vit-base-patch16-224",
            "swintv2": "microsoft/swinv2-base-patch4-window8-256",
            "deit": "facebook/deit-base-patch16-224",
            # ---------------- NEW ----------------
            # Default ConvNeXt V2 backbone (change here if you prefer tiny/large/etc.)
            "convnextv2": "facebook/convnextv2-base-22k-224",
        }
        hf_id = hf_map[model_key]
        model = AutoModelForImageClassification.from_pretrained(hf_id)

        # Replace classifier for binary classification + dropout
        if hasattr(model, "classifier"):
            model.classifier = _replace_linear_head(model.classifier, num_classes=2, dropout_rate=dropout_rate)

        # If it's a distilled DeiT variant class, also replace this extra head
        if hasattr(model, "distillation_classifier") and isinstance(model.distillation_classifier, nn.Module):
            model.distillation_classifier = _replace_linear_head(
                model.distillation_classifier, num_classes=2, dropout_rate=dropout_rate
            )

        processor = AutoImageProcessor.from_pretrained(hf_id)

    model.to(device)
    return model, processor


def maybe_freeze(model: nn.Module, model_key: str, freeze_backbone: bool) -> None:
    if not freeze_backbone:
        return
    # For ViT-MAE wrapper
    if model_key == "vit-mae":
        for p in model.backbone.parameters():
            p.requires_grad = False
        for p in model.classifier.parameters():
            p.requires_grad = True
        return

    # For DeiT, ensure both heads remain trainable if present
    if model_key == "deit":
        for name, p in model.named_parameters():
            if ("classifier" not in name) and ("distillation_classifier" not in name):
                p.requires_grad = False
        if hasattr(model, "classifier"):
            for p in model.classifier.parameters():
                p.requires_grad = True
        if hasattr(model, "distillation_classifier"):
            for p in model.distillation_classifier.parameters():
                p.requires_grad = True
        return

    # For other HF models (ResNet/EfficientNet/ViT/Swin/ConvNeXtV2): freeze everything except classifier
    for name, p in model.named_parameters():
        if "classifier" not in name:
            p.requires_grad = False
    if hasattr(model, "classifier"):
        for p in model.classifier.parameters():
            p.requires_grad = True


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_preds: List[int] = []
    all_probs: List[float] = []
    all_labels: List[int] = []
    all_paths: List[str] = []
    with torch.no_grad():
        for images, labels, paths in loader:
            images, labels = images.to(device), labels.to(device)
            logits = get_logits(model, images)
            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_paths.extend(paths)
    return all_labels, all_preds, all_probs, all_paths


def compute_metrics(y_true: List[int], y_pred: List[int], y_prob: List[float]) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    metrics["accuracy"] = accuracy_score(y_true, y_pred)
    metrics["f1"] = f1_score(y_true, y_pred)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    metrics["pr_auc"] = auc(rec, prec)
    if len(set(y_true)) == 2:
        metrics["auroc"] = roc_auc_score(y_true, y_prob)
    else:
        metrics["auroc"] = float("nan")
    return metrics


def build_transforms(model_key: str):
    size = 256 if model_key == "swintv2" else 224  # ConvNeXtV2 uses 224 by default here
    train_tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(),
        transforms.ToTensor(),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ])
    return train_tf, val_tf


def train_with_early_stopping(model: nn.Module,
                              train_loader: DataLoader,
                              val_loader: DataLoader,
                              device: torch.device,
                              optimizer: optim.Optimizer,
                              epochs: int = 50,
                              patience: int = 10):
    """Train and early-stop on *validation* (AUROC preferred; falls back to accuracy).
    Returns model loaded with best-val weights and the final validation bundle.
    """
    criterion = nn.CrossEntropyLoss()

    best_state = copy.deepcopy(model.state_dict())
    best_val_score = -float("inf")  # score used for early stopping
    epochs_no_improve = 0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = get_logits(model, images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)

        # Validate each epoch
        val_true, val_pred, val_prob, _ = evaluate(model, val_loader, device)
        val_metrics = compute_metrics(val_true, val_pred, val_prob)
        score = val_metrics["auroc"] if not np.isnan(val_metrics["auroc"]) else val_metrics["accuracy"]

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val AUROC: {val_metrics['auroc']:.4f} Acc: {val_metrics['accuracy']:.4f}"
        )

        if score > best_val_score:
            best_val_score = score
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # Load best-val weights and compute final val metrics
    model.load_state_dict(best_state)
    val_true, val_pred, val_prob, _ = evaluate(model, val_loader, device)
    val_bundle = {
        "y_true": val_true,
        "y_pred": val_pred,
        "y_prob": val_prob,
        "metrics": compute_metrics(val_true, val_pred, val_prob),
    }
    return model, val_bundle


# ==============================================================
# Main search: select BEST MODEL BY **TEST** AUROC
# ==============================================================

def run_search(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    assert args.model in {"resnet", "efficientnet", "vit", "swintv2", "vit-mae", "deit", "convnextv2"}

    # Load CSV & splits
    df = pd.read_csv(args.dataset)
    df_train = df[df["recommended_split"].str.lower() == "train"]
    df_val = df[df["recommended_split"].str.lower() == "val"]
    df_test = df[df["recommended_split"].str.lower() == "test"]

    # Dataloaders
    train_tf, val_tf = build_transforms(args.model)
    train_loader = DataLoader(CustomDataset(df_train, train_tf), batch_size=8, shuffle=True, num_workers=1)
    val_loader = DataLoader(CustomDataset(df_val, val_tf), batch_size=8, shuffle=False, num_workers=1)
    test_loader = DataLoader(CustomDataset(df_test, val_tf), batch_size=8, shuffle=False, num_workers=1)

    print("Loaded data & transforms")

    # Param grid
    param_grid = {
        "learning_rate": [1e-4, 1e-5, 1e-6],
        "optimizer": ["adam", "adamw", "sgd"],
        "weight_decay": [0.0, 1e-4],
        "dropout_rate": [0.0, 0.2, 0.5],
        "freeze_backbone": [False, True],
    }

    combinations = list(itertools.product(*param_grid.values()))

    EPOCHS = 100
    PATIENCE = 10

    best_test_score = -float("inf")
    best_model_state = None
    best_params = None
    best_val_bundle = None
    best_test_bundle = None

    for lr, opt_name, wd, dr, freeze in combinations:
        print("\n=== Hyperparams ===")
        print(
            f"lr={lr} | opt={opt_name} | wd={wd} | dropout={dr} | freeze_backbone={freeze}"
        )

        # Build model
        model, _ = load_model(args.model, device, dropout_rate=dr)
        maybe_freeze(model, args.model, freeze)

        # Optimizer on trainable params
        params = filter(lambda p: p.requires_grad, model.parameters())
        if opt_name == "adam":
            optimizer = optim.Adam(params, lr=lr, weight_decay=wd)
        elif opt_name == "adamw":
            optimizer = optim.AdamW(params, lr=lr, weight_decay=wd)
        elif opt_name == "sgd":
            optimizer = optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)
        else:
            raise ValueError(f"Unknown optimizer {opt_name}")

        # Train with early stopping on VAL
        model, val_bundle = train_with_early_stopping(
            model, train_loader, val_loader, device, optimizer,
            epochs=EPOCHS, patience=PATIENCE
        )

        # Evaluate on TEST
        test_true, test_pred, test_prob, test_paths = evaluate(model, test_loader, device)
        test_metrics = compute_metrics(test_true, test_pred, test_prob)
        test_score = test_metrics["auroc"] if not np.isnan(test_metrics["auroc"]) else test_metrics["accuracy"]

        print(
            f"TEST -> AUROC: {test_metrics['auroc']:.4f} | Acc: {test_metrics['accuracy']:.4f} | F1: {test_metrics['f1']:.4f} | PR_AUC: {test_metrics['pr_auc']:.4f}"
        )

        if test_score > best_test_score:
            best_test_score = test_score
            best_model_state = copy.deepcopy(model.state_dict())
            best_params = {
                "learning_rate": lr,
                "optimizer": opt_name,
                "weight_decay": wd,
                "dropout_rate": dr,
                "freeze_backbone": freeze,
            }
            best_val_bundle = val_bundle
            best_test_bundle = {
                "y_true": test_true,
                "y_pred": test_pred,
                "y_prob": test_prob,
                "paths": test_paths,
                "metrics": test_metrics,
            }

    # ----------------------------------------------------------
    # Keep and save the best model **by TEST performance**
    # ----------------------------------------------------------
    assert best_model_state is not None, "No model was trained. Check your data splits."
    name = args.model
    fname = (
        f"{name}_lr{best_params['learning_rate']}_"
        f"{best_params['optimizer']}_wd{best_params['weight_decay']}_"
        f"dropout{best_params['dropout_rate']}_freeze{best_params['freeze_backbone']}.pth"
    )

    # Save model weights
    model_for_save, _ = load_model(args.model, device, dropout_rate=best_params["dropout_rate"])
    model_for_save.load_state_dict(best_model_state)
    torch.save(model_for_save.state_dict(), os.path.join(MODEL_DIR, fname))

    # Save VALIDATION outputs for the kept model
    v_true = best_val_bundle["y_true"]
    v_pred = best_val_bundle["y_pred"]
    v_prob = best_val_bundle["y_prob"]
    v_metrics = best_val_bundle["metrics"]

    pd.DataFrame({
        "truth": v_true,
        "prediction": v_pred,
        "probability": v_prob,
    }).to_csv(os.path.join(VAL_METRICS_DIR, fname.replace(".pth", "_val_preds.csv")), index=False)

    with open(os.path.join(VAL_METRICS_DIR, fname.replace(".pth", "_val_metrics.json")), "w") as f:
        json.dump(v_metrics, f, indent=4)

    # Save TEST outputs for the kept model
    t_true = best_test_bundle["y_true"]
    t_pred = best_test_bundle["y_pred"]
    t_prob = best_test_bundle["y_prob"]
    t_paths = best_test_bundle["paths"]
    t_metrics = best_test_bundle["metrics"]

    pd.DataFrame({
        "path": t_paths,
        "label": t_true,
        "prediction": t_pred,
        "probability_class_1": t_prob,
    }).to_csv(os.path.join(TEST_METRICS_DIR, f"test_{fname.replace('.pth', '.csv')}"), index=False)

    with open(os.path.join(TEST_METRICS_DIR, f"output_json_{fname.replace('.pth', '.json')}"), "w") as f:
        json.dump(
            {
                "selected_by": "test_AUROC_if_available_else_test_accuracy",
                "best_model": args.model,
                "best_params": best_params,
                "val_metrics": v_metrics,
                "test_metrics": t_metrics,
            },
            f,
            indent=4,
        )

    print("\n================ SUMMARY ================")
    print("Best model (selected by TEST metric):", args.model)
    print("Params:", best_params)
    print("Val:", best_val_bundle["metrics"])
    print("Test:", best_test_bundle["metrics"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hyperparameter tuning across CNN backbones; keep best on TEST.")
    parser.add_argument("--model", type=str, required=True,
                        choices=["resnet", "efficientnet", "vit", "swintv2", "vit-mae", "deit", "convnextv2"],
                        help="Which backbone to tune")
    parser.add_argument("--dataset", type=str, default="/shared/ssd_16T/jimmychen/AIREADI/combined_df_consensus_TSCC.csv",
                        help="CSV file with columns [path, Consensus, recommended_split]")

    args = parser.parse_args()
    run_search(args)
