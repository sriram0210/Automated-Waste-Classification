"""
Evaluate all cosine+label-smoothing trained models.
Produces per-class classification reports and a summary table.
Uses torchvision only (no timm dependency).
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
import pandas as pd
from pathlib import Path
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os
import json


class WasteDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform
        self.classes = sorted(self.data['class_name'].unique())
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img = Image.open(Path(row['image_path'])).convert('RGB')
        label = self.class_to_idx[row['class_name']]
        if self.transform:
            img = self.transform(img)
        return img, label


def build_model(arch, num_classes):
    """Build architecture without pretrained weights (we load from checkpoint)."""
    if arch == 'efficientnet_b0':
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif arch == 'efficientnet_b1':
        m = models.efficientnet_b1(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif arch == 'efficientnet_b2':
        m = models.efficientnet_b2(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif arch == 'densenet121':
        m = models.densenet121(weights=None)
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
    else:
        raise ValueError(f"Unknown arch: {arch}")
    return m


def load_model(arch, checkpoint_path, num_classes, device):
    model = build_model(arch, num_classes)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device)
    model.eval()
    val_acc = ckpt.get('val_acc', 0.0)
    return model, val_acc


def evaluate_model(model, loader, device):
    preds_all, labels_all = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            out = model(imgs)
            _, predicted = torch.max(out, 1)
            preds_all.extend(predicted.cpu().numpy())
            labels_all.extend(labels.numpy())
    test_acc = accuracy_score(labels_all, preds_all) * 100
    return test_acc, preds_all, labels_all


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    # Use validation split (same as training used)
    VAL_CSV = 'data_splits/val.csv'

    # Try test split first, fall back to val
    if Path('data_splits/test.csv').exists():
        EVAL_CSV = 'data_splits/test.csv'
        split_name = 'test'
    else:
        EVAL_CSV = VAL_CSV
        split_name = 'val'

    print(f"Evaluating on: {EVAL_CSV} ({split_name} split)\n")

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    dataset = WasteDataset(EVAL_CSV, transform=transform)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    classes = dataset.classes
    num_classes = len(classes)
    print(f"Classes ({num_classes}): {classes}\n")

    # Models: arch -> checkpoint filename
    MODELS = {
        'efficientnet_b0': 'efficientnet_b0_cosine_ls.pth',
        'efficientnet_b1': 'efficientnet_b1_cosine_ls.pth',
        'efficientnet_b2': 'efficientnet_b2_cosine_ls.pth',
        'densenet121':     'densenet121_cosine_ls.pth',
    }

    PARAMS_M = {
        'efficientnet_b0': 5.29,
        'efficientnet_b1': 6.52,
        'efficientnet_b2': 7.71,
        'densenet121':     6.96,
    }

    out_dir = Path('research_docs/reports')
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []

    print("=" * 75)
    print("EVALUATION — EfficientNet B0/B1/B2 + DenseNet-121 (Cosine LR + Label Smoothing)")
    print("=" * 75)

    for arch, ckpt_file in MODELS.items():
        ckpt_path = Path('checkpoints') / ckpt_file
        if not ckpt_path.exists():
            print(f"\n[SKIP] {arch}: checkpoint not found at {ckpt_path}")
            continue

        print(f"\n>>> Evaluating: {arch}")
        model, val_acc = load_model(arch, ckpt_path, num_classes, device)
        test_acc, preds, labels_all = evaluate_model(model, loader, device)

        params_m = PARAMS_M.get(arch, 0)
        size_mb = round(sum(p.numel() * 4 for p in model.parameters()) / (1024**2), 1)

        results.append({
            'Model':          arch,
            'Params (M)':     params_m,
            'Size (MB)':      size_mb,
            f'{split_name.title()} Acc (%)': round(test_acc, 2),
            'Best Val Acc (training) (%)': round(val_acc, 2),
        })

        # Classification report
        report = classification_report(labels_all, preds, target_names=classes, digits=4)
        rpt_path = out_dir / f"classification_report_{arch}_cosine_ls.txt"
        with open(rpt_path, 'w') as f:
            f.write(f"Model: {arch} (Cosine LR + Label Smoothing)\n")
            f.write(f"Checkpoint: {ckpt_file}\n")
            f.write(f"Best Val Acc (training): {val_acc:.2f}%\n")
            f.write(f"Evaluation split: {split_name} ({len(dataset)} images)\n")
            f.write(f"Eval Accuracy: {test_acc:.2f}%\n")
            f.write("=" * 70 + "\n\n")
            f.write(report)
        print(f"  Accuracy: {test_acc:.2f}%")
        print(f"  Classification report saved -> {rpt_path.name}")
        print()
        print(report)

    # Summary table
    df = pd.DataFrame(results)
    df = df.sort_values(f'{split_name.title()} Acc (%)', ascending=False).reset_index(drop=True)

    print("\n" + "=" * 75)
    print("SUMMARY TABLE")
    print("=" * 75)
    print(df.to_string(index=False))
    print("=" * 75)

    # Save CSV
    summary_path = 'research_docs/cosine_ls_benchmark.csv'
    df.to_csv(summary_path, index=False)
    print(f"\nSummary saved -> {summary_path}")
    print("\n[SUCCESS] Evaluation complete!")


if __name__ == '__main__':
    main()
