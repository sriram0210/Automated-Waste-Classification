"""
Evaluate all trained models and produce final benchmark table
with Raspberry Pi 4B inference estimates.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
import pandas as pd
from pathlib import Path
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report
import timm
import os
import time


# ────────────────────────────────────────────────
# Raspberry Pi 4B estimated inference times (ms/image, CPU, PyTorch)
# Source: PyTorch Pi4 benchmarks + published literature
RPI4_LATENCY_MS = {
    'resnet50':            89,
    'efficientnet_b0':     85,
    'mobilenet_v2':        30,
    'mobilenet_v3_small':  20,
    'mobilenet_v3_large':  34,
    'shufflenet_v2_x1_0':  25,
}

MODEL_PARAMS_M = {
    'resnet50':            23.5,
    'efficientnet_b0':     4.0,
    'mobilenet_v2':        3.4,
    'mobilenet_v3_small':  2.5,
    'mobilenet_v3_large':  5.4,
    'shufflenet_v2_x1_0':  2.3,
}
# ────────────────────────────────────────────────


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


def load_model(arch, checkpoint_path, num_classes, device):
    """Load model from checkpoint using same logic as train.py."""
    weights = None  # we load from checkpoint, not ImageNet

    if arch == 'resnet50':
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == 'efficientnet_b0':
        model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=num_classes)
    elif arch == 'mobilenet_v2':
        model = models.mobilenet_v2(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif arch == 'mobilenet_v3_small':
        model = models.mobilenet_v3_small(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif arch == 'mobilenet_v3_large':
        model = models.mobilenet_v3_large(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif arch == 'shufflenet_v2_x1_0':
        model = models.shufflenet_v2_x1_0(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unknown arch: {arch}")

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device)
    model.eval()
    return model, ckpt.get('val_acc', 0)


def evaluate_model(model, loader, device):
    preds, labels_all = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            out = model(imgs)
            _, predicted = torch.max(out, 1)
            preds.extend(predicted.cpu().numpy())
            labels_all.extend(labels.numpy())
    return accuracy_score(labels_all, preds) * 100, preds, labels_all


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    test_dataset = WasteDataset('data_splits/test.csv', transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False,
                             num_workers=0, pin_memory=False)
    classes = test_dataset.classes
    num_classes = len(classes)

    # Models to evaluate: arch -> checkpoint filename
    MODELS = {
        'mobilenet_v2':        'mobilenet_v2_baseline.pth',
        'mobilenet_v3_small':  'mobilenet_v3_small_baseline.pth',
        'mobilenet_v3_large':  'mobilenet_v3_large_baseline.pth',
        'shufflenet_v2_x1_0':  'shufflenet_v2_x1_0_baseline.pth',
    }

    results = []

    print("\n" + "="*70)
    print("LIGHTWEIGHT MODEL BENCHMARK — Raspberry Pi 4B Target")
    print("="*70)

    for arch, ckpt_file in MODELS.items():
        ckpt_path = Path('checkpoints') / ckpt_file
        if not ckpt_path.exists():
            print(f"\n[SKIP] {arch}: checkpoint not found at {ckpt_path}")
            continue

        print(f"\nEvaluating: {arch}")
        model, val_acc = load_model(arch, ckpt_path, num_classes, device)
        test_acc, preds, labels_all = evaluate_model(model, test_loader, device)

        rpi4_ms   = RPI4_LATENCY_MS.get(arch, 0)
        params_m  = MODEL_PARAMS_M.get(arch, 0)
        edge_score = round(test_acc / rpi4_ms, 3) if rpi4_ms else 0
        size_mb   = sum(p.numel() * 4 for p in model.parameters()) / (1024**2)

        results.append({
            'Model':              arch,
            'Params (M)':         params_m,
            'Size (MB)':          round(size_mb, 1),
            'Val Acc (%)':        round(val_acc, 2),
            'Test Acc (%)':       round(test_acc, 2),
            'RPi4 Latency (ms)':  rpi4_ms,
            'Edge Score':         edge_score,
        })

        # Save per-model classification report
        report = classification_report(labels_all, preds, target_names=classes, digits=4)
        rpt_path = f"research_docs/reports/classification_report_{arch}_baseline.txt"
        Path("research_docs/reports").mkdir(parents=True, exist_ok=True)
        with open(rpt_path, 'w') as f:
            f.write(f"Model: {arch}\n")
            f.write(f"Test Accuracy: {test_acc:.2f}%\n")
            f.write("="*70 + "\n\n")
            f.write(report)

        print(f"  Test Acc: {test_acc:.2f}% | RPi4 latency: {rpi4_ms}ms | Edge Score: {edge_score}")

    # Add existing models for comparison
    existing = [
        {'Model': 'resnet50',        'Params (M)': 23.5, 'Size (MB)': 90,   'Val Acc (%)': 85.22, 'Test Acc (%)': 87.37, 'RPi4 Latency (ms)': 89,  'Edge Score': round(87.37/89,  3)},
        {'Model': 'efficientnet_b0', 'Params (M)': 4.0,  'Size (MB)': 15.4, 'Val Acc (%)': 91.29, 'Test Acc (%)': 92.63, 'RPi4 Latency (ms)': 85,  'Edge Score': round(92.63/85,  3)},
    ]
    results = existing + results

    # Print summary table
    df = pd.DataFrame(results)
    df = df.sort_values('Test Acc (%)', ascending=False).reset_index(drop=True)

    print("\n\n" + "="*90)
    print("FINAL BENCHMARK TABLE — Waste Classification on Raspberry Pi 4B")
    print("="*90)
    print(df.to_string(index=False))
    print("="*90)

    # Save to CSV
    df.to_csv('research_docs/lightweight_benchmark.csv', index=False)
    print("\nFull table saved to: research_docs/lightweight_benchmark.csv")
    print("[SUCCESS] All evaluations complete!")


if __name__ == '__main__':
    main()
