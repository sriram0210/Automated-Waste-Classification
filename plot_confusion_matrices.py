"""
Generate confusion matrices for all 4 cosine+LS trained models.
Saves individual PNGs + a combined 2x2 figure.
Uses torchvision only (no timm).
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use('Agg')   # non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os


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


def get_predictions(arch, ckpt_path, loader, num_classes, device):
    model = build_model(arch, num_classes)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    val_acc = ckpt.get('val_acc', 0.0)
    model = model.to(device)
    model.eval()

    preds_all, labels_all = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            out = model(imgs)
            _, predicted = torch.max(out, 1)
            preds_all.extend(predicted.cpu().numpy())
            labels_all.extend(labels.numpy())

    test_acc = (sum(p == l for p, l in zip(preds_all, labels_all)) / len(labels_all)) * 100
    return labels_all, preds_all, test_acc, val_acc


def plot_confusion_matrix(cm, classes, title, test_acc, val_acc, ax, cmap='Blues'):
    """Plot a single confusion matrix on a given matplotlib Axes."""
    cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)  # row-normalised

    im = ax.imshow(cm_norm, interpolation='nearest', cmap=cmap, vmin=0, vmax=1)

    # Colour bar
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7)

    # Ticks
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=40, ha='right', fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)

    # Cell annotations
    thresh = cm_norm.max() / 2.0
    for i in range(len(classes)):
        for j in range(len(classes)):
            count = cm[i, j]
            norm_val = cm_norm[i, j]
            color = 'white' if norm_val > thresh else 'black'
            ax.text(j, i, f'{count}\n({norm_val:.2f})',
                    ha='center', va='center', fontsize=7.5, color=color, fontweight='bold')

    ax.set_title(f'{title}\nTest: {test_acc:.2f}%  |  Best Val: {val_acc:.2f}%',
                 fontsize=10, fontweight='bold', pad=8)
    ax.set_xlabel('Predicted', fontsize=9)
    ax.set_ylabel('True', fontsize=9)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Eval split
    EVAL_CSV = 'data_splits/test.csv' if Path('data_splits/test.csv').exists() else 'data_splits/val.csv'
    split_name = 'test' if 'test' in EVAL_CSV else 'val'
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
    print(f"Classes: {classes}")
    print(f"Images:  {len(dataset)}\n")

    MODELS = {
        'efficientnet_b0': ('efficientnet_b0_cosine_ls.pth', 'EfficientNet-B0'),
        'efficientnet_b1': ('efficientnet_b1_cosine_ls.pth', 'EfficientNet-B1'),
        'efficientnet_b2': ('efficientnet_b2_cosine_ls.pth', 'EfficientNet-B2'),
        'densenet121':     ('densenet121_cosine_ls.pth',     'DenseNet-121'),
    }

    out_dir = Path('research_docs/figures')
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Combined 2×2 figure ───────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(18, 16))
    fig.suptitle('Confusion Matrices — Waste Classification\n(Cosine LR Annealing + Label Smoothing, 30 epochs)',
                 fontsize=14, fontweight='bold', y=1.01)

    all_results = []

    for idx, (arch, (ckpt_file, display_name)) in enumerate(MODELS.items()):
        ckpt_path = Path('checkpoints') / ckpt_file
        if not ckpt_path.exists():
            print(f"[SKIP] {arch}: checkpoint not found.")
            continue

        print(f">>> Processing: {display_name}")
        labels_all, preds_all, test_acc, val_acc = get_predictions(
            arch, ckpt_path, loader, num_classes, device)

        cm = confusion_matrix(labels_all, preds_all)

        # ── Individual figure ──────────────────────────────────────────
        fig_ind, ax_ind = plt.subplots(figsize=(8, 7))
        plot_confusion_matrix(cm, classes, display_name, test_acc, val_acc, ax_ind)
        fig_ind.tight_layout()
        ind_path = out_dir / f'confusion_matrix_{arch}_cosine_ls.png'
        fig_ind.savefig(ind_path, dpi=150, bbox_inches='tight')
        plt.close(fig_ind)
        print(f"  Saved: {ind_path.name}")

        # ── Add to combined grid ───────────────────────────────────────
        ax = axes[idx // 2][idx % 2]
        plot_confusion_matrix(cm, classes, display_name, test_acc, val_acc, ax)

        all_results.append((display_name, test_acc, val_acc))

    fig.tight_layout()
    combined_path = out_dir / 'confusion_matrices_all_models.png'
    fig.savefig(combined_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\nCombined figure saved: {combined_path}")

    # ── Quick accuracy comparison bar chart ───────────────────────────
    fig_bar, ax_bar = plt.subplots(figsize=(9, 5))
    names   = [r[0] for r in all_results]
    t_accs  = [r[1] for r in all_results]
    v_accs  = [r[2] for r in all_results]

    x = np.arange(len(names))
    w = 0.35
    bars1 = ax_bar.bar(x - w/2, v_accs, w, label='Best Val Acc (training)', color='#4C72B0', alpha=0.9)
    bars2 = ax_bar.bar(x + w/2, t_accs, w, label='Test Acc',                color='#DD8452', alpha=0.9)

    for bar in bars1 + bars2:
        ax_bar.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.2,
                    f'{bar.get_height():.2f}%',
                    ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax_bar.set_ylim(88, 100)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(names, fontsize=10)
    ax_bar.set_ylabel('Accuracy (%)', fontsize=11)
    ax_bar.set_title('Model Comparison — Val vs Test Accuracy\n(Cosine LR + Label Smoothing)', fontsize=12, fontweight='bold')
    ax_bar.legend(fontsize=10)
    ax_bar.yaxis.set_minor_locator(ticker.MultipleLocator(0.5))
    ax_bar.grid(axis='y', alpha=0.3)
    ax_bar.set_axisbelow(True)

    fig_bar.tight_layout()
    bar_path = out_dir / 'accuracy_comparison_cosine_ls.png'
    fig_bar.savefig(bar_path, dpi=150, bbox_inches='tight')
    plt.close(fig_bar)
    print(f"Accuracy bar chart saved: {bar_path}")

    print("\n[SUCCESS] All confusion matrices generated!")
    print(f"\nOutput directory: {out_dir.resolve()}")
    print("\nFiles generated:")
    for f in sorted(out_dir.glob('*.png')):
        print(f"  {f.name}")


if __name__ == '__main__':
    main()
