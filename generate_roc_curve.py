"""
ROC Curve Generator for Best Model (Hybrid V1: EfficientNet-B1 + Transformer)
Saves: study/roc_curve_best_model.png
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─── CONFIG ───────────────────────────────────────────────────────
CKPT_HYBRID   = Path('checkpoints/hybrid_effb1_transformer.pth')
CKPT_B1       = Path('checkpoints/efficientnet_b1_cosine_ls.pth')
CACHE_DIR     = Path('cache_hybrid')
OUT_PATH      = Path('study/roc_curve_best_model.png')
DEVICE        = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CLASSES       = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

# ─── TRANSFORMER HEAD (same as train_hybrid.py) ───────────────────
class TransformerHead(nn.Module):
    def __init__(self, in_channels=1280, proj_dim=256,
                 n_heads=4, n_layers=2,
                 ffn_dim=512, num_classes=6, dropout=0.1):
        super().__init__()
        # Match exactly what train_hybrid.py saved
        self.proj = nn.Conv2d(in_channels, proj_dim, kernel_size=1, bias=False)
        self.bn   = nn.BatchNorm2d(proj_dim)
        self.act  = nn.ReLU(inplace=True)
        self.cls_token = nn.Parameter(torch.randn(1, 1, proj_dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, 50, proj_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=proj_dim, nhead=n_heads,
            dim_feedforward=ffn_dim, dropout=dropout,
            activation='gelu', batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(proj_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(proj_dim, num_classes)

    def forward(self, x):
        B = x.size(0)
        x = self.act(self.bn(self.proj(x)))   # (B, proj_dim, 7, 7)
        x = x.flatten(2).transpose(1, 2)      # (B, 49, proj_dim)
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1) + self.pos_embed
        x   = self.transformer(x)
        return self.head(self.drop(self.norm(x[:, 0])))



# ─── DATASET ─────────────────────────────────────────────────────
class CachedFeatureDataset(Dataset):
    def __init__(self, feat_path, label_path):
        self.feats  = torch.load(feat_path)
        self.labels = torch.load(label_path)
    def __len__(self): return len(self.labels)
    def __getitem__(self, idx): return self.feats[idx], self.labels[idx]


class WasteDataset(Dataset):
    def __init__(self, csv_file, transform):
        self.data = pd.read_csv(csv_file)
        self.transform = transform
        self.classes = sorted(self.data['class_name'].unique())
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img = Image.open(Path(row['image_path'])).convert('RGB')
        return self.transform(img), self.class_to_idx[row['class_name']]


# ─── MAIN ────────────────────────────────────────────────────────
def main():
    print("Loading Hybrid V1 model (EfficientNet-B1 + Transformer) ...")

    # Build model
    model = TransformerHead(in_channels=1280, proj_dim=256,
                            n_heads=4, n_layers=2,
                            ffn_dim=512, num_classes=6)
    ckpt = torch.load(CKPT_HYBRID, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval().to(DEVICE)
    print(f"  Loaded: {CKPT_HYBRID}")

    # Load test features from cache (already includes EfficientNet-B1 features)
    feat_path  = CACHE_DIR / 'test_feats.pt'
    label_path = CACHE_DIR / 'test_labels.pt'

    if not feat_path.exists():
        print("Cache not found — extracting features from EfficientNet-B1 ...")
        transform = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
        ])
        full_model = models.efficientnet_b1(weights=None)
        full_model.classifier[1] = nn.Linear(full_model.classifier[1].in_features, 6)
        b1_ckpt = torch.load(CKPT_B1, map_location='cpu')
        full_model.load_state_dict(b1_ckpt['model_state_dict'])
        backbone = full_model.features.eval()
        for p in backbone.parameters(): p.requires_grad_(False)
        CACHE_DIR.mkdir(exist_ok=True)
        ds = WasteDataset('data_splits/test.csv', transform)
        dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
        feats_all, labels_all = [], []
        with torch.no_grad():
            for imgs, lbls in dl:
                feats_all.append(backbone(imgs).cpu())
                labels_all.append(lbls)
        torch.save(torch.cat(feats_all),  feat_path)
        torch.save(torch.cat(labels_all), label_path)

    test_ds = CachedFeatureDataset(feat_path, label_path)
    test_dl = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    # Get softmax probabilities
    all_probs, all_labels = [], []
    with torch.no_grad():
        for feats, labels in test_dl:
            logits = model(feats.to(DEVICE))
            probs  = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.extend(labels.numpy())

    all_probs  = np.vstack(all_probs)             # (380, 6)
    all_labels = np.array(all_labels)
    y_bin      = label_binarize(all_labels, classes=list(range(6)))  # (380, 6)

    # ─── PLOT ───────────────────────────────────────────────────
    COLORS = ['#2196F3', '#4CAF50', '#FF5722', '#9C27B0', '#FF9800', '#00BCD4']

    fig, ax = plt.subplots(figsize=(9, 7))

    fpr_all, tpr_all = {}, {}
    for i, cls in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], all_probs[:, i])
        roc_auc     = auc(fpr, tpr)
        fpr_all[i]  = fpr
        tpr_all[i]  = tpr
        ax.plot(fpr, tpr, color=COLORS[i], lw=2,
                label=f'{cls.capitalize()}  (AUC = {roc_auc:.3f})')

    # Micro-average
    fpr_micro, tpr_micro, _ = roc_curve(y_bin.ravel(), all_probs.ravel())
    auc_micro = auc(fpr_micro, tpr_micro)
    ax.plot(fpr_micro, tpr_micro, color='black', lw=2.5, linestyle='--',
            label=f'Micro-avg  (AUC = {auc_micro:.3f})')

    # Macro-average
    all_fpr = np.unique(np.concatenate([fpr_all[i] for i in range(6)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(6):
        mean_tpr += np.interp(all_fpr, fpr_all[i], tpr_all[i])
    mean_tpr /= 6
    auc_macro = auc(all_fpr, mean_tpr)
    ax.plot(all_fpr, mean_tpr, color='#333333', lw=2.5, linestyle=':',
            label=f'Macro-avg  (AUC = {auc_macro:.3f})')

    # Diagonal
    ax.plot([0, 1], [0, 1], color='lightgray', lw=1.5,
            linestyle='--', label='Random classifier')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(
        'ROC Curve — Hybrid EfficientNet-B1 + Transformer\n'
        f'Test Accuracy: 93.68%  |  Macro AUC: {auc_macro:.3f}',
        fontsize=13, fontweight='bold', pad=12
    )
    ax.legend(loc='lower right', fontsize=9.5, framealpha=0.9)
    ax.grid(alpha=0.25)
    ax.spines[['top','right']].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"\nROC curve saved: {OUT_PATH}")
    print(f"Macro AUC: {auc_macro:.4f}  |  Micro AUC: {auc_micro:.4f}")
    for i, cls in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], all_probs[:, i])
        print(f"  {cls:<12}: AUC = {auc(fpr, tpr):.4f}")

if __name__ == '__main__':
    main()
