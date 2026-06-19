"""
EfficientNet-B1 + Transformer Encoder Hybrid Model
===================================================
Speed strategy:
  1. Load frozen EfficientNet-B1 backbone (from our best checkpoint).
  2. Extract & cache ALL feature maps (7x7x1280) to disk in one pass.
  3. Train ONLY the lightweight Transformer head on cached features.

Per-epoch time:  ~10-20 seconds (vs ~200s for full fine-tuning)
Total est. time: ~15-20 minutes
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time
import os

# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────
CHECKPOINT_B1  = Path('checkpoints/efficientnet_b1_cosine_ls.pth')
CACHE_DIR      = Path('cache_hybrid')          # cached feature maps
CKPT_OUT       = Path('checkpoints/hybrid_effb1_transformer.pth')
REPORT_DIR     = Path('research_docs/reports')
FIGURE_DIR     = Path('study')

PROJ_DIM   = 256    # project 1280 -> 256 for transformer tokens
N_HEADS    = 4      # attention heads
N_LAYERS   = 2      # transformer encoder layers
FFN_DIM    = 512    # feedforward hidden dim inside transformer
DROPOUT    = 0.1
EPOCHS     = 15
LR         = 3e-4
BATCH      = 64     # large batch fine for cached tensors
LABEL_EPS  = 0.1
DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

for d in [CACHE_DIR, REPORT_DIR, FIGURE_DIR, CKPT_OUT.parent]:
    d.mkdir(parents=True, exist_ok=True)

print(f"Device : {DEVICE}")
print(f"Config : proj={PROJ_DIM}, heads={N_HEADS}, layers={N_LAYERS}, "
      f"ffn={FFN_DIM}, epochs={EPOCHS}, lr={LR}\n")


# ─────────────────────────────────────────────────────────────────
# DATASET (for image loading only — used in feature extraction)
# ─────────────────────────────────────────────────────────────────
class WasteDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform
        self.classes = sorted(self.data['class_name'].unique())
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

    def __len__(self):  return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img = Image.open(Path(row['image_path'])).convert('RGB')
        if self.transform:
            img = self.transform(img)
        label = self.class_to_idx[row['class_name']]
        return img, label

    @property
    def num_classes(self): return len(self.classes)


# ─────────────────────────────────────────────────────────────────
# CACHED FEATURE DATASET (used during transformer training)
# ─────────────────────────────────────────────────────────────────
class CachedFeatureDataset(Dataset):
    def __init__(self, feat_path, label_path):
        self.feats  = torch.load(feat_path)    # (N, 1280, 7, 7)
        self.labels = torch.load(label_path)   # (N,)

    def __len__(self):  return len(self.labels)
    def __getitem__(self, idx):
        return self.feats[idx], self.labels[idx]


# ─────────────────────────────────────────────────────────────────
# FEATURE EXTRACTOR — frozen EfficientNet-B1 backbone
# ─────────────────────────────────────────────────────────────────
def build_backbone():
    """Return EfficientNet-B1 backbone without avgpool/classifier."""
    backbone = models.efficientnet_b1(weights=None)
    # Load weights from our best checkpoint
    if CHECKPOINT_B1.exists():
        ckpt = torch.load(CHECKPOINT_B1, map_location='cpu')
        # The checkpoint has a full model state dict; load it into a full model
        full_model = models.efficientnet_b1(weights=None)
        full_model.classifier[1] = nn.Linear(
            full_model.classifier[1].in_features, 6)
        full_model.load_state_dict(ckpt['model_state_dict'])
        backbone.features = full_model.features   # copy feature layers
        print(f"  Loaded backbone weights from: {CHECKPOINT_B1}")
    else:
        print("  WARNING: checkpoint not found, using random backbone weights.")

    # Only keep the feature extractor
    feat_extractor = backbone.features          # outputs (B, 1280, 7, 7)
    for p in feat_extractor.parameters():
        p.requires_grad_(False)
    feat_extractor.eval()
    return feat_extractor


# ─────────────────────────────────────────────────────────────────
# HYBRID TRANSFORMER HEAD
# ─────────────────────────────────────────────────────────────────
class TransformerHead(nn.Module):
    """
    Input:  (B, 1280, 7, 7)  — spatial feature map from EfficientNet-B1
    Output: (B, num_classes) — class logits

    Steps:
      1. 1×1 conv projection: 1280 → PROJ_DIM
      2. Flatten spatial: (B, PROJ_DIM, 7, 7) → (B, 49, PROJ_DIM)
      3. Prepend [CLS] token → (B, 50, PROJ_DIM)
      4. Add learnable positional embeddings
      5. TransformerEncoder (N_LAYERS × [MHSA + FFN])
      6. Take [CLS] token → (B, PROJ_DIM)
      7. LayerNorm + Dropout + Linear → num_classes
    """
    def __init__(self, in_channels=1280, proj_dim=PROJ_DIM,
                 n_heads=N_HEADS, n_layers=N_LAYERS,
                 ffn_dim=FFN_DIM, num_classes=6, dropout=DROPOUT):
        super().__init__()
        self.proj_dim = proj_dim

        # 1×1 conv to reduce channel dim
        self.proj = nn.Conv2d(in_channels, proj_dim, kernel_size=1, bias=False)
        self.bn   = nn.BatchNorm2d(proj_dim)
        self.act  = nn.ReLU(inplace=True)

        # CLS token & positional embeddings (49 spatial + 1 CLS = 50 tokens)
        self.cls_token = nn.Parameter(torch.randn(1, 1, proj_dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, 50, proj_dim) * 0.02)

        # Transformer encoder
        enc_layer = nn.TransformerEncoderLayer(
            d_model=proj_dim,
            nhead=n_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,   # Pre-LN for training stability
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        # Classifier
        self.norm = nn.LayerNorm(proj_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(proj_dim, num_classes)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        B = x.size(0)
        # Project & flatten
        x = self.act(self.bn(self.proj(x)))          # (B, proj_dim, 7, 7)
        x = x.flatten(2).transpose(1, 2)             # (B, 49, proj_dim)

        # Prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)       # (B, 1, proj_dim)
        x   = torch.cat([cls, x], dim=1)             # (B, 50, proj_dim)

        # Positional embedding + transformer
        x   = x + self.pos_embed
        x   = self.transformer(x)                    # (B, 50, proj_dim)

        # CLS token output → classifier
        cls_out = x[:, 0]                            # (B, proj_dim)
        return self.head(self.drop(self.norm(cls_out)))


# ─────────────────────────────────────────────────────────────────
# STEP 1: EXTRACT & CACHE FEATURES
# ─────────────────────────────────────────────────────────────────
def extract_and_cache(split, csv_path, backbone, transform):
    feat_path  = CACHE_DIR / f'{split}_feats.pt'
    label_path = CACHE_DIR / f'{split}_labels.pt'

    if feat_path.exists() and label_path.exists():
        print(f"  [{split}] Using cached features.")
        return

    print(f"  [{split}] Extracting features ...", end=' ', flush=True)
    t0 = time.time()
    ds = WasteDataset(csv_path, transform=transform)
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)

    all_feats, all_labels = [], []
    backbone.eval()
    with torch.no_grad():
        for imgs, labels in dl:
            feats = backbone(imgs.to(DEVICE))   # (B, 1280, 7, 7)
            all_feats.append(feats.cpu())
            all_labels.append(labels)

    torch.save(torch.cat(all_feats),  feat_path)
    torch.save(torch.cat(all_labels), label_path)
    print(f"done in {time.time()-t0:.1f}s  ->  {feat_path.name}")


# ─────────────────────────────────────────────────────────────────
# STEP 2: TRAIN TRANSFORMER HEAD
# ─────────────────────────────────────────────────────────────────
def train_head(model, train_loader, val_loader, classes):
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_EPS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_val_acc = 0.0
    history = {'train_acc': [], 'val_acc': [], 'train_loss': [], 'val_loss': []}

    print(f"\nTraining Transformer Head for {EPOCHS} epochs ...\n" + "-"*65)

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for feats, labels in train_loader:
            feats, labels = feats.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(feats)
            loss   = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running_loss += loss.item() * feats.size(0)
            correct      += (logits.argmax(1) == labels).sum().item()
            total        += feats.size(0)

        train_loss = running_loss / total
        train_acc  = correct / total * 100

        # Validation
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for feats, labels in val_loader:
                feats, labels = feats.to(DEVICE), labels.to(DEVICE)
                logits = model(feats)
                v_loss    += criterion(logits, labels).item() * feats.size(0)
                v_correct += (logits.argmax(1) == labels).sum().item()
                v_total   += feats.size(0)

        val_loss = v_loss / v_total
        val_acc  = v_correct / v_total * 100
        scheduler.step()
        elapsed = time.time() - t0

        marker = ''
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({'model_state_dict': model.state_dict(),
                        'val_acc': best_val_acc, 'epoch': epoch}, CKPT_OUT)
            marker = '  [BEST]'

        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        print(f"Epoch [{epoch:2d}/{EPOCHS}] ({elapsed:.1f}s) | LR: {scheduler.get_last_lr()[0]:.2e}")
        print(f"  Train  Loss: {train_loss:.4f} | Train  Acc: {train_acc:.2f}%")
        print(f"  Val    Loss: {val_loss:.4f} | Val    Acc: {val_acc:.2f}%{marker}")
        print("-" * 65)

    print(f"\nTraining complete! Best Val Acc: {best_val_acc:.2f}%")
    return history, best_val_acc


# ─────────────────────────────────────────────────────────────────
# STEP 3: EVALUATE ON TEST SET
# ─────────────────────────────────────────────────────────────────
def evaluate(model, test_loader, classes):
    ckpt = torch.load(CKPT_OUT, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    preds_all, labels_all = [], []
    with torch.no_grad():
        for feats, labels in test_loader:
            feats  = feats.to(DEVICE)
            logits = model(feats)
            preds_all.extend(logits.argmax(1).cpu().numpy())
            labels_all.extend(labels.numpy())
    acc    = accuracy_score(labels_all, preds_all) * 100
    report = classification_report(labels_all, preds_all,
                                   target_names=classes, digits=4)
    cm     = confusion_matrix(labels_all, preds_all)
    return acc, report, cm


# ─────────────────────────────────────────────────────────────────
# STEP 4: PLOTS
# ─────────────────────────────────────────────────────────────────
def save_confusion_matrix(cm, classes, test_acc, best_val_acc):
    fig, ax = plt.subplots(figsize=(8, 7))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=7)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=40, ha='right', fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    thresh = cm_norm.max() / 2
    for i in range(len(classes)):
        for j in range(len(classes)):
            color = 'white' if cm_norm[i, j] > thresh else 'black'
            ax.text(j, i, f'{cm[i,j]}\n({cm_norm[i,j]:.2f})',
                    ha='center', va='center', fontsize=7.5,
                    color=color, fontweight='bold')
    ax.set_title(
        f'EfficientNet-B1 + Transformer Hybrid\n'
        f'Test: {test_acc:.2f}%  |  Best Val: {best_val_acc:.2f}%',
        fontsize=10, fontweight='bold')
    ax.set_xlabel('Predicted', fontsize=9)
    ax.set_ylabel('True', fontsize=9)
    fig.tight_layout()
    out = FIGURE_DIR / 'confusion_matrix_hybrid_effb1_transformer.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Confusion matrix saved: {out}")


def save_training_curves(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(history['train_acc']) + 1)

    ax1.plot(epochs, history['train_acc'], 'b-o', markersize=4, label='Train')
    ax1.plot(epochs, history['val_acc'],   'r-o', markersize=4, label='Val')
    ax1.set_title('Accuracy', fontweight='bold')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Accuracy (%)')
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, history['train_loss'], 'b-o', markersize=4, label='Train')
    ax2.plot(epochs, history['val_loss'],   'r-o', markersize=4, label='Val')
    ax2.set_title('Loss (Label-Smoothed CE)', fontweight='bold')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Loss')
    ax2.legend(); ax2.grid(alpha=0.3)

    fig.suptitle('EfficientNet-B1 + Transformer — Training Curves', fontweight='bold')
    fig.tight_layout()
    out = FIGURE_DIR / 'training_curves_hybrid_effb1_transformer.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Training curves saved: {out}")


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────
def main():
    total_t0 = time.time()

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    # --- Get class list from val CSV (quick) ---
    val_ds  = WasteDataset('data_splits/val.csv', transform)
    classes = val_ds.classes
    num_cls = val_ds.num_classes
    print(f"Classes ({num_cls}): {classes}\n")

    # --- STEP 1: Build backbone & cache features ---
    print("=" * 65)
    print("STEP 1: Extracting & caching EfficientNet-B1 feature maps")
    print("=" * 65)
    backbone = build_backbone().to(DEVICE)

    for split, csv in [('train', 'data_splits/train.csv'),
                       ('val',   'data_splits/val.csv'),
                       ('test',  'data_splits/test.csv')]:
        extract_and_cache(split, csv, backbone, transform)

    del backbone  # free memory
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # --- STEP 2: Build cached data loaders ---
    train_ds = CachedFeatureDataset(CACHE_DIR/'train_feats.pt', CACHE_DIR/'train_labels.pt')
    val_ds   = CachedFeatureDataset(CACHE_DIR/'val_feats.pt',   CACHE_DIR/'val_labels.pt')
    test_ds  = CachedFeatureDataset(CACHE_DIR/'test_feats.pt',  CACHE_DIR/'test_labels.pt')

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH, shuffle=False, num_workers=0)

    print(f"\nCached splits: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    # --- STEP 3: Build & train Transformer head ---
    print("\n" + "=" * 65)
    print("STEP 2: Training EfficientNet-B1 + Transformer Head")
    print("=" * 65)
    params_info = f"proj_dim={PROJ_DIM}, heads={N_HEADS}, layers={N_LAYERS}, ffn={FFN_DIM}"
    print(f"Transformer config: {params_info}")

    model = TransformerHead(
        in_channels=1280, proj_dim=PROJ_DIM,
        n_heads=N_HEADS,  n_layers=N_LAYERS,
        ffn_dim=FFN_DIM,  num_classes=num_cls
    ).to(DEVICE)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {trainable:,}  (~{trainable/1e6:.2f} M)")

    history, best_val_acc = train_head(model, train_loader, val_loader, classes)

    # --- STEP 4: Evaluate ---
    print("\n" + "=" * 65)
    print("STEP 3: Evaluating on Test Set")
    print("=" * 65)
    test_acc, report, cm = evaluate(model, test_loader, classes)

    print(f"\nTest Accuracy: {test_acc:.2f}%")
    print(f"Best Val Acc : {best_val_acc:.2f}%")
    print("\nClassification Report:")
    print(report)

    # --- Save report ---
    rpt_path = REPORT_DIR / 'classification_report_hybrid_effb1_transformer.txt'
    with open(rpt_path, 'w') as f:
        f.write("Model: EfficientNet-B1 + Transformer Encoder (Hybrid)\n")
        f.write(f"Config: {params_info}\n")
        f.write(f"Best Val Acc (training): {best_val_acc:.2f}%\n")
        f.write(f"Test Accuracy: {test_acc:.2f}%\n")
        f.write("=" * 70 + "\n\n")
        f.write(report)
    print(f"Report saved: {rpt_path}")

    # --- Plots ---
    save_confusion_matrix(cm, classes, test_acc, best_val_acc)
    save_training_curves(history)

    # --- Final comparison ---
    total_time = time.time() - total_t0
    print("\n" + "=" * 65)
    print("FINAL COMPARISON")
    print("=" * 65)
    print(f"{'Model':<40} {'Test Acc':>10}")
    print("-" * 52)
    print(f"{'EfficientNet-B1 (Cosine+LS) [Prev Best]':<40} {'93.42%':>10}")
    print(f"{'EfficientNet-B1 + Transformer [Hybrid]':<40} {test_acc:>9.2f}%")
    print("-" * 52)
    diff = test_acc - 93.42
    sign = '+' if diff >= 0 else ''
    print(f"{'Change vs previous best':<40} {sign+f'{diff:.2f}%':>10}")
    print(f"\nTotal runtime: {total_time/60:.1f} minutes")
    print("\n[SUCCESS] Hybrid model training complete!")


if __name__ == '__main__':
    main()
