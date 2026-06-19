"""
EfficientNet-B1 + Transformer Hybrid  —  Version 2 (Higher Accuracy)
=====================================================================
Two-phase progressive training:

PHASE 1 (~13 min): Train a LARGER Transformer head on cached B1 features.
  - proj_dim=384, 3 layers, 8 heads, ffn=768
  - 40 epochs x ~20s = ~13 min
  - Warms up Transformer weights before backbone fine-tuning

PHASE 2 (~67 min): End-to-end fine-tuning (frozen→unfrozen backbone).
  - Unfreeze full EfficientNet-B1 backbone
  - Differential LR: backbone=1e-5 (prevent forgetting), head=5e-5
  - 20 epochs x ~200s = ~67 min

Total estimated: ~80 min  (within 1.5hr budget)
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

# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────
CHECKPOINT_B1 = Path('checkpoints/efficientnet_b1_cosine_ls.pth')
CACHE_DIR     = Path('cache_hybrid')
CKPT_P1       = Path('checkpoints/hybrid_v2_phase1.pth')
CKPT_FINAL    = Path('checkpoints/hybrid_v2_final.pth')
REPORT_DIR    = Path('research_docs/reports')
FIGURE_DIR    = Path('study')

# Transformer config (bigger than v1)
PROJ_DIM  = 384   # was 256
N_HEADS   = 8     # was 4
N_LAYERS  = 3     # was 2
FFN_DIM   = 768   # was 512
DROPOUT   = 0.1

# Phase 1
P1_EPOCHS = 40
P1_LR     = 5e-4

# Phase 2
P2_EPOCHS      = 20
P2_LR_HEAD     = 5e-5   # transformer head
P2_LR_BACKBONE = 1e-5   # EfficientNet backbone (small to avoid forgetting)

BATCH     = 64
LABEL_EPS = 0.1
DEVICE    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

for d in [CACHE_DIR, REPORT_DIR, FIGURE_DIR, CKPT_P1.parent]:
    d.mkdir(parents=True, exist_ok=True)

print(f"Device: {DEVICE}")
print(f"Transformer: proj={PROJ_DIM}, heads={N_HEADS}, layers={N_LAYERS}, ffn={FFN_DIM}")
print(f"Phase 1: {P1_EPOCHS} epochs @ lr={P1_LR}")
print(f"Phase 2: {P2_EPOCHS} epochs @ lr_head={P2_LR_HEAD}, lr_backbone={P2_LR_BACKBONE}\n")


# ─────────────────────────────────────────────────────────────────
# DATASETS
# ─────────────────────────────────────────────────────────────────
class WasteDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform
        self.classes = sorted(self.data['class_name'].unique())
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img = Image.open(Path(row['image_path'])).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.class_to_idx[row['class_name']]

    @property
    def num_classes(self): return len(self.classes)


class CachedFeatureDataset(Dataset):
    def __init__(self, feat_path, label_path):
        self.feats  = torch.load(feat_path)
        self.labels = torch.load(label_path)

    def __len__(self): return len(self.labels)
    def __getitem__(self, idx): return self.feats[idx], self.labels[idx]


# ─────────────────────────────────────────────────────────────────
# TRANSFORMER HEAD
# ─────────────────────────────────────────────────────────────────
class TransformerHead(nn.Module):
    def __init__(self, in_channels=1280, proj_dim=PROJ_DIM,
                 n_heads=N_HEADS, n_layers=N_LAYERS,
                 ffn_dim=FFN_DIM, num_classes=6, dropout=DROPOUT):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, proj_dim, 1, bias=False),
            nn.BatchNorm2d(proj_dim),
            nn.GELU(),
        )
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

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        B = x.size(0)
        x = self.proj(x)                              # (B, proj_dim, 7, 7)
        x = x.flatten(2).transpose(1, 2)             # (B, 49, proj_dim)
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1)             # (B, 50, proj_dim)
        x   = x + self.pos_embed
        x   = self.transformer(x)
        return self.head(self.drop(self.norm(x[:, 0])))


# ─────────────────────────────────────────────────────────────────
# FULL HYBRID MODEL (backbone + head — used in Phase 2)
# ─────────────────────────────────────────────────────────────────
class HybridModel(nn.Module):
    def __init__(self, backbone_features, head):
        super().__init__()
        self.backbone = backbone_features  # EfficientNet-B1 .features
        self.head     = head

    def forward(self, x):
        feats = self.backbone(x)           # (B, 1280, 7, 7)
        return self.head(feats)


# ─────────────────────────────────────────────────────────────────
# FEATURE EXTRACTION (reuse cache from v1 if exists)
# ─────────────────────────────────────────────────────────────────
def extract_and_cache(split, csv_path, backbone, transform):
    feat_path  = CACHE_DIR / f'{split}_feats.pt'
    label_path = CACHE_DIR / f'{split}_labels.pt'
    if feat_path.exists() and label_path.exists():
        print(f"  [{split}] cache found, reusing.")
        return
    print(f"  [{split}] extracting ...", end=' ', flush=True)
    t0 = time.time()
    ds = WasteDataset(csv_path, transform)
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    feats_all, labels_all = [], []
    backbone.eval()
    with torch.no_grad():
        for imgs, labels in dl:
            feats_all.append(backbone(imgs.to(DEVICE)).cpu())
            labels_all.append(labels)
    torch.save(torch.cat(feats_all),  feat_path)
    torch.save(torch.cat(labels_all), label_path)
    print(f"done in {time.time()-t0:.1f}s")


# ─────────────────────────────────────────────────────────────────
# TRAIN LOOP (generic)
# ─────────────────────────────────────────────────────────────────
def run_epoch(model, loader, criterion, optimizer=None, device=DEVICE):
    training = optimizer is not None
    model.train() if training else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for data, labels in loader:
            data, labels = data.to(device), labels.to(device)
            if training: optimizer.zero_grad()
            logits = model(data)
            loss   = criterion(logits, labels)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item() * data.size(0)
            correct    += (logits.argmax(1) == labels).sum().item()
            total      += data.size(0)
    return total_loss / total, correct / total * 100


def train_loop(model, train_loader, val_loader, optimizer, scheduler,
               epochs, ckpt_path, phase_name):
    criterion    = nn.CrossEntropyLoss(label_smoothing=LABEL_EPS)
    best_val_acc = 0.0
    history = {'train_acc': [], 'val_acc': [], 'train_loss': [], 'val_loss': []}

    print(f"\n{'='*65}")
    print(f"{phase_name}  ({epochs} epochs)")
    print(f"{'='*65}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader,   criterion)
        scheduler.step()
        elapsed = time.time() - t0

        marker = ''
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save({'model_state_dict': model.state_dict(),
                        'val_acc': best_val_acc, 'epoch': epoch}, ckpt_path)
            marker = '  [BEST]'

        history['train_acc'].append(tr_acc)
        history['val_acc'].append(va_acc)
        history['train_loss'].append(tr_loss)
        history['val_loss'].append(va_loss)

        print(f"Epoch [{epoch:2d}/{epochs}] ({elapsed:.1f}s) | "
              f"LR: {scheduler.get_last_lr()[0]:.2e}")
        print(f"  Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc:.2f}%")
        print(f"  Val   Loss: {va_loss:.4f} | Val   Acc: {va_acc:.2f}%{marker}")
        print("-" * 65)

    print(f"\n{phase_name} complete! Best Val Acc: {best_val_acc:.2f}%")
    return history, best_val_acc


# ─────────────────────────────────────────────────────────────────
# EVALUATE
# ─────────────────────────────────────────────────────────────────
def evaluate(model, loader, classes, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    preds_all, labels_all = [], []
    with torch.no_grad():
        for data, labels in loader:
            logits = model(data.to(DEVICE))
            preds_all.extend(logits.argmax(1).cpu().numpy())
            labels_all.extend(labels.numpy())
    acc    = accuracy_score(labels_all, preds_all) * 100
    report = classification_report(labels_all, preds_all, target_names=classes, digits=4)
    cm     = confusion_matrix(labels_all, preds_all)
    return acc, report, cm


# ─────────────────────────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────────────────────────
def save_confusion_matrix(cm, classes, test_acc, best_val_acc, fname):
    fig, ax = plt.subplots(figsize=(8, 7))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=7)
    ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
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
        f'EfficientNet-B1 + Transformer V2 (Two-Phase)\n'
        f'Test: {test_acc:.2f}%  |  Best Val: {best_val_acc:.2f}%',
        fontsize=10, fontweight='bold')
    ax.set_xlabel('Predicted', fontsize=9); ax.set_ylabel('True', fontsize=9)
    fig.tight_layout()
    path = FIGURE_DIR / fname
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


def save_curves(h1, h2, fname):
    e1 = list(range(1, len(h1['val_acc']) + 1))
    e2 = list(range(len(e1) + 1, len(e1) + len(h2['val_acc']) + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    ax1.plot(e1, h1['train_acc'], 'b-o', ms=3, label='P1 Train')
    ax1.plot(e1, h1['val_acc'],   'b--o', ms=3, label='P1 Val')
    ax1.plot(e2, h2['train_acc'], 'r-o', ms=3, label='P2 Train')
    ax1.plot(e2, h2['val_acc'],   'r--o', ms=3, label='P2 Val')
    ax1.axvline(x=len(e1) + 0.5, color='gray', linestyle=':', label='Phase boundary')
    ax1.set_title('Accuracy', fontweight='bold')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Accuracy (%)')
    ax1.legend(fontsize=8); ax1.grid(alpha=0.3)

    ax2.plot(e1, h1['val_loss'], 'b--o', ms=3, label='P1 Val Loss')
    ax2.plot(e2, h2['val_loss'], 'r--o', ms=3, label='P2 Val Loss')
    ax2.axvline(x=len(e1) + 0.5, color='gray', linestyle=':')
    ax2.set_title('Val Loss', fontweight='bold')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Loss')
    ax2.legend(fontsize=8); ax2.grid(alpha=0.3)

    fig.suptitle('Two-Phase Hybrid Training — EfficientNet-B1 + Transformer V2',
                 fontweight='bold')
    fig.tight_layout()
    path = FIGURE_DIR / fname
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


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

    # Augmented transform for Phase 2
    aug_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    classes   = sorted(pd.read_csv('data_splits/val.csv')['class_name'].unique())
    num_cls   = len(classes)
    print(f"Classes ({num_cls}): {classes}\n")

    # ── Load EfficientNet-B1 backbone ─────────────────────────────
    print("Loading EfficientNet-B1 backbone ...")
    full_model = models.efficientnet_b1(weights=None)
    full_model.classifier[1] = nn.Linear(
        full_model.classifier[1].in_features, num_cls)
    ckpt = torch.load(CHECKPOINT_B1, map_location='cpu')
    full_model.load_state_dict(ckpt['model_state_dict'])
    backbone_features = full_model.features   # (B, 1280, 7, 7)
    print(f"  Loaded from: {CHECKPOINT_B1}\n")

    # ── FEATURE CACHING for Phase 1 ───────────────────────────────
    print("Checking feature cache for Phase 1 ...")
    backbone_frozen = backbone_features
    for p in backbone_frozen.parameters():
        p.requires_grad_(False)
    backbone_frozen.eval().to(DEVICE)

    for split, csv in [('train', 'data_splits/train.csv'),
                       ('val',   'data_splits/val.csv'),
                       ('test',  'data_splits/test.csv')]:
        extract_and_cache(split, csv, backbone_frozen, transform)

    del backbone_frozen

    # ── Build Transformer head ────────────────────────────────────
    head = TransformerHead(
        in_channels=1280, proj_dim=PROJ_DIM,
        n_heads=N_HEADS, n_layers=N_LAYERS,
        ffn_dim=FFN_DIM, num_classes=num_cls
    )
    trainable = sum(p.numel() for p in head.parameters())
    print(f"\nTransformer head params: {trainable:,}  ({trainable/1e6:.2f} M)")

    # ════════════════════════════════════════════════════════
    # PHASE 1 — Train Transformer head on cached features
    # ════════════════════════════════════════════════════════
    train_cached = CachedFeatureDataset(CACHE_DIR/'train_feats.pt', CACHE_DIR/'train_labels.pt')
    val_cached   = CachedFeatureDataset(CACHE_DIR/'val_feats.pt',   CACHE_DIR/'val_labels.pt')
    train_cached_dl = DataLoader(train_cached, batch_size=BATCH, shuffle=True,  num_workers=0)
    val_cached_dl   = DataLoader(val_cached,   batch_size=BATCH, shuffle=False, num_workers=0)

    head.to(DEVICE)
    opt1  = torch.optim.AdamW(head.parameters(), lr=P1_LR, weight_decay=1e-4)
    sch1  = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=P1_EPOCHS, eta_min=1e-6)
    h1, best_p1 = train_loop(head, train_cached_dl, val_cached_dl,
                              opt1, sch1, P1_EPOCHS, CKPT_P1,
                              "PHASE 1 — Transformer Head (Cached Features)")

    # Load best phase-1 weights
    head.load_state_dict(torch.load(CKPT_P1, map_location=DEVICE)['model_state_dict'])
    print(f"\nPhase 1 best val acc: {best_p1:.2f}% — loading for Phase 2")

    # ════════════════════════════════════════════════════════
    # PHASE 2 — End-to-end fine-tune backbone + head
    # ════════════════════════════════════════════════════════
    # Unfreeze backbone
    for p in backbone_features.parameters():
        p.requires_grad_(True)
    backbone_features.train()

    hybrid = HybridModel(backbone_features, head).to(DEVICE)
    total_params = sum(p.numel() for p in hybrid.parameters() if p.requires_grad)
    print(f"Phase 2 trainable params: {total_params:,}  ({total_params/1e6:.2f} M)")

    # Differential LR: lower for backbone, higher for head
    opt2 = torch.optim.AdamW([
        {'params': hybrid.backbone.parameters(), 'lr': P2_LR_BACKBONE},
        {'params': hybrid.head.parameters(),     'lr': P2_LR_HEAD},
    ], weight_decay=1e-4)
    sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt2, T_max=P2_EPOCHS, eta_min=1e-7)

    # Re-create full image loaders WITH augmentation for training
    train_full_ds = WasteDataset('data_splits/train.csv', aug_transform)
    val_full_ds   = WasteDataset('data_splits/val.csv',   transform)
    train_full_dl = DataLoader(train_full_ds, batch_size=32, shuffle=True,  num_workers=0)
    val_full_dl   = DataLoader(val_full_ds,   batch_size=32, shuffle=False, num_workers=0)

    h2, best_p2 = train_loop(hybrid, train_full_dl, val_full_dl,
                              opt2, sch2, P2_EPOCHS, CKPT_FINAL,
                              "PHASE 2 — End-to-End Fine-Tuning (Backbone + Head)")

    # ════════════════════════════════════════════════════════
    # EVALUATION on test set
    # ════════════════════════════════════════════════════════
    print(f"\n{'='*65}")
    print("FINAL EVALUATION on Test Set")
    print(f"{'='*65}")
    test_full_ds = WasteDataset('data_splits/test.csv', transform)
    test_full_dl = DataLoader(test_full_ds, batch_size=32, shuffle=False, num_workers=0)

    test_acc, report, cm = evaluate(hybrid, test_full_dl, classes, CKPT_FINAL)

    print(f"\nTest Accuracy : {test_acc:.2f}%")
    print(f"Best Val Acc  : {best_p2:.2f}%")
    print("\nClassification Report:")
    print(report)

    # Save report
    rpt = REPORT_DIR / 'classification_report_hybrid_v2_twophase.txt'
    with open(rpt, 'w') as f:
        f.write("Model: EfficientNet-B1 + Transformer (Two-Phase Hybrid V2)\n")
        f.write(f"Transformer: proj={PROJ_DIM}, heads={N_HEADS}, layers={N_LAYERS}, ffn={FFN_DIM}\n")
        f.write(f"Phase 1: {P1_EPOCHS} epochs (head only). Phase 2: {P2_EPOCHS} epochs (end-to-end).\n")
        f.write(f"Best Val Acc (Phase 2): {best_p2:.2f}%\n")
        f.write(f"Test Accuracy: {test_acc:.2f}%\n")
        f.write("="*70 + "\n\n")
        f.write(report)
    print(f"Report saved: {rpt}")

    # Plots
    save_confusion_matrix(cm, classes, test_acc, best_p2,
                          'confusion_matrix_hybrid_v2_twophase.png')
    save_curves(h1, h2, 'training_curves_hybrid_v2_twophase.png')

    # Final summary
    elapsed = (time.time() - total_t0) / 60
    print(f"\n{'='*65}")
    print("FINAL COMPARISON")
    print(f"{'='*65}")
    print(f"{'Model':<45} {'Test Acc':>10}")
    print("-" * 57)
    print(f"{'EfficientNet-B1 Cosine+LS (baseline best)':<45} {'93.42%':>10}")
    print(f"{'Hybrid V1 (2-layer, frozen backbone)':<45} {'93.68%':>10}")
    print(f"{'Hybrid V2 (3-layer, two-phase) [THIS RUN]':<45} {test_acc:>9.2f}%")
    print("-" * 57)
    diff = test_acc - 93.42
    sign = '+' if diff >= 0 else ''
    print(f"{'Improvement vs EfficientNet-B1 best':<45} {sign+f'{diff:.2f}%':>10}")
    print(f"\nTotal runtime: {elapsed:.1f} minutes")
    print("\n[SUCCESS] Two-phase hybrid training complete!")


if __name__ == '__main__':
    main()
