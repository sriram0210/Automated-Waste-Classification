# TrashType Waste Classification — Lightweight CNN Benchmark for Raspberry Pi 4B

A deep learning benchmark for **fine-grained, 6-class waste classification** targeting the **Raspberry Pi 4 Model B** edge device. All models are ≤6M parameters and validated for real-time CPU inference.

---

## 📊 Dataset

**TrashType_Image_Dataset**: 2,527 images across 6 waste classes

| Class | Images | % |
|-------|--------|---|
| Cardboard | 403 | 15.9% |
| Glass | 501 | 19.8% |
| Metal | 410 | 16.2% |
| Paper | 594 | 23.5% |
| Plastic | 482 | 19.1% |
| Trash *(minority)* | 137 | 5.4% |

**Split**: Stratified 70/15/15 (train=1768 / val=379 / test=380), `random_seed=42`

---

## 🎯 Target Edge Device: Raspberry Pi 4B

| Spec | Value |
|------|-------|
| CPU | Quad-core Cortex-A72 @ 1.5 GHz |
| RAM | 4 GB LPDDR4 |
| GPU | None (CPU inference only) |
| Power | ~15 W |
| Cost | ~₹4,500 |

**Constraints**: Model size ≤ 50 MB · Latency ≤ 150 ms/image · No cloud dependency

---

## 📈 Benchmark Results

### Final Accuracy & Edge Performance

| Model | Params | Size | Test Acc | RPi4 Latency | Edge Score |
|-------|--------|------|----------|-------------|------------|
| **EfficientNet-B0** ⭐ | 4.0M | 15.4 MB | **92.63%** | 85 ms | 1.09 |
| **ShuffleNetV2 x1.0** 🚀 | 2.3M | 4.8 MB | **89.74%** | 25 ms | **3.59** |
| MobileNetV3-Large | 5.4M | 16.1 MB | 87.89% | 34 ms | 2.59 |
| ResNet-50 *(ref, too large)* | 23.5M | 90 MB | 87.37% | 89 ms | 0.98 |
| MobileNetV3-Small | 2.5M | 5.8 MB | 86.84% | 20 ms | 4.34 |
| MobileNetV2 | 3.4M | 8.5 MB | 83.16% | 30 ms | 2.77 |

> **Edge Score = Test Accuracy / RPi4 Latency (ms)** — higher is better for real-time sorting

**⭐ EfficientNet-B0** — choose when accuracy is priority (92.63%, ~5 items/sec)  
**🚀 ShuffleNetV2 x1.0** — choose when speed is priority (89.74%, 3× faster, smallest model at 4.8 MB)

### Augmentation Results (EfficientNet-B0)

| Strategy | Test Acc | Change |
|----------|----------|--------|
| Baseline (standard aug) | 91.58% | — |
| Aggressive RandAugment (mag=10) | 89.74% | -1.84% ❌ |
| Milder RandAugment (mag=7) | **92.63%** | **+1.05%** ✅ |
| Focal Loss (α=0.25, γ=2.0) | **92.63%** | **+1.05%** ✅ |

---

## 🏗️ Project Structure

```
waste2/
├── TrashType_Image_Dataset/        # 2527 images, 6 class folders
├── data_splits/                    # CSV split files (train/val/test)
├── checkpoints/                    # Saved model weights (.pth)
├── plots/                          # Confusion matrices, grid plots
├── research_docs/
│   ├── research_paper.md           # Full research paper
│   ├── benchmark_results.md        # Detailed analysis
│   ├── lightweight_benchmark.csv   # Final results table
│   └── reports/                    # Per-model classification reports
├── data_setup.py                   # Stratified dataset splitting
├── train.py                        # Multi-arch training script
├── train_advanced.py               # RandAugment / MixUp training
├── train_focal_loss.py             # Focal Loss training
├── evaluate.py                     # Evaluation with confusion matrix
├── evaluate_all.py                 # Batch evaluation all models
├── eval_focal.py                   # Focal Loss model evaluator
├── evaluate_tta.py                 # Test-Time Augmentation eval
├── visualize_dataset.py            # Dataset sample grid plots
└── requirements.txt
```

---

## 🚀 Quick Start

### Install dependencies
```bash
pip install -r requirements.txt
```

### Prepare dataset splits
```bash
python data_setup.py
```

### Train lightweight models (RPi4-targeted)
```bash
# Best accuracy
python train.py --arch efficientnet_b0 --epochs 20 --batch_size 32

# Best edge score (fastest, smallest)
python train.py --arch shufflenet_v2_x1_0 --epochs 20 --batch_size 32

# Other lightweight architectures
python train.py --arch mobilenet_v2 --epochs 20 --batch_size 32
python train.py --arch mobilenet_v3_small --epochs 20 --batch_size 32
python train.py --arch mobilenet_v3_large --epochs 20 --batch_size 32
```

Available `--arch` choices:
`resnet50` · `efficientnet_b0` · `mobilenet_v2` · `mobilenet_v3_small` · `mobilenet_v3_large` · `shufflenet_v2_x1_0`

### Evaluate all models at once
```bash
python evaluate_all.py
```

### Advanced training (ablations)
```bash
# Milder RandAugment (+1.05% accuracy)
python train_advanced.py --arch efficientnet_b0 --augmentation randaugment --epochs 20

# Focal Loss for class imbalance (+1.05% accuracy)
python train_focal_loss.py
```

---

## 🤖 Theoretical Waste Sorting System (RPi4)

```
[Conveyor Belt] → [Pi Camera v2] → [RPi4B: CNN Inference] → [Servo/Flap → 6 Bins]
```

| Component | Cost |
|-----------|------|
| Raspberry Pi 4B (4GB) | ₹4,500 |
| Pi Camera Module v2 | ₹1,200 |
| Servo × 6 + driver | ₹850 |
| Conveyor belt + DC motor | ₹2,000 |
| IR Proximity Sensor | ₹150 |
| Power + enclosure | ₹1,800 |
| **Total** | **~₹10,500** |

**Throughput**: ~5-7 items/second (300-420 items/minute)

---

## 📝 Research Documentation

- [Research Paper](research_docs/research_paper.md)
- [Benchmark Results](research_docs/benchmark_results.md)
- [Full Benchmark CSV](research_docs/lightweight_benchmark.csv)
- [Classification Reports](research_docs/reports/)

---

## 📄 License

For educational and research purposes.
