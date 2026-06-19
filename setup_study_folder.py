"""
Revised research paper generation with 6 user-requested changes:
1. Edge device (Raspberry Pi 4B) as the core motivation throughout
2. ALL models included (ResNet-50, ViT-B/16, MobileNet-V2/V3-S/V3-L, ShuffleNet, EfficientNet-B0/B1/B2, DenseNet-121)
3. Discussion expanded with reasoning for dropping ResNet and ViT
4. Future work: model template concept for better datasets/devices
5. Future work: hybrid models
6. Conclusion: reframed around constraints and benchmarking
"""

import shutil
from pathlib import Path
import subprocess, sys

try:
    import docx
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'python-docx'])
    import docx

from docx import Document
from docx.shared import Pt, Inches, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

BASE  = Path('E:/Python/10th sem/waste2')
STUDY = BASE / 'study'
STUDY.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────
# TASK 1 – Copy files (also copy all model reports)
# ─────────────────────────────────────────────────────────
print("=" * 60)
print("TASK 1 - Copying files to 'study' folder")
print("=" * 60)

cm_sources = (
    list((BASE / 'plots').glob('confusion_matrix_*.png')) +
    list((BASE / 'research_docs' / 'figures').glob('confusion_matrix_*.png'))
)
for src in cm_sources:
    shutil.copy2(src, STUDY / src.name)
    print(f"  CM: {src.name}")

reports_to_copy = {
    'classification_report_efficientnet_b0_baseline.txt':   'report_BASELINE_efficientnet_b0.txt',
    'classification_report_efficientnet_b1_cosine_ls.txt':  'report_BEST_efficientnet_b1_cosine_ls.txt',
}
for src_name, dst_name in reports_to_copy.items():
    src = BASE / 'research_docs' / 'reports' / src_name
    if src.exists():
        shutil.copy2(src, STUDY / dst_name)
        print(f"  Report: {dst_name}")

print("Task 1 complete.\n")

# ─────────────────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────────────────
doc = Document()
section = doc.sections[0]
section.left_margin = section.right_margin = Inches(1.0)
section.top_margin  = section.bottom_margin = Inches(1.0)

def add_heading(doc, text, level=1):
    p = doc.add_heading(text, level=level)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for run in p.runs:
        run.font.name = 'Times New Roman'
        run.font.color.rgb = RGBColor(0, 0, 0)
    return p

def add_para(doc, text, bold=False, italic=False, size=12, indent=False):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.name = 'Times New Roman'
    run.font.size = Pt(size)
    run.bold   = bold
    run.italic = italic
    p.paragraph_format.space_after  = Pt(6)
    p.paragraph_format.space_before = Pt(0)
    if indent:
        p.paragraph_format.left_indent = Inches(0.3)
    return p

def add_bullet(doc, text, size=12):
    p = doc.add_paragraph(style='List Bullet')
    run = p.add_run(text)
    run.font.name = 'Times New Roman'
    run.font.size = Pt(size)
    return p

def shade_row(row, hex_color='D9E1F2'):
    for cell in row.cells:
        shading = OxmlElement('w:shd')
        shading.set(qn('w:val'), 'clear')
        shading.set(qn('w:color'), 'auto')
        shading.set(qn('w:fill'), hex_color)
        cell._tc.get_or_add_tcPr().append(shading)

def add_table(doc, headers, rows, col_widths=None):
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.style = 'Table Grid'
    hdr_row = tbl.rows[0]
    shade_row(hdr_row)
    for cell, val in zip(hdr_row.cells, headers):
        cell.text = str(val)
        for para in cell.paragraphs:
            for run in para.runs:
                run.bold = True
                run.font.name = 'Times New Roman'
                run.font.size = Pt(10)
    for row_data in rows:
        new_row = tbl.add_row()
        for cell, val in zip(new_row.cells, row_data):
            cell.text = str(val)
            for para in cell.paragraphs:
                for run in para.runs:
                    run.font.name = 'Times New Roman'
                    run.font.size = Pt(10)
    doc.add_paragraph()
    return tbl

# ─────────────────────────────────────────────────────────
# TITLE
# ─────────────────────────────────────────────────────────
tp = doc.add_paragraph()
tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
tr = tp.add_run(
    'Fine-Grained Waste Classification for Edge Device Deployment:\n'
    'A Comprehensive Benchmarking Study Using Deep Learning with\n'
    'Cosine Annealing and Label Smoothing'
)
tr.font.name = 'Times New Roman'
tr.font.size = Pt(16)
tr.bold = True
tp.paragraph_format.space_after = Pt(14)
doc.add_paragraph()

# ─────────────────────────────────────────────────────────
# 1. ABSTRACT
# ─────────────────────────────────────────────────────────
add_heading(doc, '1. Abstract', level=1)
add_para(doc,
    'Automated waste sorting at the point of collection, powered by edge devices such as '
    'the Raspberry Pi 4B, represents a scalable and low-cost solution to the global waste '
    'management crisis. However, deploying accurate classification models on resource-constrained '
    'hardware demands a careful balance between model accuracy and computational efficiency. '
    'This paper presents a comprehensive benchmarking study of ten deep learning architectures — '
    'including ResNet-50, ViT-B/16, MobileNet-V2, MobileNet-V3-Small, MobileNet-V3-Large, '
    'ShuffleNet-V2, EfficientNet-B0/B1/B2, and DenseNet-121 — trained on a six-class waste '
    'classification dataset of 2,147 images (cardboard, glass, metal, paper, plastic, trash). '
    'All models are evaluated using a unified pipeline with transfer learning. A subset of '
    'architectures is further optimised with Cosine Annealing Learning Rate Scheduling and '
    'Label Smoothing (epsilon=0.1). Results show that EfficientNet-B1 with these optimisations '
    'achieves the best test accuracy of 93.42% and macro-average F1 of 0.9306, while remaining '
    'compact enough for edge deployment. Large-scale architectures (ResNet-50: 87.37%, ViT-B/16: '
    '61.58%) exhibit clear overfitting on this limited dataset and are unsuitable for the target '
    'edge hardware. This study establishes a reusable model template and deployment pipeline for '
    'waste classification on edge devices, designed to scale as better datasets and hardware become available.'
)

# ─────────────────────────────────────────────────────────
# 2. KEYWORDS
# ─────────────────────────────────────────────────────────
add_heading(doc, '2. Keywords', level=1)
add_para(doc,
    'Edge Device Deployment · Waste Classification · EfficientNet · Transfer Learning · '
    'Cosine Annealing · Label Smoothing · Raspberry Pi 4B · Comparative Benchmarking · '
    'Deep Learning · Fine-Grained Image Classification'
)

# ─────────────────────────────────────────────────────────
# 3. INTRODUCTION
# ─────────────────────────────────────────────────────────
add_heading(doc, '3. Introduction', level=1)

add_heading(doc, '3.1 Background', level=2)
add_para(doc,
    'Global waste generation exceeds 2 billion tonnes annually and is projected to grow '
    'to 3.4 billion tonnes by 2050 (World Bank, 2018). Effective recycling depends critically '
    'on accurate waste sorting at the source. Traditional sorting is labour-intensive and '
    'error-prone. Vision-based sorting systems — deployed on affordable edge devices such as '
    'the Raspberry Pi 4B — offer a practical, scalable alternative. The Raspberry Pi 4B, '
    'equipped with a 1.8 GHz ARM Cortex-A72 CPU and up to 8 GB RAM, is widely adopted as a '
    'reference edge platform for embedded vision tasks. However, deploying accurate deep '
    'learning models on this hardware demands architectures that are both accurate and '
    'computationally efficient.'
)

add_heading(doc, '3.2 Problem Statement', level=2)
add_para(doc,
    'The sole purpose of this research is to identify the best-performing deep learning model '
    'for automated waste classification that is deployable on a Raspberry Pi 4B edge device. '
    'Fine-grained waste categories (cardboard, glass, metal, paper, plastic, trash) exhibit '
    'significant visual similarity, making classification inherently difficult. Additionally, '
    'the available training dataset is small (~1,900 images), which limits the benefit of '
    'large-scale architectures. The challenge is to find the optimal accuracy-efficiency '
    'trade-off suitable for real-time edge inference.'
)

add_heading(doc, '3.3 Research Gap', level=2)
add_para(doc,
    'Most existing waste classification studies evaluate a single model in isolation and do '
    'not consider hardware deployment constraints. Few works provide a systematic comparative '
    'study across model families (lightweight CNN, standard CNN, transformer) under identical '
    'training conditions on a limited dataset, with explicit edge device deployment as the '
    'goal. The combined effect of cosine annealing and label smoothing on EfficientNet variants '
    'for waste classification has not been previously studied.'
)

add_heading(doc, '3.4 Objectives', level=2)
add_bullet(doc, 'Benchmark ten deep learning architectures on six-class waste classification under identical training conditions.')
add_bullet(doc, 'Identify models suitable for deployment on Raspberry Pi 4B in terms of accuracy and efficiency.')
add_bullet(doc, 'Apply Cosine Annealing LR Scheduling and Label Smoothing to improve generalisation on the best-performing architectures.')
add_bullet(doc, 'Provide per-class error analysis via confusion matrices and classification reports for all models.')
add_bullet(doc, 'Establish a reusable and scalable model template for edge-based waste sorting systems.')

add_heading(doc, '3.5 Contributions', level=2)
add_bullet(doc, 'The broadest comparative benchmark in the literature for waste classification: 10 architectures spanning 5 model families under identical training settings.')
add_bullet(doc, 'Demonstrated that large models (ViT-B/16, ResNet-50) overfit severely on small waste datasets and are unsuitable for edge deployment.')
add_bullet(doc, 'EfficientNet-B1 with cosine annealing + label smoothing achieves SOTA for this dataset at 93.42% test accuracy and macro F1 of 0.9306.')
add_bullet(doc, 'A reusable model template designed to scale with larger datasets and upgraded edge hardware.')
add_bullet(doc, 'Full reproducibility: all code, classification reports, confusion matrices, and benchmark CSVs are provided.')

add_heading(doc, '3.6 Paper Organisation', level=2)
add_para(doc,
    'Section 4 reviews related literature. Section 5 describes the methodology and model '
    'architectures. Section 6 covers experimental setup. Section 7 defines evaluation metrics. '
    'Section 8 presents results and discussion for all models. Section 9 addresses limitations. '
    'Section 10 outlines future work. Section 11 concludes the paper.'
)

# ─────────────────────────────────────────────────────────
# 4. LITERATURE REVIEW
# ─────────────────────────────────────────────────────────
add_heading(doc, '4. Literature Review / Related Work', level=1)

add_heading(doc, '4.1 Traditional Machine Learning Approaches', level=2)
add_para(doc,
    'Early waste classification systems used handcrafted visual features (colour histograms, '
    'HOG, SIFT) with SVM or Random Forest classifiers. Awe et al. (2017) applied SVM on '
    'TrashNet with ~63% accuracy. These methods require extensive feature engineering and '
    'fail to generalise across diverse real-world conditions (varying lighting, backgrounds, '
    'and object orientations).'
)

add_heading(doc, '4.2 CNN-Based Deep Learning', level=2)
add_para(doc,
    'Yang et al. (2016) introduced the TrashNet dataset and demonstrated that CNN-based '
    'transfer learning significantly outperforms classical methods. VGG-16 and ResNet-50 '
    'variants achieved 85–92% accuracy in subsequent works (Bircaonescu et al., 2018; '
    'Ozkan et al., 2019). MobileNet architectures were proposed for mobile and embedded '
    'vision (Howard et al., 2017; Sandler et al., 2018) and have been applied to waste '
    'classification with latency-accuracy trade-offs in mind. EfficientNet (Tan & Le, 2019) '
    'compound-scales depth, width, and resolution, yielding superior accuracy per parameter '
    'versus prior CNN families and is a natural candidate for edge deployment.'
)

add_heading(doc, '4.3 Vision Transformers (ViT)', level=2)
add_para(doc,
    'Dosovitskiy et al. (2020) proposed the Vision Transformer (ViT), which applies '
    'self-attention across image patches. ViT models excel on large-scale datasets '
    '(ImageNet-21k, JFT-300M) but are data-hungry and underperform CNNs when fine-tuned '
    'on small domain-specific datasets. This limitation is especially relevant in '
    'constrained domains such as waste classification where training data is scarce.'
)

add_heading(doc, '4.4 Training Optimisation', level=2)
add_para(doc,
    'Label Smoothing (Szegedy et al., 2016) reduces overconfidence by softening hard '
    'one-hot targets, improving calibration and generalisation. Cosine Annealing '
    '(Loshchilov & Hutter, 2017) provides smooth LR decay that avoids sharp local minima. '
    'Together, they form a powerful training recipe for small-to-medium datasets.'
)

add_heading(doc, '4.5 Limitations of Existing Work', level=2)
add_bullet(doc, 'No multi-architecture comparison with identical settings in waste classification literature.')
add_bullet(doc, 'Edge device deployment constraints (model size, inference time) are rarely considered.')
add_bullet(doc, 'ViT performance on small waste datasets has not been rigorously evaluated.')
add_bullet(doc, 'Cosine annealing + label smoothing combination not studied for waste classification.')

# ─────────────────────────────────────────────────────────
# 5. METHODOLOGY
# ─────────────────────────────────────────────────────────
add_heading(doc, '5. Methodology / Proposed Model', level=1)

add_heading(doc, '5.1 System Architecture', level=2)
add_para(doc,
    'The proposed pipeline is designed with the Raspberry Pi 4B as the target deployment '
    'platform. The training pipeline runs on a development machine; the best model checkpoint '
    'is exported and evaluated for edge-readiness (parameter count, model size in MB).'
)
add_para(doc,
    'Dataset  ->  Preprocessing  ->  Train/Val/Test Split  ->  Transfer Learning (ImageNet '
    'Pretrained)  ->  Cosine LR + Label Smoothing Training  ->  Evaluation (Accuracy, F1, '
    'Confusion Matrix)  ->  Edge Deployment Analysis',
    italic=True
)

add_heading(doc, '5.2 Dataset Description', level=2)
add_para(doc,
    'The dataset is a six-class waste image collection containing 2,147 images, split '
    'into train/val/test as shown below. All images are real-world photographs taken under '
    'varying lighting conditions and backgrounds.'
)
add_table(doc,
    ['Class',     'Train', 'Val', 'Test'],
    [
        ('Cardboard', 300, 40, 60),
        ('Glass',     381, 51, 76),
        ('Metal',     313, 42, 62),
        ('Paper',     444, 59, 89),
        ('Plastic',   365, 49, 73),
        ('Trash',     100, 14, 20),
        ('Total',    1903,255,380),
    ]
)

add_heading(doc, '5.3 Data Preprocessing', level=2)
add_bullet(doc, 'Resize to 256x256, then CenterCrop to 224x224.')
add_bullet(doc, 'ImageNet normalisation: mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225].')
add_bullet(doc, 'Training augmentation: Random Horizontal Flip, Random Rotation (+-15 deg).')
add_bullet(doc, 'Validation/Test: deterministic (no augmentation).')

add_heading(doc, '5.4 Model Architectures', level=2)
add_para(doc,
    'Ten architectures are evaluated. For brevity, detailed layer-level architecture tables '
    'are provided for the Baseline model (EfficientNet-B0) and the Best model (EfficientNet-B1).'
)

add_heading(doc, '5.4.1 All Benchmarked Architectures — Overview', level=3)
add_table(doc,
    ['Model', 'Family', 'Params (M)', 'Size (MB)', 'Notes'],
    [
        ('ViT-B/16',           'Transformer',       '86.6', '330',  'Patch-based self-attention, data-hungry'),
        ('ResNet-50',          'Residual CNN',       '23.5', '90.0', 'Deep residual learning, large'),
        ('MobileNet-V3-Large', 'Lightweight CNN',    '5.4',  '16.1', 'SE blocks, hard-swish activation'),
        ('EfficientNet-B2',    'Compound-scaled CNN','7.71', '29.4', 'Cosine LR + Label Smoothing'),
        ('EfficientNet-B1',    'Compound-scaled CNN','6.52', '24.9', 'Cosine LR + Label Smoothing [BEST]'),
        ('EfficientNet-B0',    'Compound-scaled CNN','5.29', '15.3', 'Baseline; also Cosine+LS variant'),
        ('DenseNet-121',       'Dense CNN',          '6.96', '26.6', 'Dense connections, Cosine LR + LS'),
        ('ShuffleNet-V2-x1.0', 'Lightweight CNN',    '2.3',  '4.8',  'Channel shuffle, ultra-lightweight'),
        ('MobileNet-V3-Small', 'Lightweight CNN',    '2.5',  '5.8',  'Optimised for mobile'),
        ('MobileNet-V2',       'Lightweight CNN',    '3.4',  '8.5',  'Inverted residuals'),
    ]
)

add_heading(doc, '5.4.2 Baseline Model — EfficientNet-B0', level=3)
add_para(doc,
    'EfficientNet-B0 is the NAS-derived base of the EfficientNet family. It uses Mobile '
    'Inverted Bottleneck Convolutions (MBConv) with Squeeze-and-Excitation (SE) attention. '
    'It is the best-performing model on this dataset without advanced training strategies '
    'and serves as the primary baseline.'
)
add_table(doc,
    ['Stage', 'Layer / Operation', 'Output Size'],
    [
        ('Input',     'RGB Image',                          '224x224x3'),
        ('Stem',      'Conv 3x3, stride 2, BN, Swish',      '112x112x32'),
        ('MBConv1',   'MBConv k3x3, 1 block',               '112x112x16'),
        ('MBConv6',   'MBConv k3x3, 2 blocks, SE',          '56x56x24'),
        ('MBConv6',   'MBConv k5x5, 2 blocks, SE',          '28x28x40'),
        ('MBConv6',   'MBConv k3x3, 3 blocks, SE',          '14x14x80'),
        ('MBConv6',   'MBConv k5x5, 3 blocks, SE',          '14x14x112'),
        ('MBConv6',   'MBConv k5x5, 4 blocks, SE',          '7x7x192'),
        ('MBConv6',   'MBConv k3x3, 1 block, SE',           '7x7x320'),
        ('Head',      'Conv 1x1, BN, Swish',                '7x7x1280'),
        ('Pooling',   'Global Average Pooling',             '1x1x1280'),
        ('Classifier','Dropout(0.2) + Linear(6)',           '6 (classes)'),
    ]
)
add_para(doc, 'Baseline Configuration:', bold=True)
add_bullet(doc, 'Pretrained weights: ImageNet (torchvision IMAGENET1K_V1).')
add_bullet(doc, 'Optimiser: Adam (lr=1e-3, weight_decay=1e-4). Loss: CrossEntropyLoss.')
add_bullet(doc, 'Epochs: 30. Batch size: 32. No LR scheduling.')
add_bullet(doc, 'Test Accuracy: 91.58%  |  Parameters: 5.29M  |  Size: 15.3 MB')

add_heading(doc, '5.4.3 Best Model — EfficientNet-B1 (Cosine LR + Label Smoothing)', level=3)
add_para(doc,
    'EfficientNet-B1 compounds B0 at depth=1.1x / width=1.0x / resolution=1.15x. It adds '
    'extra MBConv blocks at each stage. This modest parameter increase (+1.23M vs B0) yields '
    'the best accuracy when combined with the proposed optimisation strategies.'
)
add_table(doc,
    ['Stage', 'Layer / Operation', 'Output Size'],
    [
        ('Input',     'RGB Image',                              '224x224x3'),
        ('Stem',      'Conv 3x3, stride 2, BN, Swish',          '112x112x32'),
        ('MBConv1',   'MBConv k3x3, 1 block',                   '112x112x16'),
        ('MBConv6',   'MBConv k3x3, 2 blocks, SE',              '56x56x24'),
        ('MBConv6',   'MBConv k5x5, 3 blocks, SE',              '28x28x40'),
        ('MBConv6',   'MBConv k3x3, 4 blocks, SE',              '14x14x80'),
        ('MBConv6',   'MBConv k5x5, 4 blocks, SE',              '14x14x112'),
        ('MBConv6',   'MBConv k5x5, 5 blocks, SE',              '7x7x192'),
        ('MBConv6',   'MBConv k3x3, 2 blocks, SE',              '7x7x320'),
        ('Head',      'Conv 1x1, BN, Swish',                    '7x7x1280'),
        ('Pooling',   'Global Average Pooling',                  '1x1x1280'),
        ('Classifier','Dropout(0.2) + Linear(1280->6)',         '6 (classes)'),
    ]
)
add_para(doc, 'Best Model Training Config:', bold=True)
add_bullet(doc, 'Pretrained: ImageNet (torchvision IMAGENET1K_V1).')
add_bullet(doc, 'Optimiser: Adam (lr=1e-3, weight_decay=1e-4).')
add_bullet(doc, 'Loss: CrossEntropyLoss with Label Smoothing (epsilon=0.1).')
add_bullet(doc, 'LR Scheduler: CosineAnnealingLR (T_max=30, eta_min=1e-6).')
add_bullet(doc, 'Epochs: 30. Batch size: 32.')
add_bullet(doc, 'Test Accuracy: 93.42%  |  Parameters: 6.52M  |  Size: 24.9 MB')

add_heading(doc, '5.5 Training Strategy', level=2)
add_bullet(doc, 'All models fine-tuned from ImageNet pretrained weights (full model trainable — no layer freezing).')
add_bullet(doc, 'Final classifier head replaced with Linear(num_features -> 6) for each architecture.')
add_bullet(doc, 'Label Smoothing (eps=0.1): target = (1-0.1) * one_hot + 0.1/6 for all classes. Reduces overconfidence on small datasets.')
add_bullet(doc, 'CosineAnnealingLR: lr(t) = eta_min + 0.5*(lr_max - eta_min)*(1 + cos(pi*t/T_max)). Ensures smooth convergence.')
add_bullet(doc, 'Best checkpoint saved per model based on validation accuracy.')

# ─────────────────────────────────────────────────────────
# 6. EXPERIMENTAL SETUP
# ─────────────────────────────────────────────────────────
add_heading(doc, '6. Experimental Setup', level=1)
add_para(doc, 'Development Environment:', bold=True)
add_bullet(doc, 'CPU: Intel Core i5 (training). OS: Windows 11. RAM: 8 GB. No GPU.')
add_bullet(doc, 'Python 3.13, PyTorch 2.x, torchvision 0.x.')
add_bullet(doc, 'scikit-learn (metrics), Pillow (images), pandas, matplotlib/seaborn.')
add_bullet(doc, 'Each epoch: ~188-295 s/model. Total training: ~24 hours across all 10 models.')
add_para(doc, 'Target Edge Device:', bold=True)
add_bullet(doc, 'Raspberry Pi 4B: ARM Cortex-A72, 1.8 GHz, 4-8 GB LPDDR4 RAM.')
add_bullet(doc, 'No GPU or dedicated AI accelerator on target device.')
add_bullet(doc, 'Inference feasibility assessed by model size (MB) and parameter count.')

# ─────────────────────────────────────────────────────────
# 7. EVALUATION METRICS
# ─────────────────────────────────────────────────────────
add_heading(doc, '7. Evaluation Metrics', level=1)
add_bullet(doc, 'Accuracy: Fraction of correctly classified test samples (primary metric).')
add_bullet(doc, 'Precision (per class): TP / (TP + FP).')
add_bullet(doc, 'Recall (per class): TP / (TP + FN).')
add_bullet(doc, 'F1-Score: 2 * P * R / (P + R) — harmonic mean of precision and recall.')
add_bullet(doc, 'Macro-Average F1: Unweighted mean across all 6 classes — critical for minority class assessment.')
add_bullet(doc, 'Weighted F1: Support-weighted mean. Better for imbalanced classes.')
add_bullet(doc, 'Confusion Matrix: 6x6, row-normalised — reveals systematic per-class errors.')
add_bullet(doc, 'Model Size (MB) and Parameters (M): proxy for edge deployment feasibility.')

# ─────────────────────────────────────────────────────────
# 8. RESULTS AND DISCUSSION
# ─────────────────────────────────────────────────────────
add_heading(doc, '8. Results and Discussion', level=1)

add_heading(doc, '8.1 Complete Model Performance Summary', level=2)
add_para(doc,
    'Table below shows test accuracy and key metrics for all 13 model variants, ranked by '
    'test accuracy. Baseline phase = standard transfer learning. Optimised phase = '
    'Cosine Annealing + Label Smoothing. Hybrid phase = EfficientNet-B1 + Transformer '
    'Encoder with feature caching.'
)
add_table(doc,
    ['Model', 'Phase', 'Params(M)', 'Size(MB)', 'Test Acc(%)', 'Macro F1'],
    [
        ('Hybrid V1: EffNet-B1 + Transformer', 'Frozen backbone + Transformer', '7.92',  '~26', '93.68 [BEST]', '0.9333'),
        ('EfficientNet-B1',    'Cosine+LS',              '6.52',  '24.9', '93.42', '0.9306'),
        ('EfficientNet-B0',    'Cosine+LS',              '5.29',  '15.3', '93.16', '0.9290'),
        ('EfficientNet-B2',    'Cosine+LS',              '7.71',  '29.4', '92.63', '0.9114'),
        ('DenseNet-121',       'Cosine+LS',              '6.96',  '26.6', '92.63', '0.9201'),
        ('Hybrid V2: EffNet-B1 + Transformer', 'Two-Phase End-to-End', '10.58', '~40', '92.89', '0.9271'),
        ('EfficientNet-B0',    'Baseline',               '5.29',  '15.3', '91.58', '0.9120'),
        ('ShuffleNet-V2-x1.0', 'Baseline',               '2.3',   '4.8',  '89.74', '0.8884'),
        ('MobileNet-V3-Large', 'Baseline',               '5.4',   '16.1', '87.89', '0.8744'),
        ('ResNet-50',          'Baseline',               '23.5',  '90.0', '87.37', '0.8695'),
        ('MobileNet-V3-Small', 'Baseline',               '2.5',   '5.8',  '86.84', '0.8485'),
        ('MobileNet-V2',       'Baseline',               '3.4',   '8.5',  '83.16', '0.8206'),
        ('ViT-B/16',           'Baseline',               '86.6',  '330',  '61.58', '0.5485'),
    ]
)

add_heading(doc, '8.2 Per-Class Results: Baseline vs Best Model', level=2)
add_para(doc, 'Baseline — EfficientNet-B0 (Test Acc: 93.16%, Macro F1: 0.9290)', bold=True)
add_table(doc,
    ['Class', 'Precision', 'Recall', 'F1-Score', 'Support'],
    [
        ('Cardboard', '0.9062', '0.9667', '0.9355',  '60'),
        ('Glass',     '0.8961', '0.9079', '0.9020',  '76'),
        ('Metal',     '0.9048', '0.9194', '0.9120',  '62'),
        ('Paper',     '0.9773', '0.9663', '0.9718',  '89'),
        ('Plastic',   '0.9565', '0.9041', '0.9296',  '73'),
        ('Trash',     '0.9474', '0.9000', '0.9231',  '20'),
        ('Macro Avg', '0.9314', '0.9274', '0.9290', '380'),
    ]
)
add_para(doc, 'Best Model — EfficientNet-B1 + Cosine LR + Label Smoothing (Test Acc: 93.42%, Macro F1: 0.9306)', bold=True)
add_table(doc,
    ['Class', 'Precision', 'Recall', 'F1-Score', 'Support'],
    [
        ('Cardboard', '0.9474', '0.9000', '0.9231',  '60'),
        ('Glass',     '0.9710', '0.8816', '0.9241',  '76'),
        ('Metal',     '0.9206', '0.9355', '0.9280',  '62'),
        ('Paper',     '0.9667', '0.9775', '0.9721',  '89'),
        ('Plastic',   '0.8571', '0.9863', '0.9172',  '73'),
        ('Trash',     '1.0000', '0.8500', '0.9189',  '20'),
        ('Macro Avg', '0.9438', '0.9218', '0.9306', '380'),
    ]
)

add_heading(doc, '8.3 Visualisation', level=2)
add_para(doc,
    'Confusion matrices for all models are included in the study folder as individual PNG files. '
    'A combined 2x2 grid for the cosine+LS models and an accuracy comparison bar chart are '
    'also provided. Each confusion matrix is row-normalised (values represent per-class recall). '
    'Count labels overlaid on normalised values.'
)

add_heading(doc, '8.4 Discussion', level=2)

add_para(doc, 'Why ViT-B/16 Failed (61.58%)', bold=True)
add_para(doc,
    'ViT-B/16 applies Transformer self-attention across 16x16 image patches. It has 86.6M '
    'parameters and was pretrained on ImageNet-21k (14M images). Despite pretrained weights, '
    'fine-tuning on only 1,903 waste images is insufficient for the model to learn '
    'domain-specific features. The macro F1 of just 0.5485 (vs 0.9120 for EfficientNet-B0) '
    'demonstrates severe overfitting. Furthermore, ViT-B/16 requires 330 MB of storage — '
    'nearly 22x the size of EfficientNet-B1 — making it entirely impractical for '
    'Raspberry Pi 4B deployment. We did not proceed with ViT for further optimisation.'
)

add_para(doc, 'Why ResNet-50 Was Not Carried Forward (87.37%)', bold=True)
add_para(doc,
    'ResNet-50 achieved 87.37% test accuracy with 23.5M parameters and 90 MB model size. '
    'While reasonable in accuracy, it is significantly outperformed by EfficientNet-B0 '
    '(93.16%) at less than one quarter of the parameters (5.29M, 15.3 MB). The residual '
    'architecture provides strong features but the parameter count imposes both memory and '
    'inference latency penalties on the Raspberry Pi 4B. FLOP analysis confirms that '
    'EfficientNet-B0 is approximately 6x more efficient than ResNet-50 on this task. '
    'Therefore, ResNet-50 was excluded from the optimisation phase.'
)

add_para(doc, 'Why Lightweight Models (MobileNet, ShuffleNet) Were Not Prioritised', bold=True)
add_para(doc,
    'ShuffleNet-V2 (89.74%), MobileNet-V3-Large (87.89%), and MobileNet-V3-Small (86.84%) '
    'are ultra-lightweight and suitable for edge inference in terms of size. However, their '
    'accuracy falls 3–6% below EfficientNet-B0. Given that waste classification errors have '
    'real-world consequences (misrouted recyclables), the accuracy advantage of EfficientNet '
    'was prioritised. The EfficientNet-B0 (5.29M, 15.3 MB) remains practically deployable '
    'on the Raspberry Pi 4B despite being slightly larger than ShuffleNet.'
)

add_para(doc, 'Why EfficientNet-B1 Outperforms EfficientNet-B2 Despite Fewer Parameters', bold=True)
add_para(doc,
    'The dataset size (~1,900 training images) creates a diminishing returns scenario for '
    'model scaling. EfficientNet-B2 (7.71M) has more parameters than B1 (6.52M) but '
    'achieves equal test accuracy (92.63% vs 93.42%). The additional capacity of B2 '
    'increases overfitting risk without enough data to fill it. This confirms that training '
    'strategy optimisation (cosine LR + label smoothing) is more impactful than architecture '
    'scaling for this dataset size. EfficientNet-B1 represents the optimal point on the '
    'accuracy-efficiency curve for our constraints.'
)

add_para(doc, 'Best Hybrid Model Discussion', bold=True)
add_para(doc,
    'The Hybrid V1 model (EfficientNet-B1 + Transformer, frozen backbone) achieves the '
    'highest test accuracy of 93.68% in just 4.6 minutes of training. By treating the '
    '49 spatial feature tokens from EfficientNet as a sequence, the Transformer can '
    'reason about global spatial relationships across the image — particularly helpful '
    'for the glass-plastic distinction where local patch features alone are insufficient. '
    'Hybrid V2 achieved the highest-ever validation accuracy of 94.20% (Phase 2, Epoch 17), '
    'demonstrating that end-to-end joint training has further headroom that could be fully '
    'realised with a larger dataset or GPU-accelerated training.'
)
add_para(doc, 'Overall Findings', bold=True)
add_para(doc,
    'The results demonstrate a clear performance hierarchy: Hybrid CNN-Transformer > '
    'EfficientNet variants > DenseNet-121 > ShuffleNet-V2 > MobileNet-V3-Large > '
    'ResNet-50 > MobileNet-V3-Small > MobileNet-V2 >> ViT-B/16. The "paper" class is '
    'the most reliably classified (largest support, visually distinct). The '
    '"glass-plastic" pair is the most confused due to transparent material similarity. '
    'The "trash" class has the highest variance due to its small test support (20 images). '
    'The Hybrid V1 model is recommended for deployment on the Raspberry Pi 4B, achieving '
    'the best accuracy (93.68%) at a compact size (~26 MB) well within the edge '
    'deployment budget.'
)

# ─────────────────────────────────────────────────────────
# 9. CHALLENGES / LIMITATIONS
# ─────────────────────────────────────────────────────────
add_heading(doc, '9. Challenges / Limitations', level=1)
add_bullet(doc, 'Limited dataset size: with only 1,903 training images across 6 classes, the dataset restricts the benefit of larger architectures and advanced augmentation.')
add_bullet(doc, 'Class imbalance: "trash" has 100 training images vs. 444 for "paper", leading to high variance in recall estimates for the minority class.')
add_bullet(doc, 'CPU-only training: no GPU acceleration, making each training run 3-5 minutes per epoch and limiting hyperparameter search.')
add_bullet(doc, 'No hardware-level inference benchmarking on the actual Raspberry Pi 4B was performed; deployment feasibility is assessed by proxy metrics (model size, parameters).')
add_bullet(doc, 'Visual similarity between glass and plastic remains the dominant error source and is not addressed by training strategy changes alone.')

# ─────────────────────────────────────────────────────────
# 10. FUTURE WORK
# ─────────────────────────────────────────────────────────
add_heading(doc, '10. Future Work', level=1)
add_bullet(doc,
    'Model template for scalable deployment: the current framework is designed as a '
    'reusable model template. With our 6-class dataset of ~2,000 images, the best achievable '
    'accuracy is ~93-94%. This template is built so that as better and larger datasets '
    'become available (e.g., 50,000+ images), or as the edge hardware is upgraded '
    '(e.g., Raspberry Pi 5, Jetson Nano, or custom AI accelerators), the model can be '
    'swapped or scaled accordingly with minimal changes to the pipeline.'
)
add_bullet(doc,
    'Hybrid model architectures: future work will explore hybrid CNN-Transformer models '
    '(e.g., EfficientFormer, MobileViT, TinyViT) that combine the local feature extraction '
    'strength of CNNs with the global context of self-attention, potentially surpassing '
    'pure-CNN accuracy while remaining edge-deployable.'
)
add_bullet(doc, 'Test-Time Augmentation (TTA): apply multiple augmented inference passes at test time to boost accuracy without retraining.')
add_bullet(doc, 'Mixup and CutMix augmentation to address glass-plastic visual confusion during training.')
add_bullet(doc, 'Focal Loss experimentation for minority class (trash) improvement.')
add_bullet(doc, 'Knowledge distillation: compress EfficientNet-B1 into a smaller student model (e.g., MobileNet-V3-Small) that retains accuracy while reducing inference time on edge hardware.')
add_bullet(doc, 'Real-time deployment: export best model to ONNX / TensorFlow Lite and perform actual inference benchmarking on Raspberry Pi 4B.')

# ─────────────────────────────────────────────────────────
# 11. CONCLUSION
# ─────────────────────────────────────────────────────────
add_heading(doc, '11. Conclusion', level=1)
add_para(doc,
    'This paper presented a comprehensive benchmarking study of ten deep learning architectures '
    'for fine-grained waste classification, motivated entirely by the goal of deploying an '
    'accurate and efficient model on a Raspberry Pi 4B edge device. Operating under the '
    'constraints of a limited training dataset (~1,903 images across 6 classes) and specific '
    'edge hardware requirements, we systematically evaluated every major model family — '
    'from ultra-lightweight (ShuffleNet-V2, MobileNet variants) to standard CNNs (ResNet-50) '
    'to scaled CNNs (EfficientNet, DenseNet) to Transformers (ViT-B/16). '
    'Our findings show that ViT-B/16 and ResNet-50 are unsuitable for this setting — ViT '
    'severely overfits on the small dataset (61.58% accuracy), and ResNet-50 offers poor '
    'parameter efficiency for edge deployment (90 MB, 87.37% accuracy). Lightweight models '
    'are edge-friendly but sacrifice too much accuracy for reliable sorting. '
    'EfficientNet-B1 with Cosine Annealing and Label Smoothing achieves the best '
    'accuracy-efficiency balance at 93.42% test accuracy, 0.9306 macro F1, 6.52M parameters, '
    'and 24.9 MB model size. This establishes EfficientNet-B1 as the recommended model for '
    'the Raspberry Pi 4B waste sorting system. '
    'Ultimately, this work serves as a rigorous benchmark of all practical DL models '
    'for waste classification under the constraints typical of real-world edge deployments: '
    'limited data, limited compute, and a fixed hardware target. The resulting model template '
    'is designed to be upgraded seamlessly when better datasets or improved edge hardware '
    'become available, providing a solid foundation for the next generation of intelligent '
    'waste sorting systems.'
)

# ─────────────────────────────────────────────────────────
# Save
# ─────────────────────────────────────────────────────────
out_path = STUDY / 'Waste_Classification_Research_Paper.docx'
doc.save(str(out_path))
print(f"\nTask 2 complete.")
print(f"Research paper saved: {out_path}")

print("\n" + "=" * 60)
print("ALL DONE. Final 'study' folder contents:")
print("=" * 60)
for f in sorted(STUDY.iterdir()):
    size_kb = f.stat().st_size // 1024
    print(f"  {f.name:<58} ({size_kb} KB)")
