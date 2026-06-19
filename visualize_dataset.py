"""
Create a 10x5 grid visualization of sample images from each class
"""

import os
import random
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

# Set random seed for reproducibility
random.seed(42)

# Dataset path
dataset_root = 'TrashType_Image_Dataset'

# Get all classes
classes = sorted([d for d in os.listdir(dataset_root) if os.path.isdir(os.path.join(dataset_root, d))])

print(f"Found {len(classes)} classes: {classes}")

# Collect sample images from each class
all_images = []
all_labels = []

# We need 50 images total for 10x5 grid
# With 6 classes, we'll get ~8-9 images per class
images_per_class = 50 // len(classes) + 1

for class_name in classes:
    class_dir = os.path.join(dataset_root, class_name)
    image_files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    # Randomly sample images from this class
    sampled_files = random.sample(image_files, min(images_per_class, len(image_files)))
    
    for img_file in sampled_files:
        img_path = os.path.join(class_dir, img_file)
        all_images.append(img_path)
        all_labels.append(class_name)

# Take exactly 50 images
all_images = all_images[:50]
all_labels = all_labels[:50]

print(f"\nSelected {len(all_images)} images for visualization")

# Create 10x5 grid
fig, axes = plt.subplots(10, 5, figsize=(15, 30))
fig.suptitle('Waste Classification Dataset - Sample Images', fontsize=20, fontweight='bold', y=0.995)

for idx, (img_path, label) in enumerate(zip(all_images, all_labels)):
    row = idx // 5
    col = idx % 5
    
    # Load and display image
    img = Image.open(img_path).convert('RGB')
    axes[row, col].imshow(img)
    axes[row, col].set_title(label, fontsize=10, fontweight='bold')
    axes[row, col].axis('off')

plt.tight_layout()
plt.savefig('plots/dataset_sample_grid.png', dpi=150, bbox_inches='tight')
print(f"\nGrid saved to: plots/dataset_sample_grid.png")

# Also create a smaller version with just 1-2 samples per class (2x3 grid)
fig2, axes2 = plt.subplots(2, 3, figsize=(12, 8))
fig2.suptitle('Waste Classification Dataset - One Sample Per Class', fontsize=16, fontweight='bold')

for idx, class_name in enumerate(classes):
    row = idx // 3
    col = idx % 3
    
    class_dir = os.path.join(dataset_root, class_name)
    image_files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    # Get first image from this class
    img_path = os.path.join(class_dir, random.choice(image_files))
    img = Image.open(img_path).convert('RGB')
    
    axes2[row, col].imshow(img)
    axes2[row, col].set_title(f'{class_name.upper()}', fontsize=14, fontweight='bold')
    axes2[row, col].axis('off')

plt.tight_layout()
plt.savefig('plots/dataset_sample_per_class.png', dpi=150, bbox_inches='tight')
print(f"Per-class grid saved to: plots/dataset_sample_per_class.png")

print("\n[SUCCESS] Visualizations created!")
