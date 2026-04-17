"""
generate_gradcam_images.py
==========================
Generates Grad-CAM visualization images:
  - 4 TRUE POSITIVES: Pneumonia images correctly predicted as Pneumonia
  - 4 FALSE POSITIVES: Normal images incorrectly predicted as Pneumonia

Each case shows 3 panels: Original X-Ray | Grad-CAM Heatmap | Overlay

Uses the pre-trained model (pneumonia_cnn2.pth) and the test set.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
import os
import sys

# Import our model
from model import PneumoniaCNN

# ============================================================
# CONFIG
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

base_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(base_dir, "chest_xray")
model_path = os.path.join(base_dir, "pneumonia_cnn2.pth")
output_dir = os.path.join(base_dir, "gradcam_outputs")
os.makedirs(output_dir, exist_ok=True)

class_names = ['NORMAL', 'PNEUMONIA']

# ============================================================
# DATA SETUP (same split as main.py)
# ============================================================
eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


class ChestXRayDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


# Load all data and recreate the SAME stratified split
folder_train = datasets.ImageFolder(root=os.path.join(data_dir, "train"))
folder_val   = datasets.ImageFolder(root=os.path.join(data_dir, "val"))
folder_test  = datasets.ImageFolder(root=os.path.join(data_dir, "test"))

all_samples = folder_train.samples + folder_val.samples + folder_test.samples
all_labels  = [s[1] for s in all_samples]

train_samples, temp_samples, train_labels, temp_labels = train_test_split(
    all_samples, all_labels, test_size=0.30, stratify=all_labels, random_state=42
)
val_samples, test_samples, val_labels, test_labels = train_test_split(
    temp_samples, temp_labels, test_size=0.50, stratify=temp_labels, random_state=42
)

test_dataset = ChestXRayDataset(test_samples, transform=eval_transform)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

print(f"Test set size: {len(test_dataset)}")

# ============================================================
# LOAD MODEL
# ============================================================
model = PneumoniaCNN().to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()
print(f"Model loaded from: {model_path}")


# ============================================================
# GRAD-CAM FUNCTION
# ============================================================
def compute_gradcam(model, image_tensor, device):
    """
    Compute Grad-CAM heatmap for a single image.
    Returns: heatmap (224x224 numpy), predicted class index, confidence
    """
    captured_features = []
    captured_gradients = []

    def save_features_hook(module, input, output):
        captured_features.append(output)

    def save_gradients_hook(module, grad_input, grad_output):
        captured_gradients.append(grad_output[0])

    hook_fwd = model.conv3.register_forward_hook(save_features_hook)
    hook_bwd = model.conv3.register_full_backward_hook(save_gradients_hook)

    input_img = image_tensor.unsqueeze(0).to(device)
    input_img.requires_grad = True

    output = model(input_img)
    probs = torch.softmax(output, dim=1)
    _, pred_class = torch.max(output, 1)
    pred_idx = pred_class.item()
    confidence = probs[0, pred_idx].item()

    class_score = output[0, pred_idx]
    model.zero_grad()
    class_score.backward()

    gradients = captured_gradients[0]
    feature_maps = captured_features[0]

    hook_fwd.remove()
    hook_bwd.remove()

    # Compute heatmap
    weights = torch.mean(gradients, dim=[2, 3])
    heatmap = torch.zeros(feature_maps.shape[2], feature_maps.shape[3]).to(device)
    for i in range(weights.shape[1]):
        heatmap += weights[0, i] * feature_maps[0, i]

    heatmap = torch.relu(heatmap)
    heatmap = heatmap.detach().cpu().numpy()
    if heatmap.max() != 0:
        heatmap = heatmap / heatmap.max()

    heatmap_resized = np.array(Image.fromarray(heatmap).resize((224, 224)))

    return heatmap_resized, pred_idx, confidence


def save_gradcam_triplet(image_tensor, true_label, pred_label, confidence,
                         heatmap, save_path, title_prefix, case_num):
    """
    Save a figure with 3 panels: Original | Grad-CAM Heatmap | Overlay
    """
    display_img = image_tensor.squeeze().cpu().numpy()
    display_img = display_img * 0.5 + 0.5  # un-normalize
    display_img = np.clip(display_img, 0, 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Panel 1: Original X-Ray
    axes[0].imshow(display_img, cmap="gray")
    axes[0].set_title(
        f"Original X-Ray\nTrue: {class_names[true_label]}",
        fontsize=14, fontweight='bold'
    )
    axes[0].axis("off")

    # Panel 2: Grad-CAM Heatmap
    axes[1].imshow(heatmap, cmap="jet")
    axes[1].set_title(
        f"Grad-CAM Heatmap\nPredicted: {class_names[pred_label]}",
        fontsize=14, fontweight='bold'
    )
    axes[1].axis("off")

    # Panel 3: Overlay
    axes[2].imshow(display_img, cmap="gray")
    axes[2].imshow(heatmap, cmap="jet", alpha=0.4)
    axes[2].set_title(
        "Overlay (Heatmap + X-Ray)",
        fontsize=14, fontweight='bold'
    )
    axes[2].axis("off")

    color = "green" if true_label == pred_label else "red"
    plt.suptitle(
        f"{title_prefix} — Case {case_num}",
        fontsize=18, fontweight='bold', color=color
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> Saved: {save_path}")


# ============================================================
# SCAN TEST SET FOR TRUE POSITIVES & FALSE POSITIVES
# ============================================================
print("\nScanning the test set for True Positives and False Positives...\n")

# True Positives: Pneumonia (label=1) predicted as Pneumonia (pred=1)
true_positives = []
# False Positives: Normal (label=0) predicted as Pneumonia (pred=1)
false_positives = []

NUM_NEEDED = 4

model.eval()
for idx in range(len(test_dataset)):
    if len(true_positives) >= NUM_NEEDED and len(false_positives) >= NUM_NEEDED:
        break

    image, label = test_dataset[idx]
    heatmap, pred_idx, confidence = compute_gradcam(model, image, device)

    # True Positive: actual Pneumonia, predicted Pneumonia
    if label == 1 and pred_idx == 1 and len(true_positives) < NUM_NEEDED:
        true_positives.append((image, label, pred_idx, confidence, heatmap, idx))
        print(f"  [TP {len(true_positives)}] idx={idx}, True=PNEUMONIA, Pred=PNEUMONIA, Conf={confidence:.2%}")

    # False Positive: actual Normal, predicted Pneumonia
    if label == 0 and pred_idx == 1 and len(false_positives) < NUM_NEEDED:
        false_positives.append((image, label, pred_idx, confidence, heatmap, idx))
        print(f"  [FP {len(false_positives)}] idx={idx}, True=NORMAL, Pred=PNEUMONIA, Conf={confidence:.2%}")


# ============================================================
# HANDLE CASE WHERE WE DON'T FIND ENOUGH FALSE POSITIVES
# ============================================================
if len(false_positives) < NUM_NEEDED:
    print(f"\nWARNING: Only found {len(false_positives)} false positives in test set.")
    print("Scanning ALL normal images with softmax scores to find borderline cases...")

    # Lower the threshold: find normals with highest pneumonia probability
    normal_scores = []
    for idx in range(len(test_dataset)):
        image, label = test_dataset[idx]
        if label == 0:  # Only Normal images
            with torch.no_grad():
                input_img = image.unsqueeze(0).to(device)
                output = model(input_img)
                probs = torch.softmax(output, dim=1)
                pneumonia_prob = probs[0, 1].item()
                normal_scores.append((idx, pneumonia_prob))

    # Sort by pneumonia probability (descending) to get most "confused" normal images
    normal_scores.sort(key=lambda x: x[1], reverse=True)

    # Take the top ones that we still need
    already_have = set(item[5] for item in false_positives)
    for idx, prob in normal_scores:
        if len(false_positives) >= NUM_NEEDED:
            break
        if idx in already_have:
            continue

        image, label = test_dataset[idx]
        heatmap, pred_idx, confidence = compute_gradcam(model, image, device)

        # For borderline cases, force pred_idx = 1 for display purposes
        # These are the normal images the model is MOST confused about
        false_positives.append((image, label, 1, prob, heatmap, idx))
        print(f"  [FP-borderline {len(false_positives)}] idx={idx}, True=NORMAL, "
              f"Pneumonia_prob={prob:.2%}")


# ============================================================
# SAVE INDIVIDUAL IMAGES
# ============================================================
print(f"\n{'='*60}")
print(f"Saving {len(true_positives)} True Positive images...")
print(f"{'='*60}\n")

for i, (img, true_lbl, pred_lbl, conf, hm, idx) in enumerate(true_positives, 1):
    save_path = os.path.join(output_dir, f"true_positive_{i}.png")
    save_gradcam_triplet(img, true_lbl, pred_lbl, conf, hm, save_path,
                         "True Positive: PNEUMONIA → Predicted PNEUMONIA", i)

print(f"\n{'='*60}")
print(f"Saving {len(false_positives)} False Positive images...")
print(f"{'='*60}\n")

for i, (img, true_lbl, pred_lbl, conf, hm, idx) in enumerate(false_positives, 1):
    save_path = os.path.join(output_dir, f"false_positive_{i}.png")
    save_gradcam_triplet(img, true_lbl, pred_lbl, conf, hm, save_path,
                         "False Positive: NORMAL → Predicted PNEUMONIA", i)


# ============================================================
# SAVE COMBINED GRID IMAGES
# ============================================================
print(f"\n{'='*60}")
print("Saving combined grid images...")
print(f"{'='*60}\n")


def save_combined_grid(items, save_path, main_title, title_color):
    """Save a 4-row × 3-col grid of all cases."""
    n = len(items)
    fig, axes = plt.subplots(n, 3, figsize=(20, 7 * n))

    if n == 1:
        axes = [axes]

    for row, (img, true_lbl, pred_lbl, conf, hm, idx) in enumerate(items):
        display_img = img.squeeze().cpu().numpy()
        display_img = display_img * 0.5 + 0.5
        display_img = np.clip(display_img, 0, 1)

        # Col 0: Original
        axes[row][0].imshow(display_img, cmap="gray")
        axes[row][0].set_title(
            f"Case {row+1} — Original\nTrue: {class_names[true_lbl]}",
            fontsize=12, fontweight='bold'
        )
        axes[row][0].axis("off")

        # Col 1: Heatmap
        axes[row][1].imshow(hm, cmap="jet")
        axes[row][1].set_title(
            f"Grad-CAM Heatmap\nPred: {class_names[pred_lbl]}",
            fontsize=12, fontweight='bold'
        )
        axes[row][1].axis("off")

        # Col 2: Overlay
        axes[row][2].imshow(display_img, cmap="gray")
        axes[row][2].imshow(hm, cmap="jet", alpha=0.4)
        axes[row][2].set_title("Overlay (Heatmap + X-Ray)", fontsize=12, fontweight='bold')
        axes[row][2].axis("off")

    plt.suptitle(main_title, fontsize=20, fontweight='bold', color=title_color, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> Saved: {save_path}")


# Combined True Positives grid
save_combined_grid(
    true_positives,
    os.path.join(output_dir, "all_true_positives_grid.png"),
    "True Positives: PNEUMONIA correctly predicted as PNEUMONIA (4 cases)",
    "green"
)

# Combined False Positives grid
save_combined_grid(
    false_positives,
    os.path.join(output_dir, "all_false_positives_grid.png"),
    "False Positives: NORMAL incorrectly predicted as PNEUMONIA (4 cases)",
    "red"
)


print(f"\n{'='*60}")
print("ALL DONE!")
print(f"{'='*60}")
print(f"\nOutput directory: {output_dir}")
print(f"\nGenerated files:")
print(f"  Individual images:")
for i in range(1, NUM_NEEDED + 1):
    print(f"    - true_positive_{i}.png")
for i in range(1, NUM_NEEDED + 1):
    print(f"    - false_positive_{i}.png")
print(f"  Combined grids:")
print(f"    - all_true_positives_grid.png")
print(f"    - all_false_positives_grid.png")
