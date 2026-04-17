"""
failure_pneumonia_as_normal.py
===============================
Finds a test image where TRUE label = PNEUMONIA but model PREDICTED = NORMAL,
then runs Grad-CAM on it to explain why the model got it wrong.

Saves result as: failure_pneumonia_as_normal.png
Does NOT overwrite any existing files.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from PIL import Image
import os

from model import PneumoniaCNN

# ============================================================
# SETUP
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

base_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(base_dir, "chest_xray")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

test_dataset = datasets.ImageFolder(root=os.path.join(data_dir, "test"), transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
class_names = test_dataset.classes  # ['NORMAL', 'PNEUMONIA']

# Load the trained model
model = PneumoniaCNN().to(device)
model.load_state_dict(torch.load(os.path.join(base_dir, "pneumonia_cnn.pth"),
                                  map_location=device, weights_only=True))
print("Loaded trained model from pneumonia_cnn.pth")

# ============================================================
# FIND A PNEUMONIA IMAGE PREDICTED AS NORMAL
# ============================================================
print("\nSearching for a PNEUMONIA image predicted as NORMAL...")

model.eval()
found_image = None
found_true_label = None
found_pred_label = None

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        for i in range(len(labels)):
            true_label = labels[i].item()
            pred_label = predicted[i].item()

            # We want: TRUE = PNEUMONIA (1), PREDICTED = NORMAL (0)
            if class_names[true_label] == "PNEUMONIA" and class_names[pred_label] == "NORMAL":
                found_image = images[i].cpu()
                found_true_label = true_label
                found_pred_label = pred_label
                break

        if found_image is not None:
            break

if found_image is None:
    print("No PNEUMONIA->NORMAL misclassification found in the test set!")
    print("The model correctly classified all PNEUMONIA images.")
    exit()

print(f"FOUND misclassified image!")
print(f"  True label:      {class_names[found_true_label]} (index {found_true_label})")
print(f"  Predicted label:  {class_names[found_pred_label]} (index {found_pred_label})")

# ============================================================
# GRAD-CAM ON THE FAILURE CASE
# ============================================================
print("\nRunning Grad-CAM on the failure case...")

# Storage for hooks
captured_features = []
captured_gradients = []

def save_features(module, input, output):
    captured_features.append(output)

def save_gradients(module, grad_input, grad_output):
    captured_gradients.append(grad_output[0])

# Register hooks on conv3 (last conv layer)
hook_forward = model.conv3.register_forward_hook(save_features)
hook_backward = model.conv3.register_full_backward_hook(save_gradients)

# Forward pass with gradients
input_image = found_image.unsqueeze(0).to(device)
input_image.requires_grad = True

output = model(input_image)
_, pred = torch.max(output, 1)
class_score = output[0, pred.item()]

model.zero_grad()
class_score.backward()

# Compute Grad-CAM heatmap
gradients = captured_gradients[0]
feature_maps = captured_features[0]

hook_forward.remove()
hook_backward.remove()

weights = torch.mean(gradients, dim=[2, 3])  # (1, 128)
heatmap = torch.zeros(feature_maps.shape[2], feature_maps.shape[3]).to(device)

for i in range(weights.shape[1]):
    heatmap += weights[0, i] * feature_maps[0, i]

heatmap = torch.relu(heatmap)
heatmap = heatmap.detach().cpu().numpy()
if heatmap.max() != 0:
    heatmap = heatmap / heatmap.max()

heatmap_resized = np.array(Image.fromarray(heatmap).resize((224, 224)))

# ============================================================
# VISUALIZE AND SAVE
# ============================================================
display_image = found_image.squeeze().numpy()
display_image = display_image * 0.5 + 0.5  # un-normalize

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Subplot 1: Original image
axes[0].imshow(display_image, cmap="gray")
axes[0].set_title(
    f"Original X-Ray\n"
    f"True: {class_names[found_true_label]}\n"
    f"Predicted: {class_names[found_pred_label]}",
    fontsize=13, color="red", fontweight="bold"
)
axes[0].axis("off")

# Subplot 2: Grad-CAM heatmap
axes[1].imshow(heatmap_resized, cmap="jet")
axes[1].set_title(
    f"Grad-CAM Heatmap\n"
    f"(Where model looked)",
    fontsize=13
)
axes[1].axis("off")

# Subplot 3: Overlay
axes[2].imshow(display_image, cmap="gray")
axes[2].imshow(heatmap_resized, cmap="jet", alpha=0.4)
axes[2].set_title(
    f"Overlay (Heatmap + X-Ray)\n"
    f"(Why model predicted NORMAL)",
    fontsize=13
)
axes[2].axis("off")

plt.suptitle(
    "Failure Analysis: PNEUMONIA misclassified as NORMAL",
    fontsize=16, fontweight="bold", color="red"
)
plt.tight_layout()

save_path = os.path.join(base_dir, "failure_pneumonia_as_normal.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved failure analysis to: {save_path}")
print("Done!")
