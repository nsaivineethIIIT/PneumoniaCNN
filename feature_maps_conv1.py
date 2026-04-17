"""
feature_maps_conv1.py
======================
Re-trains PneumoniaCNN for 10 epochs and at epochs 1, 3, 5:
  - Saves all 32 conv1 feature maps as grid images
  - Saves model weights to text files (like model_weights_epoch5.txt)
  - Saves model gradients to text files (like model_gradients_epoch5.txt)

Output files created (all NEW, nothing overwritten):
  - conv1_feature_maps_epoch1.png
  - conv1_feature_maps_epoch3.png
  - conv1_feature_maps_epoch5.png
  - retrained_model_weights_epoch3.txt
  - retrained_model_weights_epoch5.txt
  - retrained_model_gradients_epoch3.txt
  - retrained_model_gradients_epoch5.txt
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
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

# Load datasets
train_dataset = datasets.ImageFolder(root=os.path.join(data_dir, "train"), transform=transform)
val_dataset   = datasets.ImageFolder(root=os.path.join(data_dir, "val"),   transform=transform)
test_dataset  = datasets.ImageFolder(root=os.path.join(data_dir, "test"),  transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=32, shuffle=False)
test_loader  = DataLoader(test_dataset,  batch_size=32, shuffle=False)

print(f"Training images:   {len(train_dataset)}")
print(f"Validation images: {len(val_dataset)}")
print(f"Test images:       {len(test_dataset)}")
print(f"Classes: {train_dataset.classes}")

# Epochs at which to capture feature maps and weights/gradients
CAPTURE_FEATURE_MAP_EPOCHS = {1, 3, 5}
CAPTURE_WEIGHTS_GRADIENTS_EPOCHS = {3, 5}
NUM_EPOCHS = 10

# Pick a fixed test image for feature map visualization
sample_image, sample_label = test_dataset[0]
class_names = test_dataset.classes


# ============================================================
# HELPER: SAVE CONV1 FEATURE MAPS (32 maps as a grid)
# ============================================================
def save_conv1_feature_maps(model, image, epoch, device, save_dir):
    """
    Passes one image through the model, captures conv1 output (32 feature maps),
    and saves them as an 4x8 grid image.
    """
    model.eval()

    # Storage for hook
    conv1_output = []

    def hook_fn(module, input, output):
        conv1_output.append(output.detach().cpu())

    # Register hook on conv1
    hook = model.conv1.register_forward_hook(hook_fn)

    # Forward pass
    input_image = image.unsqueeze(0).to(device)
    with torch.no_grad():
        _ = model(input_image)

    hook.remove()

    # Get the 32 feature maps: shape (1, 32, 112, 112) after conv1+relu+pool
    # But our hook is on conv1 ONLY, so shape is (1, 32, 224, 224)
    feature_maps = conv1_output[0].squeeze(0)  # (32, H, W)
    num_maps = feature_maps.shape[0]  # 32

    # Create a 4x8 grid
    rows, cols = 4, 8
    fig, axes = plt.subplots(rows, cols, figsize=(20, 10))

    for i in range(num_maps):
        row = i // cols
        col = i % cols
        fmap = feature_maps[i].numpy()

        axes[row, col].imshow(fmap, cmap="viridis")
        axes[row, col].set_title(f"Filter {i+1}", fontsize=8)
        axes[row, col].axis("off")

    plt.suptitle(
        f"Conv1 Feature Maps — All 32 Filters (Epoch {epoch})",
        fontsize=16, fontweight="bold"
    )
    plt.tight_layout()

    save_path = os.path.join(save_dir, f"conv1_feature_maps_epoch{epoch}.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> Saved conv1 feature maps to: {save_path}")


# ============================================================
# HELPER: SAVE WEIGHTS TO TEXT FILE
# ============================================================
def save_weights(model, epoch, save_dir):
    """
    Saves all layer weights and biases to a text file,
    same format as model_weights_epoch5.txt.
    """
    filename = f"retrained_model_weights_epoch{epoch}.txt"
    filepath = os.path.join(save_dir, filename)

    with open(filepath, "w") as f:
        f.write(f"=== WEIGHTS AND BIASES FOR ALL LAYERS AFTER EPOCH {epoch} ===\n\n")
        for name, param in model.named_parameters():
            shape_str = str(list(param.shape))
            output = f"Layer Name (Parameter): {name}\n"
            output += f"Shape: {shape_str} -> This means there are {param.numel()} total weights here.\n"
            output += f"Values:\n{param.data}\n"
            output += "-" * 50 + "\n\n"
            f.write(output)

    print(f"  -> Saved weights to: {filepath}")


# ============================================================
# HELPER: SAVE GRADIENTS TO TEXT FILE
# ============================================================
def save_gradients(model, train_loader, epoch, device, save_dir):
    """
    Runs one forward+backward pass on a small batch to compute gradients,
    then saves them to a text file, same format as model_gradients_epoch5.txt.
    """
    model.train()

    # Get one batch
    images, labels = next(iter(train_loader))
    images = images.to(device)
    labels = labels.to(device)

    # Forward pass
    outputs = model(images)
    loss_function = nn.CrossEntropyLoss()
    loss = loss_function(outputs, labels)

    # Backward pass
    model.zero_grad()
    loss.backward()

    # Save gradients
    filename = f"retrained_model_gradients_epoch{epoch}.txt"
    filepath = os.path.join(save_dir, filename)

    with open(filepath, "w") as f:
        f.write(f"=== GRADIENTS FOR ALL LAYERS AFTER EPOCH {epoch} ===\n\n")
        for name, param in model.named_parameters():
            if param.grad is not None:
                shape_str = str(list(param.grad.shape))
                output = f"Layer Name (Gradient): {name}.grad\n"
                output += f"Shape: {shape_str}\n"
                output += f"Gradient Values (Derivatives):\n{param.grad.data}\n"
                output += "-" * 50 + "\n\n"
                f.write(output)

    print(f"  -> Saved gradients to: {filepath}")


# ============================================================
# TRAINING LOOP (10 EPOCHS)
# ============================================================
model = PneumoniaCNN().to(device)
loss_function = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print(f"\n{'='*60}")
print(f"  TRAINING FOR {NUM_EPOCHS} EPOCHS")
print(f"  Feature maps captured at epochs: {sorted(CAPTURE_FEATURE_MAP_EPOCHS)}")
print(f"  Weights/gradients saved at epochs: {sorted(CAPTURE_WEIGHTS_GRADIENTS_EPOCHS)}")
print(f"{'='*60}\n")

for epoch in range(1, NUM_EPOCHS + 1):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = loss_function(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / len(train_loader)
    epoch_accuracy = 100 * correct / total

    print(f"Epoch [{epoch}/{NUM_EPOCHS}]  Loss: {epoch_loss:.4f}  Accuracy: {epoch_accuracy:.2f}%")

    # --- Capture feature maps at selected epochs ---
    if epoch in CAPTURE_FEATURE_MAP_EPOCHS:
        print(f"\n  [Epoch {epoch}] Capturing conv1 feature maps...")
        save_conv1_feature_maps(model, sample_image, epoch, device, base_dir)

    # --- Save weights and gradients at selected epochs ---
    if epoch in CAPTURE_WEIGHTS_GRADIENTS_EPOCHS:
        print(f"\n  [Epoch {epoch}] Saving weights and gradients...")
        save_weights(model, epoch, base_dir)
        save_gradients(model, train_loader, epoch, device, base_dir)

    print()

print("=" * 60)
print("DONE! All files saved. Existing files were NOT modified.")
print("=" * 60)
print("\nNew files created:")
print("  - conv1_feature_maps_epoch1.png")
print("  - conv1_feature_maps_epoch3.png")
print("  - conv1_feature_maps_epoch5.png")
print("  - retrained_model_weights_epoch3.txt")
print("  - retrained_model_weights_epoch5.txt")
print("  - retrained_model_gradients_epoch3.txt")
print("  - retrained_model_gradients_epoch5.txt")
