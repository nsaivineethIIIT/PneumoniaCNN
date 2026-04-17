"""
main.py - Training, Testing, Explainability, Feature Maps, Weights/Gradients
=============================================================================
This file handles:
1. Loading the chest X-ray dataset with STRATIFIED 70/15/15 split
2. Training the CNN model for 10 epochs (with data augmentation)
3. Displaying training AND validation accuracy each epoch
4. Saving conv1 feature maps (all 32) at epochs 1, 3, 5
5. Saving weights and gradients at epochs 3 and 5
6. Testing the model accuracy
7. Running explainability (Grad-CAM, Saliency Maps)
8. Failure analysis: finding a PNEUMONIA image predicted as NORMAL
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import os

# import our custom model and explainability functions
from model import PneumoniaCNN
from explainability import run_gradcam, run_saliency_map


# ============================================================
# STEP 1: SET UP THE DEVICE (GPU or CPU)
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# ============================================================
# STEP 2: DEFINE DATA TRANSFORMS
# ============================================================
# Training transform: includes mild augmentation to prevent overfitting
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=1),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# Validation/Test transform: NO augmentation, just preprocessing
eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


# ============================================================
# CUSTOM DATASET CLASS
# ============================================================
class ChestXRayDataset(Dataset):
    """
    Custom dataset that takes a list of (filepath, label) samples
    and applies the given transform. This allows us to apply different
    transforms to train vs val/test after a stratified split.
    """
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform
        self.classes = ['NORMAL', 'PNEUMONIA']

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


# ============================================================
# STEP 3: LOAD DATASET & STRATIFIED 70/15/15 SPLIT
# ============================================================
base_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(base_dir, "chest_xray")

if not os.path.exists(data_dir):
    print("=" * 60)
    print("ERROR: 'chest_xray' folder not found!")
    print(f"  Expected at: {data_dir}")
    print("=" * 60)
    exit()

# Load all three folders just to collect file paths and labels
folder_train = datasets.ImageFolder(root=os.path.join(data_dir, "train"))
folder_val   = datasets.ImageFolder(root=os.path.join(data_dir, "val"))
folder_test  = datasets.ImageFolder(root=os.path.join(data_dir, "test"))

# Combine ALL samples from all folders: each sample is (filepath, label)
all_samples = folder_train.samples + folder_val.samples + folder_test.samples
all_labels  = [s[1] for s in all_samples]

print(f"Total images found: {len(all_samples)}")
print(f"  NORMAL:    {all_labels.count(0)}")
print(f"  PNEUMONIA: {all_labels.count(1)}")

# --- Stratified 70/15/15 split ---
# Step 1: Split off 30% (temp) from 70% (train)
train_samples, temp_samples, train_labels, temp_labels = train_test_split(
    all_samples, all_labels,
    test_size=0.30,
    stratify=all_labels,
    random_state=42
)

# Step 2: Split the 30% into 15% val + 15% test (50/50 of temp)
val_samples, test_samples, val_labels, test_labels = train_test_split(
    temp_samples, temp_labels,
    test_size=0.50,
    stratify=temp_labels,
    random_state=42
)

# Create datasets with appropriate transforms
train_dataset = ChestXRayDataset(train_samples, transform=train_transform)
val_dataset   = ChestXRayDataset(val_samples,   transform=eval_transform)
test_dataset  = ChestXRayDataset(test_samples,  transform=eval_transform)

print(f"\nStratified 70/15/15 split:")
print(f"  Training:   {len(train_dataset)}  (NORMAL: {train_labels.count(0)}, PNEUMONIA: {train_labels.count(1)})")
print(f"  Validation: {len(val_dataset)}  (NORMAL: {val_labels.count(0)}, PNEUMONIA: {val_labels.count(1)})")
print(f"  Test:       {len(test_dataset)}  (NORMAL: {test_labels.count(0)}, PNEUMONIA: {test_labels.count(1)})")

class_names = ['NORMAL', 'PNEUMONIA']

# DataLoaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=32, shuffle=False)
test_loader  = DataLoader(test_dataset,  batch_size=32, shuffle=False)


# ============================================================
# CONFIGURATION
# ============================================================
num_epochs = 10
CAPTURE_FEATURE_MAP_EPOCHS = {1, 3, 5}
CAPTURE_WEIGHTS_GRADIENTS_EPOCHS = {3, 5}

# Pick a fixed test image for feature map visualization
sample_image, sample_label = test_dataset[0]


# ============================================================
# HELPER: SAVE CONV1 FEATURE MAPS (all 32 as a 4x8 grid)
# ============================================================
def save_conv1_feature_maps(model, image, epoch, device, save_dir):
    model.eval()
    conv1_output = []

    def hook_fn(module, input, output):
        conv1_output.append(output.detach().cpu())

    hook = model.conv1.register_forward_hook(hook_fn)
    input_image = image.unsqueeze(0).to(device)
    with torch.no_grad():
        _ = model(input_image)
    hook.remove()

    feature_maps = conv1_output[0].squeeze(0)
    num_maps = feature_maps.shape[0]

    rows, cols = 4, 8
    fig, axes = plt.subplots(rows, cols, figsize=(20, 10))
    for i in range(num_maps):
        row = i // cols
        col = i % cols
        axes[row, col].imshow(feature_maps[i].numpy(), cmap="viridis")
        axes[row, col].set_title(f"Filter {i+1}", fontsize=8)
        axes[row, col].axis("off")

    plt.suptitle(f"Conv1 Feature Maps — All 32 Filters (Epoch {epoch})", fontsize=16, fontweight="bold")
    plt.tight_layout()
    save_path = os.path.join(save_dir, f"conv1_feature_maps_epoch{epoch}.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> Saved conv1 feature maps to: {save_path}")


# ============================================================
# HELPER: SAVE WEIGHTS TO TEXT FILE
# ============================================================
def save_weights(model, epoch, save_dir):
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
    model.train()
    images, labels = next(iter(train_loader))
    images = images.to(device)
    labels = labels.to(device)

    outputs = model(images)
    loss_fn = nn.CrossEntropyLoss()
    loss = loss_fn(outputs, labels)
    model.zero_grad()
    loss.backward()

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
# HELPER: COMPUTE VALIDATION ACCURACY
# ============================================================
def compute_accuracy(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    return 100 * correct / total if total > 0 else 0.0


# ============================================================
# STEP 4: CREATE THE MODEL, LOSS FUNCTION, AND OPTIMIZER
# ============================================================
model = PneumoniaCNN().to(device)
loss_function = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


# ============================================================
# STEP 5: TRAINING LOOP (10 EPOCHS)
# ============================================================
print(f"\n{'='*60}")
print(f"  TRAINING FOR {num_epochs} EPOCHS")
print(f"  Feature maps captured at epochs: {sorted(CAPTURE_FEATURE_MAP_EPOCHS)}")
print(f"  Weights/gradients saved at epochs: {sorted(CAPTURE_WEIGHTS_GRADIENTS_EPOCHS)}")
print(f"{'='*60}\n")

train_losses = []
train_accuracies = []
val_accuracies = []

for epoch in range(1, num_epochs + 1):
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
    val_accuracy = compute_accuracy(model, val_loader, device)

    train_losses.append(epoch_loss)
    train_accuracies.append(epoch_accuracy)
    val_accuracies.append(val_accuracy)

    print(f"Epoch [{epoch}/{num_epochs}]  Loss: {epoch_loss:.4f}  "
          f"Train Acc: {epoch_accuracy:.2f}%  Val Acc: {val_accuracy:.2f}%")

    # --- Capture conv1 feature maps ---
    if epoch in CAPTURE_FEATURE_MAP_EPOCHS:
        print(f"\n  [Epoch {epoch}] Capturing conv1 feature maps...")
        save_conv1_feature_maps(model, sample_image, epoch, device, base_dir)

    # --- Save weights and gradients ---
    if epoch in CAPTURE_WEIGHTS_GRADIENTS_EPOCHS:
        print(f"\n  [Epoch {epoch}] Saving weights and gradients...")
        save_weights(model, epoch, base_dir)
        save_gradients(model, train_loader, epoch, device, base_dir)

    print()


# ============================================================
# STEP 6: SAVE TRAINING CURVES (Loss + Accuracy Plot)
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(range(1, num_epochs + 1), train_losses, 'b-o', label='Training Loss')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Training Loss Curve')
ax1.legend()
ax1.grid(True)

ax2.plot(range(1, num_epochs + 1), train_accuracies, 'b-o', label='Train Accuracy')
ax2.plot(range(1, num_epochs + 1), val_accuracies, 'r-o', label='Validation Accuracy')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.set_title('Train vs Validation Accuracy')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
curves_path = os.path.join(base_dir, "training_curves.png")
plt.savefig(curves_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nTraining curves saved to: {curves_path}")


# ============================================================
# STEP 7: SAVE THE TRAINED MODEL (as pneumonia_cnn2.pth)
# ============================================================
model_path = os.path.join(base_dir, "pneumonia_cnn2.pth")
torch.save(model.state_dict(), model_path)
print(f"Model saved to: {model_path}")


# ============================================================
# STEP 8: TEST THE MODEL
# ============================================================
print("\n--- Testing the Model ---\n")

model.eval()
test_correct = 0
test_total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        test_correct += (predicted == labels).sum().item()
        test_total += labels.size(0)

test_accuracy = 100 * test_correct / test_total
print(f"Test Accuracy: {test_accuracy:.2f}%")
print(f"Correct: {test_correct} / {test_total}")


# ============================================================
# STEP 9: RUN EXPLAINABILITY (Grad-CAM and Saliency Map)
# ============================================================
print("\n--- Running Explainability ---\n")

test_image, test_label = test_dataset[0]
print(f"Selected image — True label: {class_names[test_label]}")

print("\nGenerating Grad-CAM heatmap...")
run_gradcam(model, test_image, test_label, class_names, device)

print("Generating Saliency Map...")
run_saliency_map(model, test_image, test_label, class_names, device)


# ============================================================
# STEP 10: FAILURE ANALYSIS — PNEUMONIA predicted as NORMAL
# ============================================================
print("\n--- Failure Analysis: Finding PNEUMONIA predicted as NORMAL ---\n")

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
            true_lbl = labels[i].item()
            pred_lbl = predicted[i].item()

            if class_names[true_lbl] == "PNEUMONIA" and class_names[pred_lbl] == "NORMAL":
                found_image = images[i].cpu()
                found_true_label = true_lbl
                found_pred_label = pred_lbl
                break

        if found_image is not None:
            break

if found_image is None:
    print("No PNEUMONIA->NORMAL misclassification found in the test set!")
    print("The model correctly classified all PNEUMONIA images.")
else:
    print(f"FOUND misclassified image!")
    print(f"  True label:      {class_names[found_true_label]}")
    print(f"  Predicted label:  {class_names[found_pred_label]}")

    print("\nRunning Grad-CAM on the failure case...")

    captured_features = []
    captured_gradients = []

    def save_features_hook(module, input, output):
        captured_features.append(output)

    def save_gradients_hook(module, grad_input, grad_output):
        captured_gradients.append(grad_output[0])

    hook_forward = model.conv3.register_forward_hook(save_features_hook)
    hook_backward = model.conv3.register_full_backward_hook(save_gradients_hook)

    input_image = found_image.unsqueeze(0).to(device)
    input_image.requires_grad = True

    output = model(input_image)
    _, pred = torch.max(output, 1)
    class_score = output[0, pred.item()]

    model.zero_grad()
    class_score.backward()

    gradients = captured_gradients[0]
    feature_maps = captured_features[0]

    hook_forward.remove()
    hook_backward.remove()

    weights = torch.mean(gradients, dim=[2, 3])
    heatmap = torch.zeros(feature_maps.shape[2], feature_maps.shape[3]).to(device)

    for i in range(weights.shape[1]):
        heatmap += weights[0, i] * feature_maps[0, i]

    heatmap = torch.relu(heatmap)
    heatmap = heatmap.detach().cpu().numpy()
    if heatmap.max() != 0:
        heatmap = heatmap / heatmap.max()

    heatmap_resized = np.array(Image.fromarray(heatmap).resize((224, 224)))

    display_image = found_image.squeeze().numpy()
    display_image = display_image * 0.5 + 0.5

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(display_image, cmap="gray")
    axes[0].set_title(
        f"Original X-Ray\nTrue: {class_names[found_true_label]}\n"
        f"Predicted: {class_names[found_pred_label]}",
        fontsize=13, color="red", fontweight="bold"
    )
    axes[0].axis("off")

    axes[1].imshow(heatmap_resized, cmap="jet")
    axes[1].set_title("Grad-CAM Heatmap\n(Where model looked)", fontsize=13)
    axes[1].axis("off")

    axes[2].imshow(display_image, cmap="gray")
    axes[2].imshow(heatmap_resized, cmap="jet", alpha=0.4)
    axes[2].set_title("Overlay (Heatmap + X-Ray)\n(Why model predicted NORMAL)", fontsize=13)
    axes[2].axis("off")

    plt.suptitle(
        "Failure Analysis: PNEUMONIA misclassified as NORMAL",
        fontsize=16, fontweight="bold", color="red"
    )
    plt.tight_layout()
    failure_path = os.path.join(base_dir, "failure_pneumonia_as_normal.png")
    plt.savefig(failure_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved failure analysis to: {failure_path}")


print("\n--- Done! Check the saved images and text files. ---")
