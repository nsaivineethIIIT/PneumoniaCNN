"""
extract_weights_and_gradients.py - Extracting all node weights and gradients for the layers.
"""

import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os
from model import PneumoniaCNN

# ==========================================
# 0. SETUP AND LOAD TRAINED MODEL
# ==========================================
device = torch.device("cpu") # CPU is fine since we are just doing one forward pass for gradient extraction
model = PneumoniaCNN()

# Load the trained weights from after Epoch 5
model.load_state_dict(torch.load("pneumonia_cnn.pth", map_location=device, weights_only=True))

print("==========================================================")
print("1. EXTRACTING WEIGHTS FOR EVERY LAYER AND NODE")
print("==========================================================")

# Open a text file to save the weights clearly
with open("model_weights_epoch5.txt", "w") as f:
    f.write("=== WEIGHTS AND BIASES FOR ALL LAYERS AFTER EPOCH 5 ===\n\n")
    # model.named_parameters() iterates through every fully connected, and conv weight/bias tensor
    for name, param in model.named_parameters():
        shape_str = str(list(param.shape))
        output = f"Layer Name (Parameter): {name}\n"
        output += f"Shape: {shape_str} -> This means there are {param.numel()} total weights here.\n"
        output += f"Values:\n{param.data}\n"
        output += "-" * 50 + "\n\n"
        
        f.write(output)
        print(f"[Done] Extracted weights for: {name} (Total weights: {param.numel()})")

print("\n(SUCCESS) All mathematical weights saved to 'model_weights_epoch5.txt'\n")


print("==========================================================")
print("2. COMPUTING GRADIENTS FOR EVERY NODE IN EVERY LAYER")
print("==========================================================")
# Gradients only exist logically when a loss is computed during training. 
# They are the derivatives. Since they get zeroed out, we must run 1 batch 
# through the model right now and call .backward() to reveal them.

# Quickly setup the dataset loader to grab just ONE batch of data.
base_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(base_dir, "chest_xray")
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

try:
    train_dataset = datasets.ImageFolder(root=os.path.join(data_dir, "train"), transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True) # grab 4 images

    model.train() # Put model in train mode to enable gradient tracking

    # 1. Forward Pass
    images, labels = next(iter(train_loader)) # Get 1 batch
    outputs = model(images)
    loss_function = nn.CrossEntropyLoss()
    loss = loss_function(outputs, labels)

    # 2. Backward Pass (This computes derivatives/gradients mathematically for every layer)
    model.zero_grad() 
    loss.backward()   

    # Open a text file to save the gradients
    with open("model_gradients_epoch5.txt", "w") as f:
        f.write("=== GRADIENTS FOR ALL LAYERS AFTER ONE FRESH FORWARD PASS ===\n\n")
        for name, param in model.named_parameters():
            if param.grad is not None:
                shape_str = str(list(param.grad.shape))
                output = f"Layer Name (Gradient): {name}.grad\n"
                output += f"Shape: {shape_str}\n"
                output += f"Gradient Values (Derivatives):\n{param.grad.data}\n"
                output += "-" * 50 + "\n\n"
                
                f.write(output)
                print(f"[Done] Computed gradients for: {name}.grad")
            else:
                print(f"[Warning] No gradient found for {name}")

    print("\n(SUCCESS) All calculated gradients saved to 'model_gradients_epoch5.txt'\n")
except Exception as e:
    print(f"\n[Error] Make sure the 'chest_xray/train/' folder exists with data to calculate gradients. Error Details: {e}")

print("Extraction complete! You can open the text files to show your professor.")
