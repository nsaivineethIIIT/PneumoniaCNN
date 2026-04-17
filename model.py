"""
model.py - Simple CNN Model for Pneumonia Detection
=====================================================
This file defines a Convolutional Neural Network (CNN) that takes
a grayscale chest X-ray image and classifies it as NORMAL or PNEUMONIA.
"""

import torch
import torch.nn as nn


class PneumoniaCNN(nn.Module):
    """
    A simple CNN with 3 convolutional layers followed by fully connected layers.
    
    Input:  Grayscale image of size 1 x 224 x 224
    Output: 2 classes (NORMAL, PNEUMONIA)
    """

    def __init__(self):
        super(PneumoniaCNN, self).__init__()

        # ============================================================
        # CONVOLUTIONAL LAYERS (Feature Extraction)
        # These layers learn to detect patterns like edges, textures,
        # and shapes in the X-ray images.
        # ============================================================

        # First conv layer: takes 1 grayscale channel, outputs 32 feature maps
        # kernel_size=3 means a 3x3 filter slides over the image
        # padding=1 keeps the image size the same after convolution
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)

        # Second conv layer: takes 32 feature maps, outputs 64 feature maps
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)

        # Third conv layer: takes 64 feature maps, outputs 128 feature maps
        # This is the last conv layer — we will use it for Grad-CAM later
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)

        # ============================================================
        # OTHER LAYERS
        # ============================================================

        # ReLU activation: replaces negative values with 0
        # This adds non-linearity so the model can learn complex patterns
        self.relu = nn.ReLU()

        # MaxPool: reduces image size by half (picks max value in 2x2 window)
        # This makes the model faster and helps it focus on important features
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # ============================================================
        # FULLY CONNECTED LAYERS (Classification)
        # After convolutions, we flatten the features and classify them.
        # ============================================================

        # After 2 pooling layers, image size: 224 -> 112 -> 56
        # Last conv has 128 channels, so flattened size = 128 * 56 * 56
        self.fc1 = nn.Linear(128 * 56 * 56, 128)

        # Final output layer: 2 classes (NORMAL and PNEUMONIA)
        self.fc2 = nn.Linear(128, 2)

    def forward(self, x):
        """
        Forward pass: defines how data flows through the network.
        
        Input x shape: (batch_size, 1, 224, 224)
        Output shape:  (batch_size, 2)
        """

        # --- Block 1: Conv -> ReLU -> MaxPool ---
        # Input:  (batch, 1, 224, 224)
        # After conv1: (batch, 32, 224, 224)
        # After pool:  (batch, 32, 112, 112)
        x = self.conv1(x)       # apply first convolution
        x = self.relu(x)        # apply ReLU activation
        x = self.pool(x)        # reduce size by half

        # --- Block 2: Conv -> ReLU -> MaxPool ---
        # Input:  (batch, 32, 112, 112)
        # After conv2: (batch, 64, 112, 112)
        # After pool:  (batch, 64, 56, 56)
        x = self.conv2(x)       # apply second convolution
        x = self.relu(x)        # apply ReLU activation
        x = self.pool(x)        # reduce size by half

        # --- Block 3: Conv -> ReLU (NO pooling here) ---
        # Input:  (batch, 64, 56, 56)
        # After conv3: (batch, 128, 56, 56)
        x = self.conv3(x)       # apply third convolution
        x = self.relu(x)        # apply ReLU activation

        # --- Flatten ---
        # Convert 3D feature maps into a 1D vector for the fully connected layer
        # Shape changes from (batch, 128, 56, 56) to (batch, 128*56*56)
        x = x.view(x.size(0), -1)

        # --- Fully Connected Layers ---
        # First FC layer with ReLU
        x = self.fc1(x)         # linear transformation
        x = self.relu(x)        # apply ReLU activation

        # Output layer (no activation here — CrossEntropyLoss applies softmax)
        x = self.fc2(x)         # final output: 2 class scores

        return x
