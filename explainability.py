"""
explainability.py - Grad-CAM, Saliency Maps, and Failure Analysis
===================================================================
This file contains functions to explain WHY the CNN model made
a particular prediction. This helps us understand and trust the model.

Techniques implemented:
1. Grad-CAM     - highlights important regions in the image
2. Saliency Map - highlights important pixels in the image
3. Failure Case Analysis - analyzes misclassified images
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm


# ============================================================
# HELPER: CAPTURE FEATURE MAPS FROM THE LAST CONV LAYER
# ============================================================
# We need feature maps and gradients from the last conv layer for Grad-CAM.
# We use PyTorch "hooks" to capture these during forward and backward passes.

# these lists will store the feature maps and gradients
captured_features = []
captured_gradients = []


def save_features(module, input, output):
    """
    Hook function: called during forward pass.
    Saves the output (feature maps) of the last conv layer.
    """
    captured_features.append(output)


def save_gradients(module, grad_input, grad_output):
    """
    Hook function: called during backward pass.
    Saves the gradients flowing back through the last conv layer.
    """
    captured_gradients.append(grad_output[0])


# ============================================================
# FUNCTION 1: GRAD-CAM
# ============================================================
def run_gradcam(model, image, true_label, class_names, device):
    """
    Grad-CAM (Gradient-weighted Class Activation Mapping)
    
    How it works:
    1. Feed the image through the model
    2. Capture feature maps from the last conv layer
    3. Compute gradients of the predicted class score
    4. Use global average pooling on the gradients to get weights
    5. Create a weighted sum of feature maps = heatmap
    6. Overlay the heatmap on the original image
    
    Args:
        model:       the trained CNN model
        image:       one test image (tensor)
        true_label:  the correct label (0=NORMAL, 1=PNEUMONIA)
        class_names: list of class names ['NORMAL', 'PNEUMONIA']
        device:      'cuda' or 'cpu'
    """
    # clear any previously captured data
    captured_features.clear()
    captured_gradients.clear()

    # register hooks on the last conv layer (conv3)
    # these hooks will automatically capture feature maps and gradients
    hook_forward  = model.conv3.register_forward_hook(save_features)
    hook_backward = model.conv3.register_full_backward_hook(save_gradients)

    # set model to evaluation mode
    model.eval()

    # prepare the image: add batch dimension and move to device
    # image shape: (1, 224, 224) -> (1, 1, 224, 224)
    input_image = image.unsqueeze(0).to(device)

    # forward pass: feed image through the model
    output = model(input_image)

    # get the predicted class
    _, predicted_class = torch.max(output, 1)
    predicted_class = predicted_class.item()

    # get the score for the predicted class
    class_score = output[0, predicted_class]

    # backward pass: compute gradients of the class score
    model.zero_grad()
    class_score.backward()

    # get the captured gradients and feature maps
    gradients = captured_gradients[0]    # shape: (1, 128, 56, 56)
    feature_maps = captured_features[0]  # shape: (1, 128, 56, 56)

    # remove hooks (we don't need them anymore)
    hook_forward.remove()
    hook_backward.remove()

    # ---- COMPUTE GRAD-CAM HEATMAP ----

    # step 1: global average pooling on the gradients
    # this gives us the importance weight for each feature map channel
    # mean over the height and width dimensions (2 and 3)
    weights = torch.mean(gradients, dim=[2, 3])  # shape: (1, 128)

    # step 2: weighted sum of feature maps
    # multiply each feature map by its weight and sum them up
    # this creates the Grad-CAM heatmap
    heatmap = torch.zeros(feature_maps.shape[2], feature_maps.shape[3]).to(device)

    for i in range(weights.shape[1]):  # loop over 128 channels
        heatmap += weights[0, i] * feature_maps[0, i]

    # step 3: apply ReLU (keep only positive values)
    # we only care about features that positively contribute to the prediction
    heatmap = torch.relu(heatmap)

    # step 4: normalize the heatmap to range [0, 1]
    heatmap = heatmap.detach().cpu().numpy()
    if heatmap.max() != 0:
        heatmap = heatmap / heatmap.max()

    # step 5: resize heatmap to match image size (224x224)
    # we use simple interpolation via matplotlib
    from PIL import Image
    heatmap_resized = np.array(Image.fromarray(heatmap).resize((224, 224)))

    # ---- VISUALIZE ----
    # get the original image for display
    original_image = image.squeeze().cpu().numpy()  # shape: (224, 224)

    # un-normalize the image (reverse the normalization we applied)
    # original: normalized = (pixel - 0.5) / 0.5, so pixel = normalized * 0.5 + 0.5
    original_image = original_image * 0.5 + 0.5

    # create a figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # subplot 1: original image
    axes[0].imshow(original_image, cmap="gray")
    axes[0].set_title(f"Original Image\nTrue: {class_names[true_label]}")
    axes[0].axis("off")

    # subplot 2: Grad-CAM heatmap
    axes[1].imshow(heatmap_resized, cmap="jet")
    axes[1].set_title(f"Grad-CAM Heatmap\nPredicted: {class_names[predicted_class]}")
    axes[1].axis("off")

    # subplot 3: overlay (heatmap on top of original image)
    axes[2].imshow(original_image, cmap="gray")
    axes[2].imshow(heatmap_resized, cmap="jet", alpha=0.4)  # alpha=0.4 for transparency
    axes[2].set_title("Overlay (Heatmap + Image)")
    axes[2].axis("off")

    plt.suptitle("Grad-CAM Visualization", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig("gradcam_result.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Grad-CAM saved as: gradcam_result.png")


# ============================================================
# FUNCTION 2: SALIENCY MAP
# ============================================================
def run_saliency_map(model, image, true_label, class_names, device):
    """
    Saliency Map
    
    How it works:
    1. Feed the image through the model
    2. Compute the gradient of the predicted class score with respect to the INPUT image
    3. Take the absolute value of the gradient
    4. The brightest pixels are the most important for the prediction
    
    Args:
        model:       the trained CNN model
        image:       one test image (tensor)
        true_label:  the correct label
        class_names: list of class names
        device:      'cuda' or 'cpu'
    """
    model.eval()

    # prepare the image and enable gradient computation on it
    # normally, we only compute gradients for model weights
    # but for saliency maps, we need gradients for the input image itself
    input_image = image.unsqueeze(0).to(device)
    input_image.requires_grad = True  # this is the key step

    # forward pass
    output = model(input_image)

    # get the predicted class
    _, predicted_class = torch.max(output, 1)
    predicted_class = predicted_class.item()

    # get the score for the predicted class
    class_score = output[0, predicted_class]

    # backward pass: compute gradient of class score w.r.t input image
    model.zero_grad()
    class_score.backward()

    # get the gradient of the input image
    # this tells us how much each pixel affects the prediction
    saliency = input_image.grad.data  # shape: (1, 1, 224, 224)

    # take absolute value (we care about magnitude, not direction)
    saliency = saliency.abs()

    # squeeze to remove batch and channel dimensions
    saliency = saliency.squeeze().cpu().numpy()  # shape: (224, 224)

    # normalize to range [0, 1]
    if saliency.max() != 0:
        saliency = saliency / saliency.max()

    # ---- VISUALIZE ----
    original_image = image.squeeze().cpu().numpy()
    original_image = original_image * 0.5 + 0.5  # un-normalize

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # subplot 1: original image
    axes[0].imshow(original_image, cmap="gray")
    axes[0].set_title(f"Original Image\nTrue: {class_names[true_label]}")
    axes[0].axis("off")

    # subplot 2: saliency map
    axes[1].imshow(saliency, cmap="hot")
    axes[1].set_title(f"Saliency Map\nPredicted: {class_names[predicted_class]}")
    axes[1].axis("off")

    # subplot 3: overlay
    axes[2].imshow(original_image, cmap="gray")
    axes[2].imshow(saliency, cmap="hot", alpha=0.4)
    axes[2].set_title("Overlay (Saliency + Image)")
    axes[2].axis("off")

    plt.suptitle("Saliency Map Visualization", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig("saliency_result.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saliency Map saved as: saliency_result.png")


# ============================================================
# FUNCTION 3: FAILURE CASE ANALYSIS
# ============================================================
def find_and_analyze_failure(model, test_loader, class_names, device):
    """
    Failure Case Analysis
    
    How it works:
    1. Loop through test images to find one that the model got WRONG
    2. Show the original image with true and predicted labels
    3. Run Grad-CAM on the misclassified image to understand WHY
    
    Args:
        model:       the trained CNN model
        test_loader: DataLoader for the test set
        class_names: list of class names
        device:      'cuda' or 'cpu'
    """
    model.eval()

    misclassified_image = None
    misclassified_true_label = None
    misclassified_pred_label = None

    # loop through test images to find a misclassified one
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            # find images where prediction != true label
            for i in range(len(labels)):
                if predicted[i] != labels[i]:
                    # found a misclassified image!
                    misclassified_image = images[i].cpu()
                    misclassified_true_label = labels[i].item()
                    misclassified_pred_label = predicted[i].item()
                    break

            if misclassified_image is not None:
                break

    # check if we found a misclassified image
    if misclassified_image is None:
        print("No misclassified images found! The model got everything right.")
        return

    print(f"Found misclassified image:")
    print(f"  True label:      {class_names[misclassified_true_label]}")
    print(f"  Predicted label:  {class_names[misclassified_pred_label]}")

    # ---- VISUALIZE THE FAILURE CASE ----

    # un-normalize the image for display
    display_image = misclassified_image.squeeze().numpy()
    display_image = display_image * 0.5 + 0.5

    # show the misclassified image
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(display_image, cmap="gray")
    axes[0].set_title(
        f"MISCLASSIFIED IMAGE\n"
        f"True: {class_names[misclassified_true_label]}\n"
        f"Predicted: {class_names[misclassified_pred_label]}",
        fontsize=12, color="red"
    )
    axes[0].axis("off")

    # ---- Run Grad-CAM on the failure case ----
    # clear captured data
    captured_features.clear()
    captured_gradients.clear()

    # register hooks
    hook_forward  = model.conv3.register_forward_hook(save_features)
    hook_backward = model.conv3.register_full_backward_hook(save_gradients)

    # forward pass with gradients enabled
    input_image = misclassified_image.unsqueeze(0).to(device)
    input_image.requires_grad = True

    output = model(input_image)
    _, pred = torch.max(output, 1)
    class_score = output[0, pred.item()]

    model.zero_grad()
    class_score.backward()

    # compute Grad-CAM heatmap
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

    from PIL import Image
    heatmap_resized = np.array(Image.fromarray(heatmap).resize((224, 224)))

    # show Grad-CAM overlay for the failure case
    axes[1].imshow(display_image, cmap="gray")
    axes[1].imshow(heatmap_resized, cmap="jet", alpha=0.4)
    axes[1].set_title(
        f"Grad-CAM on Failure Case\n"
        f"(Model focused on these regions)",
        fontsize=12
    )
    axes[1].axis("off")

    plt.suptitle("Failure Case Analysis", fontsize=16, fontweight="bold", color="red")
    plt.tight_layout()
    plt.savefig("failure_analysis.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Failure analysis saved as: failure_analysis.png")
