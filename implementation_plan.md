# Failure Analysis (PNEUMONIA→NORMAL) + Conv1 Feature Maps at Epochs 1, 3, 5

## Proposed Changes

### Script 1: Targeted Failure Analysis

#### [NEW] [failure_pneumonia_as_normal.py](file:///c:/Users/SAI VINEETH/DL Project Final/Whole/failure_pneumonia_as_normal.py)

- Loads the existing trained model from [pneumonia_cnn.pth](file:///c:/Users/SAI%20VINEETH/DL%20Project%20Final/Whole/pneumonia_cnn.pth)
- Iterates through the test set to find an image where **TRUE = PNEUMONIA** but **PREDICTED = NORMAL**
- Runs Grad-CAM on that misclassified image (hooks on `conv3`)
- Saves result as `failure_pneumonia_as_normal.png` (does NOT overwrite [failure_analysis.png](file:///c:/Users/SAI%20VINEETH/DL%20Project%20Final/Whole/failure_analysis.png))

---

### Script 2: Conv1 Feature Maps at Multiple Epochs

#### [NEW] [feature_maps_conv1.py](file:///c:/Users/SAI VINEETH/DL Project Final/Whole/feature_maps_conv1.py)

- Re-trains the model from scratch for 5 epochs (same hyperparameters as [main.py](file:///c:/Users/SAI%20VINEETH/DL%20Project%20Final/Whole/main.py))
- At the end of epochs **1, 3, and 5**, picks one sample test image and passes it through the model
- Captures the output of `conv1` (all 32 feature maps) using a forward hook
- Saves the 32 feature maps as a grid image for each epoch:
  - `conv1_feature_maps_epoch1.png`
  - `conv1_feature_maps_epoch3.png`
  - `conv1_feature_maps_epoch5.png`
- Does **NOT** overwrite [pneumonia_cnn.pth](file:///c:/Users/SAI%20VINEETH/DL%20Project%20Final/Whole/pneumonia_cnn.pth), [model_gradients_epoch5.txt](file:///c:/Users/SAI%20VINEETH/DL%20Project%20Final/Whole/model_gradients_epoch5.txt), or [model_weights_epoch5.txt](file:///c:/Users/SAI%20VINEETH/DL%20Project%20Final/Whole/model_weights_epoch5.txt)

## Verification Plan

### Manual Verification
1. Run `python failure_pneumonia_as_normal.py` — confirm it prints `True: PNEUMONIA, Predicted: NORMAL` and saves `failure_pneumonia_as_normal.png`
2. Run `python feature_maps_conv1.py` — confirm it trains for 5 epochs and saves 3 feature-map images
3. Verify existing files ([pneumonia_cnn.pth](file:///c:/Users/SAI%20VINEETH/DL%20Project%20Final/Whole/pneumonia_cnn.pth), [model_gradients_epoch5.txt](file:///c:/Users/SAI%20VINEETH/DL%20Project%20Final/Whole/model_gradients_epoch5.txt), [model_weights_epoch5.txt](file:///c:/Users/SAI%20VINEETH/DL%20Project%20Final/Whole/model_weights_epoch5.txt)) are untouched
