# Explainable Pneumonia Detection — Project Walkthrough

## Files Created

| File | Purpose |
|------|---------|
| [model.py](file:///c:/Users/mutya/OneDrive/Documents/DL_Project/Whole/model.py) | CNN architecture (3 conv layers → FC → 2 classes) |
| [main.py](file:///c:/Users/mutya/OneDrive/Documents/DL_Project/Whole/main.py) | Dataset loading, training, testing, and explainability calls |
| [explainability.py](file:///c:/Users/mutya/OneDrive/Documents/DL_Project/Whole/explainability.py) | Grad-CAM, saliency maps, and failure case analysis |

## Dataset Setup

Place your chest X-ray dataset inside `Whole/dataset/` with this structure:

```
Whole/
├── model.py
├── main.py
├── explainability.py
└── dataset/
    ├── train/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    ├── val/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    └── test/
        ├── NORMAL/
        └── PNEUMONIA/
```

## How to Run

```bash
cd c:\Users\mutya\OneDrive\Documents\DL_Project\Whole
python main.py
```

## What Each File Does

### model.py
- Defines [PneumoniaCNN](file:///c:/Users/mutya/OneDrive/Documents/DL_Project/Whole/model.py#12-109) with: `Conv(1→32) → ReLU → Pool → Conv(32→64) → ReLU → Pool → Conv(64→128) → ReLU → Flatten → FC(128) → ReLU → FC(2)`
- Every layer is commented with input/output shapes

### main.py
1. Loads dataset using `ImageFolder` (auto-labels from folder names)
2. Trains for 5 epochs with `CrossEntropyLoss` + `Adam` optimizer
3. Tests accuracy on the test set
4. Runs Grad-CAM, saliency map, and failure analysis on a test image

### explainability.py
- **Grad-CAM**: Uses hooks to capture conv3 feature maps and gradients, computes weighted heatmap, overlays on image → saves `gradcam_result.png`
- **Saliency Map**: Computes gradient of class score w.r.t. input pixels → saves `saliency_result.png`
- **Failure Analysis**: Finds a misclassified image, shows it with Grad-CAM → saves `failure_analysis.png`

## Output Files
- `pneumonia_cnn.pth` — saved model weights
- `gradcam_result.png` — Grad-CAM visualization (3 panels)
- `saliency_result.png` — saliency map visualization (3 panels)
- `failure_analysis.png` — failure case with Grad-CAM overlay
