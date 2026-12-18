# Question 2 — Residual CNN and Transfer Learning

## Objective
Implement residual connections and compare plain/residual CNNs, apply augmentation and batch normalization, compare frozen feature extraction with partial fine-tuning, and visualize feature maps and Grad-CAM.

## Setup
```bash
python -m pip install -r requirements.txt
```

## Run
```bash
python main.py
```

## Files
- Main Python program: implements the experiment and creates visualizations/results when run.
- `outputs/` or image files: supporting visualizations included with this submission.
- `requirements.txt`: required Python packages.

The program trains on a CIFAR-10 subset, saves model checkpoints in the working directory, and generates comparison, feature-map, and Grad-CAM figures. The included preview images are illustrative, not measured model results.

**Reproducibility note:** Any included preview figures are illustrative visual assets for explaining the workflow. Final performance plots, confusion matrices, and trained weights are produced by running the program on the specified dataset. No untrained/fabricated `.pth` model weights are included.
