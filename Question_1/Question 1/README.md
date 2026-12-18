# Question 1 — CNN and CIFAR-10

## Objective
Introduce the Hugging Face Hub, implement convolution and max-pooling using NumPy, examine kernel size/stride/padding, and train a basic CNN for CIFAR-10 classification.

## Setup
```bash
python -m pip install -r requirements.txt
```

## Run
```bash
python cnn_part1.py
```

## Files
- Main Python program: implements the experiment and creates visualizations/results when run.
- `outputs/` or image files: supporting visualizations included with this submission.
- `requirements.txt`: required Python packages.

The script downloads CIFAR-10 and trains on 10,000 training images, validates on 2,000 images, and evaluates on 2,000 test images. It saves learning curves, a confusion matrix, sample predictions, and `cifar10_cnn.pth` after execution.

**Reproducibility note:** Any included preview figures are illustrative visual assets for explaining the workflow. Final performance plots, confusion matrices, and trained weights are produced by running the program on the specified dataset. No untrained/fabricated `.pth` model weights are included.
