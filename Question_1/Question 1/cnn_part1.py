"""
Q1 - Hugging Face Hub, NumPy Convolution/Max-Pooling, and CIFAR-10 CNN
Requirements:
    pip install numpy matplotlib torch torchvision datasets huggingface_hub pillow scikit-learn
Run:
    python Q1.py
The script uses 10,000 training, 2,000 validation, and 2,000 test images.
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def hub_intro():
    """Demonstrate Hub search and dataset/model-card metadata when online."""
    print("\n=== Hugging Face Hub ===")
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        print("Example public datasets:", [x.id for x in api.list_datasets(search="cifar10", limit=5)])
        print("Example public models:", [x.id for x in api.list_models(search="cifar10", limit=5)])
        print("Open a model/dataset page to inspect its model card/dataset card.")
    except Exception as exc:
        print("Hub lookup skipped (internet/package issue):", exc)

    try:
        from datasets import load_dataset
        print("Hugging Face dataset loader is available.")
        print("Example (optional, downloads data): load_dataset('ag_news')")
    except Exception as exc:
        print("Datasets library not available:", exc)


def conv2d_valid(image, kernel, stride=1, padding=0):
    """Single-channel 2D convolution (cross-correlation) implemented with NumPy."""
    image = np.asarray(image, dtype=float)
    kernel = np.asarray(kernel, dtype=float)
    if padding:
        image = np.pad(image, ((padding, padding), (padding, padding)))
    h, w = image.shape
    kh, kw = kernel.shape
    oh = (h - kh) // stride + 1
    ow = (w - kw) // stride + 1
    result = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            result[i, j] = np.sum(image[i*stride:i*stride+kh, j*stride:j*stride+kw] * kernel)
    return result


def max_pool2d(feature_map, pool=2, stride=2):
    h, w = feature_map.shape
    oh = (h - pool) // stride + 1
    ow = (w - pool) // stride + 1
    result = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            result[i, j] = np.max(feature_map[i*stride:i*stride+pool,
                                               j*stride:j*stride+pool])
    return result


def numpy_demo():
    image = np.array([[1, 2, 0, 3], [4, 5, 6, 1],
                      [0, 2, 3, 4], [1, 2, 1, 0]], dtype=float)
    kernel = np.array([[1, 0], [0, -1]], dtype=float)
    feature = conv2d_valid(image, kernel)
    pooled = max_pool2d(feature, pool=2, stride=2)
    print("\n=== NumPy demonstration ===")
    print("Input:\n", image)
    print("Kernel:\n", kernel)
    print("Convolution output:\n", feature)
    print("2x2 max-pooling output:\n", pooled)
    for k, s, p in [(3, 1, 0), (3, 1, 1), (3, 2, 1)]:
        size = (32 + 2*p - k) // s + 1
        print(f"32x32, kernel={k}, stride={s}, padding={p} -> {size}x{size}")


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Linear(128, 10)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


def main():
    hub_intro()
    numpy_demo()
    print("\n=== CIFAR-10 CNN ===")
    transform = transforms.Compose([transforms.ToTensor()])
    train_full = datasets.CIFAR10("./data", train=True, download=True, transform=transform)
    test_full = datasets.CIFAR10("./data", train=False, download=True, transform=transform)

    # Exact requested subset sizes; deterministic selection.
    train_ds, val_ds = torch.utils.data.random_split(
        train_full, [10000, len(train_full)-10000],
        generator=torch.Generator().manual_seed(SEED))
    train_ds = torch.utils.data.Subset(train_ds, range(10000))
    val_ds = torch.utils.data.Subset(val_ds, range(2000))
    test_ds = torch.utils.data.Subset(test_full, range(2000))
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    model = SmallCNN().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    train_losses, val_accuracies = [], []
    epochs = int(os.getenv("EPOCHS", "5"))

    for epoch in range(epochs):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        train_losses.append(running / len(train_loader.dataset))

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in val_loader:
                pred = model(x.to(DEVICE)).argmax(1).cpu()
                correct += (pred == y).sum().item()
                total += y.size(0)
        acc = correct / total
        val_accuracies.append(acc)
        print(f"Epoch {epoch+1}/{epochs}: loss={train_losses[-1]:.4f}, val_acc={acc:.4f}")

    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in test_loader:
            pred = model(x.to(DEVICE)).argmax(1).cpu()
            y_true.extend(y.numpy())
            y_pred.extend(pred.numpy())
    test_acc = np.mean(np.array(y_true) == np.array(y_pred))
    print(f"\nTest accuracy on 2,000 images: {test_acc:.4f}")
    print(classification_report(y_true, y_pred, target_names=CLASSES, zero_division=0))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(train_losses, marker="o"); ax[0].set_title("Training loss")
    ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Loss")
    ax[1].plot(val_accuracies, marker="o"); ax[1].set_title("Validation accuracy")
    ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Accuracy")
    plt.tight_layout(); plt.savefig("Q1_learning_curves.png"); plt.show()

    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=CLASSES,
                                             xticks_rotation=45, cmap="Blues")
    plt.tight_layout(); plt.savefig("Q1_confusion_matrix.png"); plt.show()

    images, labels = next(iter(test_loader))
    with torch.no_grad():
        predictions = model(images[:8].to(DEVICE)).argmax(1).cpu()
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i].permute(1, 2, 0))
        ax.set_title(f"True: {CLASSES[labels[i]]}\nPred: {CLASSES[predictions[i]]}")
        ax.axis("off")
    plt.tight_layout(); plt.savefig("Q1_sample_predictions.png"); plt.show()
    torch.save(model.state_dict(), "Q1_cifar10_cnn.pth")
    print("Saved Q1_cifar10_cnn.pth and visualizations.")


if __name__ == "__main__":
    main()
