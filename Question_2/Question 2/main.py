"""
Q2 - Plain vs Residual CNN, Augmentation, BatchNorm, Transfer Learning and Grad-CAM
Requirements:
    pip install torch torchvision matplotlib numpy scikit-learn pillow
Run:
    python Q2.py
Uses a reproducible CIFAR-10 subset. Set EPOCHS=1 for a quick smoke test.
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from sklearn.metrics import accuracy_score

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


class PlainCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1))
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        return self.fc(self.net(x).flatten(1))


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        identity = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + identity)


class ResidualCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(32), nn.ReLU())
        self.block1 = ResidualBlock(32)
        self.down = nn.Sequential(nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
                                  nn.BatchNorm2d(64), nn.ReLU())
        self.block2 = ResidualBlock(64)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        x = self.stem(x); x = self.block1(x); x = self.down(x)
        x = self.block2(x)
        return self.fc(self.pool(x).flatten(1))


def train_model(model, train_loader, val_loader, epochs, name):
    model.to(DEVICE)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    history = {"loss": [], "val_acc": []}
    for epoch in range(epochs):
        model.train(); total_loss = 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward(); optimizer.step()
            total_loss += loss.item() * len(y)
        model.eval(); truth, pred = [], []
        with torch.no_grad():
            for x, y in val_loader:
                pred.extend(model(x.to(DEVICE)).argmax(1).cpu().tolist())
                truth.extend(y.tolist())
        history["loss"].append(total_loss / len(train_loader.dataset))
        history["val_acc"].append(accuracy_score(truth, pred))
        print(f"{name} epoch {epoch+1}/{epochs}: loss={history['loss'][-1]:.4f}, "
              f"val_acc={history['val_acc'][-1]:.4f}")
    return history


def evaluate(model, loader):
    model.eval(); truth, pred = [], []
    with torch.no_grad():
        for x, y in loader:
            pred.extend(model(x.to(DEVICE)).argmax(1).cpu().tolist())
            truth.extend(y.tolist())
    return accuracy_score(truth, pred)


def gradcam(model, image, target_layer):
    activations, gradients = [], []
    def forward_hook(_, __, output): activations.append(output)
    def backward_hook(_, grad_in, grad_out): gradients.append(grad_out[0])
    h1 = target_layer.register_forward_hook(forward_hook)
    h2 = target_layer.register_full_backward_hook(backward_hook)
    model.eval()
    x = image.unsqueeze(0).to(DEVICE)
    score = model(x).max(1)[0]
    model.zero_grad(); score.backward()
    weights = gradients[0].mean(dim=(2, 3), keepdim=True)
    cam = (weights * activations[0]).sum(1, keepdim=True).relu()
    cam = F.interpolate(cam, size=image.shape[1:], mode="bilinear", align_corners=False)
    cam = cam.squeeze().detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    h1.remove(); h2.remove()
    return cam


def main():
    epochs = int(os.getenv("EPOCHS", "3"))
    # Augmentation is applied only to training data.
    train_tf = transforms.Compose([transforms.RandomCrop(32, padding=4),
                                   transforms.RandomHorizontalFlip(),
                                   transforms.ToTensor()])
    eval_tf = transforms.ToTensor()
    train_aug = datasets.CIFAR10("./data", train=True, download=True, transform=train_tf)
    train_eval = datasets.CIFAR10("./data", train=True, download=True, transform=eval_tf)
    test = datasets.CIFAR10("./data", train=False, download=True, transform=eval_tf)
    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(train_aug))
    train_idx, val_idx = indices[:10000].tolist(), indices[10000:12000].tolist()
    train_loader = DataLoader(Subset(train_aug, train_idx), batch_size=128, shuffle=True)
    val_loader = DataLoader(Subset(train_eval, val_idx), batch_size=256)
    test_loader = DataLoader(Subset(test, list(range(2000))), batch_size=256)

    plain = PlainCNN()
    residual = ResidualCNN()
    plain_hist = train_model(plain, train_loader, val_loader, epochs, "Plain CNN")
    residual_hist = train_model(residual, train_loader, val_loader, epochs, "Residual CNN")
    print("Plain CNN test accuracy:", evaluate(plain, test_loader))
    print("Residual CNN test accuracy:", evaluate(residual, test_loader))
    torch.save(plain.state_dict(), "Q2_plain_cnn.pth")
    torch.save(residual.state_dict(), "Q2_residual_cnn.pth")

    # Lightweight pretrained MobileNetV3 transfer-learning comparison.
    print("\n=== Transfer learning (MobileNetV3-Small) ===")
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    transfer_tf = transforms.Compose([
        transforms.Resize((96, 96)), transforms.ToTensor(),
        transforms.Normalize(mean=weights.transforms().mean, std=weights.transforms().std)])
    transfer_train = datasets.CIFAR10("./data", train=True, download=True, transform=transfer_tf)
    transfer_test = datasets.CIFAR10("./data", train=False, download=True, transform=transfer_tf)
    t_train = DataLoader(Subset(transfer_train, train_idx[:4000]), batch_size=64, shuffle=True)
    t_val = DataLoader(Subset(transfer_test, list(range(1000))), batch_size=128)

    def make_mobile(fine_tune):
        net = models.mobilenet_v3_small(weights=weights)
        for p in net.features.parameters(): p.requires_grad = fine_tune
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, 10)
        return net

    transfer_results = {}
    for mode, fine_tune in [("frozen", False), ("partial_finetune", True)]:
        net = make_mobile(fine_tune)
        # Keep this comparison short and reproducible; train the classifier/features.
        hist = train_model(net, t_train, t_val, max(1, min(epochs, 2)), mode)
        transfer_results[mode] = hist["val_acc"][-1]
        torch.save(net.state_dict(), f"Q2_mobilenet_{mode}.pth")
    print("Transfer-learning validation accuracy:", transfer_results)

    plt.figure(figsize=(7, 4))
    plt.plot(plain_hist["val_acc"], marker="o", label="Plain CNN")
    plt.plot(residual_hist["val_acc"], marker="o", label="Residual CNN")
    plt.xlabel("Epoch"); plt.ylabel("Validation accuracy"); plt.legend()
    plt.title("Plain vs Residual CNN"); plt.tight_layout()
    plt.savefig("Q2_plain_vs_residual.png"); plt.show()

    # Feature-map and Grad-CAM visualization from the residual network.
    sample, label = test[0]
    residual.eval()
    with torch.no_grad():
        feature = residual.stem(sample.unsqueeze(0).to(DEVICE)).cpu()[0, :8]
    fig, axes = plt.subplots(2, 4, figsize=(9, 5))
    for i, ax in enumerate(axes.flat):
        ax.imshow(feature[i], cmap="viridis"); ax.set_title(f"Feature map {i+1}"); ax.axis("off")
    plt.tight_layout(); plt.savefig("Q2_feature_maps.png"); plt.show()

    cam = gradcam(residual, sample, residual.block2.conv2)
    image = sample.permute(1, 2, 0).numpy()
    plt.figure(figsize=(5, 4)); plt.imshow(image); plt.imshow(cam, cmap="jet", alpha=0.4)
    plt.title(f"Grad-CAM (true class: {CLASSES[label]})"); plt.axis("off")
    plt.tight_layout(); plt.savefig("Q2_gradcam.png"); plt.show()
    print("Saved model weights and Q2 visualizations.")


if __name__ == "__main__":
    main()
