import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from datasets import load_dataset

print("PyTorch version:", torch.__version__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# 1. Hugging Face CIFAR-10 dataset
print("\nLoading CIFAR-10 from Hugging Face...")
dataset = load_dataset("uoft-cs/cifar10")
print(dataset)

# 2. NumPy single-channel convolution
def convolution2d(image, kernel, stride=1, padding=0):
    if padding:
        image = np.pad(image, ((padding, padding), (padding, padding)), mode="constant")
    h, w = image.shape
    kh, kw = kernel.shape
    oh = (h - kh) // stride + 1
    ow = (w - kw) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            region = image[i*stride:i*stride+kh, j*stride:j*stride+kw]
            out[i, j] = np.sum(region * kernel)
    return out

small = np.array([[1,2,3,4],[5,6,7,8],[9,10,11,12],[13,14,15,16]])
kernel = np.array([[1,0],[0,-1]])
print("\nNumPy convolution:\n", convolution2d(small, kernel))

# 3. NumPy max pooling
def max_pool2d(matrix, pool_size=2, stride=2):
    h, w = matrix.shape
    oh = (h - pool_size) // stride + 1
    ow = (w - pool_size) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            region = matrix[i*stride:i*stride+pool_size, j*stride:j*stride+pool_size]
            out[i, j] = np.max(region)
    return out

print("\nNumPy max pooling:\n", max_pool2d(small))

# 4. Kernel, stride and padding
N, K, P, S = 32, 3, 1, 1
O = (N + 2*P - K) // S + 1
print(f"\nOutput dimension: ({N}+2*{P}-{K})/{S}+1 = {O}")

# 5. Convert RGB PIL images to PyTorch tensors, using required subsets
def convert_split(split):
    images = np.stack([
        np.asarray(item["img"], dtype=np.float32).transpose(2, 0, 1) / 255.0
        for item in split
    ])
    labels = np.asarray(split["label"], dtype=np.int64)
    return torch.from_numpy(images), torch.from_numpy(labels)

train_split = dataset["train"].select(range(10000))
val_split = dataset["train"].select(range(10000, 12000))
test_split = dataset["test"].select(range(2000))

X_train, y_train = convert_split(train_split)
X_val, y_val = convert_split(val_split)
X_test, y_test = convert_split(test_split)

print("\nRequired subsets:")
print("Training :", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Testing  :", X_test.shape, y_test.shape)

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=256, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=256)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=256)

# 6. Basic CNN
class BasicCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128), nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

model = BasicCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# CPU-friendly training; GPU can use more epochs if desired
epochs = 2
train_losses, val_losses, train_accs, val_accs = [], [], [], []

for epoch in range(epochs):
    model.train()
    total_loss = correct = total = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

    train_loss = total_loss / len(train_loader)
    train_acc = 100 * correct / total

    model.eval()
    total_loss = correct = total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

    val_loss = total_loss / len(val_loader)
    val_acc = 100 * correct / total
    train_losses.append(train_loss); val_losses.append(val_loss)
    train_accs.append(train_acc); val_accs.append(val_acc)

    print(f"Epoch {epoch+1}/{epochs} | Train Loss {train_loss:.4f} | Train Acc {train_acc:.2f}% | "
          f"Val Loss {val_loss:.4f} | Val Acc {val_acc:.2f}%")

# 7. Test evaluation and confusion matrix without extra packages
classes = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]
all_preds, all_labels = [], []

model.eval()
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images.to(device))
        all_preds.extend(outputs.argmax(1).cpu().numpy())
        all_labels.extend(labels.numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
test_acc = 100 * np.mean(all_preds == all_labels)
print(f"\nTest Accuracy: {test_acc:.2f}%")

cm = np.zeros((10, 10), dtype=int)
for true, pred in zip(all_labels, all_preds):
    cm[true, pred] += 1

# 8. Learning curves
plt.figure(figsize=(7,5))
plt.plot(train_losses, label="Training Loss")
plt.plot(val_losses, label="Validation Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Training and Validation Loss")
plt.legend(); plt.tight_layout(); plt.savefig("loss_curve.png"); plt.show()

plt.figure(figsize=(7,5))
plt.plot(train_accs, label="Training Accuracy")
plt.plot(val_accs, label="Validation Accuracy")
plt.xlabel("Epoch"); plt.ylabel("Accuracy (%)"); plt.title("Training and Validation Accuracy")
plt.legend(); plt.tight_layout(); plt.savefig("accuracy_curve.png"); plt.show()

# 9. Confusion matrix
plt.figure(figsize=(9,8))
plt.imshow(cm)
plt.colorbar()
plt.xticks(range(10), classes, rotation=45, ha="right")
plt.yticks(range(10), classes)
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("CIFAR-10 Confusion Matrix")
plt.tight_layout(); plt.savefig("confusion_matrix.png"); plt.show()

# 10. Example predictions
images, labels = next(iter(test_loader))
with torch.no_grad():
    preds = model(images.to(device)).argmax(1).cpu()

plt.figure(figsize=(12,6))
for i in range(8):
    plt.subplot(2,4,i+1)
    plt.imshow(images[i].permute(1,2,0))
    plt.title(f"Actual: {classes[labels[i]]}\nPred: {classes[preds[i]]}")
    plt.axis("off")
plt.tight_layout(); plt.savefig("example_predictions.png"); plt.show()

print("\nLAB PROGRAM COMPLETED SUCCESSFULLY")
