"""
Q4 - NumPy RNN, Backpropagation Through Time, Gradient Check and Spoken Digits
Requirements:
    pip install numpy matplotlib torch torchaudio
Dataset: prepared MFCC sequence files in ./mfcc_data, saved as .npz with arrays
    X_train, y_train, X_test, y_test
Each X array has shape (samples, time_steps, mfcc_features).
If prepared files are absent, a clearly labelled synthetic sequence demo is run.
"""

import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


class NumpyRNN:
    """Vanilla tanh RNN with softmax output and BPTT for sequence classification."""
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.01):
        self.H = hidden_size
        scale = 0.1
        self.Wxh = np.random.randn(input_size, hidden_size) * scale
        self.Whh = np.random.randn(hidden_size, hidden_size) * scale
        self.Why = np.random.randn(hidden_size, output_size) * scale
        self.bh = np.zeros((1, hidden_size))
        self.by = np.zeros((1, output_size))
        self.lr = learning_rate

    @staticmethod
    def softmax(x):
        x = x - np.max(x, axis=1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(axis=1, keepdims=True)

    def forward(self, sequence):
        h = np.zeros((1, self.H))
        states = [h]
        for x_t in sequence:
            h = np.tanh(x_t.reshape(1, -1) @ self.Wxh + h @ self.Whh + self.bh)
            states.append(h)
        logits = h @ self.Why + self.by
        probs = self.softmax(logits)
        return probs, states

    def loss_and_grads(self, sequence, target):
        probs, states = self.forward(sequence)
        loss = -np.log(probs[0, target] + 1e-12)
        dlogits = probs.copy()
        dlogits[0, target] -= 1
        grads = {k: np.zeros_like(v) for k, v in
                 zip(("Wxh", "Whh", "Why", "bh", "by"),
                     (self.Wxh, self.Whh, self.Why, self.bh, self.by))}
        grads["Why"] = states[-1].T @ dlogits
        grads["by"] = dlogits
        dh = dlogits @ self.Why.T
        for t in reversed(range(len(sequence))):
            h = states[t + 1]
            dh_raw = dh * (1 - h * h)
            grads["bh"] += dh_raw
            grads["Wxh"] += sequence[t].reshape(-1, 1) @ dh_raw
            grads["Whh"] += states[t].T @ dh_raw
            dh = dh_raw @ self.Whh.T
        for key in grads:
            np.clip(grads[key], -5, 5, out=grads[key])
        return loss, grads, states

    def train_step(self, sequence, target):
        loss, grads, states = self.loss_and_grads(sequence, target)
        for key in grads:
            setattr(self, key, getattr(self, key) - self.lr * grads[key])
        return loss, states


def numerical_gradient_check():
    np.random.seed(3)
    rnn = NumpyRNN(input_size=3, hidden_size=4, output_size=2)
    seq = np.random.randn(3, 3) * 0.1
    target = 1
    _, grads, _ = rnn.loss_and_grads(seq, target)
    eps = 1e-5
    original = rnn.Wxh[0, 0]
    rnn.Wxh[0, 0] = original + eps
    p1 = rnn.forward(seq)[0][0, target]
    loss1 = -np.log(p1 + 1e-12)
    rnn.Wxh[0, 0] = original - eps
    p2 = rnn.forward(seq)[0][0, target]
    loss2 = -np.log(p2 + 1e-12)
    rnn.Wxh[0, 0] = original
    numeric = (loss1 - loss2) / (2 * eps)
    analytic = grads["Wxh"][0, 0]
    relative_error = abs(numeric - analytic) / max(1e-8, abs(numeric) + abs(analytic))
    print(f"Gradient check Wxh[0,0]: numeric={numeric:.8f}, analytic={analytic:.8f}, "
          f"relative_error={relative_error:.8e}")


class TorchRNN(nn.Module):
    def __init__(self, input_size, hidden_size, classes=10):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True, nonlinearity="tanh")
        self.fc = nn.Linear(hidden_size, classes)

    def forward(self, x, return_states=False):
        states, _ = self.rnn(x)
        logits = self.fc(states[:, -1])
        return (logits, states) if return_states else logits


def load_prepared_mfcc():
    candidates = glob.glob(os.path.join("mfcc_data", "*.npz"))
    if not candidates:
        return None
    data = np.load(candidates[0])
    required = ["X_train", "y_train", "X_test", "y_test"]
    if not all(k in data for k in required):
        raise ValueError("MFCC .npz must contain X_train, y_train, X_test, y_test.")
    return [data[k] for k in required]


def synthetic_demo():
    """Fallback only: generated MFCC-like sequences, not real spoken-digit audio."""
    print("No prepared MFCC dataset found. Running synthetic sequence demonstration only.")
    rng = np.random.default_rng(SEED)
    def make(n):
        labels = rng.integers(0, 10, n)
        x = rng.normal(0, 0.25, (n, 30, 13)).astype("float32")
        for i, label in enumerate(labels):
            x[i, :, label % 13] += (label + 1) / 10
        return x, labels.astype("int64")
    return (*make(2000), *make(400))


def main():
    numerical_gradient_check()
    loaded = load_prepared_mfcc()
    if loaded is None:
        X_train, y_train, X_test, y_test = synthetic_demo()
    else:
        X_train, y_train, X_test, y_test = loaded
        print("Loaded prepared MFCC sequences from ./mfcc_data.")

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=128)

    model = TorchRNN(X_train.shape[-1], hidden_size=64).to("cuda" if torch.cuda.is_available() else "cpu")
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    epochs = int(os.getenv("EPOCHS", "8"))
    losses = []
    for epoch in range(epochs):
        model.train(); total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(y)
        losses.append(total / len(train_loader.dataset))
        print(f"Epoch {epoch+1}/{epochs}: loss={losses[-1]:.4f}")

    model.eval(); correct = total = 0
    with torch.no_grad():
        for x, y in test_loader:
            pred = model(x.to(device)).argmax(1).cpu()
            correct += (pred == y).sum().item()
            total += len(y)
    print(f"Test accuracy: {correct / total:.4f}")
    torch.save(model.state_dict(), "Q4_spoken_digit_rnn.pth")

    # Hidden-state evolution for one sequence.
    with torch.no_grad():
        _, states = model(X_test[:1].to(device), return_states=True)
    state_matrix = states[0].cpu().numpy().T
    plt.figure(figsize=(10, 4))
    plt.imshow(state_matrix, aspect="auto", cmap="viridis", origin="lower")
    plt.colorbar(label="Hidden activation")
    plt.xlabel("Time step"); plt.ylabel("Hidden unit")
    plt.title("RNN hidden-state evolution")
    plt.tight_layout(); plt.savefig("Q4_hidden_state_evolution.png"); plt.show()

    plt.figure(figsize=(6, 4))
    plt.plot(losses, marker="o"); plt.xlabel("Epoch"); plt.ylabel("Training loss")
    plt.title("RNN training loss"); plt.tight_layout()
    plt.savefig("Q4_training_loss.png"); plt.show()
    print("Saved Q4_spoken_digit_rnn.pth and Q4 visualizations.")
    if loaded is None:
        print("IMPORTANT: Replace the synthetic fallback with your prepared real MFCC .npz "
              "before claiming spoken-digit recognition results.")


if __name__ == "__main__":
    main()
