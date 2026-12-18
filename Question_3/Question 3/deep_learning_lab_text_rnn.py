"""
Q3 - Multi-kernel 1D CNN for AG News + mean-pooled embedding baseline.
Student-designed extension: gated convolution. Ablation compares the CNN with
and without the gate. Uses the Hugging Face AG News dataset.
Requirements:
    pip install torch datasets transformers scikit-learn matplotlib
Run:
    python Q3.py
Set MAX_TRAIN=5000 for a faster demonstration; default uses the full train split.
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer
from sklearn.metrics import accuracy_score, classification_report

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 128
BATCH_SIZE = 64
EPOCHS = int(os.getenv("EPOCHS", "3"))
MAX_TRAIN = int(os.getenv("MAX_TRAIN", "0"))  # 0 means full dataset


class NewsDataset(Dataset):
    def __init__(self, split, tokenizer):
        self.data = split
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data[idx]
        encoded = self.tokenizer(row["text"], max_length=MAX_LEN,
                                 padding="max_length", truncation=True,
                                 return_tensors="pt")
        return encoded["input_ids"].squeeze(0), encoded["attention_mask"].squeeze(0), int(row["label"])


class MeanPoolBaseline(nn.Module):
    def __init__(self, vocab_size, emb_dim=128, classes=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.fc = nn.Linear(emb_dim, classes)

    def forward(self, ids, mask):
        x = self.embedding(ids)
        mask = mask.unsqueeze(-1).float()
        pooled = (x * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.fc(pooled)


class MultiKernelCNN(nn.Module):
    def __init__(self, vocab_size, emb_dim=128, channels=96, gated=True):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb_dim, channels, k, padding=k//2)
                                    for k in (2, 3, 4)])
        self.gates = nn.ModuleList([nn.Conv1d(emb_dim, channels, k, padding=k//2)
                                    for k in (2, 3, 4)]) if gated else None
        self.gated = gated
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(channels * 3, 4)

    def forward(self, ids, mask):
        x = self.embedding(ids).transpose(1, 2)
        pooled = []
        for i, conv in enumerate(self.convs):
            feature = torch.relu(conv(x))[:, :, :ids.shape[1]]
            if self.gated:
                gate = torch.sigmoid(self.gates[i](x))[:, :, :ids.shape[1]]
                feature = feature * gate
            # Ignore padding positions approximately by masking token windows.
            feature = feature.masked_fill(mask.unsqueeze(1) == 0, -1e4)
            pooled.append(feature.max(dim=2).values)
        return self.fc(self.dropout(torch.cat(pooled, dim=1)))


def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, y_true, y_pred = 0.0, [], []
    criterion = nn.CrossEntropyLoss()
    for ids, mask, labels in loader:
        ids, mask, labels = ids.to(DEVICE), mask.to(DEVICE), labels.to(DEVICE)
        if training: optimizer.zero_grad()
        with torch.set_grad_enabled(training):
            logits = model(ids, mask)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        total_loss += loss.item() * len(labels)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(logits.argmax(1).detach().cpu().tolist())
    return total_loss / len(loader.dataset), accuracy_score(y_true, y_pred), y_true, y_pred


def fit(name, model, train_loader, val_loader):
    model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    history = []
    for epoch in range(EPOCHS):
        tr_loss, tr_acc, _, _ = run_epoch(model, train_loader, optimizer)
        va_loss, va_acc, _, _ = run_epoch(model, val_loader)
        history.append((tr_loss, va_loss, tr_acc, va_acc))
        print(f"{name} epoch {epoch+1}/{EPOCHS}: train_acc={tr_acc:.4f}, val_acc={va_acc:.4f}")
    return history


def main():
    print("Loading AG News from Hugging Face...")
    raw = load_dataset("ag_news")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_split = raw["train"]
    if MAX_TRAIN:
        train_split = train_split.shuffle(seed=SEED).select(range(min(MAX_TRAIN, len(train_split))))
    # Keep the official test set untouched; split a validation set from training.
    split = train_split.train_test_split(test_size=0.1, seed=SEED)
    train_loader = DataLoader(NewsDataset(split["train"], tokenizer), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(NewsDataset(split["test"], tokenizer), batch_size=BATCH_SIZE)
    test_loader = DataLoader(NewsDataset(raw["test"], tokenizer), batch_size=BATCH_SIZE)
    vocab_size = tokenizer.vocab_size

    models_to_run = [
        ("Mean-pooled embedding baseline", MeanPoolBaseline(vocab_size)),
        ("Multi-kernel CNN", MultiKernelCNN(vocab_size, gated=False)),
        ("Multi-kernel CNN + gated convolution", MultiKernelCNN(vocab_size, gated=True)),
    ]
    histories, trained = {}, {}
    for name, model in models_to_run:
        histories[name] = fit(name, model, train_loader, val_loader)
        trained[name] = model
        torch.save(model.state_dict(), name.lower().replace(" ", "_").replace("+", "plus") + ".pth")

    print("\n=== Ablation on official AG News test split ===")
    results = {}
    for name, model in trained.items():
        loss, acc, y_true, y_pred = run_epoch(model, test_loader)
        results[name] = acc
        print(f"{name}: test_loss={loss:.4f}, test_accuracy={acc:.4f}")
        if "gated" in name.lower():
            print(classification_report(y_true, y_pred,
                  target_names=["World", "Sports", "Business", "Sci/Tech"], zero_division=0))

    names = list(results)
    plt.figure(figsize=(10, 4))
    plt.bar(range(len(names)), [results[n] for n in names])
    plt.xticks(range(len(names)), names, rotation=15, ha="right")
    plt.ylabel("Test accuracy"); plt.title("AG News model comparison / gated-convolution ablation")
    plt.tight_layout(); plt.savefig("Q3_ablation_comparison.png"); plt.show()
    print("Saved model weights and Q3_ablation_comparison.png.")


if __name__ == "__main__":
    main()
