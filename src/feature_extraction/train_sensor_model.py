# src/feature_extraction/train_sensor_model.py
import os
import glob
import json
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from sensor_dataset import SensorSegmentDataset
from cnn_lstm_sensor import CNNLSTMEncoder

# Resolve project root and canonical paths (robust on Windows)
HERE = os.path.dirname(os.path.abspath(__file__))         # .../src/feature_extraction
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))  # .../gaitsecure

SEGMENTS_DIR = os.path.join(PROJECT_ROOT, "dataset", "preprocessed", "sensor_cleaned")
MODEL_OUT = os.path.join(PROJECT_ROOT, "src", "models", "trained")
os.makedirs(MODEL_OUT, exist_ok=True)

print("Using sensor segments from:", SEGMENTS_DIR)
print("Model output directory:", MODEL_OUT)

def collate_fn(batch):
    # batch: list of (user, arr)
    users = [b[0] for b in batch]
    xs = [b[1] for b in batch]
    maxT = max(x.shape[0] for x in xs)
    xs_pad = []
    for x in xs:
        if x.shape[0] < maxT:
            pad = torch.zeros((maxT - x.shape[0], x.shape[1]), dtype=torch.float32)
            x_t = torch.from_numpy(x).float()
            xs_pad.append(torch.cat([x_t, pad], dim=0))
        else:
            xs_pad.append(torch.from_numpy(x[:maxT]).float())
    xs = torch.stack(xs_pad, dim=0)  # (B, T, C)
    return users, xs

def build_user_map(samples):
    users = sorted(list(set(u for u,_ in samples)))
    user2idx = {u:i for i,u in enumerate(users)}
    return user2idx

def main():
    # hyperparams
    batch_size = 16
    epochs = 20
    lr = 1e-3
    window_samples = None  # adapt from data if None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # build dataset
    dataset = SensorSegmentDataset(segments_dir=SEGMENTS_DIR, users=None, window_samples=window_samples, normalize=True)
    if len(dataset) == 0:
        raise RuntimeError("No segments found in "+SEGMENTS_DIR)
    # build user map from dataset.samples
    user_map = {u for u,_ in dataset.samples}
    user2idx = {u:i for i,u in enumerate(sorted(user_map))}
    # we will use simple classification head on top of encoder
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    encoder = CNNLSTMEncoder(in_channels=3, cnn_channels=64, lstm_hidden=128, embedding_dim=128).to(device)
    classifier = nn.Linear(128, len(user2idx)).to(device)  # classification head

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(list(encoder.parameters()) + list(classifier.parameters()), lr=lr)

    for ep in range(1, epochs+1):
        encoder.train(); classifier.train()
        total_loss = 0.0
        total = 0
        for users, xs in dataloader:
            xs = xs.to(device)  # (B, T, C)
            emb = encoder(xs)   # (B, emb_dim)
            # build target indices
            targets = torch.tensor([user2idx[u] for u in users], dtype=torch.long, device=device)
            logits = classifier(emb)
            loss = criterion(logits, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xs.shape[0]
            total += xs.shape[0]
        avg_loss = total_loss/total if total>0 else 0.0
        print(f"[Epoch {ep}] loss: {avg_loss:.4f}")

    # save encoder weights
    encoder_path = os.path.join(MODEL_OUT, "cnn_lstm_encoder.pth")
    torch.save(encoder.state_dict(), encoder_path)
    print("✅ Saved encoder to", encoder_path)

    # Save user map
    with open(os.path.join(MODEL_OUT, "sensor_user_map.json"), "w") as f:
        json.dump(user2idx, f, indent=2)
    print("✅ Saved user map")

if __name__ == "__main__":
    main()
