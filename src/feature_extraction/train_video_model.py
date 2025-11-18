# src/feature_extraction/train_video_model.py
import os
import json
import torch
import random
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from video_dataset import SkeletonSequenceDataset
from stgcn_video import SimpleSTGCN

# Robust path resolution
HERE = os.path.dirname(os.path.abspath(__file__))            # .../src/feature_extraction
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))  # .../gaitsecure

SKELETON_DIR = os.path.join(PROJECT_ROOT, "dataset", "preprocessed", "skeleton_data")
MODEL_OUT = os.path.join(PROJECT_ROOT, "src", "models", "trained")
os.makedirs(MODEL_OUT, exist_ok=True)

print("Using skeleton data from:", SKELETON_DIR)
print("Model output directory:", MODEL_OUT)

def collate_fn(batch):
    users = [b[0] for b in batch]
    xs = [torch.from_numpy(b[1]).float() for b in batch]
    # pad to max T
    maxT = max(x.shape[0] for x in xs)
    padded = []
    for x in xs:
        if x.shape[0] < maxT:
            pad = torch.zeros((maxT - x.shape[0], x.shape[1], x.shape[2]))
            padded.append(torch.cat([x, pad], dim=0))
        else:
            padded.append(x)
    xs = torch.stack(padded, dim=0)  # (B, T, J, 3)
    return users, xs

def main():
    batch_size = 8
    epochs = 20
    lr = 1e-3
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = SkeletonSequenceDataset(skeleton_dir=SKELETON_DIR, window_frames=None)  # full sequence
    if len(dataset) == 0:
        raise RuntimeError("No skeleton files found in " + SKELETON_DIR)
    # build user map (dataset.samples entries are tuples (user,start,arr) for full sequence mode)
    user_map = {s[0] for s in dataset.samples}
    user2idx = {u: i for i, u in enumerate(sorted(user_map))}
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    model = SimpleSTGCN(n_joints=33, in_channels=3, hidden=64, embedding_dim=128).to(device)
    classifier = nn.Linear(128, len(user2idx)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(list(model.parameters()) + list(classifier.parameters()), lr=lr)

    for ep in range(1, epochs + 1):
        model.train(); classifier.train()
        total_loss = 0.0; total = 0
        for users, xs in dataloader:
            xs = xs.to(device)
            emb = model(xs)
            targets = torch.tensor([user2idx[u] for u in users], dtype=torch.long, device=device)
            logits = classifier(emb)
            loss = criterion(logits, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xs.size(0)
            total += xs.size(0)
        avg = total_loss / total if total > 0 else 0.0
        print(f"[Epoch {ep}] loss: {avg:.4f}")

    model_path = os.path.join(MODEL_OUT, "stgcn_model.pth")
    torch.save(model.state_dict(), model_path)
    print("✅ Saved ST-GCN model to", model_path)
    with open(os.path.join(MODEL_OUT, "video_user_map.json"), "w") as f:
        json.dump(user2idx, f, indent=2)
    print("✅ Saved user map")

if __name__ == "__main__":
    main()
