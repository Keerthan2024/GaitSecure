# src/feature_extraction/extract_embeddings.py
import os
import json
import numpy as np
import torch
from pathlib import Path

from sensor_dataset import SensorSegmentDataset
from cnn_lstm_sensor import CNNLSTMEncoder
from video_dataset import SkeletonSequenceDataset
from stgcn_video import SimpleSTGCN

# Resolve project root reliably:
# file -> .../src/feature_extraction/extract_embeddings.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # .../gaitsecure

MODEL_DIR = PROJECT_ROOT / "src" / "models" / "trained"
EMB_DIR = PROJECT_ROOT / "dataset" / "embeddings"
EMB_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Project root:", PROJECT_ROOT)
print("Model dir:", MODEL_DIR)
print("Embeddings dir:", EMB_DIR)
print("Using device:", device)

def extract_sensor_embeddings():
    seg_dir = PROJECT_ROOT / "dataset" / "preprocessed" / "sensor_cleaned"
    if not seg_dir.exists():
        print("No sensor preprocessed folder found at:", seg_dir)
        return

    dataset = SensorSegmentDataset(str(seg_dir))
    if len(dataset) == 0:
        print("No sensor segments found under:", seg_dir)
        return

    enc_path = MODEL_DIR / "cnn_lstm_encoder.pth"
    if not enc_path.exists():
        raise FileNotFoundError(f"Encoder weights not found: {enc_path}")

    encoder = CNNLSTMEncoder(in_channels=3, cnn_channels=64, lstm_hidden=128, embedding_dim=128)
    encoder.load_state_dict(torch.load(str(enc_path), map_location=device))
    encoder.to(device).eval()

    embeddings_meta = {}
    counters = {}  # per-user counters to number files
    for idx in range(len(dataset)):
        user, x = dataset[idx]
        counters.setdefault(user, 0)
        x_t = torch.from_numpy(x).unsqueeze(0).to(device)  # (1,T,3)
        with torch.no_grad():
            emb = encoder(x_t).cpu().numpy().squeeze()

        user_dir = EMB_DIR / "sensor" / user
        user_dir.mkdir(parents=True, exist_ok=True)
        file_name = f"seg_{counters[user]:04d}.npy"
        np.save(user_dir / file_name, emb)
        embeddings_meta.setdefault(user, []).append(str((user_dir / file_name).resolve()))
        counters[user] += 1

    with open(EMB_DIR / "sensor_embeddings_meta.json", "w") as f:
        json.dump(embeddings_meta, f, indent=2)
    print("✅ Sensor embeddings extracted to", str(EMB_DIR / "sensor"))

def extract_video_embeddings():
    skel_dir = PROJECT_ROOT / "dataset" / "preprocessed" / "skeleton_data"
    if not skel_dir.exists():
        print("No skeleton preprocessed folder found at:", skel_dir)
        return

    dataset = SkeletonSequenceDataset(str(skel_dir), window_frames=None)
    if len(dataset) == 0:
        print("No skeleton sequences found under:", skel_dir)
        return

    model_path = MODEL_DIR / "stgcn_model.pth"
    if not model_path.exists():
        raise FileNotFoundError(f"ST-GCN weights not found: {model_path}")

    model = SimpleSTGCN(n_joints=33, in_channels=3, hidden=64, embedding_dim=128)
    model.load_state_dict(torch.load(str(model_path), map_location=device))
    model.to(device).eval()

    embeddings_meta = {}
    counters = {}
    for idx in range(len(dataset)):
        user, arr = dataset[idx]
        counters.setdefault(user, 0)
        x_t = torch.from_numpy(arr).unsqueeze(0).to(device)  # (1,T,J,3)
        with torch.no_grad():
            emb = model(x_t).cpu().numpy().squeeze()

        user_dir = EMB_DIR / "video" / user
        user_dir.mkdir(parents=True, exist_ok=True)
        file_name = f"seq_{counters[user]:04d}.npy"
        np.save(user_dir / file_name, emb)
        embeddings_meta.setdefault(user, []).append(str((user_dir / file_name).resolve()))
        counters[user] += 1

    with open(EMB_DIR / "video_embeddings_meta.json", "w") as f:
        json.dump(embeddings_meta, f, indent=2)
    print("✅ Video embeddings extracted to", str(EMB_DIR / "video"))

if __name__ == "__main__":
    try:
        extract_sensor_embeddings()
    except Exception as e:
        print("Error extracting sensor embeddings:", e)
    try:
        extract_video_embeddings()
    except Exception as e:
        print("Error extracting video embeddings:", e)
