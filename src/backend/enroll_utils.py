# src/backend/enroll_utils.py
"""
Helpers to convert raw sensor CSV and video file into embeddings and
to save enrollment embeddings to dataset/embeddings and meta JSON.

Assumptions:
 - Sensor model weights: src/models/trained/cnn_lstm_encoder.pth
 - Video model weights:   src/models/trained/stgcn_model.pth
 - Embedding dim: 128 (adjust if different)
 - Uses existing CNNLSTMEncoder and SimpleSTGCN from src/feature_extraction.
 - MediaPipe for skeleton extraction is used for video -> skeleton -> numpy array.
"""

import os, io, json, numpy as np
from pathlib import Path
import pandas as pd
import mediapipe as mp
import cv2
import torch

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "src" / "models" / "trained"
EMB_DIR = ROOT / "dataset" / "embeddings"
EMB_DIR.mkdir(parents=True, exist_ok=True)

# import local model classes (ensure python path allows src)
from src.feature_extraction.cnn_lstm_sensor import CNNLSTMEncoder
from src.feature_extraction.stgcn_video import SimpleSTGCN

# MediaPipe setup
mp_pose = mp.solutions.pose

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- Sensor CSV -> embedding ----------
def sensor_csv_to_embedding(csv_bytes, window_samples=None):
    """
    csv_bytes: bytes of the uploaded CSV
    returns: 1D numpy embedding (float32)
    """
    # read CSV from bytes
    df = pd.read_csv(io.BytesIO(csv_bytes))
    # try to detect accel columns
    cand = []
    for c in ["ax","accel_x","acc_x","accel_x","accelX","acc_x_f","accel_x_f"]:
        if c in df.columns: cand.append(c)
    if len(cand) < 3:
        # fallback: first three numeric columns
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        cand = numeric_cols[:3]
    arr = df[cand[:3]].values.astype(np.float32)  # (T,3)

    # optional: simple bandpass or smoothing could be applied here (omitted for brevity)

    # pad/truncate to window_samples if provided, else use as-is
    if window_samples:
        T = arr.shape[0]
        if T < window_samples:
            pad = np.zeros((window_samples - T, arr.shape[1]), dtype=arr.dtype)
            arr = np.vstack([arr, pad])
        else:
            arr = arr[:window_samples]

    # load encoder
    encoder = CNNLSTMEncoder(in_channels=3, cnn_channels=64, lstm_hidden=128, embedding_dim=128)
    enc_path = MODEL_DIR / "cnn_lstm_encoder.pth"
    if not enc_path.exists():
        raise FileNotFoundError("Sensor encoder weights not found: " + str(enc_path))
    encoder.load_state_dict(torch.load(str(enc_path), map_location=DEVICE))
    encoder.to(DEVICE).eval()

    x = torch.from_numpy(arr).unsqueeze(0).float().to(DEVICE)  # (1, T, 3)
    with torch.no_grad():
        emb = encoder(x).cpu().numpy().squeeze()
    return emb.astype(np.float32)


# ---------- Video file -> embedding ----------
def video_file_to_embedding(video_bytes, resize=(320,240)):
    """
    Accept raw video bytes (e.g., uploaded .mp4/.avi); extract pose keypoints
    with MediaPipe per frame, produce a (T, J, 3) array, and run ST-GCN to get embedding.
    returns: 1D numpy embedding
    """
    # Save to temp file
    import tempfile
    tf = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tf.write(video_bytes)
    tf.flush()
    tf.close()
    cap = cv2.VideoCapture(tf.name)

    all_joints = []
    with mp_pose.Pose(static_image_mode=False, model_complexity=1, min_detection_confidence=0.5) as pose:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, resize)
            results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            # 33 landmarks expected
            if not results.pose_landmarks:
                # append NaNs for this frame
                all_joints.append(np.full((33,3), np.nan, dtype=np.float32))
                continue
            coords = []
            for lm in results.pose_landmarks.landmark:
                coords.append([lm.x, lm.y, lm.z])
            coords = np.array(coords, dtype=np.float32)  # (33,3)
            all_joints.append(coords)
    cap.release()
    os.unlink(tf.name)

    arr = np.stack(all_joints, axis=0)  # (T, 33, 3)
    # If frames have NaNs, optionally interpolate; for simplicity, fill forward/backward or zero
    if np.isnan(arr).any():
        # simple fill: replace NaNs with zeros (you can do better interpolation)
        arr = np.nan_to_num(arr, nan=0.0)

    # load ST-GCN model
    model = SimpleSTGCN(n_joints=33, in_channels=3, hidden=64, embedding_dim=128)
    model_path = MODEL_DIR / "stgcn_model.pth"
    if not model_path.exists():
        raise FileNotFoundError("Video ST-GCN weights not found: " + str(model_path))
    model.load_state_dict(torch.load(str(model_path), map_location=DEVICE))
    model.to(DEVICE).eval()

    x = torch.from_numpy(arr).unsqueeze(0).float().to(DEVICE)  # (1,T,J,3)
    with torch.no_grad():
        emb = model(x).cpu().numpy().squeeze()
    return emb.astype(np.float32)


# ---------- Save embedding to enroll directory & update meta ----------
def save_enrollment_embeddings(user_id, sensor_emb=None, video_emb=None):
    """
    Saves numpy .npy embeddings under dataset/embeddings/{sensor|video}/{user}/
    Updates sensor_embeddings_meta.json and video_embeddings_meta.json (creates if missing).
    """
    if sensor_emb is not None:
        sensor_dir = EMB_DIR / "sensor" / user_id
        sensor_dir.mkdir(parents=True, exist_ok=True)
        # name with timestamp
        idx = len(list(sensor_dir.glob("seg_*.npy")))
        path = sensor_dir / f"seg_{idx:04d}.npy"
        np.save(path, sensor_emb)
        # update meta
        meta_path = EMB_DIR / "sensor_embeddings_meta.json"
        meta = {}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
        meta.setdefault(user_id, []).append(str(path))
        meta_path.write_text(json.dumps(meta, indent=2))

    if video_emb is not None:
        video_dir = EMB_DIR / "video" / user_id
        video_dir.mkdir(parents=True, exist_ok=True)
        idx = len(list(video_dir.glob("seq_*.npy")))
        path = video_dir / f"seq_{idx:04d}.npy"
        np.save(path, video_emb)
        meta_path = EMB_DIR / "video_embeddings_meta.json"
        meta = {}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
        meta.setdefault(user_id, []).append(str(path))
        meta_path.write_text(json.dumps(meta, indent=2))

    return True
