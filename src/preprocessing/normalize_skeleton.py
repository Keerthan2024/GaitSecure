"""
normalize_skeleton.py (Enhanced)
--------------------------------
- Reads skeleton CSV (from preprocess_video.py output)
- Normalizes coordinates:
   * Translates origin to mid-hip (avg of left_hip + right_hip)
   * Scales by torso length (distance between mid-shoulder and mid-hip)
- Handles missing values (NaNs) safely
- Saves normalized coordinates as <user>_skeleton_normalized.csv

Usage:
    python normalize_skeleton.py --user user1
"""

import os
import pandas as pd
import numpy as np
import argparse

IN_DIR = os.path.join("..", "..", "dataset", "preprocessed", "skeleton_data")
OUT_DIR = IN_DIR  # same folder
os.makedirs(OUT_DIR, exist_ok=True)

# MediaPipe landmark indices
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12

def normalize_row(row):
    """Normalize a single frame’s skeleton."""
    coords = []
    for j in range(33):
        try:
            x = float(row[f"l{j}_x"])
            y = float(row[f"l{j}_y"])
            z = float(row[f"l{j}_z"])
        except KeyError:
            # Skip if missing columns
            return None
        coords.append([x, y, z])
    coords = np.array(coords, dtype=np.float32)

    if np.isnan(coords).all():
        return None  # entire frame invalid

    # Replace partial NaNs with mean of valid coordinates
    col_means = np.nanmean(coords, axis=0)
    nan_mask = np.isnan(coords)
    coords[nan_mask] = np.take(col_means, np.where(nan_mask)[1])

    # mid-hip and torso normalization
    mid_hip = (coords[LEFT_HIP] + coords[RIGHT_HIP]) / 2.0
    mid_shoulder = (coords[LEFT_SHOULDER] + coords[RIGHT_SHOULDER]) / 2.0
    torso_len = np.linalg.norm(mid_shoulder - mid_hip)
    if np.isnan(torso_len) or torso_len == 0:
        torso_len = 1.0

    coords_centered = coords - mid_hip
    coords_normalized = coords_centered / torso_len
    return coords_normalized

def normalize_user(user_id):
    """Normalize all frames of a given user’s skeleton CSV."""
    in_path = os.path.join(IN_DIR, f"{user_id}_skeleton.csv")
    if not os.path.exists(in_path):
        raise FileNotFoundError(f"❌ Skeleton CSV not found: {in_path}")

    df = pd.read_csv(in_path)
    norm_rows = []
    skipped = 0

    for idx, row in df.iterrows():
        coords = normalize_row(row)
        if coords is None:
            skipped += 1
            continue
        flat = coords.flatten().tolist()
        norm_rows.append([row["frame"], row["timestamp"]] + flat)

    if not norm_rows:
        raise ValueError("All frames invalid or empty, nothing to normalize.")

    # Build column names
    cols = ["frame", "timestamp"]
    for j in range(33):
        cols += [f"l{j}_x", f"l{j}_y", f"l{j}_z"]

    out_df = pd.DataFrame(norm_rows, columns=cols)
    out_path = os.path.join(OUT_DIR, f"{user_id}_skeleton_normalized.csv")
    out_df.to_csv(out_path, index=False)

    print(f"✅ Normalized skeleton saved → {out_path}")
    print(f"📊 Total frames processed: {len(df)} | Normalized: {len(out_df)} | Skipped: {skipped}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", required=True, help="User ID (e.g., user1)")
    args = parser.parse_args()
    normalize_user(args.user)
