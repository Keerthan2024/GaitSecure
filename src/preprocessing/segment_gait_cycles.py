"""
segment_gait_cycles.py (improved)
- Loads cleaned accel CSV
- Finds peaks in acceleration magnitude to detect gait cycles
- Writes segmented windows (start,end) as CSV files under dataset/preprocessed/sensor_cleaned/<user>_segments/
- Saves a small meta JSON describing segments and parameters

Usage:
    python segment_gait_cycles.py --user user1 --window 1.0 --min_prom 0.1 --sr 50
"""

import os
import argparse
import json
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

INPUT_DIR = os.path.abspath(os.path.join("..", "..", "dataset", "preprocessed", "sensor_cleaned"))

def safe_mean_diff(t, fallback_sr):
    if len(t) < 2:
        return 1.0 / fallback_sr
    dt = np.diff(t)
    dt = dt[~np.isnan(dt)]
    if len(dt) == 0:
        return 1.0 / fallback_sr
    m = np.mean(dt)
    return m if m > 0 else 1.0 / fallback_sr

def segment_user(user_id, window_seconds=1.0, min_prominence=0.1, min_distance_seconds=0.4, sample_rate=50):
    accel_path = os.path.join(INPUT_DIR, f"{user_id}_accel_clean.csv")
    if not os.path.exists(accel_path):
        raise FileNotFoundError("Cleaned accel not found for: " + accel_path)

    accel = pd.read_csv(accel_path)
    if accel.empty:
        raise ValueError("Cleaned accel CSV is empty: " + accel_path)

    # timestamp handling
    if "timestamp" in accel.columns:
        t = accel["timestamp"].values.astype(float)
    else:
        t = np.arange(len(accel)) / sample_rate

    # resultant magnitude
    if "a_res" not in accel.columns:
        # try to compute from accel filtered columns if present
        fcols = [c for c in accel.columns if c.endswith("_f") and c.startswith(("ax","acc","Acc","accel"))]
        if len(fcols) >= 3:
            ares = np.sqrt(np.sum(np.square(accel[fcols].values[:, :3]), axis=1))
        else:
            # try raw accel names
            possible = []
            for prefix in ["ax","accel_x","AccX","acc_x"]:
                if prefix in accel.columns:
                    possible.append(prefix)
            if len(possible) >= 3:
                ares = np.sqrt(np.sum(np.square(accel[possible].values[:, :3]), axis=1))
            else:
                raise KeyError("a_res column not found and unable to compute resultant from columns: " + ", ".join(accel.columns))
    else:
        ares = accel["a_res"].values

    # replace NaNs with small values (so peak detection doesn't break)
    ares = np.nan_to_num(ares, nan=np.nanmedian(ares) if not np.isnan(np.nanmedian(ares)) else 0.0)

    mean_dt = safe_mean_diff(t, sample_rate)
    inferred_fs = 1.0 / mean_dt

    # distance in samples (min distance between peaks)
    distance_samples = max(1, int(min_distance_seconds / mean_dt))

    # adaptive height threshold (fallback)
    median = np.median(ares)
    std = np.std(ares)
    height_threshold = median + 0.2 * std

    # use find_peaks with prominence as primary control + optional height
    peaks, props = find_peaks(ares, distance=distance_samples, prominence=min_prominence, height=height_threshold)

    out_dir = os.path.join(INPUT_DIR, f"{user_id}_segments")
    os.makedirs(out_dir, exist_ok=True)

    half_w = max(1, int((window_seconds / 2.0) / mean_dt))

    segments_info = []
    for i, p in enumerate(peaks):
        start = max(0, p - half_w)
        end = min(len(ares) - 1, p + half_w)
        seg_df = accel.iloc[start:end+1].reset_index(drop=True)
        seg_path = os.path.join(out_dir, f"{user_id}_seg_{i:03d}.csv")
        seg_df.to_csv(seg_path, index=False)

        segments_info.append({
            "segment_index": i,
            "peak_sample": int(p),
            "start_sample": int(start),
            "end_sample": int(end),
            "start_time": float(t[start]) if len(t) > start else None,
            "peak_time": float(t[p]) if len(t) > p else None,
            "end_time": float(t[end]) if len(t) > end else None,
            "path": os.path.abspath(seg_path)
        })

    # save metadata
    meta = {
        "user": user_id,
        "inferred_fs": float(inferred_fs),
        "window_seconds": window_seconds,
        "min_prominence": min_prominence,
        "min_distance_seconds": min_distance_seconds,
        "height_threshold_used": float(height_threshold),
        "num_peaks": int(len(peaks)),
        "segments_dir": os.path.abspath(out_dir),
        "segments": segments_info
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("✅ Segmentation complete.")
    print(f"User: {user_id} | Samples: {len(ares)} | Inferred FS: {inferred_fs:.2f} Hz")
    print(f"Peaks found: {len(peaks)} | Segments saved to: {out_dir}")
    if len(peaks) == 0:
        print("⚠️ No peaks found. Try lowering --min_prom or decreasing --min_distance or adjusting --window.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", required=True, help="user id (e.g., user1)")
    parser.add_argument("--window", type=float, default=1.0, help="segment window in seconds (default 1.0)")
    parser.add_argument("--min_prom", type=float, default=0.08, help="minimum prominence for peak detection (default 0.08)")
    parser.add_argument("--min_distance", type=float, default=0.4, help="min distance between peaks in seconds (default 0.4)")
    parser.add_argument("--sr", type=float, default=50.0, help="fallback sample rate if timestamps missing (default 50)")
    args = parser.parse_args()

    segment_user(args.user, window_seconds=args.window, min_prominence=args.min_prom,
                 min_distance_seconds=args.min_distance, sample_rate=args.sr)
