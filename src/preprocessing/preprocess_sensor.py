"""
Robust preprocess_sensor.py (updated)
- Accepts accel_x/accel_y/accel_z or ax/ay/az variants
- Handles ISO timestamps by parsing them to seconds
- Skips filtering when data is too short
Usage:
    python preprocess_sensor.py --user user1
"""

import os
import argparse
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

INPUT_DIR = os.path.join("..","..","dataset","sensor_data")
OUTPUT_DIR = os.path.join("..","..","dataset","preprocessed","sensor_cleaned")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def bandpass_filter(data, lowcut, highcut, fs, order=4):
    if len(data) < max(8, order*3):
        # too short to filter meaningfully — return original
        return data
    b,a = butter_bandpass(lowcut, highcut, fs, order=order)
    try:
        return filtfilt(b,a,data)
    except Exception as e:
        print("Warning: filtfilt failed — returning original data. Error:", e)
        return data

# candidate name lists
ACCEL_NAMES = [["ax","ay","az"], ["acc_x","acc_y","acc_z"], ["AccX","AccY","AccZ"], ["accel_x","accel_y","accel_z"]]
GYRO_NAMES  = [["gx","gy","gz"], ["gyro_x","gyro_y","gyro_z"], ["GyroX","GyroY","GyroZ"], ["gyr_x","gyr_y","gyr_z"]]

def find_columns(df, candidates_list):
    for cand in candidates_list:
        if all(c in df.columns for c in cand):
            return cand
    return None

def parse_timestamp_column(series, fallback_sr):
    # try numeric
    try:
        arr = pd.to_numeric(series)
        if not np.isnan(arr).any():
            return arr.astype(float)
    except Exception:
        pass
    # try datetime parse
    try:
        dt = pd.to_datetime(series, errors='coerce')
        if dt.isna().all():
            return None
        secs = (dt - dt.iloc[0]).dt.total_seconds().astype(float)
        return secs
    except Exception:
        return None

def process_user(user_id, sample_rate=50):
    accel_path = os.path.join(INPUT_DIR, f"{user_id}_accel.csv")
    gyro_path  = os.path.join(INPUT_DIR, f"{user_id}_gyro.csv")

    if not os.path.exists(accel_path) or not os.path.exists(gyro_path):
        raise FileNotFoundError(f"Missing files. Expected:\n{accel_path}\n{gyro_path}")

    accel = pd.read_csv(accel_path)
    gyro  = pd.read_csv(gyro_path)

    if accel.empty:
        raise ValueError(f"Accel file is empty: {accel_path}")
    if gyro.empty:
        raise ValueError(f"Gyro file is empty: {gyro_path}")

    # detect columns
    accel_cols = find_columns(accel, ACCEL_NAMES)
    gyro_cols  = find_columns(gyro, GYRO_NAMES)

    if accel_cols is None:
        print("Accel columns not found. Available:", list(accel.columns))
        raise KeyError("Could not find accel columns (ax/acc_x/accel_x/etc.)")
    if gyro_cols is None:
        print("Gyro columns not found. Available:", list(gyro.columns))
        raise KeyError("Could not find gyro columns (gx/gyro_x/gyr_x/etc.)")

    # handle timestamp column (parse ISO datetimes if necessary)
    t_acc = None
    if "timestamp" in accel.columns:
        t_acc = parse_timestamp_column(accel["timestamp"], sample_rate)
    if t_acc is None:
        t_acc = np.arange(len(accel)) / sample_rate
        accel["timestamp"] = t_acc
    else:
        accel["timestamp"] = t_acc

    t_gyr = None
    if "timestamp" in gyro.columns:
        t_gyr = parse_timestamp_column(gyro["timestamp"], sample_rate)
    if t_gyr is None:
        t_gyr = np.arange(len(gyro)) / sample_rate
        gyro["timestamp"] = t_gyr
    else:
        gyro["timestamp"] = t_gyr

    # infer sample rate from accel timestamps (prefer accel)
    if len(accel["timestamp"]) > 1:
        dt = np.mean(np.diff(accel["timestamp"].values))
        fs = 1.0 / dt if dt > 0 else sample_rate
    else:
        fs = sample_rate

    # filtering band
    lowcut = 0.5
    highcut = 8.0

    # apply filtering (or skip if too short)
    for col in accel_cols:
        arr = pd.to_numeric(accel[col], errors="coerce").fillna(0).values.astype(float)
        accel[col + "_f"] = bandpass_filter(arr, lowcut, highcut, fs)

    for col in gyro_cols:
        arr = pd.to_numeric(gyro[col], errors="coerce").fillna(0).values.astype(float)
        gyro[col + "_f"] = bandpass_filter(arr, lowcut, highcut, fs)

    # resultant magnitudes using filtered cols (if present)
    accel_f_cols = [c + "_f" for c in accel_cols]
    gyro_f_cols  = [c + "_f" for c in gyro_cols]

    accel["a_res"] = np.sqrt(np.sum([np.square(accel[c].values) for c in accel_f_cols], axis=0))
    gyro["g_res"]  = np.sqrt(np.sum([np.square(gyro[c].values) for c in gyro_f_cols], axis=0))

    # Save cleaned files
    out_accel = os.path.join(OUTPUT_DIR, f"{user_id}_accel_clean.csv")
    out_gyro  = os.path.join(OUTPUT_DIR, f"{user_id}_gyro_clean.csv")
    accel.to_csv(out_accel, index=False)
    gyro.to_csv(out_gyro, index=False)
    print(f"✅ Cleaned sensor files saved:\n {out_accel}\n {out_gyro}")
    # debug summary
    print(f"Rows - accel: {len(accel)}, gyro: {len(gyro)}, inferred fs: {fs:.2f} Hz")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", required=True, help="user id, e.g., user1")
    parser.add_argument("--sr", required=False, type=int, default=50, help="fallback sample rate")
    args = parser.parse_args()
    process_user(args.user, sample_rate=args.sr)
