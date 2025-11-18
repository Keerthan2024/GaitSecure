# src/feature_extraction/sensor_dataset.py
import os
import glob
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

class SensorSegmentDataset(Dataset):
    """
    Loads sensor segment CSVs produced by segment_gait_cycles.py.
    Each sample returned is (user_id, np.array shape (T, C)) where C is 3 (ax,ay,az).
    """

    DEFAULT_ACCEL_CANDIDATES = [
        ["ax", "ay", "az"],
        ["accel_x", "accel_y", "accel_z"],
        ["acc_x", "acc_y", "acc_z"],
        ["AccX", "AccY", "AccZ"]
    ]

    def __init__(self, segments_dir, users=None, window_samples=None, normalize=True, pad_value=0.0):
        """
        segments_dir: folder containing per-user folders named '<user>_segments' OR
                      folder that directly contains <user>_seg_*.csv files.
        users: optional list of user ids to include (without '_segments' suffix).
        window_samples: if provided, pads/truncates sequences to this length (int).
        normalize: per-sample zscore normalization.
        pad_value: value used to pad short sequences.
        """
        self.samples = []            # list of tuples (user_id, seg_path)
        self.window_samples = window_samples
        self.normalize = normalize
        self.pad_value = pad_value

        segments_dir = os.path.abspath(segments_dir)
        if not os.path.exists(segments_dir):
            raise FileNotFoundError(f"Segments directory does not exist: {segments_dir}")

        # If users explicitly provided, look for those folders
        if users:
            for user in users:
                user_dir = os.path.join(segments_dir, f"{user}_segments")
                if os.path.isdir(user_dir):
                    for f in glob.glob(os.path.join(user_dir, "*.csv")):
                        self.samples.append((user, os.path.abspath(f)))
        else:
            # Try: 1) find all folders ending with _segments; 2) fallback: CSVs directly in segments_dir
            found = False
            for entry in os.listdir(segments_dir):
                full = os.path.join(segments_dir, entry)
                if os.path.isdir(full) and entry.endswith("_segments"):
                    user = entry[:-9]  # remove _segments
                    for f in glob.glob(os.path.join(full, "*.csv")):
                        self.samples.append((user, os.path.abspath(f)))
                        found = True

            if not found:
                # fallback: look for CSVs directly in segments_dir and try to infer user from filename
                for f in glob.glob(os.path.join(segments_dir, "*.csv")):
                    base = os.path.basename(f)
                    # infer user prefix up to first underscore, else 'user'
                    user = base.split("_")[0] if "_" in base else "user"
                    self.samples.append((user, os.path.abspath(f)))

        if len(self.samples) == 0:
            # do not raise here; caller can check len(dataset) == 0
            return

    def __len__(self):
        return len(self.samples)

    def _detect_accel_columns(self, df):
        # prefer filtered columns (ending with _f) for stability
        fcols = [c for c in df.columns if c.endswith("_f") and any(k in c.lower() for k in ("ax", "acc", "accel"))]
        if len(fcols) >= 3:
            return fcols[:3]

        # try standard candidate sets
        for cand in self.DEFAULT_ACCEL_CANDIDATES:
            if all(c in df.columns for c in cand):
                return cand

        # fallback: pick first three numeric columns excluding timestamp/frame
        numeric_cols = [c for c in df.select_dtypes(include=["number"]).columns if c.lower() not in ("timestamp","frame")]
        if len(numeric_cols) >= 3:
            return numeric_cols[:3]

        return None

    def _load_segment(self, path):
        try:
            df = pd.read_csv(path)
        except Exception as e:
            raise IOError(f"Failed to read CSV {path}: {e}")

        if df.shape[0] == 0:
            raise ValueError(f"Empty segment file: {path}")

        cols = self._detect_accel_columns(df)
        if cols is None:
            raise KeyError(f"Could not find 3 accel columns in {path}. Available: {list(df.columns)}")

        arr = df[cols].astype(np.float32).values  # shape (T, C)
        # if more than 3 cols accidentally selected, keep first 3
        if arr.shape[1] > 3:
            arr = arr[:, :3]
        return arr

    def _pad_trunc(self, x):
        if self.window_samples is None:
            return x
        T = x.shape[0]
        if T == self.window_samples:
            return x
        if T > self.window_samples:
            return x[:self.window_samples]
        # pad with pad_value
        pad = np.full((self.window_samples - T, x.shape[1]), fill_value=self.pad_value, dtype=x.dtype)
        return np.vstack([x, pad])

    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self.samples):
            raise IndexError("Index out of range")
        user, path = self.samples[idx]
        x = self._load_segment(path)  # may raise informative exceptions
        x = self._pad_trunc(x)
        if self.normalize:
            mean = x.mean(axis=0, keepdims=True)
            std = x.std(axis=0, keepdims=True)
            std[std == 0] = 1.0
            x = (x - mean) / (std + 1e-6)
        return user, x
