# src/feature_extraction/video_dataset.py
import os
import glob
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

class SkeletonSequenceDataset(Dataset):
    """
    Loads normalized skeleton CSVs and provides sequences of shape (T, J, 3).

    CSV format expected: frame, timestamp, l0_x, l0_y, l0_z, l1_x, ...
    - If joint count differs from expected, it adapts automatically.
    - If some joint columns are missing, it fills with NaNs then replaces with 0.0.
    - If window_frames is None -> returns full sequence per file.
    - Otherwise -> returns sliding windows with given stride.

    Usage:
        dataset = SkeletonSequenceDataset("dataset/preprocessed/skeleton_data", window_frames=64, stride=8)
        len(dataset), dataset[0] -> (user, np.array(T,J,3))
    """

    def __init__(self, skeleton_dir, users=None, window_frames=None, stride=8, fill_value=0.0):
        self.samples = []  # tuples (user, start, arr)
        self.window_frames = window_frames
        self.stride = int(max(1, stride))
        self.fill_value = fill_value

        skeleton_dir = os.path.abspath(skeleton_dir)
        if not os.path.exists(skeleton_dir):
            raise FileNotFoundError(f"Skeleton directory not found: {skeleton_dir}")

        # build file list
        if users is None:
            files = glob.glob(os.path.join(skeleton_dir, "*_skeleton_normalized.csv"))
        else:
            files = [os.path.join(skeleton_dir, f"{u}_skeleton_normalized.csv") for u in users]

        if len(files) == 0:
            # empty dataset allowed; caller should check len(dataset)
            return

        for fpath in files:
            if not os.path.exists(fpath):
                continue
            user = os.path.basename(fpath).split("_skeleton_normalized")[0]
            try:
                df = pd.read_csv(fpath)
            except Exception:
                continue
            if df.empty:
                continue

            # infer joints by scanning columns that match l{idx}_x
            joint_indices = []
            for col in df.columns:
                if col.startswith("l") and col.endswith("_x"):
                    try:
                        idx = int(col[1:-2])
                        joint_indices.append(idx)
                    except ValueError:
                        pass
            if len(joint_indices) == 0:
                # fallback: try to infer by counting groups of l{j}_x/l{j}_y/l{j}_z
                # assume contiguous j from 0..J-1 until missing
                j = 0
                while f"l{j}_x" in df.columns and f"l{j}_y" in df.columns and f"l{j}_z" in df.columns:
                    joint_indices.append(j)
                    j += 1

            if len(joint_indices) == 0:
                # give up on this file
                continue

            J = max(joint_indices) + 1
            N = len(df)
            arr = np.full((N, J, 3), fill_value=np.nan, dtype=np.float32)

            # fill arr with available columns, missing entries stay NaN
            for j in range(J):
                for k, suffix in enumerate(["_x", "_y", "_z"]):
                    col = f"l{j}{suffix}"
                    if col in df.columns:
                        arr[:, j, k] = df[col].astype(np.float32).values
                    else:
                        # leave as NaN
                        pass

            # Replace NaNs (partial missing joints) with fill_value (usually 0.0)
            nan_mask = np.isnan(arr)
            if nan_mask.any():
                arr[nan_mask] = self.fill_value

            if window_frames is None:
                # full sequence
                self.samples.append((user, 0, arr))
            else:
                if N < self.window_frames:
                    # pad short sequences to window_frames
                    pad_len = self.window_frames - N
                    pad_arr = np.full((pad_len, J, 3), fill_value, dtype=np.float32)
                    seq = np.concatenate([arr, pad_arr], axis=0)
                    self.samples.append((user, 0, seq))
                else:
                    # sliding windows
                    for start in range(0, N - self.window_frames + 1, self.stride):
                        win = arr[start:start + self.window_frames]
                        self.samples.append((user, start, win))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        user, start, arr = self.samples[idx]
        # ensure float32
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        return user, arr

    def list_users(self):
        """Return sorted list of users in dataset."""
        return sorted(list({s[0] for s in self.samples}))

    def info(self):
        """Return a small info dict about dataset contents."""
        users = self.list_users()
        return {
            "num_samples": len(self.samples),
            "num_users": len(users),
            "users": users,
            "window_frames": self.window_frames,
            "stride": self.stride
        }
