# src/feature_extraction/test_video_dataset.py
from src.feature_extraction.video_dataset import SkeletonSequenceDataset

ds = SkeletonSequenceDataset("dataset/preprocessed/skeleton_data", window_frames=None)
info = ds.info() if hasattr(ds, "info") else {"num_samples": len(ds)}
print("Dataset info:", info)
if len(ds) > 0:
    user, arr = ds[0]
    print("First sample user:", user)
    print("Array shape (T, J, 3):", arr.shape)
else:
    print("Dataset is empty. Check dataset/preprocessed/skeleton_data for files.")
