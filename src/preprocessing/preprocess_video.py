"""
preprocess_video.py (Upload Version)
-----------------------------------
✅ Lets you upload (select) an existing walking video file instead of recording.
✅ Extracts 33 skeleton landmarks per frame using MediaPipe Pose.
✅ Saves as CSV: frame, timestamp, l0_x, l0_y, l0_z, l0_v, ... l32_v

Usage Example:
    python preprocess_video.py --user user1 --video "C:/path/to/your/walking_video.mp4"
"""

import os
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
import argparse
from tqdm import tqdm

# Output directory
OUT_DIR = os.path.join("..", "..", "dataset", "preprocessed", "skeleton_data")
os.makedirs(OUT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose

def process_uploaded_video(user_id, video_path):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"❌ Video not found at: {video_path}")

    print(f"🎥 Processing video for {user_id}...\n→ {video_path}")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Video details: {frame_count} frames | {fps:.1f} FPS | {width}x{height}")

    rows = []
    with mp_pose.Pose(static_image_mode=False,
                      min_detection_confidence=0.5,
                      min_tracking_confidence=0.5) as pose:
        for i in tqdm(range(frame_count), desc="Extracting skeleton"):
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)
            ts = i / fps

            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark
                values = []
                for j in range(len(lm)):
                    values.extend([lm[j].x, lm[j].y, lm[j].z, lm[j].visibility])
                rows.append([i, ts] + values)
            else:
                rows.append([i, ts] + [np.nan] * 33 * 4)

    cap.release()

    # Column names
    cols = ["frame", "timestamp"]
    for j in range(33):
        cols += [f"l{j}_x", f"l{j}_y", f"l{j}_z", f"l{j}_v"]

    df = pd.DataFrame(rows, columns=cols)
    out_path = os.path.join(OUT_DIR, f"{user_id}_skeleton.csv")
    df.to_csv(out_path, index=False)

    print(f"\n✅ Pose data saved successfully:\n{out_path}")
    print(f"📊 Total frames processed: {len(df)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", required=True, help="User ID (e.g., user1)")
    parser.add_argument("--video", required=True, help="Path to your walking video file")
    args = parser.parse_args()

    process_uploaded_video(args.user, args.video)
