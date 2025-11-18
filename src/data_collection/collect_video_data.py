"""
collect_video_data.py
---------------------
Two modes:
1) Upload mode (recommended):
   python collect_video_data.py --user user1 --video "C:/path/to/walk1.mp4"
   -> Copies the provided file into dataset/video_data/user1_walk.<ext>

2) Webcam recording mode:
   python collect_video_data.py --user user1
   -> Opens webcam; press 'q' to stop recording. Saves as user1_walk.avi

Notes:
- Works on Windows/Mac/Linux as long as OpenCV can access webcam and read file paths.
- Supported extension check: .mp4, .avi, .mov, .mkv
"""

import os
import shutil
import argparse
import cv2

VIDEO_DIR = os.path.abspath(os.path.join("..", "..", "dataset", "video_data"))
os.makedirs(VIDEO_DIR, exist_ok=True)

SUPPORTED_EXTS = [".mp4", ".avi", ".mov", ".mkv"]

def copy_uploaded_video(user_id, video_path):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    _, ext = os.path.splitext(video_path)
    ext = ext.lower()
    if ext not in SUPPORTED_EXTS:
        print(f"Warning: extension '{ext}' may not be supported by all players, but script will still copy it.")
    dest = os.path.join(VIDEO_DIR, f"{user_id}_walk{ext}")
    shutil.copy2(video_path, dest)
    print(f"✅ Uploaded video copied to: {dest}")
    return dest

def record_from_webcam(user_id, fourcc_str='XVID', fps=20.0, width=640, height=480):
    dest = os.path.join(VIDEO_DIR, f"{user_id}_walk.avi")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Make sure your webcam is connected and not used by another app.")
    # try to set resolution (may be ignored by camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
    out = cv2.VideoWriter(dest, fourcc, fps, (int(width), int(height)))

    print("🎥 Recording from webcam. Walk naturally in front of the camera.")
    print("Press 'q' in the preview window to stop recording.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: frame not received from webcam. Stopping.")
                break
            cv2.imshow('Recording - Press q to Stop', frame)
            out.write(frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        out.release()
        cv2.destroyAllWindows()
    print(f"✅ Recording saved to: {dest}")
    return dest

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", required=True, help="user id (e.g., user1)")
    parser.add_argument("--video", required=False, help="Path to an existing walking video file (upload mode)")
    parser.add_argument("--webcam-fallback", action="store_true",
                        help="If upload path is invalid, fall back to webcam recording")
    args = parser.parse_args()

    try:
        if args.video:
            try:
                saved = copy_uploaded_video(args.user, args.video)
            except FileNotFoundError as e:
                print("❌", e)
                if args.webcam_fallback:
                    print("Falling back to webcam recording...")
                    saved = record_from_webcam(args.user)
                else:
                    print("Use --webcam-fallback to record from webcam if upload is missing.")
                    raise SystemExit(1)
        else:
            saved = record_from_webcam(args.user)
    except Exception as e:
        print("Error:", e)
        raise SystemExit(1)
