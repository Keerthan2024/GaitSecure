# src/backend/routes/auth_routes.py
import os
import io
import json
import hashlib
from pathlib import Path
from functools import wraps
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import jwt
from flask import Blueprint, request, jsonify, current_app
from flask_cors import cross_origin

# ---- Models / Vision deps ----
import torch
import cv2
import mediapipe as mp

# ---- Project paths & imports ----
# This file lives at: <project_root>/src/backend/routes/auth_routes.py
# project root is 3 levels up from here
PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_ROOT / "src" / "models" / "trained"
EMB_DIR = PROJECT_ROOT / "dataset" / "embeddings"
EMB_DIR.mkdir(parents=True, exist_ok=True)

# Model classes (your existing files)
from src.feature_extraction.cnn_lstm_sensor import CNNLSTMEncoder
from src.feature_extraction.stgcn_video import SimpleSTGCN
from src.feature_extraction.compare_auth import (
    auth_compare,
    DEFAULT_SENSOR_THRESH,
    DEFAULT_VIDEO_THRESH,
)

bp = Blueprint("auth_routes", __name__)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mp_pose = mp.solutions.pose


# ---------------------------------------------------------------------
# Utility: robust liveness step-rate computation
# ---------------------------------------------------------------------
def compute_rate(times):
    """
    times: list/tuple/ndarray of step timestamps (seconds)
    returns steps-per-second or None if not computable
    """
    if times is None:
        return None
    # Accept JSON string lists too
    if isinstance(times, str):
        try:
            times = json.loads(times)
        except Exception:
            return None
    # Must be iterable of at least 2
    if not isinstance(times, (list, tuple, np.ndarray)):
        return None
    if len(times) < 2:
        return None

    arr = np.array(times, dtype=float)
    diffs = np.diff(arr)
    m = float(np.mean(diffs)) if diffs.size > 0 else 0.0
    if m <= 0:
        return None
    return float(1.0 / m)


def build_liveness(sensor_step_times, video_step_times, ratio_pass_threshold=0.85):
    """Return liveness dict or None."""
    s_rate = compute_rate(sensor_step_times)
    v_rate = compute_rate(video_step_times)
    if s_rate is None or v_rate is None:
        return None
    rate_ratio = float(min(s_rate, v_rate) / max(s_rate, v_rate)) if max(s_rate, v_rate) > 0 else 0.0
    return {
        "sensor_rate": s_rate,
        "video_rate": v_rate,
        "rate_ratio": rate_ratio,
        "passed": rate_ratio >= ratio_pass_threshold,
    }


# ---------------------------------------------------------------------
# Helpers: Enrollment — CSV->sensor embedding, video->video embedding,
#          and saving to dataset/embeddings/* + meta JSON
# ---------------------------------------------------------------------
def _load_sensor_encoder():
    enc = CNNLSTMEncoder(in_channels=3, cnn_channels=64, lstm_hidden=128, embedding_dim=128)
    enc_path = MODEL_DIR / "cnn_lstm_encoder.pth"
    if not enc_path.exists():
        raise FileNotFoundError(f"Sensor encoder weights not found: {enc_path}")
    enc.load_state_dict(torch.load(str(enc_path), map_location=DEVICE))
    enc.to(DEVICE).eval()
    return enc


def _load_video_model():
    stgcn = SimpleSTGCN(n_joints=33, in_channels=3, hidden=64, embedding_dim=128)
    model_path = MODEL_DIR / "stgcn_model.pth"
    if not model_path.exists():
        raise FileNotFoundError(f"Video ST-GCN weights not found: {model_path}")
    stgcn.load_state_dict(torch.load(str(model_path), map_location=DEVICE))
    stgcn.to(DEVICE).eval()
    return stgcn


def sensor_csv_to_embedding(csv_bytes, window_samples=None):
    """
    Reads a sensor CSV (bytes) with columns like:
      timestamp, accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z
    Uses accel_x/y/z (or the first 3 numeric columns) to create a (T,3) sequence,
    then encodes with CNN+LSTM into a 128-dim embedding.
    """
    df = pd.read_csv(io.BytesIO(csv_bytes))

    # choose accel columns if present
    accel_candidates = [c for c in df.columns if c.lower() in ("ax", "accel_x", "acc_x", "acx")]
    if len(accel_candidates) >= 3:
        cols = accel_candidates[:3]
    else:
        # fallback to first three numeric columns
        num_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if len(num_cols) < 3:
            raise ValueError("CSV must have at least 3 numeric columns for accel.")
        cols = num_cols[:3]

    arr = df[cols].values.astype(np.float32)  # (T,3)

    # pad/trunc if requested
    if window_samples is not None:
        T = arr.shape[0]
        if T < window_samples:
            pad = np.zeros((window_samples - T, 3), dtype=np.float32)
            arr = np.vstack([arr, pad])
        else:
            arr = arr[:window_samples]

    encoder = _load_sensor_encoder()
    x = torch.from_numpy(arr).unsqueeze(0).float().to(DEVICE)  # (1,T,3)
    with torch.no_grad():
        emb = encoder(x).cpu().numpy().squeeze()
    return emb.astype(np.float32)


def video_file_to_embedding(video_bytes, resize=(320, 240)):
    """
    Accept raw video bytes; extract pose keypoints with MediaPipe Pose for each frame,
    build (T,33,3) array, then encode with ST-GCN into a 128-dim embedding.
    """
    import tempfile

    tf = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tf.write(video_bytes)
    tf.flush()
    tf.close()

    cap = cv2.VideoCapture(tf.name)
    frames = []
    with mp_pose.Pose(static_image_mode=False, model_complexity=1, min_detection_confidence=0.5) as pose:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, resize)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            if not res.pose_landmarks:
                frames.append(np.zeros((33, 3), dtype=np.float32))
                continue
            coords = []
            for lm in res.pose_landmarks.landmark:
                coords.append([lm.x, lm.y, lm.z])
            frames.append(np.array(coords, dtype=np.float32))
    cap.release()
    try:
        os.unlink(tf.name)
    except Exception:
        pass

    if len(frames) == 0:
        raise ValueError("No frames read from video.")

    arr = np.stack(frames, axis=0)  # (T,33,3)

    model = _load_video_model()
    x = torch.from_numpy(arr).unsqueeze(0).float().to(DEVICE)  # (1,T,33,3)
    with torch.no_grad():
        emb = model(x).cpu().numpy().squeeze()
    return emb.astype(np.float32)


def _update_meta(meta_path: Path, user: str, new_path: Path):
    meta = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    meta.setdefault(user, []).append(str(new_path))
    meta_path.write_text(json.dumps(meta, indent=2))


def save_enrollment_embeddings(user_id, sensor_emb=None, video_emb=None):
    """
    Saves numpy .npy embeddings to:
      dataset/embeddings/sensor/<user>/seg_XXXX.npy
      dataset/embeddings/video/<user>/seq_XXXX.npy
    and updates sensor_embeddings_meta.json / video_embeddings_meta.json
    """
    saved = {"sensor": False, "video": False}

    if sensor_emb is not None:
        user_dir = EMB_DIR / "sensor" / user_id
        user_dir.mkdir(parents=True, exist_ok=True)
        idx = len(list(user_dir.glob("seg_*.npy")))
        out_path = user_dir / f"seg_{idx:04d}.npy"
        np.save(out_path, sensor_emb)
        _update_meta(EMB_DIR / "sensor_embeddings_meta.json", user_id, out_path)
        saved["sensor"] = True

    if video_emb is not None:
        user_dir = EMB_DIR / "video" / user_id
        user_dir.mkdir(parents=True, exist_ok=True)
        idx = len(list(user_dir.glob("seq_*.npy")))
        out_path = user_dir / f"seq_{idx:04d}.npy"
        np.save(out_path, video_emb)
        _update_meta(EMB_DIR / "video_embeddings_meta.json", user_id, out_path)
        saved["video"] = True

    return saved


# ---------------------------------------------------------------------
# Authentication Helpers
# ---------------------------------------------------------------------
# In a real app, store this in a database
users_db = {}

def token_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        token = None
        if 'Authorization' in request.headers:
            auth_header = request.headers['Authorization']
            if auth_header.startswith('Bearer '):
                token = auth_header.split(" ")[1]
        
        if not token:
            return jsonify({'message': 'Token is missing!'}), 401
        
        try:
            data = jwt.decode(token, current_app.config['SECRET_KEY'], algorithms=["HS256"])
            current_user = data['user']
            if current_user not in users_db:
                return jsonify({'message': 'User not found!'}), 401
        except jwt.ExpiredSignatureError:
            return jsonify({'message': 'Token has expired!'}), 401
        except jwt.InvalidTokenError:
            return jsonify({'message': 'Token is invalid!'}), 401
        except Exception as e:
            return jsonify({'message': str(e)}), 500
        
        return f(current_user, *args, **kwargs)
    return decorated

def create_token(username, expires_in=None):
    if not expires_in:
        expires_in = current_app.config.get('JWT_ACCESS_TOKEN_EXPIRES', 3600)
    
    token = jwt.encode(
        {
            'user': username,
            'exp': datetime.utcnow() + expires_in
        },
        current_app.config['SECRET_KEY'],
        algorithm='HS256'
    )
    return token

# ---------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------
@bp.route("/health", methods=["GET"])
@cross_origin()
def health():
    return jsonify({
        "status": "ok", 
        "message": "GaitSecure backend is healthy",
        "version": "1.0.0",
        "timestamp": datetime.utcnow().isoformat() + 'Z'
    }), 200

@bp.route("/register", methods=["POST"])
@cross_origin()
def register():
    data = request.get_json()
    if not data or 'username' not in data or 'password' not in data:
        return jsonify({'message': 'Missing username or password'}), 400
    
    username = data['username']
    if username in users_db:
        return jsonify({'message': 'User already exists'}), 400
    
    # In a real app, store hashed password
    hashed_password = hashlib.sha256(data['password'].encode()).hexdigest()
    users_db[username] = {
        'password': hashed_password,
        'created_at': datetime.utcnow().isoformat()
    }
    
    return jsonify({
        'message': 'User registered successfully',
        'user': username
    }), 201

@bp.route("/login", methods=["POST"])
@cross_origin()
def login():
    auth = request.get_json()
    if not auth or 'username' not in auth or 'password' not in auth:
        return jsonify({'message': 'Could not verify'}), 401
    
    username = auth['username']
    hashed_password = hashlib.sha256(auth['password'].encode()).hexdigest()
    
    if username not in users_db or users_db[username]['password'] != hashed_password:
        return jsonify({'message': 'Invalid credentials'}), 401
    
    token = create_token(username)
    return jsonify({
        'token': token,
        'user': username,
        'expires_in': current_app.config['JWT_ACCESS_TOKEN_EXPIRES'].total_seconds()
    })


@bp.route("/authenticate", methods=["POST"])
@cross_origin()
def authenticate():
    """
    JSON body:
      mod: "sensor"|"video"|"both"
      user: user id (optional; if omitted, compares against all users)
      test_sensor_path / test_video_path (optional)
      test_sensor_array / test_video_array (optional, list of floats)
      threshold_sensor, threshold_video, fusion_weight_video (optional)
      sensor_step_times, video_step_times (optional arrays for liveness)
    """
    data = request.get_json() or {}

    mod = data.get("mod")
    if mod not in ("sensor", "video", "both"):
        return jsonify({"error": "invalid_mod", "msg": f"Unsupported mod: {mod}"}), 400

    user = data.get("user")

    # accept either a path (string) or raw array (list)
    test_sensor = data.get("test_sensor_array")
    if test_sensor is None:
        test_sensor = data.get("test_sensor_path")  # string path

    test_video = data.get("test_video_array")
    if test_video is None:
        test_video = data.get("test_video_path")  # string path

    thr_s = float(data.get("threshold_sensor", DEFAULT_SENSOR_THRESH))
    thr_v = float(data.get("threshold_video", DEFAULT_VIDEO_THRESH))
    fusion_w = float(data.get("fusion_weight_video", 0.6))

    sensor_step_times = data.get("sensor_step_times")
    video_step_times = data.get("video_step_times")

    try:
        res = auth_compare(
            mod=mod,
            user=user,
            test_sensor=test_sensor,
            test_video=test_video,
            thr_sensor=thr_s,
            thr_video=thr_v,
            fusion_weight_video=fusion_w,
        )

        res["liveness"] = build_liveness(sensor_step_times, video_step_times)
        return jsonify(res)
    except FileNotFoundError as e:
        return jsonify({"error": "file_not_found", "msg": str(e)}), 400
    except Exception as e:
        return jsonify({"error": "internal_error", "msg": str(e)}), 500


@bp.route("/authenticate_upload", methods=["POST"])
@cross_origin()
def authenticate_upload():
    """
    multipart/form-data:
      mod: "sensor"|"video"|"both"
      user: user id (optional)
      sensor_file: .npy (embedding) OR .csv (raw)  [we accept either]
      video_file:  .npy (embedding) OR video file   [we accept either]
      threshold_sensor, threshold_video, fusion_weight_video (optional numbers)
      sensor_step_times, video_step_times (optional JSON string arrays)
    Behavior:
      - If .npy is uploaded, load it directly as embedding array.
      - If .csv is uploaded for sensor, compute embedding with CNNLSTM.
      - If a video file is uploaded, compute embedding via MediaPipe + ST-GCN.
    """
    mod = request.form.get("mod")
    if mod not in ("sensor", "video", "both"):
        return jsonify({"error": "invalid_mod"}), 400

    user = request.form.get("user")
    thr_s = float(request.form.get("threshold_sensor", DEFAULT_SENSOR_THRESH))
    thr_v = float(request.form.get("threshold_video", DEFAULT_VIDEO_THRESH))
    fusion_w = float(request.form.get("fusion_weight_video", 0.6))

    sensor_step_times = request.form.get("sensor_step_times")
    video_step_times = request.form.get("video_step_times")

    test_sensor = None  # embedding array or path
    test_video = None   # embedding array or path

    # ---- Sensor file handling ----
    if "sensor_file" in request.files:
        f = request.files["sensor_file"]
        raw = f.read()
        name = (f.filename or "").lower()

        if name.endswith(".npy"):
            # already an embedding
            try:
                test_sensor = np.load(io.BytesIO(raw)).reshape(-1).astype(np.float32)
            except Exception as e:
                return jsonify({"error": "invalid_sensor_npy", "msg": str(e)}), 400
        else:
            # assume CSV -> compute embedding
            try:
                test_sensor = sensor_csv_to_embedding(raw)
            except Exception as e:
                return jsonify({"error": "sensor_processing_failed", "msg": str(e)}), 500

    # ---- Video file handling ----
    if "video_file" in request.files:
        f = request.files["video_file"]
        raw = f.read()
        name = (f.filename or "").lower()

        if name.endswith(".npy"):
            # already an embedding
            try:
                test_video = np.load(io.BytesIO(raw)).reshape(-1).astype(np.float32)
            except Exception as e:
                return jsonify({"error": "invalid_video_npy", "msg": str(e)}), 400
        else:
            # assume real video -> compute embedding
            try:
                test_video = video_file_to_embedding(raw)
            except Exception as e:
                return jsonify({"error": "video_processing_failed", "msg": str(e)}), 500

    try:
        res = auth_compare(
            mod=mod,
            user=user,
            test_sensor=test_sensor,
            test_video=test_video,
            thr_sensor=thr_s,
            thr_video=thr_v,
            fusion_weight_video=fusion_w,
        )
        res["liveness"] = build_liveness(sensor_step_times, video_step_times)
        return jsonify(res)
    except Exception as e:
        return jsonify({"error": "internal_error", "msg": str(e)}), 500


@bp.route("/enroll", methods=["POST"])
@cross_origin()
def enroll():
    """
    Enrollment:
      multipart/form-data:
        user: string (required)
        sensor_file: CSV (raw sensor)  OR .npy embedding (optional)
        video_file:  MP4/AVI (raw)     OR .npy embedding (optional)
      Behavior:
        - If .csv: compute sensor embedding via CNNLSTM.
        - If .mp4/.avi: compute video embedding via MediaPipe + ST-GCN.
        - If .npy: treat as already-computed embedding.
      Saves embeddings to dataset/embeddings/*/<user>/ and updates meta JSONs.
    """
    user = request.form.get("user")
    if not user:
        return jsonify({"error": "missing_user"}), 400

    sensor_emb = None
    video_emb = None

    # ---- Sensor ----
    if "sensor_file" in request.files:
        f = request.files["sensor_file"]
        raw = f.read()
        name = (f.filename or "").lower()

        if name.endswith(".npy"):
            try:
                sensor_emb = np.load(io.BytesIO(raw)).reshape(-1).astype(np.float32)
            except Exception as e:
                return jsonify({"error": "invalid_sensor_npy", "msg": str(e)}), 400
        else:
            # assume CSV
            try:
                sensor_emb = sensor_csv_to_embedding(raw)
            except Exception as e:
                return jsonify({"error": "sensor_processing_failed", "msg": str(e)}), 500

    # ---- Video ----
    if "video_file" in request.files:
        f = request.files["video_file"]
        raw = f.read()
        name = (f.filename or "").lower()

        if name.endswith(".npy"):
            try:
                video_emb = np.load(io.BytesIO(raw)).reshape(-1).astype(np.float32)
            except Exception as e:
                return jsonify({"error": "invalid_video_npy", "msg": str(e)}), 400
        else:
            # assume real video
            try:
                video_emb = video_file_to_embedding(raw)
            except Exception as e:
                return jsonify({"error": "video_processing_failed", "msg": str(e)}), 500

    if sensor_emb is None and video_emb is None:
        return jsonify({"error": "no_files_provided"}), 400

    try:
        saved = save_enrollment_embeddings(user, sensor_emb=sensor_emb, video_emb=video_emb)
        return jsonify({"status": "enrolled", "user": user, **saved}), 200
    except Exception as e:
        return jsonify({"error": "save_failed", "msg": str(e)}), 500
