# src/feature_extraction/compare_auth.py
"""
Compare enrollment embeddings with a test embedding and decide authentication.

Supports passing test embeddings as either:
  - file path string (existing behavior): "dataset/embeddings/sensor/gn/seg_0000.npy"
  - raw list/tuple/ndarray in JSON or in-memory (new): [0.12, -0.03, ...]
"""

import os
import json
import argparse
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
EMB_DIR = PROJECT_ROOT / "dataset" / "embeddings"

# default thresholds (cosine similarity)
DEFAULT_VIDEO_THRESH = 0.75
DEFAULT_SENSOR_THRESH = 0.75


def load_meta(mod):
    meta_path = EMB_DIR / f"{mod}_embeddings_meta.json"
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text())
    except Exception:
        return {}


def load_embeddings_list(paths):
    """Load .npy files from paths (list of strings). Returns list of 1D numpy arrays."""
    embs = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        arr = np.load(str(p)).reshape(-1).astype(np.float32)
        embs.append(arr)
    return embs


def cosine_sim(a, b):
    """
    Compute cosine similarity between a (D,) and b (N,D) or (D,).
    Returns a 1D numpy array of similarities.
    """
    a = np.asarray(a).reshape(1, -1)
    b = np.asarray(b).reshape(-1, a.shape[1])
    a_norm = np.linalg.norm(a, axis=1, keepdims=True) + 1e-8
    b_norm = np.linalg.norm(b, axis=1, keepdims=True) + 1e-8
    sims = (b @ a.T).squeeze() / (b_norm.squeeze() * a_norm.squeeze())
    sims = np.clip(sims, -1.0, 1.0)
    return sims


def best_score_against_user(test_emb, user_emb_paths):
    embs = load_embeddings_list(user_emb_paths)
    if len(embs) == 0:
        return None
    arr = np.stack(embs, axis=0)
    sims = cosine_sim(test_emb, arr)
    return float(np.max(sims)), float(np.mean(sims)), float(np.std(sims))


def _ensure_embedding(x):
    """
    Accept either:
      - a filepath string -> loads np.load(path).reshape(-1).astype(np.float32)
      - a Path object -> loads np.load(path)
      - a list/tuple/numpy array -> converts to np.array(...).astype(np.float32).reshape(-1)
      - None -> returns None
    Raises FileNotFoundError for missing paths and ValueError for unsupported types.
    """
    if x is None:
        return None
    if isinstance(x, (str, Path)):
        p = Path(x)
        if not p.exists():
            raise FileNotFoundError(str(p))
        arr = np.load(str(p))
    elif isinstance(x, (list, tuple, np.ndarray)):
        arr = np.array(x)
    else:
        raise ValueError(f"Unsupported embedding input type: {type(x)}")
    return arr.reshape(-1).astype(np.float32)


def auth_compare(mod, user, test_sensor=None, test_video=None,
                 thr_sensor=DEFAULT_SENSOR_THRESH, thr_video=DEFAULT_VIDEO_THRESH,
                 fusion_weight_video=0.6):
    """
    mod: 'video', 'sensor', 'both'
    user: user_id to compare against (if None will compare across all users and pick best)
    test_sensor/test_video: either file path (string/Path) or raw array/list/ndarray
    returns dict with scores and decision
    """
    results = {"modality": mod}
    sensor_meta = load_meta("sensor")
    video_meta = load_meta("video")

    # load test embeddings robustly (accept arrays or paths)
    try:
        test_sensor_emb = _ensure_embedding(test_sensor)
        test_video_emb = _ensure_embedding(test_video)
    except FileNotFoundError:
        raise
    except Exception as e:
        raise ValueError(f"Error loading test embeddings: {e}")

    # build users_to_check list
    all_users = set()
    all_users.update(sensor_meta.keys())
    all_users.update(video_meta.keys())
    if user:
        users_to_check = [user]
    else:
        users_to_check = sorted(list(all_users))

    # if no users available, return informative result
    if not users_to_check:
        return {
            "modality": mod,
            "chosen_user": None,
            "per_user_reports": {},
            "best_user": None,
            "best_fusion_score": None,
            "decision": "REJECT",
            "reasons": ["no_enrollment"],
            "thresholds": {"sensor": thr_sensor, "video": thr_video, "fusion_weight_video": fusion_weight_video},
            "liveness": None
        }

    best_user = None
    best_fusion_score = -999.0
    per_user_reports = {}

    for u in users_to_check:
        s_score = None
        v_score = None

        if mod in ("sensor", "both") and test_sensor_emb is not None:
            user_sensor_paths = sensor_meta.get(u, [])
            s_best = best_score_against_user(test_sensor_emb, user_sensor_paths)
            s_score = s_best[0] if s_best is not None else None

        if mod in ("video", "both") and test_video_emb is not None:
            user_video_paths = video_meta.get(u, [])
            v_best = best_score_against_user(test_video_emb, user_video_paths)
            v_score = v_best[0] if v_best is not None else None

        # compute fusion score based on available modalities
        if mod == "sensor":
            fusion_score = s_score
        elif mod == "video":
            fusion_score = v_score
        elif mod == "both":
            if s_score is None and v_score is None:
                fusion_score = None
            elif s_score is None:
                fusion_score = v_score
            elif v_score is None:
                fusion_score = s_score
            else:
                fusion_score = float(fusion_weight_video * v_score + (1.0 - fusion_weight_video) * s_score)
        else:
            fusion_score = None

        per_user_reports[u] = {"sensor_score": s_score, "video_score": v_score, "fusion_score": fusion_score}

        if fusion_score is not None and fusion_score > best_fusion_score:
            best_fusion_score = fusion_score
            best_user = u

    chosen_user = user if user else best_user
    chosen = per_user_reports.get(chosen_user, {})

    # Decision logic
    decision = "REJECT"
    reasons = []
    if mod == "sensor":
        sc = chosen.get("sensor_score")
        if sc is not None and sc >= thr_sensor:
            decision = "ACCEPT"
        else:
            decision = "REJECT"
    elif mod == "video":
        vc = chosen.get("video_score")
        if vc is not None and vc >= thr_video:
            decision = "ACCEPT"
        else:
            decision = "REJECT"
    elif mod == "both":
        sc = chosen.get("sensor_score")
        vc = chosen.get("video_score")
        if sc is None and vc is None:
            decision = "REJECT"
            reasons.append("no_test_embeddings")
        else:
            fusion = chosen.get("fusion_score")
            # prefer both thresholds satisfied, otherwise fallback to fusion threshold
            if sc is not None and vc is not None:
                if sc >= thr_sensor and vc >= thr_video:
                    decision = "ACCEPT"
                elif fusion is not None and fusion >= (0.5 * (thr_sensor + thr_video)):
                    decision = "ACCEPT"
                else:
                    decision = "REJECT"
            else:
                if sc is not None and sc >= thr_sensor:
                    decision = "ACCEPT"
                elif vc is not None and vc >= thr_video:
                    decision = "ACCEPT"
                else:
                    decision = "REJECT"

    # simple placeholder liveness if both embeddings provided (can be extended)
    liveness_flag = None
    if test_sensor_emb is not None and test_video_emb is not None:
        liveness_flag = "unknown"

    results.update({
        "chosen_user": chosen_user,
        "per_user_reports": per_user_reports,
        "best_user": best_user,
        "best_fusion_score": best_fusion_score,
        "decision": decision,
        "reasons": reasons,
        "thresholds": {"sensor": thr_sensor, "video": thr_video, "fusion_weight_video": fusion_weight_video},
        "liveness": liveness_flag
    })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mod", required=True, choices=["video", "sensor", "both"])
    parser.add_argument("--user", required=False, help="user id to compare against (optional)")
    parser.add_argument("--test_video", required=False, help="path or JSON array for test video embedding")
    parser.add_argument("--test_sensor", required=False, help="path or JSON array for test sensor embedding")
    parser.add_argument("--threshold_video", type=float, default=DEFAULT_VIDEO_THRESH)
    parser.add_argument("--threshold_sensor", type=float, default=DEFAULT_SENSOR_THRESH)
    parser.add_argument("--fusion_weight_video", type=float, default=0.6)
    args = parser.parse_args()

    # CLI usage still expects paths; passing arrays via CLI is not typical.
    res = auth_compare(mod=args.mod, user=args.user, test_sensor=args.test_sensor, test_video=args.test_video,
                       thr_sensor=args.threshold_sensor, thr_video=args.threshold_video,
                       fusion_weight_video=args.fusion_weight_video)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
