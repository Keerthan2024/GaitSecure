# src/feature_extraction/tune_thresholds.py
"""
Compute similarity distributions (genuine vs impostor) and suggest thresholds.

Usage:
  python -m src.feature_extraction.tune_thresholds --mod video
  python -m src.feature_extraction.tune_thresholds --mod sensor
Outputs:
  prints mean/std and suggests a threshold (mean genuine - 2*std_genuine) and ROC AUC if possible.
"""

import os, json, numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
from scipy.spatial.distance import cdist

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
EMB_DIR = PROJECT_ROOT / "dataset" / "embeddings"

def load_meta(mod):
    p = EMB_DIR / f"{mod}_embeddings_meta.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text())

def load_emb(path):
    return np.load(path).reshape(-1)

def gather_pairs(mod):
    meta = load_meta(mod)
    users = list(meta.keys())
    genuine = []
    impostor = []
    # for efficient compute, stack embeddings per user
    user_embs = {}
    for u in users:
        paths = meta[u]
        user_embs[u] = [load_emb(p) for p in paths]

    # genuine: for each user's pairs (i,j) compute cosine similarity
    for u, embs in user_embs.items():
        if len(embs) < 2:
            continue
        arr = np.stack(embs, axis=0)
        # compute pairwise cosine similarities
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        simmat = (arr @ arr.T) / (norms @ norms.T + 1e-8)
        # take upper triangle (i<j)
        idxs = np.triu_indices(simmat.shape[0], k=1)
        genuine.extend(simmat[idxs].tolist())

    # impostor: for user pairs, compute cross similarity (one sample per user or all)
    user_list = list(user_embs.keys())
    for i in range(len(user_list)):
        for j in range(i+1, len(user_list)):
            A = np.stack(user_embs[user_list[i]], axis=0)
            B = np.stack(user_embs[user_list[j]], axis=0)
            # compute all pairwise sims
            normsA = np.linalg.norm(A, axis=1, keepdims=True)
            normsB = np.linalg.norm(B, axis=1, keepdims=True)
            sims = (A @ B.T) / (normsA @ normsB.T + 1e-8)
            impostor.extend(sims.flatten().tolist())

    return np.array(genuine), np.array(impostor)

def suggest_thresholds(genuine, impostor):
    if len(genuine)==0:
        print("Not enough genuine pairs to estimate threshold.")
        return None
    mean_g = genuine.mean(); std_g = genuine.std()
    mean_i = impostor.mean() if len(impostor)>0 else None
    # simple rule: threshold = mean_g - 1.5*std_g (conservative)
    thr1 = mean_g - 1.5*std_g
    thr2 = mean_g - 2.0*std_g
    return {"mean_genuine": float(mean_g), "std_genuine": float(std_g), "mean_impostor": float(mean_i) if mean_i is not None else None,
            "threshold_1.5std": float(thr1), "threshold_2std": float(thr2)}

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mod", choices=["video","sensor"], required=True)
    args = parser.parse_args()
    genuine, impostor = gather_pairs(args.mod)
    print(f"genuine pairs: {len(genuine)}; impostor pairs: {len(impostor)}")
    sugg = suggest_thresholds(genuine, impostor)
    print("Suggested thresholds:", json.dumps(sugg, indent=2))
    # ROC AUC
    if len(impostor)>0 and len(genuine)>0:
        y = np.concatenate([np.ones(len(genuine)), np.zeros(len(impostor))])
        scores = np.concatenate([genuine, impostor])
        try:
            auc = roc_auc_score(y, scores)
            print("ROC AUC (genuine vs impostor):", auc)
        except Exception as e:
            print("Could not compute AUC:", e)

if __name__ == "__main__":
    main()

