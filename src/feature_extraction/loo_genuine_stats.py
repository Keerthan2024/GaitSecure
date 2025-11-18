# src/feature_extraction/loo_genuine_stats.py
import glob, numpy as np, json, os
from pathlib import Path

EMB_DIR = Path("dataset/embeddings/sensor")
meta = json.load(open(EMB_DIR.parent / "sensor_embeddings_meta.json"))
user = "gn"
paths = meta.get(user, [])
if not paths:
    print("No paths for user", user); raise SystemExit(1)

# load all
embs = [np.load(p).reshape(-1) for p in paths]

def cos(a,b):
    return (a.dot(b)) / ((np.linalg.norm(a)*np.linalg.norm(b)) + 1e-8)

genuine = []
for i,a in enumerate(embs):
    for j,b in enumerate(embs):
        if i==j: continue
        genuine.append(cos(a,b))
genuine = np.array(genuine)
print("num genuine pairs (loo):", len(genuine))
print("mean:", float(genuine.mean()), "std:", float(genuine.std()), "min:", float(genuine.min()), "max:", float(genuine.max()))
print("suggested thresholds (mean-1.5std, mean-2std):", float(genuine.mean()-1.5*genuine.std()), float(genuine.mean()-2.0*genuine.std()))
