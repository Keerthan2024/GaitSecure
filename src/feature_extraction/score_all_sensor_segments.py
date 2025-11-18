# src/feature_extraction/score_all_sensor_segments.py
import json, numpy as np, glob, os
from pathlib import Path

EMB_DIR = Path("dataset/embeddings/sensor")
meta = json.load(open(EMB_DIR.parent / "sensor_embeddings_meta.json"))
enrolled = meta.get("gn", [])
if not enrolled:
    print("No enrolled sensor embeddings for gn.")
    raise SystemExit(1)

# load enrollment arrays
E = [np.load(p).reshape(-1) for p in enrolled]

# find all test segments for gn (same folder)
test_files = sorted(glob.glob(str(EMB_DIR / "gn" / "seg_*.npy")))
print("Test files:", test_files)

def cos(a,b):
    return (a.dot(b)) / ((np.linalg.norm(a)*np.linalg.norm(b)) + 1e-8)

for tf in test_files:
    t = np.load(tf).reshape(-1)
    sims = [cos(t, e) for e in E]
    print(os.path.basename(tf), "best_sim:", max(sims), "mean_sim:", sum(sims)/len(sims))
