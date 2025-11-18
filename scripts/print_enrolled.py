# scripts/print_enrolled.py
import json
from pathlib import Path

p = Path("dataset/embeddings/sensor_embeddings_meta.json")
if not p.exists():
    print("sensor_embeddings_meta.json not found at", p.resolve())
    raise SystemExit(1)

meta = json.loads(p.read_text())
user = "gn"
files = meta.get(user, [])
print(f"Enrolled sensor files for '{user}':")
if not files:
    print("  (none)")
else:
    for f in files:
        print(" ", f)
