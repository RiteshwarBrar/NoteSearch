from sentence_transformers import SentenceTransformer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
TARGET_DIR = BASE_DIR / "HF" / "models" / "all-MiniLM-L6-v2"

if TARGET_DIR.exists() and any(TARGET_DIR.iterdir()):
    print(f"Already present at {TARGET_DIR} — nothing to do.")
else:
    print("Downloading all-MiniLM-L6-v2 (one-time, needs internet)...")
    TARGET_DIR.parent.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer("all-MiniLM-L6-v2")
    model.save(str(TARGET_DIR))
    print(f"Saved to {TARGET_DIR}")
