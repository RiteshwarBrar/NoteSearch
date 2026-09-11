from sentence_transformers import SentenceTransformer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SentenceTransformer("all-MiniLM-L6-v2").save(str(BASE_DIR / "HF" / "models" / "all-MiniLM-L6-v2"))