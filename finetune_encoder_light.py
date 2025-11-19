# finetune_encoder_light.py
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import joblib
from pathlib import Path

DATA = Path("data/social_caption_dataset.csv")
OUT = Path("models/finetuned_encoder_light.pkl")

print("Loading captions...")
df = pd.read_csv(DATA)
sentences = df["caption"].fillna("").astype(str).tolist()

print(f"Total captions: {len(sentences)}")

# Load base MiniLM encoder
encoder = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding captions... (this may take 1–3 minutes)")
emb = encoder.encode(sentences, show_progress_bar=True)

# Compute whitening transform
print("Computing whitening projection...")
mu = emb.mean(axis=0, keepdims=True)
cov = np.cov(emb - mu, rowvar=False)
U, S, _ = np.linalg.svd(cov)

# Whitening matrix
W = U @ np.diag(1.0 / np.sqrt(S)) @ U.T

# Save components
joblib.dump({
    "mu": mu,
    "W": W,
    "encoder_name": "all-MiniLM-L6-v2"
}, OUT)

print("Saved lightweight finetuned encoder →", OUT)
