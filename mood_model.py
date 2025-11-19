# mood_model.py — Build unsupervised mood clusters

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
import joblib
from pathlib import Path

DATA = Path("data/social_caption_dataset.csv")
OUT = Path("models/mood_clusters.pkl")

encoder = SentenceTransformer("all-MiniLM-L6-v2")

print("Loading captions...")
df = pd.read_csv(DATA)
sentences = df["caption"].astype(str).tolist()

print("Embedding...")
emb = encoder.encode(sentences, show_progress_bar=True).astype(np.float64)


print("Clustering...")
k = 8  # number of vibe categories
kmeans = KMeans(n_clusters=k, random_state=42).fit(emb)

joblib.dump({"kmeans": kmeans}, OUT)
print("Saved →", OUT)
