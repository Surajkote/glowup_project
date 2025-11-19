import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import joblib

# Load dataset (use prepared_expanded.csv)
df = pd.read_csv("data/prepared_expanded.csv")

# Load encoder
adapt = joblib.load("models/finetuned_encoder_light.pkl")
mu = adapt["mu"]
W = adapt["W"]
encoder = SentenceTransformer(adapt["encoder_name"])

def embed(texts):
    emb = encoder.encode(texts).astype(np.float64)
    emb = emb - mu.astype(np.float64)
    emb = emb @ W.astype(np.float64)
    return emb

print("Embedding dataset captions...")
embs = embed(df["caption_clean"].astype(str).tolist())

# Extract hashtags from text
import re
df["hashtags"] = df["caption_clean"].apply(lambda x: re.findall(r"#\w+", x.lower()))

# Save
joblib.dump(
    {"embeddings": embs, "captions": df["caption_clean"].tolist(), "hashtags": df["hashtags"].tolist()},
    "models/hashtag_index.pkl"
)

print("Saved → models/hashtag_index.pkl")
print("Shape:", embs.shape)
