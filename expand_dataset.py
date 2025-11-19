# expand_dataset.py — Expand Instagram Reach dataset to ~8k rows
import pandas as pd
import numpy as np
from faker import Faker
import random
from pathlib import Path

DATA = Path("data/prepared.csv")
OUT = Path("data/prepared_expanded.csv")

fake = Faker()

print("Loading prepared data...")
df = pd.read_csv(DATA)

rows = []
N = 8000   # number of synthetic samples to create

def mutate_text(text):
    words = text.split()
    if len(words) < 4:
        return text
    # random duplication or removal
    if random.random() < 0.4:
        words.insert(random.randint(0, len(words)-1), random.choice(words))
    if random.random() < 0.4 and len(words) > 4:
        words.pop(random.randint(0, len(words)-1))
    return " ".join(words)

print("Generating synthetic samples...")
for _ in range(N):
    row = df.sample(1).iloc[0].copy()

    # Modify caption slightly
    row["caption_clean"] = mutate_text(row["caption_clean"])

    # Random scaling of viral score
    scale = np.random.uniform(0.75, 1.25)
    row["viral_score"] = min(100, max(0, row["viral_score"] * scale))

    # Slightly vary numeric features
    row["num_hashtags"] = max(0, int(row["num_hashtags"] * np.random.uniform(0.8, 1.2)))
    row["num_emojis"] = max(0, int(row["num_emojis"] * np.random.uniform(0.7, 1.3)))
    row["caption_len"] = len(row["caption_clean"])

    rows.append(row)

df_new = pd.DataFrame(rows)
df_final = pd.concat([df, df_new], ignore_index=True)

df_final.to_csv(OUT, index=False)

print("Expanded dataset saved →", OUT)
print("Total rows:", len(df_final))
