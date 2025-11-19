# data_prep.py — For Instagram Reach Dataset

import pandas as pd
from pathlib import Path
import re
import emoji

DATA = Path("data/instagram_reach.csv")
OUT = Path("data/prepared.csv")

def clean_caption(text):
    if isinstance(text, float):
        return ""
    text = text.lower().strip()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"[^a-z0-9 #@!?'.,]+", " ", text)
    return text

def extract_hashtags(text):
    return re.findall(r"#\w+", text.lower())

def count_emojis(text):
    return emoji.emoji_count(text)

def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA,encoding="latin1")

    # Ensure caption column exists
    rename_map = {
        "Caption": "caption",
        "caption": "caption",
        "Caption ": "caption"
    }
    df.rename(columns=rename_map, inplace=True)

    # Clean caption text
    df["caption_clean"] = df["caption"].astype(str).apply(clean_caption)

    # Feature: hashtag count
    df["num_hashtags"] = df["caption_clean"].apply(lambda x: len(extract_hashtags(x)))

    # Feature: emoji count
    df["num_emojis"] = df["caption"].astype(str).apply(count_emojis)

    # Feature: caption length
    df["caption_len"] = df["caption_clean"].str.len()

    # Compute engagement rate / viral score
    # Each row should have Impressions, Likes, Saves, Shares, Profile visits

    # Rename columns for consistency
    df.columns = [c.lower().strip() for c in df.columns]

    # viral score = normalized reach (0–100)
    max_reach = df["impressions"].max()
    df["viral_score"] = (df["impressions"] / max_reach) * 100

    print("Saving...")
    df.to_csv(OUT, index=False)
    print("Saved processed file →", OUT)
    print("Rows:", len(df))

if __name__ == "__main__":
    main()
