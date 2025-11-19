# train_reach_model.py — Train viral score regressor
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

DATA = Path("data/prepared_expanded.csv")
ENCODER = Path("models/finetuned_encoder_light.pkl")
OUT = Path("models/viral_regressor.pkl")

# Load adapted encoder
adapt = joblib.load(ENCODER)
mu = adapt["mu"]
W = adapt["W"]
base_encoder = SentenceTransformer(adapt["encoder_name"])

def embed_and_transform(texts):
    emb = base_encoder.encode(texts, show_progress_bar=True)
    emb = emb - mu
    emb = emb @ W
    return emb

def main():
    print("Loading expanded dataset...")
    df = pd.read_csv(DATA)

    print("Embedding captions...")
    text_emb = embed_and_transform(df["caption_clean"].astype(str).tolist())

    numeric = df[["num_hashtags", "num_emojis", "caption_len"]].values

    # final feature vector
    X = np.hstack([text_emb, numeric])
    y = df["viral_score"].values

    print("Splitting...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42
    )

    # Try LightGBM first
    try:
        import lightgbm as lgb
        print("Training LightGBM regressor...")
        model = lgb.LGBMRegressor(
            n_estimators=700,
            learning_rate=0.05,
            num_leaves=32
        )
    except:
        print("LightGBM not available → Using RandomForest")
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor(n_estimators=400)

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print("\n========== RESULTS ==========")
    print("MSE:", mse)
    print("R2 :", r2)
    print("=============================")

    joblib.dump({"model": model}, OUT)
    print("Saved model →", OUT)

if __name__ == "__main__":
    main()
