import streamlit as st
import joblib
import numpy as np
import emoji
import re
from sentence_transformers import SentenceTransformer
import plotly.graph_objects as go

# ==========================================================
# PAGE CONFIG
# ==========================================================
st.set_page_config(
    page_title="Glow-Up Predictor",
    page_icon="🔥",
    layout="centered"
)

# Force scroll to top on load
st.markdown("""
<script>
window.scrollTo(0, 0);
</script>
""", unsafe_allow_html=True)

# ==========================================================
# CUSTOM CSS (Dark Theme + Glow + Styling)
# ==========================================================
st.markdown("""
<style>

html, body, [data-testid="stAppViewContainer"] {
    background: linear-gradient(180deg, #000000, #1a1a1a, #2e2e2e) !important;
    color: white !important;
    text-align: center !important;
    font-family: 'Poppins', sans-serif;
    overflow-x: hidden !important;
}

/* Prevent initial scroll */
[data-testid="stAppViewContainer"] {
    overflow-y: hidden !important;
    display: flex;
    justify-content: center;
    align-items: center;
    flex-direction: column;
}

/* Title glow */
h1 {
    font-weight: 700 !important;
    text-shadow: 0 0 15px #a855f7, 0 0 25px #9333ea, 0 0 45px #6d28d9 !important;
}

/* Glassy input */
textarea {
    background: rgba(255,255,255,0.05) !important;
    border: 2px solid rgba(255,255,255,0.15) !important;
    border-radius: 12px !important;
    padding: 12px !important;
    color: white !important;
    backdrop-filter: blur(10px);
}
textarea:focus {
    border-color: #a855f7 !important;
    box-shadow: 0 0 20px #b47aff !important;
}

/* Glow Buttons */
button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    background-color: #3b0764 !important;
    color: white !important;
    transition: 0.3s;
}
button:hover {
    box-shadow: 0 0 15px #c084fc !important;
    background-color: #a855f7 !important;
}

/* Section Cards */
.section {
    background: rgba(255,255,255,0.06);
    padding: 20px;
    border-radius: 14px;
    margin-top: 25px;
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.12);
}

/* Meteor Animation */
.meteor {
  position: fixed;
  width: 3px;
  height: 60px;
  background: linear-gradient(white, rgba(255,255,255,0));
  top: -100px;
  animation: fall linear infinite;
  opacity: 0.5;
  z-index: -1;
}

@keyframes fall {
  0% { transform: translateY(-100px) translateX(0); opacity: 1; }
  100% { transform: translateY(100vh) translateX(200px); opacity: 0; }
}

/* Floating Particle Animation */
.particle {
  position: fixed;
  background: radial-gradient(circle, rgba(255,255,255,0.8), transparent);
  width: 5px;
  height: 5px;
  border-radius: 50%;
  animation: floatParticles linear infinite;
  opacity: 0.4;
  filter: blur(1px);
  z-index: -1;
}

@keyframes floatParticles {
  0% { transform: translateY(100vh) translateX(0px); opacity: 0.2; }
  100% { transform: translateY(-10vh) translateX(60px); opacity: 0.9; }
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# LOAD MODELS
# ==========================================================
reg = joblib.load("models/viral_regressor.pkl")["model"]

adapt = joblib.load("models/finetuned_encoder_light.pkl")
mu = adapt["mu"]
W = adapt["W"]
encoder = SentenceTransformer(adapt["encoder_name"])

cluster_data = joblib.load("models/mood_clusters.pkl")
kmeans = cluster_data["kmeans"]

# Load hashtag index
hashtag_data = joblib.load("models/hashtag_index.pkl")
index_embs = hashtag_data["embeddings"]
index_tags = hashtag_data["hashtags"]

MOOD_LABELS = [
    "✨ Aesthetic / Soft Girl",
    "💪 Hustle / Gym",
    "💭 Emotional / Deep",
    "🔥 Bold / Confident",
    "😂 Meme / Funny",
    "📸 Selfie / Personal",
    "🌍 Travel / Adventure",
    "📚 Study / Productivity"
]

# ==========================================================
# FUNCTIONS
# ==========================================================
def embed(text):
    emb = encoder.encode([text]).astype(np.float64)
    emb = emb - mu.astype(np.float64)
    emb = emb @ W.astype(np.float64)
    return emb

def predict_viral(text):
    emb = embed(text)
    numeric = np.array([[len(re.findall(r"#\w+", text)), emoji.emoji_count(text), len(text)]])
    final = np.hstack([emb, numeric])
    return reg.predict(final)[0]

def classify_mood(text):
    return MOOD_LABELS[kmeans.predict(embed(text))[0]]

def trend_score(text):
    emb = embed(text)
    center = kmeans.cluster_centers_[kmeans.predict(emb)[0]]
    sim = float(np.dot(emb, center) / (np.linalg.norm(emb) * np.linalg.norm(center)))
    return sim * 100

def rewrite_caption(text):
    hooks = [
        "no one is talking about this 👇",
        "read this twice 🫶",
        "ngl this might be my fav pic 💅",
        "this needed to be said.",
        "idk who needs to hear this but"
    ]
    return f"{np.random.choice(hooks)} {text} ✨"

def smart_tips(text):
    tips = []
    if len(text) > 150:
        tips.append("Shorter captions (<120 chars) perform better.")
    if emoji.emoji_count(text) == 0:
        tips.append("Add 1–2 emojis for engagement.")
    if "#" not in text:
        tips.append("Use 3–5 niche hashtags instead of generic ones.")
    return tips or ["Caption already looks strong—focus on timing + consistency."]


# ==========================================================
# NEW: HASHTAG GENERATOR
# ==========================================================
def generate_hashtags(text, top_k=5):
    emb = embed(text)
    sims = np.dot(index_embs, emb.T).flatten()
    top = sims.argsort()[-top_k:]

    collected = []
    for idx in top:
        collected.extend(index_tags[idx])

    collected = list(set(collected))
    blacklist = {"#love", "#insta", "#viral", "#follow"}
    collected = [h for h in collected if h not in blacklist]

    return collected[:10]


# ==========================================================
# UI CONTENT
# ==========================================================
st.markdown("<h1>🔥 Social Media Glow-Up Predictor</h1>", unsafe_allow_html=True)
st.write("Enter a caption to see how viral it might go ✨")

caption = st.text_area("Enter caption", height=150, key="caption_input")


# ==========================================================
# PREDICTION OUTPUT
# ==========================================================
if st.button("Predict 🔮"):
    if caption.strip() == "":
        st.error("Please enter a caption.")
    else:
        score = predict_viral(caption)
        mood = classify_mood(caption)
        trend = trend_score(caption)
        rewrite = rewrite_caption(caption)
        tips = smart_tips(caption)
        hashtags = generate_hashtags(caption)

        # ------------------ SCORE ARC ------------------
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score,
            number={'suffix': " / 100", 'font': {'color': 'white', 'size': 36}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': "white"},
                'bar': {'color': "#a855f7"},
                'bordercolor': "#9333ea",
                'bgcolor': "rgba(0,0,0,0)",
                'steps': [
                    {'range': [0, 40], 'color': "rgba(255,0,0,0.25)"},
                    {'range': [40, 70], 'color': "rgba(255,165,0,0.25)"},
                    {'range': [70, 100], 'color': "rgba(0,255,0,0.25)"}
                ]
            }
        ))
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            font={'color': 'white'},
            margin=dict(l=20, r=20, t=30, b=30)
        )

        st.markdown("<div class='section'>", unsafe_allow_html=True)
        st.subheader("📊 Viral Score")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # ------------------ MOOD ------------------
        st.markdown("<div class='section'>", unsafe_allow_html=True)
        st.subheader("🎭 Mood")
        st.write(mood)
        st.markdown("</div>", unsafe_allow_html=True)

        # ------------------ TREND ------------------
        st.markdown("<div class='section'>", unsafe_allow_html=True)
        st.subheader("📈 Trend Score")
        st.write(f"{trend:.2f} / 100")
        st.markdown("</div>", unsafe_allow_html=True)

        # ------------------ REWRITE ------------------
        st.markdown("<div class='section'>", unsafe_allow_html=True)
        st.subheader("✨ Suggested Rewrite")
        st.write(rewrite)
        st.markdown("</div>", unsafe_allow_html=True)

        # ------------------ TIPS ------------------
        st.markdown("<div class='section'>", unsafe_allow_html=True)
        st.subheader("📌 Smart Tips")
        for t in tips:
            st.write("- " + t)
        st.markdown("</div>", unsafe_allow_html=True)

        # ------------------ HASHTAGS ------------------
        st.markdown("<div class='section'>", unsafe_allow_html=True)
        st.subheader("🏷 Recommended Hashtags")

        if len(hashtags) == 0:
            st.write("No hashtags found — try adding more context.")
        else:
            st.write(" ".join(hashtags))

        st.markdown("</div>", unsafe_allow_html=True)


# ==========================================================
# MOVE BACKGROUND HERE (BOTTOM)
# ==========================================================
for i in range(25):
    st.markdown(
        f"<div class='meteor' style='left:{np.random.randint(0,100)}vw; animation-duration:{np.random.uniform(2,6)}s; animation-delay:{np.random.uniform(0,5)}s;'></div>",
        unsafe_allow_html=True
    )

for i in range(40):
    st.markdown(
        f"<div class='particle' style='left:{np.random.randint(0,100)}vw; animation-duration:{np.random.uniform(5,12)}s; animation-delay:{np.random.uniform(0,4)}s;'></div>",
        unsafe_allow_html=True
    )
