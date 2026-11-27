import re
import string
import warnings
from pathlib import Path 

import joblib
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

APP_NAME = "Emotion Analyzer"
MODEL_DIR = Path(__file__).parent

st.set_page_config(page_title=APP_NAME, page_icon="🧠", layout="centered")

# ---------- Emotion metadata ----------
EMOTION_META = {
    "joy":      {"emoji": "😄", "color": "#F5B700"},
    "love":     {"emoji": "❤️", "color": "#E63977"},
    "surprise": {"emoji": "😲", "color": "#8E6CEF"},
    "sadness":  {"emoji": "😢", "color": "#3B82F6"},
    "anger":    {"emoji": "😠", "color": "#EF4444"},
    "fear":     {"emoji": "😨", "color": "#14B8A6"},
}

EXAMPLES = {
    "Joy": "i feel so happy and grateful for everything today",
    "Anger": "i am furious that they ignored my complaint again",
    "Fear": "i feel terrified walking home alone at night",
    "Sadness": "i feel lonely and heartbroken since she left",
    "Love": "i feel so much love and tenderness for my family",
    "Surprise": "i am amazed and shocked by this unexpected news",
}

REQUIRED = ["bow_vectorizer.pkl", "lr_bow_model.pkl", "emotion_mapping.pkl", "stop_words.pkl"]


# ---------- Loading ----------
@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    vectorizer = joblib.load(MODEL_DIR / "bow_vectorizer.pkl")
    model = joblib.load(MODEL_DIR / "lr_bow_model.pkl")
    mapping = joblib.load(MODEL_DIR / "emotion_mapping.pkl")      # {'sadness': 0, ...}
    stop_words = set(joblib.load(MODEL_DIR / "stop_words.pkl"))
    id_to_emotion = {v: k for k, v in mapping.items()}
    return vectorizer, model, id_to_emotion, stop_words


def vectorizer_is_fitted(vectorizer) -> bool:
    return hasattr(vectorizer, "vocabulary_") and len(vectorizer.vocabulary_) > 0


def clean_text(text: str, stop_words: set) -> str:
    """Same steps as the training notebook, in the same order."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))   # remove punctuation
    text = "".join(ch for ch in text if not ch.isdigit())              # remove numbers
    text = re.sub(r"https?://\S+|www\.\S+", "", text)                  # remove urls
    text = "".join(ch for ch in text if ch.isascii())                  # remove emojis / non-ascii
    return " ".join(w for w in text.split() if w not in stop_words)    # remove stop words


def predict(text, vectorizer, model, id_to_emotion, stop_words):
    cleaned = clean_text(text, stop_words)
    X = vectorizer.transform([cleaned])
    probs = model.predict_proba(X)[0]
    rows = [(id_to_emotion[int(c)], float(p)) for c, p in zip(model.classes_, probs)]
    df = (
        pd.DataFrame(rows, columns=["Emotion", "Probability"])
        .sort_values("Probability", ascending=False)
        .reset_index(drop=True)
    )
    return cleaned, df


# ---------- Styling ----------
st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 820px;}
      .hero {text-align:center; padding: 1.4rem 1rem 0.6rem;}
      .hero h1 {font-size: 2.3rem; margin-bottom: .2rem;}
      .hero p {color: #6b7280; margin-top: 0;}
      .card {border-radius: 16px; padding: 1.4rem; text-align:center;
             border: 1px solid rgba(128,128,128,.25); margin: .6rem 0 1rem;}
      .card .big {font-size: 3.2rem; line-height: 1.1;}
      .card .lbl {font-size: .8rem; text-transform: uppercase; letter-spacing: .08em;
                  opacity: .7; margin-bottom: .3rem;}
      .card .val {font-size: 1.7rem; font-weight: 700;}
      .card .sub {font-size: .95rem; opacity: .75;}
    </style>
    <div class="hero">
      <h1>🧠 Emotion Analyzer</h1>
      <p>Type any sentence and discover the emotion behind it.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Load model ----------
missing = [f for f in REQUIRED if not (MODEL_DIR / f).exists()]
if missing:
    st.error(f"Missing file(s): {', '.join(missing)}")
    st.markdown(
        f"Copy them into the **same folder as `app.py`**:\n\n`{MODEL_DIR}`"
    )
    st.stop()

try:
    vectorizer, model, id_to_emotion, stop_words = load_artifacts()
except Exception as e:
    st.error(f"Could not load model files: {e}")
    st.stop()

if not vectorizer_is_fitted(vectorizer):
    st.error(
        "**`bow_vectorizer.pkl` is not fitted** (it contains no vocabulary). "
        "Re-save it after `fit_transform`, or run `train_and_save.py`."
    )
    st.stop()

# ---------- Input ----------
if "text" not in st.session_state:
    st.session_state.text = ""

st.markdown("**Try an example**")
cols = st.columns(len(EXAMPLES))
for col, (name, sample) in zip(cols, EXAMPLES.items()):
    if col.button(name, use_container_width=True):
        st.session_state.text = sample

text = st.text_area(
    "Your text",
    key="text",
    height=130,
    placeholder="e.g. i feel so happy and excited about the trip tomorrow",
)
analyze = st.button("Analyze", type="primary", use_container_width=True)

# ---------- Output ----------
if analyze:
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        cleaned, df = predict(text, vectorizer, model, id_to_emotion, stop_words)
        if not cleaned:
            st.warning("No meaningful words found after cleaning. Try a longer sentence.")
            st.stop()

        top = df.iloc[0]
        meta = EMOTION_META[top["Emotion"]]

        st.markdown(
            f"""<div class="card" style="border-color:{meta['color']}66;">
                <div class="lbl">Detected emotion</div>
                <div class="big">{meta['emoji']}</div>
                <div class="val" style="color:{meta['color']}">{top['Emotion'].title()}</div>
                <div class="sub">{top['Probability']*100:.1f}% confidence</div></div>""",
            unsafe_allow_html=True,
        )

        st.markdown("### Emotion probabilities")
        for _, r in df.iterrows():
            m = EMOTION_META[r["Emotion"]]
            pct = r["Probability"] * 100
            st.markdown(
                f"""<div style="margin-bottom:.55rem">
                  <div style="display:flex;justify-content:space-between;font-size:.92rem">
                    <span>{m['emoji']} {r['Emotion'].title()}</span><span>{pct:.1f}%</span></div>
                  <div style="background:rgba(128,128,128,.18);border-radius:8px;height:10px">
                    <div style="width:{pct:.1f}%;background:{m['color']};height:10px;border-radius:8px"></div>
                  </div></div>""",
                unsafe_allow_html=True,
            )

        with st.expander("Cleaned text used by the model"):
            st.write(cleaned)

st.markdown("---")
st.caption("Disclaimer: This tool does not give 100% accurate results. Predictions are based on a machine learning model and may sometimes be wrong.")