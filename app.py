import streamlit as st
import torch, numpy as np, pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from io import StringIO

# ====== Config ======
MODEL_DIR = "./fake-news-bert"
APP_TITLE = "📰 Fake News Detector (BERT)"
DEFAULT_THRESHOLD = 0.50

# ====== Helpers ======
@st.cache_resource
def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    mdl = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    mdl.eval()
    return tok, mdl

def predict_proba(texts, tokenizer, model, max_len=512, batch_size=16):
    """Return numpy array of prob(fake=1) for a list of texts."""
    probs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        enc = tokenizer(
            batch, return_tensors="pt", truncation=True, max_length=max_len, padding=True
        )
        with torch.no_grad():
            logits = model(**enc).logits
            p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            probs.append(p)
    return np.concatenate(probs, axis=0)

def decision_from_prob(p_fake, th):
    return (p_fake >= th).astype(int)  # 0=REAL, 1=FAKE

def badge(pred):
    # small HTML badges for crisp color
    if pred == 1:
        return '<span style="background:#ffe3e3;color:#b00020;padding:6px 10px;border-radius:999px;font-weight:600">FAKE ❌</span>'
    return '<span style="background:#e7f7ee;color:#006d3a;padding:6px 10px;border-radius:999px;font-weight:600">REAL ✅</span>'

def prob_bar(p):
    # simple horizontal bar
    pct = int(round(p * 100))
    fg = "#b00020" if p >= 0.5 else "#006d3a"
    bg = "#f0f2f6"
    return f"""
    <div style="width:100%;background:{bg};border-radius:10px;overflow:hidden;height:16px;">
        <div style="width:{pct}%;height:100%;background:{fg};opacity:0.18"></div>
    </div>
    <div style="font-size:12px;margin-top:4px;color:#444">Fake probability: <b>{pct}%</b></div>
    """

# ====== UI ======
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")
st.title(APP_TITLE)

with st.sidebar:
    st.subheader("⚙️ Settings")
    tokenizer, model = load_model()

    th = st.slider("Decision threshold (FAKE ≥ threshold)", 0.0, 1.0, DEFAULT_THRESHOLD, 0.01)
    st.caption("Lower the threshold to make the model more sensitive to FAKE.")

    st.markdown("---")
    st.subheader("ℹ️ Model info")
    try:
        id2label = model.config.id2label
        st.write("Labels:", id2label)
    except Exception:
        st.write("Labels:", {0: "REAL", 1: "FAKE"})
    st.write("Device:", "CUDA" if torch.cuda.is_available() else "CPU")
    st.caption("Tip: GPU gives faster inference, but CPU is fine for small batches.")

# Tabs for Single vs Batch
tab_single, tab_batch = st.tabs(["🔍 Single Check", "📦 Batch (CSV)"])

# ============== SINGLE ==============
with tab_single:
    st.subheader("Analyze a single headline/article")
    colL, colR = st.columns([2, 1])

    with colL:
        text = st.text_area("Paste text here:", height=160, placeholder="e.g. Government will ban all smartphones from next week...")
        c1, c2, c3, c4 = st.columns(4)
        if c1.button("Sample: Real"):
            text = "WHO announces new vaccine has successfully reduced spread of influenza in 2025 field trials."
            st.session_state["text_area"] = text
        if c2.button("Sample: Fake"):
            text = "Scientists say Earth will explode in 7 days as cosmic rays hit from unknown dimension."
            st.session_state["text_area"] = text
        if c3.button("Sample: Real 2"):
            text = "Economy grows 3.4% in Q3 due to increase in manufacturing exports and domestic spending."
            st.session_state["text_area"] = text
        if c4.button("Sample: Fake 2"):
            text = "Drinking only air and sunlight can cure cancer completely within 30 days."

    with colR:
        st.write(" ")
        if st.button("🚀 Predict"):
            if not text or not text.strip():
                st.warning("Please enter some text.")
            else:
                p_fake = float(predict_proba([text], tokenizer, model)[0])
                pred = int(decision_from_prob(np.array([p_fake]), th)[0])

                st.markdown("#### Result")
                st.markdown(badge(pred), unsafe_allow_html=True)
                st.markdown(prob_bar(p_fake), unsafe_allow_html=True)

# ============== BATCH CSV ==============
with tab_batch:
    st.subheader("Upload CSV and classify in bulk")
    st.caption("Accepted format: CSV with one column containing the text (e.g., `text`).")

    file = st.file_uploader("Upload CSV", type=["csv"])
    if file is not None:
        try:
            data = pd.read_csv(file)
        except Exception:
            # fallback for non-UTF8 encodings
            file.seek(0)
            data = pd.read_csv(file, encoding_errors="ignore")

        st.write("Detected columns:", list(data.columns))
        text_col = st.selectbox("Select text column", options=list(data.columns), index=0)

        if st.button("📊 Run Batch Prediction"):
            texts = data[text_col].astype(str).fillna("").tolist()
            if len(texts) == 0:
                st.error("Selected column has no text.")
            else:
                p_fake = predict_proba(texts, tokenizer, model)
                pred = decision_from_prob(p_fake, th)

                out = data.copy()
                out["fake_prob"] = p_fake
                out["prediction"] = pred
                out["label"] = np.where(pred == 1, "FAKE", "REAL")

                st.success(f"Done! Classified {len(out)} rows.")
                st.dataframe(out.head(20), use_container_width=True)

                # Download
                csv = out.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download results (CSV)",
                    data=csv,
                    file_name="fake_news_predictions.csv",
                    mime="text/csv",
                )

                # Quick summary counts
                st.markdown("#### Summary")
                counts = out["label"].value_counts().to_dict()
                real = counts.get("REAL", 0)
                fake = counts.get("FAKE", 0)
                st.write(f"REAL ✅: **{real}** &nbsp;&nbsp;&nbsp; FAKE ❌: **{fake}**")

# Footer
st.markdown("---")
st.caption("Built with 🤗 Transformers + Streamlit. Threshold controls decision boundary; adjust based on your precision/recall needs.")
