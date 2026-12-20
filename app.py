"""Shopper Spectrum - Streamlit app.

Module 1: Product recommendation (item-based collaborative filtering, cosine similarity)
Module 2: Customer segmentation (RFM -> K-Means cluster -> segment label)

Run with:  streamlit run app.py
"""
from pathlib import Path

import joblib
import numpy as np
import streamlit as st

MODEL_DIR = Path(__file__).parent / "models"

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="wide")

SEGMENT_INFO = {
    "High-Value": ("🏆", "#2ca02c", "Recent, frequent, big spenders. Reward and retain them with loyalty perks and early access."),
    "Regular": ("🙂", "#1f77b4", "Steady purchasers, not premium yet. Upsell and cross-sell to grow their basket."),
    "Occasional": ("🛍️", "#ff7f0e", "Rare, low-value purchases. Nudge them with seasonal offers and bundles."),
    "At-Risk": ("⚠️", "#d62728", "Haven't purchased in a long time. Run a win-back campaign before they churn."),
}


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    return {
        "kmeans": joblib.load(MODEL_DIR / "kmeans_model.pkl"),
        "scaler": joblib.load(MODEL_DIR / "rfm_scaler.pkl"),
        "labels": joblib.load(MODEL_DIR / "cluster_labels.pkl"),
        "sim": joblib.load(MODEL_DIR / "item_similarity.pkl"),
        "popularity": joblib.load(MODEL_DIR / "product_popularity.pkl"),
    }


def recommend(sim, popularity, product_name, n=5):
    """Return (matched_product, [(product, similarity), ...]) or (None, [])."""
    q = product_name.strip().upper()
    if not q:
        return None, []
    if q in sim.index:
        match = q
    else:
        candidates = [p for p in sim.index if q in p]
        if not candidates:
            return None, []
        match = max(candidates, key=lambda p: popularity.get(p, 0))
    # similarity matrix is stored as float16 to keep the file small; pandas needs float32+ for nlargest
    top = sim[match].astype("float32").drop(match).nlargest(n)
    return match, list(top.items())


def predict_segment(models, recency, frequency, monetary):
    # Same pipeline as the notebook: log1p -> StandardScaler -> KMeans -> label
    x = models["scaler"].transform(np.log1p([[recency, frequency, monetary]]))
    cluster = int(models["kmeans"].predict(x)[0])
    return models["labels"][cluster]


def main():
    try:
        models = load_models()
    except FileNotFoundError:
        st.error("Model files not found in `models/`. Run `notebooks/shopper_spectrum.ipynb` first to generate them.")
        st.stop()

    st.title("🛒 Shopper Spectrum")
    st.caption("Customer segmentation and product recommendations for e-commerce")

    tab_rec, tab_seg = st.tabs(["🎯 Product Recommendation", "👥 Customer Segmentation"])

    # ---------------- Module 1: recommendations ----------------
    with tab_rec:
        st.subheader("Find similar products")
        st.write("Enter a product name and get 5 similar products based on what other customers bought together.")
        product = st.text_input("Product name", placeholder="e.g. WHITE HANGING HEART T-LIGHT HOLDER", key="product")

        with st.expander("Not sure what to type? Try a popular product"):
            examples = sorted(models["popularity"], key=models["popularity"].get, reverse=True)[:8]
            for e in examples:
                st.code(e, language=None)

        if st.button("Get Recommendations", type="primary"):
            if not product.strip():
                st.warning("Please enter a product name.")
            else:
                match, recs = recommend(models["sim"], models["popularity"], product)
                if match is None:
                    st.error(f"No product found matching '{product}'. Try a shorter keyword like 'lunch bag' or 'heart'.")
                else:
                    st.success(f"Showing products similar to **{match}**")
                    cols = st.columns(len(recs))
                    for i, (col, (name, score)) in enumerate(zip(cols, recs), start=1):
                        with col:
                            st.markdown(
                                f"""<div style="border:1px solid #ddd;border-radius:12px;padding:14px;height:150px;">
                                <div style="font-size:12px;color:#888;">#{i}</div>
                                <div style="font-weight:600;margin:6px 0;">{name.title()}</div>
                                <div style="font-size:13px;color:#555;">Similarity: {score:.2f}</div></div>""",
                                unsafe_allow_html=True,
                            )

    # ---------------- Module 2: segmentation ----------------
    with tab_seg:
        st.subheader("Predict a customer's segment")
        st.write("Enter a customer's RFM values to see which segment they belong to.")
        c1, c2, c3 = st.columns(3)
        recency = c1.number_input("Recency (days since last purchase)", min_value=0, value=30, step=1)
        frequency = c2.number_input("Frequency (number of purchases)", min_value=1, value=5, step=1)
        monetary = c3.number_input("Monetary (total spend)", min_value=0.0, value=1500.0, step=50.0)

        if st.button("Predict Cluster", type="primary"):
            segment = predict_segment(models, recency, frequency, monetary)
            icon, color, advice = SEGMENT_INFO[segment]
            st.markdown(
                f"""<div style="border-left:6px solid {color};background:{color}15;padding:16px 20px;border-radius:8px;">
                <div style="font-size:14px;color:#666;">Predicted segment</div>
                <div style="font-size:30px;font-weight:700;color:{color};">{icon} {segment}</div>
                <div style="margin-top:6px;">{advice}</div></div>""",
                unsafe_allow_html=True,
            )


main()
