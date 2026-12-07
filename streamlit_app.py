"""
Crack detector - local web app
Run:   streamlit run streamlit_app.py     ->  http://localhost:8501

Tab 1  Predict      : upload any images -> cracked / non cracked + confidence (+ CSV download)
Tab 2  Evaluate     : upload external images you already labelled (cracked and non cracked
                      separately) -> accuracy + confusion matrix on YOUR external data
"""
import io
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from PIL import Image

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "mobilenetv2_crack_detector.keras")
IMG_SIZE = (224, 224)

st.set_page_config(page_title="Crack Detector", page_icon="🧱", layout="wide")


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


def to_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB").resize(IMG_SIZE), dtype="float32")


def predict_whole(model, imgs):
    """One probability per image (image resized to 224x224)."""
    batch = np.stack([to_array(im) for im in imgs])
    return model.predict(batch, verbose=0).ravel()


def predict_patches(model, img, n):
    """Split a large photo into n x n patches; return the grid of probabilities.
    The model was trained on 227x227 close-up patches, so this is better for big photos."""
    img = img.convert("RGB")
    w, h = img.size
    patches = [img.crop((c * w // n, r * h // n, (c + 1) * w // n, (r + 1) * h // n))
               for r in range(n) for c in range(n)]
    return predict_whole(model, patches).reshape(n, n)


def overlay(img, grid, threshold):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(img.convert("RGB"))
    w, h = img.size
    n = grid.shape[0]
    for r in range(n):
        for c in range(n):
            if grid[r, c] >= threshold:
                ax.add_patch(plt.Rectangle((c * w / n, r * h / n), w / n, h / n,
                                           color="red", alpha=0.35))
    ax.axis("off")
    return fig


# ---------------------------------------------------------------- sidebar
st.sidebar.title("⚙️ Settings")
threshold = st.sidebar.slider("Decision threshold (P(cracked) ≥ threshold → cracked)", 0.05, 0.95, 0.50, 0.05)
mode = st.sidebar.radio("Analysis mode", ["Whole image", "Split into patches (large photos)"])
n_grid = st.sidebar.slider("Patch grid (n × n)", 2, 8, 4) if mode.startswith("Split") else None
st.sidebar.caption("Model: MobileNetV2 fine-tuned on concrete crack images (224×224).")

if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()
model = load_model()


def classify(files):
    rows, imgs = [], []
    for f in files:
        img = Image.open(io.BytesIO(f.getvalue()))
        if mode == "Whole image":
            p = float(predict_whole(model, [img])[0])
            grid = None
        else:
            grid = predict_patches(model, img, n_grid)
            p = float(grid.max())          # cracked if any patch is cracked
        rows.append({"image": f.name, "prob_cracked": round(p, 4),
                     "prediction": "cracked" if p >= threshold else "non_cracked"})
        imgs.append((img, grid))
    return pd.DataFrame(rows), imgs


st.title("🧱 Concrete Crack Detection")
tab1, tab2 = st.tabs(["🔍 Predict", "📊 Evaluate on labelled external data"])

# ---------------------------------------------------------------- tab 1
with tab1:
    files = st.file_uploader("Upload one or more images", type=["jpg", "jpeg", "png", "bmp"],
                             accept_multiple_files=True, key="pred")
    if files:
        df, imgs = classify(files)
        c1, c2, c3 = st.columns(3)
        c1.metric("Images", len(df))
        c2.metric("Cracked", int((df.prediction == "cracked").sum()))
        c3.metric("Non cracked", int((df.prediction == "non_cracked").sum()))
        st.dataframe(df, use_container_width=True)
        st.download_button("⬇️ Download predictions (CSV)", df.to_csv(index=False), "predictions.csv", "text/csv")

        cols = st.columns(4)
        for i, ((img, grid), (_, r)) in enumerate(zip(imgs, df.iterrows())):
            with cols[i % 4]:
                color = "red" if r.prediction == "cracked" else "green"
                if grid is not None:
                    st.pyplot(overlay(img, grid, threshold))
                else:
                    st.image(img, use_container_width=True)
                st.markdown(f"**{r.image}**  \n:{color}[**{r.prediction.replace('_', ' ')}**] "
                            f"— P(cracked) = {r.prob_cracked:.2%}")

# ---------------------------------------------------------------- tab 2
with tab2:
    st.write("Upload external images whose true class you know. The app reports accuracy and a confusion matrix.")
    a, b = st.columns(2)
    cracked = a.file_uploader("Images that ARE cracked", type=["jpg", "jpeg", "png", "bmp"],
                              accept_multiple_files=True, key="ev_c")
    noncracked = b.file_uploader("Images that are NOT cracked", type=["jpg", "jpeg", "png", "bmp"],
                                 accept_multiple_files=True, key="ev_n")
    if (cracked or noncracked) and st.button("Run evaluation", type="primary"):
        frames = []
        for fl, label in [(cracked or [], "cracked"), (noncracked or [], "non_cracked")]:
            if fl:
                d, _ = classify(fl)
                d.insert(1, "true_label", label)
                frames.append(d)
        df = pd.concat(frames, ignore_index=True)
        df["correct"] = df.true_label == df.prediction
        acc = df.correct.mean()

        labels = ["non_cracked", "cracked"]
        cm = pd.crosstab(df.true_label, df.prediction).reindex(index=labels, columns=labels, fill_value=0)
        tp, fn = cm.loc["cracked", "cracked"], cm.loc["cracked", "non_cracked"]
        fp = cm.loc["non_cracked", "cracked"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Accuracy", f"{acc:.2%}")
        c2.metric("Precision (cracked)", f"{tp / (tp + fp):.2%}" if tp + fp else "–")
        c3.metric("Recall (cracked)", f"{tp / (tp + fn):.2%}" if tp + fn else "–")

        fig, ax = plt.subplots(figsize=(4.5, 3.8))
        sns.heatmap(cm.values, annot=True, fmt="d", cmap="Blues", ax=ax, annot_kws={"size": 14},
                    xticklabels=["Non cracked", "Cracked"], yticklabels=["Non cracked", "Cracked"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix (external data)")
        st.pyplot(fig, use_container_width=False)

        st.dataframe(df, use_container_width=True)
        st.download_button("⬇️ Download results (CSV)", df.to_csv(index=False), "external_evaluation.csv", "text/csv")
