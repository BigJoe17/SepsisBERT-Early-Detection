# app.py
import streamlit as st
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from model import TemporalCausalTransformer
from utils import preprocess_window

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(page_title="TCAT Sepsis Risk Demo", layout="centered")

st.title("🩺 Early Sepsis Risk Prediction")
st.caption("Temporal Causal Attention Transformer (TCAT)")

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------
@st.cache_resource
def load_model():
    model = TemporalCausalTransformer(input_dim=28)
    state = torch.load("tcat_demo_weights.pt", map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model

model = load_model()

# -------------------------------------------------
# USER INPUT
# -------------------------------------------------
st.subheader("Upload ICU Time-Series (8 hours × 14 features)")

uploaded_file = st.file_uploader(
    "Upload CSV file",
    type=["csv"]
)

X_example = None

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)

        if df.shape != (8, 14):
            st.error(
                f"Invalid shape {df.shape}. CSV must be exactly 8 rows × 14 columns."
            )
            st.stop()

        X_example = df.values.astype("float32")
        st.success("CSV loaded successfully.")

    except Exception as e:
        st.error("Failed to read CSV file.")
        st.code(str(e))
        st.stop()

else:
    st.info("No file uploaded. Using synthetic demo input.")
    X_example = np.zeros((8, 14), dtype=np.float32)

# -------------------------------------------------
# MODEL INFERENCE
# -------------------------------------------------
X_input = preprocess_window(X_example)

with torch.no_grad():
    risk = model(X_input).item()
    attn = model.blocks[-1].attn.last_attn

st.metric("Sepsis Risk Probability", f"{risk:.2%}")

# -------------------------------------------------
# ATTENTION VISUALIZATION
# -------------------------------------------------
st.subheader("Temporal Attention")

attn_avg = attn.mean(dim=1).squeeze().cpu().numpy()

# Heatmap
fig1, ax1 = plt.subplots(figsize=(5, 4))
sns.heatmap(attn_avg, cmap="viridis", ax=ax1)
ax1.set_title("Temporal Attention Heatmap")
ax1.set_xlabel("Past Hours")
ax1.set_ylabel("Current Hour")
st.pyplot(fig1)

# Importance bar
fig2, ax2 = plt.subplots(figsize=(5, 2.5))
ax2.bar(range(8), attn_avg[-1])
ax2.set_xticks(range(8))
ax2.set_xticklabels([f"t-{i}" for i in range(7, -1, -1)])
ax2.set_ylabel("Attention Weight")
ax2.set_title("Importance of Past Hours")
st.pyplot(fig2)
