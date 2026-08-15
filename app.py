"""
Streamlit UI for the AI Agent for Multimodal Disaster Intelligence.

Run:
    streamlit run app.py
"""

import streamlit as st
from PIL import Image

from models.fusion_agent import DisasterIntelligenceAgent

st.set_page_config(
    page_title="Disaster Intelligence Agent",
    page_icon="🛰️",
    layout="wide",
)

# ---------------------------------------------------------------
# Cache the agent so models load only once per session
# ---------------------------------------------------------------
@st.cache_resource(show_spinner="Loading RoBERTa + ViT models...")
def load_agent():
    return DisasterIntelligenceAgent()


# ---------------------------------------------------------------
# Header
# ---------------------------------------------------------------
st.title("🛰️ AI Agent for Multimodal Disaster Intelligence")
st.markdown(
    "Combines a **RoBERTa** branch (social media text) and a **ViT** branch "
    "(satellite imagery) into one fused disaster-severity assessment."
)

with st.sidebar:
    st.header("About")
    st.markdown(
        """
        **Pipeline**
        - Text branch: fine-tuned `roberta-base` on disaster tweets
        - Image branch: fine-tuned `google/vit-base-patch16-224` on satellite
          hurricane-damage imagery
        - Fusion: weighted combination of both branches' confidence scores

        **Datasets used for fine-tuning**
        - Disaster Tweets (Kaggle: vstepanenko/disaster-tweets)
        - Satellite Images of Hurricane Damage (Kaggle: kmader/satellite-images-of-hurricane)
        """
    )
    st.divider()
    st.caption(
        "If you haven't run `train_text_model.py` / `train_image_model.py` yet, "
        "the app falls back to base pretrained checkpoints so the demo still works."
    )

agent = load_agent()

# ---------------------------------------------------------------
# Input columns
# ---------------------------------------------------------------
col_text, col_image = st.columns(2)

with col_text:
    st.subheader("📱 Social Media Input")
    tweet_text = st.text_area(
        "Enter a tweet / social media post",
        placeholder="e.g. 'Massive flooding near the coast, roads completely submerged, people stranded!'",
        height=150,
    )

with col_image:
    st.subheader("🛰️ Satellite Image Input")
    uploaded_file = st.file_uploader(
        "Upload a satellite image", type=["jpg", "jpeg", "png"]
    )
    pil_image = None
    if uploaded_file is not None:
        pil_image = Image.open(uploaded_file).convert("RGB")
        st.image(pil_image, caption="Uploaded satellite image", use_container_width=True)

st.divider()

# ---------------------------------------------------------------
# Run agent
# ---------------------------------------------------------------
run_clicked = st.button("🚀 Run Disaster Intelligence Agent", type="primary", use_container_width=True)

if run_clicked:
    if not tweet_text and pil_image is None:
        st.warning("Please enter tweet text and/or upload a satellite image.")
    else:
        with st.spinner("Analyzing..."):
            result = agent.predict(text=tweet_text or None, pil_image=pil_image)

        st.subheader("📊 Results")

        r1, r2, r3 = st.columns(3)

        with r1:
            st.markdown("**Text Branch (RoBERTa)**")
            if result["text_result"]:
                tr = result["text_result"]
                st.metric("Disaster probability", f"{tr['disaster_prob']*100:.1f}%")
                st.write(f"Label: **{tr['label']}**")
                st.progress(tr["disaster_prob"])
            else:
                st.info("No text provided")

        with r2:
            st.markdown("**Image Branch (ViT)**")
            if result["image_result"]:
                ir = result["image_result"]
                st.metric("Damage probability", f"{ir['damage_prob']*100:.1f}%")
                st.write(f"Label: **{ir['label']}**")
                st.progress(ir["damage_prob"])
            else:
                st.info("No image provided")

        with r3:
            st.markdown("**Fused Agent Output**")
            fusion = result["fusion"]
            st.metric("Combined severity score", f"{fusion['combined_score']*100:.1f}%")
            st.write(f"Assessment: **{fusion['severity']}**")
            st.progress(fusion["combined_score"])

        st.divider()

        if fusion["combined_score"] >= 0.7:
            st.error("🔴 HIGH severity — recommend immediate review by response teams.")
        elif fusion["combined_score"] >= 0.4:
            st.warning("🟠 MODERATE severity — recommend monitoring.")
        else:
            st.success("🟢 LOW severity — no strong disaster signal detected.")
