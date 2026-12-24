
import streamlit as st
import joblib
import os
import pandas as pd
# Page configuration
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="wide"
)
# Prediction history
if "history" not in st.session_state:
    st.session_state.history = []
# Load trained model
if os.path.exists("fake_news_model.pkl"):
    model = joblib.load("fake_news_model.pkl")
else:
    st.error("Model not found! Please run train_model.py first.")
    st.stop()

# Custom CSS
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}

.title {
    text-align: center;
    color: #1e3a5f;
    font-size: 38px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 17px;
}

.stButton>button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    height: 45px;
    width: 100%;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
    '<div class="title">📰 Fake News Detection System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-powered News Text Classification</div>',
    unsafe_allow_html=True
)

st.write("")
st.divider()

# Introduction
st.subheader("🔍 Analyse News")

st.write(
    "Enter a news headline or article below to classify "
    "the text using our machine learning model."
)

# News input
news_text = st.text_area(
    "Enter News Content",
    placeholder="Paste your news headline or article here...",
    height=180
)

# Prediction button
if st.button("🔎 Detect News"):

    if news_text.strip() == "":
        st.warning("Please enter some news text first.")

    else:
        prediction = model.predict([news_text])[0]

        probability = model.predict_proba([news_text])[0]
        confidence = max(probability) * 100

        st.divider()
        st.subheader("📊 Analysis Result")

        if prediction == 1:
            st.success("Prediction: REAL NEWS")
        else:
            st.error("Prediction: FAKE NEWS")
                    # Save prediction in history
        result = "REAL NEWS" if prediction == 1 else "FAKE NEWS"

        st.session_state.history.append({
            "News": news_text[:100],
            "Prediction": result,
            "Confidence": f"{confidence:.2f}%"
        })

        st.metric(
            label="Model Confidence",
            value=f"{confidence:.2f}%"
        )

        st.progress(float(confidence / 100))

        st.info(
            "Note: This is an educational machine-learning "
            "demonstration. The prediction is not proof that "
            "a news story is true or false."
        )

# Footer
st.divider()
st.markdown(
    "<center>Developed using Python, Streamlit and Machine Learning</center>",
    unsafe_allow_html=True
) 
# Prediction History
st.divider()
st.subheader("📜 Prediction History")

if st.session_state.history:
    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(history_df, use_container_width=True)

    if st.button("Clear History"):
        st.session_state.history = []
        st.rerun()
else:
    st.info("No prediction history available yet.")


