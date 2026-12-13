
import streamlit as st
import numpy as np
from keras.preprocessing import image
import pickle
import os
from PIL import Image
from google import genai
from google.genai import types

st.set_page_config(
    page_title="PneumoAI | Chest X-ray Recognition",
    page_icon="🫁",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #080d19;
    --surface: #111a2c;
    --surface-light: #172238;
    --border: rgba(255,255,255,0.09);
    --primary: #818cf8;
    --secondary: #38bdf8;
    --text: #f1f5f9;
    --muted: #94a3b8;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 15% 10%, rgba(99,102,241,0.13), transparent 35%),
        radial-gradient(ellipse at 85% 90%, rgba(56,189,248,0.08), transparent 35%),
        var(--bg);
    color: var(--text);
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 900px;
    padding-top: 2.5rem;
    padding-bottom: 2rem;
}

section[data-testid="stSidebar"] {
    background: #10182a;
    border-right: 1px solid var(--border);
}

section[data-testid="stSidebar"] * {
    color: var(--text);
}

/* HERO */

.brand-mark {
    width: 58px;
    height: 58px;
    margin: 0 auto 18px auto;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 17px;
    font-size: 27px;
    background: linear-gradient(135deg, #6366f1, #38bdf8);
    box-shadow: 0 8px 30px rgba(99,102,241,0.3);
}

.hero {
    text-align: center;
    padding: 8px 5px 22px 5px;
}

.hero-tag {
    display: inline-block;
    color: #a5b4fc;
    background: rgba(129,140,248,0.1);
    border: 1px solid rgba(129,140,248,0.2);
    padding: 7px 13px;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin-bottom: 17px;
}

.hero h1 {
    font-size: clamp(28px, 5vw, 40px);
    font-weight: 800;
    letter-spacing: -1.5px;
    margin: 0 0 12px 0;
    color: #f1f5f9;
}

.hero h1 span {
    background: linear-gradient(90deg, #818cf8, #38bdf8);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}

.hero p {
    color: var(--muted);
    font-size: 14px;
    line-height: 1.8;
    max-width: 590px;
    margin: auto;
}

.divider {
    height: 1px;
    background: var(--border);
    margin: 22px 0 26px 0;
}

/* SECTIONS */

.section-heading {
    font-size: 15px;
    font-weight: 700;
    color: #f1f5f9;
    margin: 22px 0 13px 0;
}

.section-subtitle {
    color: var(--muted);
    font-size: 12px;
    margin-top: -6px;
    margin-bottom: 15px;
}

.instructions-card {
    background: rgba(129,140,248,0.06);
    border: 1px solid rgba(129,140,248,0.15);
    padding: 20px 22px;
    border-radius: 15px;
    margin: 12px 0 25px 0;
}

.instructions-card h3 {
    font-size: 14px;
    margin: 0 0 13px 0;
    color: #c7d2fe;
}

.instructions-card p {
    color: var(--muted);
    font-size: 12px;
    line-height: 1.8;
    margin: 5px 0;
}

/* FEATURE CARDS */

.feature-card {
    background: rgba(23,34,56,0.88);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px;
    min-height: 112px;
    margin-bottom: 8px;
}

.feature-card h4 {
    font-size: 12px;
    color: #c7d2fe;
    margin: 0 0 8px 0;
}

.feature-card p {
    font-size: 11px;
    line-height: 1.6;
    color: var(--muted);
    margin: 0;
}

/* FILE UPLOADER */

[data-testid="stFileUploader"] {
    background: rgba(99,102,241,0.035);
    border: 1.5px dashed rgba(129,140,248,0.4);
    border-radius: 18px;
    padding: 22px 18px;
    transition: 0.3s ease;
}

[data-testid="stFileUploader"]:hover {
    border-color: var(--primary);
    background: rgba(99,102,241,0.09);
}

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] small {
    color: var(--muted) !important;
}

[data-testid="stFileUploader"] section {
    background: transparent;
}

/* BUTTON */

.stButton > button {
    width: 100%;
    min-height: 51px;
    border: none;
    border-radius: 12px;
    background: linear-gradient(135deg, #6366f1, #0ea5e9);
    color: white !important;
    font-family: 'Inter', sans-serif;
    font-size: 14px;
    font-weight: 700;
    box-shadow: 0 8px 25px rgba(99,102,241,0.2);
    transition: all 0.3s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 30px rgba(99,102,241,0.35);
    border: none;
}

/* RESULT CARD */

.result-popup {
    position: fixed;
    top: 4rem;
    left: 1rem;
    right: 1rem;
    max-width: 560px;
    margin: 0 auto;
    z-index: 1000000;
}

.result-card {
    padding: 26px 25px;
    text-align: center;
    border-radius: 18px;
    background: linear-gradient(145deg, #0f2f2c, #11233a);
    border: 1px solid rgba(16,185,129,0.55);
    box-shadow: 0 20px 60px rgba(0,0,0,0.6);
    animation: popIn 0.4s ease-out;
}

@keyframes popIn {
    from {
        opacity: 0;
        transform: translateY(-30px) scale(0.95);
    }
    to {
        opacity: 1;
        transform: translateY(0) scale(1);
    }
}

.result-label {
    color: #6ee7b7;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.result-value {
    font-size: clamp(22px, 4vw, 30px);
    font-weight: 800;
    margin: 12px 0;
    color: #6ee7b7;
}

.result-confidence {
    color: #cbd5e1;
    font-size: 14px;
}

.footer-custom {
    text-align: center;
    margin-top: 30px;
    padding-top: 20px;
    border-top: 1px solid var(--border);
    color: #64748b;
    font-size: 11px;
    line-height: 1.8;
}

[data-testid="stExpander"] {
    background: rgba(129,140,248,0.045);
    border: 1px solid rgba(129,140,248,0.15);
    border-radius: 13px;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

@media(max-width: 600px) {
    .block-container {
        padding: 1rem 0.7rem 2rem 0.7rem;
    }

    .hero h1 {
        font-size: 29px;
    }

    .result-card {
        padding: 22px 15px;
    }
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# API KEY HANDLING
# ---------------------------------------------------------

def get_default_api_key():
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass

    return os.getenv("GEMINI_API_KEY", "")


# ---------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------

@st.cache_resource
def load_model():
    model_path = "pneumonia.pkl"

    try:
        with open(model_path, "rb") as file:
            classifier = pickle.load(file)

        return classifier

    except FileNotFoundError:
        st.error(f"❌ Model file '{model_path}' not found.")
        return None

    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        return None


ResultMap = {
    0: "Patient is Normal",
    1: "Patient has Pneumonia"
}


# ---------------------------------------------------------
# GEMINI VERIFICATION
# ---------------------------------------------------------

def is_chest_xray(uploaded_file, api_key):
    try:
        client = genai.Client(api_key=api_key)

        image_bytes = uploaded_file.getvalue()

        mime_type = (
            uploaded_file.type
            if uploaded_file.type
            else "image/jpeg"
        )

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type=mime_type
                ),
                (
                    "Is this image a medical chest X-ray radiograph showing "
                    "human lungs/ribcage? Reply with ONLY 'YES' or 'NO'. "
                    "If it is a normal photo, screenshot, document, or an "
                    "X-ray of another body part (like a hand or teeth), "
                    "reply 'NO'."
                )
            ]
        )

        answer = response.text.strip().upper()

        return answer.startswith("YES"), None

    except Exception as e:
        return False, str(e)


# ---------------------------------------------------------
# IMAGE PREPROCESSING
# ---------------------------------------------------------

def preprocess_image(uploaded_file):
    try:
        uploaded_file.seek(0)

        pil_image = Image.open(uploaded_file)

        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")

        temp_path = "temp_image.png"

        pil_image.save(temp_path)

        test_image = image.load_img(
            temp_path,
            target_size=(64, 64)
        )

        test_image_array = image.img_to_array(test_image)

        test_image_array_exp_dim = np.expand_dims(
            test_image_array,
            axis=0
        )

        if os.path.exists(temp_path):
            os.remove(temp_path)

        return test_image_array_exp_dim, pil_image

    except Exception as e:
        st.error(f"❌ Error preprocessing image: {str(e)}")
        return None, None


# ---------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------

def predict_pneumonia(processed_image, classifier):

    if classifier is None:
        return "Model not loaded", 0.0

    try:
        result = classifier.predict(processed_image)

        predicted_class = np.argmax(result)

        predicted_label = ResultMap[predicted_class]

        confidence = float(np.max(result) * 100)

        return predicted_label, confidence

    except Exception as e:
        st.error(f"❌ Error making prediction: {str(e)}")
        return "Error in prediction", 0.0


# ---------------------------------------------------------
# RESULT DISPLAY
# ---------------------------------------------------------

def show_result(prediction, confidence):

    result_html = f"""
    <div class="result-popup">
        <div class="result-card">
            <div class="result-label">
                ✓ ANALYSIS COMPLETE
            </div>

            <div class="result-value">
                {prediction}
            </div>

            <div class="result-confidence">
                Model confidence:
                <strong>{confidence:.1f}%</strong>
            </div>
        </div>
    </div>
    """

    # Render HTML directly instead of displaying it as text.
    st.html(result_html)


# ---------------------------------------------------------
# MAIN APP
# ---------------------------------------------------------

def main():

    default_key = get_default_api_key()

    # SIDEBAR

    with st.sidebar:

        st.markdown("## 🫁 PneumoAI")

        st.caption("CHEST X-RAY INTELLIGENCE")

        st.markdown("---")

        st.markdown("### 🔑 API Configuration")

        if default_key:

            st.success("✅ Gemini API Key loaded from secrets.")

            api_key = default_key

        else:

            api_key = st.text_input(
                "Gemini API Key",
                type="password",
                help=(
                    "Add GEMINI_API_KEY to "
                    ".streamlit/secrets.toml to load automatically."
                )
            )

            st.caption("Get a free API key from Google AI Studio.")

        st.markdown("---")

        st.markdown("### Analysis pipeline")

        st.markdown("""
        **01 · Image verification**

        Gemini AI checks whether the upload is a chest X-ray.

        **02 · Image preprocessing**

        The image is resized to 64 × 64 pixels.

        **03 · Model prediction**

        Your trained model classifies the X-ray.
        """)

        st.markdown("---")

        st.caption("Built with Streamlit · Gemini AI · Python")

    # -----------------------------------------------------
    # HERO SECTION
    # -----------------------------------------------------

    st.markdown("""
    <div class="hero">

        <div class="brand-mark">🫁</div>

        <div class="hero-tag">
            ARTIFICIAL INTELLIGENCE · CNN
        </div>

        <h1>Pneumo<span>AI</span> Recognition</h1>

        <p>
            See beyond the X-ray. Discover the power of AI.
            Upload a chest X-ray and let your trained
            Convolutional Neural Network analyze image
            patterns associated with pneumonia.
        </p>

    </div>

    <div class="divider"></div>
    """, unsafe_allow_html=True)

    # -----------------------------------------------------
    # FEATURE CARDS
    # -----------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("""
        <div class="feature-card">
            <h4>🔎 Smart verification</h4>
            <p>
                Gemini AI checks whether the uploaded
                image is a chest X-ray.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="feature-card">
            <h4>🧠 CNN analysis</h4>
            <p>
                Your trained classification model
                analyzes the image.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        st.markdown("""
        <div class="feature-card">
            <h4>⚡ Quick prediction</h4>
            <p>
                View the predicted class and
                model confidence score.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # LOAD MODEL

    classifier = load_model()

    # -----------------------------------------------------
    # INSTRUCTIONS
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-heading">Before you upload</div>',
        unsafe_allow_html=True
    )

    with st.expander(
        "📋 View image requirements and instructions",
        expanded=True
    ):

        st.markdown("""
        <div class="instructions-card">

            <h3>Upload checklist</h3>

            <p>
                ✓ Upload a clear medical chest X-ray showing the lungs.
            </p>

            <p>
                ✓ Supported formats: JPG, JPEG, PNG and JFIF.
            </p>

            <p>
                ✓ The image will be resized to 64 × 64 pixels before prediction.
            </p>

            <p>
                ✓ Gemini AI verifies the image before your model analyzes it.
            </p>

        </div>
        """, unsafe_allow_html=True)

    # -----------------------------------------------------
    # UPLOAD
    # -----------------------------------------------------

    st.markdown(
        '<div class="section-heading">Upload your chest X-ray</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Choose an image from your device to start the analysis.'
        '</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Drop your image here or browse files",
        type=["png", "jpg", "jpeg", "jfif"],
        help="Upload a clear chest X-ray image."
    )

    # -----------------------------------------------------
    # PREVIEW AND PREDICTION
    # -----------------------------------------------------

    if uploaded_file is not None:

        st.markdown(
            '<div class="section-heading">Image preview</div>',
            unsafe_allow_html=True
        )

        preview_col1, preview_col2, preview_col3 = st.columns(
            [1, 2, 1]
        )

        with preview_col2:

            st.image(
                uploaded_file,
                caption=f"Selected: {uploaded_file.name}",
                use_container_width=True
            )

        if st.button(
            "Analyze Chest X-ray  →",
            type="primary",
            use_container_width=True
        ):

            if not api_key:

                st.warning(
                    "⚠️ Please enter your Gemini API Key in the sidebar "
                    "or add it to `.streamlit/secrets.toml`."
                )

                st.stop()

            if classifier is None:

                st.error(
                    "❌ Model not available. "
                    "Please check if 'pneumonia.pkl' exists."
                )

                st.stop()

            # STEP 1: GEMINI VERIFICATION

            with st.spinner(
                "🔍 Verifying if the image is a valid Chest X-ray..."
            ):

                valid_xray, error_msg = is_chest_xray(
                    uploaded_file,
                    api_key
                )

            if error_msg:

                st.error(f"❌ Gemini API Error: {error_msg}")

                st.stop()

            if not valid_xray:

                st.error(
                    "🚫 This does not appear to be a Chest X-ray. "
                    "Please upload a valid chest X-ray image."
                )

                st.stop()

            st.success(
                "✅ Valid Chest X-ray confirmed! "
                "Running Pneumonia model..."
            )

            # STEP 2: CNN MODEL PREDICTION

            with st.spinner(
                "🧠 Analyzing chest X-ray for pneumonia..."
            ):

                processed_image, _ = preprocess_image(uploaded_file)

                if processed_image is not None:

                    prediction, confidence = predict_pneumonia(
                        processed_image,
                        classifier
                    )

                    if prediction not in (
                        "Error in prediction",
                        "Model not loaded"
                    ):

                        # DISPLAY THE RESULT CARD
                        show_result(
                            prediction,
                            confidence
                        )

                        st.success(
                            f"Prediction complete: **{prediction}** "
                            f"({confidence:.1f}% confidence)"
                        )

                    else:

                        st.error(f"❌ {prediction}")

                else:

                    st.error(
                        "❌ Failed to process the image. "
                        "Please try a different image."
                    )

    # -----------------------------------------------------
    # FOOTER
    # -----------------------------------------------------

    st.markdown("""
    <div class="footer-custom">

        <strong style="color:#a5b4fc;">
            🫁 PneumoAI
        </strong>

        <br>

        Powered by Convolutional Neural Networks (CNN),
        Streamlit & Gemini AI.

        <br><br>

        Disclaimer: This application is for educational
        purposes only and is not a substitute for
        professional medical diagnosis.

    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
