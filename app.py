
import streamlit as st
import numpy as np
from keras.preprocessing import image
import pickle
import os
from PIL import Image

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="PneumoAI | X-Ray Analysis",
    page_icon="🫁",
    layout="wide"
)

# ---------------- PROFESSIONAL CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 10% 10%, #172b45 0%, transparent 35%),
        #080f1d;
    color: #f1f5f9;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1050px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.hero {
    text-align: center;
    padding: 35px 15px 25px;
}

.logo {
    display: inline-block;
    padding: 15px 19px;
    border-radius: 18px;
    background: linear-gradient(135deg, #2563eb, #38bdf8);
    font-size: 30px;
    margin-bottom: 20px;
    box-shadow: 0 8px 30px #2563eb44;
}

.tag {
    color: #93c5fd;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero h1 {
    color: #f8fafc;
    font-size: clamp(32px, 5vw, 48px);
    font-weight: 800;
    margin: 14px 0;
    letter-spacing: -1.5px;
}

.hero h1 span {
    color: #38bdf8;
}

.hero p {
    color: #94a3b8;
    font-size: 15px;
    line-height: 1.8;
    max-width: 650px;
    margin: auto;
}

.section-card {
    background: #111e30;
    border: 1px solid #26364c;
    border-radius: 18px;
    padding: 25px;
    margin: 15px 0;
}

.section-title {
    color: #f1f5f9;
    font-size: 18px;
    font-weight: 700;
    margin-bottom: 12px;
}

.section-description {
    color: #94a3b8;
    font-size: 13px;
    line-height: 1.8;
}

div[data-testid="stFileUploader"] {
    background: #14243a;
    border: 1px dashed #3b82f6;
    border-radius: 15px;
    padding: 15px;
}

div[data-testid="stFileUploader"] label {
    color: #e2e8f0 !important;
}

div[data-testid="stFileUploader"] section {
    background: transparent;
}

.stButton > button {
    background: linear-gradient(135deg, #2563eb, #0ea5e9);
    color: white;
    border: none;
    border-radius: 11px;
    padding: 13px 20px;
    font-weight: 700;
    transition: 0.3s;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #1d4ed8, #0284c7);
    border: none;
    color: white;
    transform: translateY(-2px);
    box-shadow: 0 8px 25px #2563eb44;
}

.result-box {
    background: linear-gradient(145deg, #102c36, #11243a);
    border: 1px solid #0d9488;
    border-radius: 18px;
    padding: 30px 20px;
    text-align: center;
    margin: 20px 0;
}

.result-label {
    color: #5eead4;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

.prediction-result {
    color: #f0fdfa;
    font-size: 30px;
    font-weight: 800;
    margin: 18px 0;
}

.confidence {
    color: #a5f3fc;
    font-size: 16px;
}

.info-box {
    background: #14243a;
    border: 1px solid #263d5a;
    border-radius: 14px;
    padding: 20px;
    margin: 15px 0;
}

.info-box h4 {
    color: #93c5fd;
    margin-bottom: 10px;
}

.info-box p {
    color: #aab8cb;
    font-size: 13px;
    line-height: 1.9;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    padding: 30px 0 10px;
    border-top: 1px solid #26364c;
    margin-top: 40px;
}

#MainMenu, footer {
    visibility: hidden;
}

@media(max-width: 600px) {
    .hero h1 {
        font-size: 30px;
    }
    .section-card {
        padding: 17px;
    }
}
</style>
""", unsafe_allow_html=True)


# ---------------- MODEL LOADING ----------------

@st.cache_resource
def load_model():
    model_path = 'pneumonia.pkl'

    try:
        with open(model_path, 'rb') as file:
            classifier = pickle.load(file)

        return classifier

    except FileNotFoundError:
        st.error("Model file pneumonia.pkl was not found.")
        return None

    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None


# ---------------- RESULT MAPPING ----------------

ResultMap = {
    0: 'Patient is Normal',
    1: 'Patient has Pneumonia'
}


# ---------------- IMAGE PREPROCESSING ----------------

def preprocess_image(uploaded_file):

    try:
        pil_image = Image.open(uploaded_file)

        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')

        temp_path = 'temp_image.png'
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
        st.error(f"Error preprocessing image: {str(e)}")
        return None, None


# ---------------- PREDICTION ----------------

def predict_digit(processed_image, classifier):

    if classifier is None:
        return "Model not loaded", 0.0

    try:
        result = classifier.predict(processed_image)

        predicted_class = np.argmax(result)

        predicted_digit = ResultMap[predicted_class]

        confidence = float(np.max(result) * 100)

        return predicted_digit, confidence

    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")
        return "Error in prediction", 0.0


# ---------------- MAIN APPLICATION ----------------

def main():

    # HEADER

    st.markdown("""
    <div class="hero">
        <div class="logo">🫁</div>
        <div class="tag">ARTIFICIAL INTELLIGENCE · DEEP LEARNING</div>
        <h1>Pneumo<span>AI</span></h1>
        <p>
            Intelligent chest X-ray image analysis powered by
            Convolutional Neural Networks. Upload an X-ray image
            to see the model's prediction.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # LOAD MODEL

    classifier = load_model()

    if classifier is not None:
        st.success("AI Model loaded successfully")

    # INSTRUCTIONS

    with st.expander("📋 How to use PneumoAI"):

        st.markdown("""
        **Follow these steps:**

        1. Upload a chest X-ray image.
        2. Supported formats: JPG, JPEG, PNG and JFIF.
        3. Preview your uploaded image.
        4. Click Analyze X-Ray.
        5. View the model's prediction and confidence score.

        The image is resized to 64 × 64 pixels before prediction.
        """)

    # UPLOAD SECTION

    st.markdown("""
    <div class="section-card">
        <div class="section-title">📁 Upload Chest X-Ray</div>
        <div class="section-description">
            Select a clear chest X-ray image from your device.
        </div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose your X-ray image",
        type=['png', 'jpg', 'jpeg', 'jfif'],
        help="Upload a chest X-ray image"
    )

    if uploaded_file is not None:

        st.markdown("### Image Preview")

        col1, col2, col3 = st.columns([1, 2, 1])

        with col2:
            st.image(
                uploaded_file,
                caption="Uploaded Chest X-Ray",
                use_container_width=True
            )

        st.markdown("")

        if st.button(
            "🔍 Analyze X-Ray",
            type="primary",
            use_container_width=True
        ):

            if classifier is not None:

                with st.spinner("AI model is analyzing the image..."):

                    uploaded_file.seek(0)

                    processed_image, pil_image = preprocess_image(
                        uploaded_file
                    )

                    if processed_image is not None:

                        prediction, confidence = predict_digit(
                            processed_image,
                            classifier
                        )

                        if prediction not in [
                            "Error in prediction",
                            "Model not loaded"
                        ]:

                            st.markdown(f"""
                            <div class="result-box">
                                <div class="result-label">
                                    MODEL PREDICTION COMPLETE
                                </div>
                                <div class="prediction-result">
                                    {prediction}
                                </div>
                                <div class="confidence">
                                    Confidence Score: {confidence:.1f}%
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                            st.success(
                                f"Prediction: {prediction} | "
                                f"Confidence: {confidence:.1f}%"
                            )

                        else:
                            st.error(prediction)

                    else:
                        st.error(
                            "Failed to process the image. "
                            "Please try another image."
                        )

            else:
                st.error("Model not available. Check pneumonia.pkl.")

    # INFORMATION SECTION

    st.markdown("""
    <div class="info-box">
        <h4>🧠 About the Technology</h4>
        <p>
            PneumoAI uses a Convolutional Neural Network (CNN)
            to analyze image patterns and generate a prediction.
            The model processes the uploaded image and identifies
            one of two trained classes.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.warning(
        "For educational and research purposes only. "
        "This model is not a medical diagnostic tool. "
        "Always consult a qualified healthcare professional."
    )

    # FOOTER

    st.markdown("""
    <div class="footer">
        Built with ❤️ using Python, Streamlit & CNN
        <br><br>
        PneumoAI · Deep Learning Project
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
