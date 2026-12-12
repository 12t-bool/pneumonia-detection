import streamlit as st
import numpy as np
from keras.preprocessing import image
import pickle
import os
from PIL import Image
from google import genai
from google.genai import types

# Set page config
st.set_page_config(
    page_title="🫁 Pneumonia Recognition App",
    page_icon="🫁",
    layout="centered"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        color: #2E86AB;
        font-size: 3rem;
        margin-bottom: 1rem;
    }
    .subtitle {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 2rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 15px;
        text-align: center;
        margin: 1rem 0;
    }
    .prediction-result {
        font-size: 3rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    .confidence-score {
        font-size: 1.2rem;
        opacity: 0.9;
    }
    .stFileUploader > div > div > div {
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

def get_default_api_key():
    """Safely fetch GEMINI_API_KEY from Streamlit secrets or environment variables"""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "")

# Cache the model loading
@st.cache_resource
def load_model():
    """Load the trained pneumonia classification model"""
    model_path = 'pneumonia.pkl'
    try:
        with open(model_path, 'rb') as file:
            classifier = pickle.load(file)
        return classifier
    except FileNotFoundError:
        st.error(f"❌ Model file '{model_path}' not found. Please ensure the file exists.")
        return None
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        return None

# Result mapping for pneumonia classes
ResultMap = {0: 'Patient is Normal', 1: 'Patient has Pneumonia'}

def is_chest_xray(uploaded_file, api_key):
    """Use Gemini AI to verify whether the uploaded image is a chest X-ray"""
    try:
        client = genai.Client(api_key=api_key)
        image_bytes = uploaded_file.getvalue()
        mime_type = uploaded_file.type if uploaded_file.type else "image/jpeg"
        
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                (
                    "Is this image a medical chest X-ray radiograph showing human lungs/ribcage? "
                    "Reply with ONLY 'YES' or 'NO'. If it is a normal photo, screenshot, document, "
                    "or an X-ray of another body part (like a hand or teeth), reply 'NO'."
                )
            ]
        )
        answer = response.text.strip().upper()
        return answer.startswith("YES"), None
    except Exception as e:
        return False, str(e)

def preprocess_image(uploaded_file):
    """Preprocess the uploaded image for prediction"""
    try:
        uploaded_file.seek(0)  # Reset file pointer after Gemini reads the bytes
        pil_image = Image.open(uploaded_file)
        
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        
        temp_path = 'temp_image.png'
        pil_image.save(temp_path)
        
        test_image = image.load_img(temp_path, target_size=(64, 64))
        test_image_array = image.img_to_array(test_image)
        test_image_array_exp_dim = np.expand_dims(test_image_array, axis=0)
        
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
        return test_image_array_exp_dim, pil_image
    
    except Exception as e:
        st.error(f"❌ Error preprocessing image: {str(e)}")
        return None, None

def predict_pneumonia(processed_image, classifier):
    """Predict pneumonia from the processed chest X-ray image"""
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

def main():
    """Main Streamlit app"""
    
    # Sidebar API Key handling (auto-loads from .streamlit/secrets.toml or Streamlit Cloud Secrets)
    default_key = get_default_api_key()
    with st.sidebar:
        st.header("🔑 API Configuration")
        if default_key:
            st.success("✅ Gemini API Key loaded from secrets.")
            api_key = default_key
        else:
            api_key = st.text_input(
                "Gemini API Key",
                type="password",
                help="Add GEMINI_API_KEY to .streamlit/secrets.toml to load automatically."
            )
            st.caption("Get a free API key from Google AI Studio.")

    # Header
    st.markdown('<h1 class="main-header">🫁 Pneumonia Recognition App</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Upload a patient\'s chest X-ray for instant AI-powered screening!</p>', unsafe_allow_html=True)
    
    # Load model
    classifier = load_model()
    
    # Instructions
    with st.expander("📋 Instructions", expanded=False):
        st.write("""
- Upload a clear chest X-ray image (JPG, PNG, JPEG, JFIF).
- Step 1: Gemini AI verifies whether the uploaded image is a valid chest X-ray.
- Step 2: If valid, the image is resized to 64x64 and passed to the pneumonia model.
        """)
    
    # File uploader
    st.markdown("### 📁 Upload Chest X-Ray")
    uploaded_file = st.file_uploader(
        "Choose an X-ray image", 
        type=['png', 'jpg', 'jpeg', 'jfif'],
        help="Upload a clear chest X-ray image"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.image(uploaded_file, caption="Uploaded Image", width="stretch")
        
        # Process and predict
        if st.button("🚀 Predict Pneumonia", type="primary", use_container_width=True):
            if not api_key:
                st.warning("⚠️ Please enter your Gemini API Key in the sidebar or add it to `.streamlit/secrets.toml`.")
                st.stop()

            if classifier is None:
                st.error("❌ Model not available. Please check if 'pneumonia.pkl' exists.")
                st.stop()

            # Step 1: Gatekeeper check with Gemini AI
            with st.spinner("🔍 Verifying if the image is a valid Chest X-ray..."):
                valid_xray, error_msg = is_chest_xray(uploaded_file, api_key)

            if error_msg:
                st.error(f"❌ Gemini API Error: {error_msg}")
                st.stop()

            if not valid_xray:
                st.error("🚫 This does not appear to be a Chest X-ray. Please upload a valid chest X-ray image.")
                st.stop()

            st.info("✅ Valid Chest X-ray confirmed! Running Pneumonia model...")

            # Step 2: Run your pickle model
            with st.spinner("🔄 Analyzing Chest X-ray for Pneumonia..."):
                processed_image, _ = preprocess_image(uploaded_file)
                
                if processed_image is not None:
                    prediction, confidence = predict_pneumonia(processed_image, classifier)
                    
                    if prediction not in ("Error in prediction", "Model not loaded"):
                        st.markdown(f"""
                        <div class="result-box">
                            <h3>🎯 Prediction Result</h3>
                            <div class="prediction-result">{prediction}</div>
                            <p class="confidence-score">Confidence: {confidence:.1f}%</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.success(f"✅ Prediction complete: **{prediction}** ({confidence:.1f}% confidence)")
                    else:
                        st.error(f"❌ {prediction}")
                else:
                    st.error("❌ Failed to process the image. Please try a different image.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 1rem;'>
        <p>Built with ❤️ using Streamlit & Gemini AI</p>
        <p><small>Disclaimer: This tool is for educational purposes only and not a substitute for professional medical diagnosis.</small></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()