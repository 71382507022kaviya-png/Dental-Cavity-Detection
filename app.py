
import streamlit as st
import cv2
import numpy as np
import joblib
import plotly.express as px
import pandas as pd
from PIL import Image


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Dental AI | Smart Detection",
    page_icon="🦷",
    layout="wide"
)


# ==================================================
# CUSTOM CSS DESIGN
# ==================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #eef5ff, #f8fbff);
    color: #172b4d;
    font-family: 'Segoe UI', Arial, sans-serif;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

h1 {
    color: #12345a;
    font-weight: 800;
}

h2, h3 {
    color: #174b75;
    font-weight: 700;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102b46, #174b75);
}

section[data-testid="stSidebar"] * {
    color: white;
}

.stButton > button {
    background: linear-gradient(90deg, #087e8b, #12a6a6);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 11px 24px;
    font-weight: 700;
}

.stButton > button:hover {
    background: #065f6a;
    color: white;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #dce6ef;
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0 5px 18px rgba(20,60,100,0.07);
}

div[data-testid="stFileUploader"] {
    background: white;
    border: 2px dashed #087e8b;
    border-radius: 16px;
    padding: 18px;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# LOAD TRAINED NAIVE BAYES MODEL
# ==================================================

@st.cache_resource
def load_model():

    saved_data = joblib.load("dental_model_nb.pkl")

    if isinstance(saved_data, dict):

        model = saved_data["model"]

        categories = saved_data.get(
            "categories",
            ["Caries", "Normal Teeth"]
        )

        return model, categories

    else:

        model = saved_data

        categories = ["Caries", "Normal Teeth"]

        return model, categories


# ==================================================
# IMAGE PREPROCESSING AND FEATURE EXTRACTION
# ==================================================

def extract_features(image):

    # RGB to Grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    # Resize Image
    resized = cv2.resize(
        gray,
        (224, 224)
    )

    # Noise Removal
    blurred = cv2.medianBlur(
        resized,
        5
    )

    # Contrast Enhancement
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(blurred)

    # Image Sharpening
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])

    sharpened = cv2.filter2D(
        enhanced,
        -1,
        kernel
    )

    # HOG Feature Extraction
    hog = cv2.HOGDescriptor(
        (224, 224),
        (16, 16),
        (8, 8),
        (8, 8),
        9
    )

    hog_features = hog.compute(
        sharpened
    ).flatten()

    # Statistical Features
    mean = np.mean(sharpened)

    std = np.std(sharpened)

    variance = np.var(sharpened)

    # Combine Features
    features = np.append(
        hog_features,
        [mean, std, variance]
    )

    return features.reshape(1, -1)


# ==================================================
# HEADER
# ==================================================

st.markdown(
    "<h1>🦷 Dental AI</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "### AI-Based Dental X-ray Analysis Platform"
)

st.caption(
    "Smart Image Processing and Machine Learning "
    "for Dental X-ray Classification"
)

st.divider()


# ==================================================
# SIDEBAR NAVIGATION
# ==================================================

st.sidebar.markdown("# 🦷 Dental AI")

st.sidebar.markdown(
    "### Smart Detection System"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "AI Detection",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Educational Prototype | Naive Bayes Model"
)


# ==================================================
# DASHBOARD PAGE
# ==================================================

if page == "Dashboard":

    st.title("Welcome to Dental AI")

    st.write(
        "An intelligent platform for classifying "
        "dental X-ray images."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Dataset Images",
            "53"
        )

    with col2:
        st.metric(
            "Available Classes",
            "2"
        )

    with col3:
        st.metric(
            "Selected Model",
            "Naive Bayes"
        )

    st.divider()

    st.subheader("System Overview")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            "### 🦷 Caries Detection"
        )

        st.write(
            "Identifies dental X-ray images "
            "predicted as Caries."
        )

    with col2:

        st.markdown(
            "### ✨ Normal Teeth Classification"
        )

        st.write(
            "Identifies dental X-ray images "
            "predicted as Normal Teeth."
        )

    st.divider()

    st.subheader("How It Works")

    steps = [
        "Upload a dental X-ray image.",
        "Image preprocessing and enhancement.",
        "HOG feature extraction.",
        "Naive Bayes model prediction.",
        "Display the predicted class."
    ]

    for i, step in enumerate(steps, 1):

        st.write(
            f"**{i}.** {step}"
        )

    st.info(
        "Navigate to AI Detection to upload "
        "and analyze a dental X-ray image."
    )


# ==================================================
# AI DETECTION PAGE
# ==================================================

elif page == "AI Detection":

    st.title("AI Dental X-ray Detection")

    st.write(
        "Upload a dental X-ray image "
        "to classify it."
    )

    uploaded_file = st.file_uploader(
        "Choose Dental X-ray Image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file is not None:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        image_array = np.array(image)

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Uploaded X-ray")

            st.image(
                image,
                caption="Dental X-ray Image",
                use_container_width=True
            )

        with col2:

            st.subheader("Image Information")

            st.write(
                f"**File Name:** {uploaded_file.name}"
            )

            st.write(
                f"**Image Size:** {image.size}"
            )

            st.write(
                f"**Image Format:** {uploaded_file.type}"
            )

        st.divider()

        if st.button(
            "🔍 Analyze X-ray",
            use_container_width=True
        ):

            try:

                # Load Model and Categories
                model, categories = load_model()

                # Extract Image Features
                features = extract_features(
                    image_array
                )

                # Predict Numeric Label
                prediction = model.predict(
                    features
                )[0]

                # Correct Label Mapping
                predicted_class = categories[
                    int(prediction)
                ]

                st.subheader(
                    "Prediction Result"
                )

                if predicted_class == "Caries":

                    st.error(
                        "🦷 Predicted Class: Caries"
                    )

                elif predicted_class == "Normal Teeth":

                    st.success(
                        "✨ Predicted Class: Normal Teeth"
                    )

                else:

                    st.warning(
                        f"Predicted Class: {predicted_class}"
                    )

                st.info(
                    "This is an educational prototype, "
                    "not a medical diagnosis."
                )

            except Exception as e:

                st.error(
                    f"Prediction Error: {e}"
                )


    else:

        st.info(
            "Please upload a dental X-ray image "
            "to begin analysis."
        )


# ==================================================
# MODEL PERFORMANCE PAGE
# ==================================================

elif page == "Model Performance":

    st.title(
        "Model Performance Analysis"
    )

    st.write(
        "Comparison of machine learning models "
        "using 5-fold cross-validation."
    )

    data = pd.DataFrame({

        "Model": [
            "SVM",
            "ANN",
            "Naive Bayes"
        ],

        "Accuracy": [
            75.47,
            77.36,
            81.13
        ]

    })

    fig = px.bar(
        data,
        x="Model",
        y="Accuracy",
        color="Model",
        text="Accuracy",
        title="Machine Learning Model Comparison",
        range_y=[0, 100]
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        yaxis_title="Cross-Validation Accuracy (%)",
        xaxis_title="Machine Learning Models"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader(
        "Performance Summary"
    )

    st.dataframe(
        data,
        use_container_width=True,
        hide_index=True
    )

    st.success(
        "Best preliminary CV result: "
        "Naive Bayes – 81.13%"
    )

    st.caption(
        "Preliminary 5-fold cross-validation results "
        "on a dataset of only 53 images. "
        "These results do not represent clinical accuracy."
    )


# ==================================================
# ABOUT PROJECT PAGE
# ==================================================

elif page == "About Project":

    st.title(
        "About Dental AI"
    )

    st.write(
        "Dental Cavity Detection Using Image Processing "
        "is an educational machine learning project "
        "designed to classify dental X-ray images into "
        "Caries and Normal Teeth."
    )

    st.divider()

    st.subheader(
        "Technologies Used"
    )

    technologies = [
        "Python",
        "OpenCV",
        "NumPy",
        "Scikit-learn",
        "Streamlit",
        "Plotly",
        "Naive Bayes"
    ]

    for tech in technologies:

        st.write(
            f"✓ {tech}"
        )

    st.divider()

    st.subheader(
        "Dataset Information"
    )

    st.write("Caries Images: 21")

    st.write("Normal Teeth Images: 32")

    st.write("Total Images: 53")

    st.divider()

    st.subheader(
        "Project Objective"
    )

    st.write(
        "To demonstrate image preprocessing, "
        "feature extraction and machine learning-based "
        "classification of dental X-ray images."
    )

    st.warning(
        "This system is an educational prototype. "
        "It is not intended for medical diagnosis "
        "or treatment decisions."
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown(
    "<center>🦷 Dental AI | Dental Cavity Detection Project</center>",
    unsafe_allow_html=True
)

st.markdown(
    "<center>Developed using Python, OpenCV and Machine Learning</center>",
    unsafe_allow_html=True
)
