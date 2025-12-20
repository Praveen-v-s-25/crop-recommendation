import streamlit as st
import numpy as np
import pandas as pd
import joblib
import torch
import timm
from PIL import Image
from torchvision import transforms, models
import torch.nn.functional as F

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Smart Agriculture System",
    page_icon="🌱",
    layout="centered"
)

st.title("🌱 Smart Agriculture Decision Support System")

# =====================================================
# LOAD EXCEL (TREATMENT DATA)
# =====================================================
@st.cache_data
def load_treatment_data():
    return pd.read_excel(
        "disease_treatment_38_classes.xlsx",
        sheet_name="treatments"
    )

treatment_df = load_treatment_data()

# =====================================================
# LOAD LEAF DETECTOR (IMAGENET)
# =====================================================
@st.cache_resource
def load_leaf_detector():
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    model.eval()
    return model

leaf_detector = load_leaf_detector()

leaf_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

LEAF_KEYWORDS = [
    "leaf", "plant", "tree", "flower", "vegetable", "fruit", "herb"
]

@st.cache_resource
def load_imagenet_labels():
    import requests
    url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
    return requests.get(url).text.splitlines()

imagenet_labels = load_imagenet_labels()

def is_leaf_image(image):
    img = leaf_transform(image).unsqueeze(0)
    with torch.no_grad():
        logits = leaf_detector(img)
        probs = F.softmax(logits, dim=1)

    top5 = torch.topk(probs, 5).indices[0].tolist()
    for idx in top5:
        label = imagenet_labels[idx].lower()
        if any(word in label for word in LEAF_KEYWORDS):
            return True
    return False

# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.title("Navigation")
option = st.sidebar.radio(
    "Choose Feature",
    ["🌾 Crop Recommendation", "🦠 Plant Disease Detection"]
)

# =====================================================
# 🌾 CROP RECOMMENDATION
# =====================================================
if option == "🌾 Crop Recommendation":

    st.header("🌾 Smart Crop Recommendation")
    st.info("Enter soil and climate parameters")

    crop_model = joblib.load("crop_model.pkl")
    label_encoder = joblib.load("label_encoder.pkl")

    N = st.number_input("Nitrogen (N)", 0, 140, 50)
    P = st.number_input("Phosphorus (P)", 0, 145, 50)
    K = st.number_input("Potassium (K)", 0, 205, 50)
    temperature = st.number_input("Temperature (°C)", 5.0, 45.0, 25.0)
    humidity = st.number_input("Humidity (%)", 10.0, 100.0, 70.0)
    ph = st.number_input("Soil pH", 3.5, 9.0, 6.5)
    rainfall = st.number_input("Rainfall (mm)", 20.0, 400.0, 150.0)

    if st.button("🌾 Recommend Crop"):
        X = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        prediction = crop_model.predict(X)
        crop = label_encoder.inverse_transform(prediction)[0]
        st.success(f"✅ Recommended Crop: **{crop.capitalize()}**")

# =====================================================
# 🦠 DISEASE DETECTION
# =====================================================
elif option == "🦠 Plant Disease Detection":

    st.header("🦠 Plant Disease Detection")
    st.info("Upload a clear plant leaf image")

    # Load disease model
    checkpoint = torch.load(
        "plant_disease_efficientnet_b3.pth",
        map_location="cpu",
        weights_only=True
    )

    model = timm.create_model(
        "efficientnet_b3",
        pretrained=False,
        num_classes=checkpoint["num_classes"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    class_names = checkpoint["class_names"]
    input_size = checkpoint["input_size"]

    if isinstance(input_size, tuple):
        resize_size = input_size
    else:
        resize_size = (input_size, input_size)

    disease_transform = transforms.Compose([
        transforms.Resize(resize_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    uploaded_file = st.file_uploader(
        "Upload Leaf Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

        with st.spinner("Validating leaf image..."):
            if not is_leaf_image(image):
                st.error("❌ This image is not a plant leaf.")
                st.warning("Please upload a clear leaf image.")
                st.stop()

        img_tensor = disease_transform(image).unsqueeze(0)

        if st.button("🔍 Detect Disease"):
            with torch.no_grad():
                logits = model(img_tensor)
                probs = torch.softmax(logits, dim=1)

                idx = torch.argmax(probs, dim=1).item()
                conf = torch.max(probs).item() * 100

            disease = class_names[idx]

            st.success(f"🦠 Disease Detected: **{disease}**")
            st.info(f"📊 Confidence: **{conf:.2f}%**")

            st.subheader("💊 Disease Management Advice")

            row = treatment_df[treatment_df["disease"] == disease]

            if not row.empty:
                st.markdown("### 🛡 Preventive Measures")
                st.info(row["preventive"].values[0])

                st.markdown("### 🌿 Organic Treatment")
                st.success(row["organic"].values[0])

                st.markdown("### 🧪 Chemical Treatment (If Severe)")
                st.warning(row["chemical"].values[0])
            else:
                st.warning("No treatment data available for this disease.")
                st.info("Consult a local agricultural expert.")

# =====================================================
st.divider()
st.caption("AI-Powered Smart Agriculture System | ML & Deep Learning")
