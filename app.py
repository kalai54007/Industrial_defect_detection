import streamlit as st
import numpy as np

from PIL import Image, ImageOps
from ai_edge_litert.interpreter import Interpreter
from pathlib import Path
from threading import Lock


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Industrial Defect Detection",
    page_icon="🔍",
    layout="wide"
)

st.title("Industrial Defect Detection")

st.write(
    "Upload a bottle image to classify and locate manufacturing defects."
)

st.divider()


# --------------------------------------------------
# Model configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

CLASSIFIER_PATH = BASE_DIR / "models" / "classifier_fp16.tflite"

SEGMENTATION_PATH = BASE_DIR / "models" / "unet_fp16.tflite"

IMG_SIZE = 224

CLASS_NAMES = [
    "Broken Large",
    "Broken Small",
    "Contamination",
    "Good"
]


# --------------------------------------------------
# Load trained models
# --------------------------------------------------

@st.cache_resource
def load_model(model_path):

    interpreter = Interpreter(
        model_path=str(model_path),
        num_threads=4
    )

    interpreter.allocate_tensors()

    return interpreter, Lock()


try:

    classifier, classifier_lock = load_model(CLASSIFIER_PATH)

    segmenter, segmenter_lock = load_model(SEGMENTATION_PATH)

except Exception as e:

    st.error(f"Error loading models: {e}")

    st.stop()


# --------------------------------------------------
# Image preprocessing
# --------------------------------------------------

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(
        (IMG_SIZE, IMG_SIZE),
        Image.Resampling.BILINEAR
    )

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# --------------------------------------------------
# Model prediction
# --------------------------------------------------

def predict(interpreter, image, lock):

    with lock:

        input_details = interpreter.get_input_details()[0]

        output_details = interpreter.get_output_details()[0]

        interpreter.set_tensor(
            input_details["index"],
            image.astype(input_details["dtype"])
        )

        interpreter.invoke()

        output = interpreter.get_tensor(
            output_details["index"]
        )

    return output


# --------------------------------------------------
# Generate segmentation mask
# --------------------------------------------------

def generate_mask(image_array, original_size):

    prediction = predict(
        segmenter,
        image_array,
        segmenter_lock
    )

    mask = prediction[0, :, :, 0]

    mask = (mask > 0.5).astype(np.uint8)

    mask = mask * 255

    mask_image = Image.fromarray(mask)

    mask_image = mask_image.resize(
        original_size,
        Image.Resampling.NEAREST
    )

    return mask_image


# --------------------------------------------------
# Highlight defective region
# --------------------------------------------------

def create_overlay(image, mask):

    image_array = np.array(image, dtype=np.uint8)

    mask_array = np.array(mask)

    highlighted = image_array.copy()

    highlighted[mask_array > 0] = [255, 0, 0]

    overlay = (
        0.5 * image_array +
        0.5 * highlighted
    ).astype(np.uint8)

    return Image.fromarray(overlay)


# --------------------------------------------------
# Image upload
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload a bottle image",
    type=["jpg", "jpeg", "png"]
)


# --------------------------------------------------
# Classification and segmentation
# --------------------------------------------------

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file)

        image = ImageOps.exif_transpose(image).convert("RGB")

        processed_image = preprocess_image(image)

        with st.spinner("Inspecting image..."):

            # Classification

            classification_output = predict(
                classifier,
                processed_image,
                classifier_lock
            )

            predicted_index = int(
                np.argmax(classification_output[0])
            )

            predicted_class = CLASS_NAMES[predicted_index]

            # Segmentation

            mask = generate_mask(
                processed_image,
                image.size
            )

            # Defect overlay

            overlay = create_overlay(
                image,
                mask
            )

        st.subheader("Inspection Result")

        if predicted_class == "Good":

            st.success("Product Status: Good")

        else:

            st.error("Product Status: Defective")

            st.markdown(
                f"**Defect Type:** {predicted_class}"
            )

        # Check disagreement between both models

        if predicted_class == "Good" and mask.getbbox():

            st.warning(
                "The classifier predicts a good bottle, "
                "but the segmentation model detected a possible defect."
            )

        elif predicted_class != "Good" and not mask.getbbox():

            st.warning(
                "A defect was classified, but the segmentation "
                "model could not locate the defective region."
            )

        st.divider()

        # Display results

        col1, col2, col3 = st.columns(3)

        with col1:

            st.subheader("Original Image")

            st.image(
                image,
                width="stretch"
            )

        with col2:

            st.subheader("Segmentation Mask")

            st.image(
                mask,
                width="stretch"
            )

        with col3:

            st.subheader("Defect Overlay")

            st.image(
                overlay,
                width="stretch"
            )

        st.caption(
            "White pixels represent predicted defective regions. "
            "Red highlights indicate their location on the original image."
        )

    except Exception as e:

        st.error(f"Error processing image: {e}")