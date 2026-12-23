import os
from datetime import datetime

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="LungAI | Radiology Workspace",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CONFIG
# ============================================================

MODEL_PATH = os.path.join(
    "models",
    "lungai_hybrid_final_best.keras"
)

CLASS_NAMES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia"
]

IMG_SIZE = 224


# ============================================================
# CSS ONLY
# NO HTML COMPONENTS ARE USED
# ============================================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #f4f7fb;
    }

    .block-container {
        max-width: 1400px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Sidebar */

    section[data-testid="stSidebar"] {
        background-color: #111c2d;
    }

    section[data-testid="stSidebar"] * {
        color: #dce6f3;
    }

    /* Main headings */

    h1, h2, h3 {
        color: #182235;
    }

    /* Buttons */

    .stButton > button {
        border-radius: 8px;
        min-height: 42px;
        font-weight: 600;
    }

    /* Upload */

    [data-testid="stFileUploader"] {
        background-color: white;
        border-radius: 10px;
    }

    /* Progress bars */

    .stProgress > div > div > div {
        border-radius: 8px;
    }

    /* Hide Streamlit menu/footer */

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SESSION STATE
# ============================================================

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

if "records" not in st.session_state:
    st.session_state.records = []

if "current_result" not in st.session_state:
    st.session_state.current_result = None


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        return None

    loaded_model = tf.keras.models.load_model(
        MODEL_PATH
    )

    return loaded_model


model = load_model()


# ============================================================
# MODEL COMPONENTS
# ============================================================

if model is not None:

    densenet = model.get_layer(
        "densenet121"
    )

    efficientnet = model.get_layer(
        "efficientnetb0"
    )

    densenet_target = densenet.get_layer(
        "conv5_block16_concat"
    )

    efficientnet_target = efficientnet.get_layer(
        "top_activation"
    )

    dense_target_model = tf.keras.Model(
        inputs=densenet.input,
        outputs=densenet_target.output
    )

    efficient_target_model = tf.keras.Model(
        inputs=efficientnet.input,
        outputs=efficientnet_target.output
    )

    dense_gap = model.get_layer(
        "densenet_gap"
    )

    efficient_gap = model.get_layer(
        "efficientnet_gap"
    )

    feature_fusion = model.get_layer(
        "feature_fusion"
    )

    batch_norm = model.get_layer(
        "fusion_batch_normalization"
    )

    dense_512 = model.get_layer(
        "fusion_dense_512"
    )

    dropout_40 = model.get_layer(
        "fusion_dropout_40"
    )

    dense_256 = model.get_layer(
        "fusion_dense_256"
    )

    dropout_30 = model.get_layer(
        "fusion_dropout_30"
    )

    classifier = model.get_layer(
        "hybrid_prediction"
    )


# ============================================================
# IMAGE PREPARATION
# ============================================================

def prepare_image(uploaded_file):

    image = Image.open(
        uploaded_file
    )

    image = ImageOps.exif_transpose(
        image
    )

    image = image.convert(
        "RGB"
    )

    original = np.array(
        image
    )

    resized = image.resize(
        (IMG_SIZE, IMG_SIZE)
    )

    array = np.array(
        resized
    ).astype(
        np.float32
    )

    array = np.expand_dims(
        array,
        axis=0
    )

    return image, original, array


# ============================================================
# PREDICTION
# ============================================================

def predict_image(image_array):

    prediction = model(
        image_array,
        training=False
    ).numpy()[0]

    predicted_index = int(
        np.argmax(prediction)
    )

    confidence = (
        float(
            prediction[predicted_index]
        )
        * 100
    )

    return (
        prediction,
        predicted_index,
        confidence
    )


# ============================================================
# HYBRID GRAD-CAM
# ============================================================

def make_hybrid_gradcam(
    image_array,
    target_class
):

    input_tensor = tf.convert_to_tensor(
        image_array,
        dtype=tf.float32
    )

    # --------------------------------------------------------
    # DenseNet branch
    # --------------------------------------------------------

    dense_features = dense_target_model(
        input_tensor,
        training=False
    )

    with tf.GradientTape() as tape:

        tape.watch(
            dense_features
        )

        dense_vector = dense_gap(
            dense_features
        )

        efficient_features = efficientnet(
            input_tensor,
            training=False
        )

        efficient_vector = efficient_gap(
            efficient_features
        )

        fused = feature_fusion(
            [
                dense_vector,
                efficient_vector
            ]
        )

        x = batch_norm(
            fused,
            training=False
        )

        x = dense_512(x)

        x = dropout_40(
            x,
            training=False
        )

        x = dense_256(x)

        x = dropout_30(
            x,
            training=False
        )

        output = classifier(x)

        score = output[
            :,
            target_class
        ]

    dense_gradients = tape.gradient(
        score,
        dense_features
    )

    dense_weights = tf.reduce_mean(
        dense_gradients,
        axis=(1, 2)
    )

    dense_cam = tf.reduce_sum(
        dense_features
        *
        dense_weights[
            :,
            tf.newaxis,
            tf.newaxis,
            :
        ],
        axis=-1
    )

    dense_cam = tf.nn.relu(
        dense_cam
    )

    # --------------------------------------------------------
    # EfficientNet branch
    # --------------------------------------------------------

    efficient_features = efficient_target_model(
        input_tensor,
        training=False
    )

    with tf.GradientTape() as tape:

        tape.watch(
            efficient_features
        )

        efficient_vector = efficient_gap(
            efficient_features
        )

        dense_features_full = densenet(
            input_tensor,
            training=False
        )

        dense_vector = dense_gap(
            dense_features_full
        )

        fused = feature_fusion(
            [
                dense_vector,
                efficient_vector
            ]
        )

        x = batch_norm(
            fused,
            training=False
        )

        x = dense_512(x)

        x = dropout_40(
            x,
            training=False
        )

        x = dense_256(x)

        x = dropout_30(
            x,
            training=False
        )

        output = classifier(x)

        score = output[
            :,
            target_class
        ]

    efficient_gradients = tape.gradient(
        score,
        efficient_features
    )

    efficient_weights = tf.reduce_mean(
        efficient_gradients,
        axis=(1, 2)
    )

    efficient_cam = tf.reduce_sum(
        efficient_features
        *
        efficient_weights[
            :,
            tf.newaxis,
            tf.newaxis,
            :
        ],
        axis=-1
    )

    efficient_cam = tf.nn.relu(
        efficient_cam
    )

    # --------------------------------------------------------
    # Convert to NumPy
    # --------------------------------------------------------

    dense_cam = dense_cam.numpy()[0]

    efficient_cam = efficient_cam.numpy()[0]

    # --------------------------------------------------------
    # Resize
    # --------------------------------------------------------

    dense_cam = cv2.resize(
        dense_cam,
        (IMG_SIZE, IMG_SIZE)
    )

    efficient_cam = cv2.resize(
        efficient_cam,
        (IMG_SIZE, IMG_SIZE)
    )

    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    dense_max = np.max(
        dense_cam
    )

    efficient_max = np.max(
        efficient_cam
    )

    if dense_max > 0:

        dense_cam = (
            dense_cam /
            dense_max
        )

    if efficient_max > 0:

        efficient_cam = (
            efficient_cam /
            efficient_max
        )

    # --------------------------------------------------------
    # Hybrid fusion
    # --------------------------------------------------------

    hybrid_cam = (
        0.5 * dense_cam
        +
        0.5 * efficient_cam
    )

    hybrid_cam = np.maximum(
        hybrid_cam,
        0
    )

    hybrid_max = np.max(
        hybrid_cam
    )

    if hybrid_max > 0:

        hybrid_cam = (
            hybrid_cam /
            hybrid_max
        )

    return hybrid_cam


# ============================================================
# CREATE GRAD-CAM IMAGE
# ============================================================

def create_gradcam_image(
    original,
    cam
):

    original_resized = cv2.resize(
        original,
        (IMG_SIZE, IMG_SIZE)
    )

    heatmap = cv2.applyColorMap(
        np.uint8(
            cam * 255
        ),
        cv2.COLORMAP_JET
    )

    original_bgr = cv2.cvtColor(
        original_resized,
        cv2.COLOR_RGB2BGR
    )

    overlay = cv2.addWeighted(
        original_bgr,
        0.55,
        heatmap,
        0.45,
        0
    )

    overlay = cv2.cvtColor(
        overlay,
        cv2.COLOR_BGR2RGB
    )

    return overlay


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🫁 LungAI")

    st.caption(
        "RADIOLOGY IMAGING WORKSPACE"
    )

    st.divider()

    st.subheader(
        "WORKSPACE"
    )

    if st.button(
        "Dashboard",
        use_container_width=True
    ):

        st.session_state.page = "Dashboard"
        st.rerun()

    if st.button(
        "New Examination",
        use_container_width=True
    ):

        st.session_state.page = "New Examination"
        st.rerun()

    if st.button(
        "Patient Records",
        use_container_width=True
    ):

        st.session_state.page = "Patient Records"
        st.rerun()

    if st.button(
        "Reports",
        use_container_width=True
    ):

        st.session_state.page = "Reports"
        st.rerun()

    st.divider()

    st.subheader(
        "SYSTEM"
    )

    if st.button(
        "Model & System",
        use_container_width=True
    ):

        st.session_state.page = "Model & System"
        st.rerun()

    st.divider()

    if model is not None:

        st.success(
            "System Online"
        )

    else:

        st.error(
            "Model Not Found"
        )


# ============================================================
# TOP HEADER
# ============================================================

header_left, header_right = st.columns(
    [4, 1]
)

with header_left:

    st.title(
        "LungAI"
    )

    st.caption(
        "Radiology Imaging Workspace"
    )

with header_right:

    st.success(
        "SYSTEM ONLINE"
        if model is not None
        else "MODEL ERROR"
    )


st.divider()


# ============================================================
# DASHBOARD
# ============================================================

if st.session_state.page == "Dashboard":

    st.header(
        "Dashboard"
    )

    st.caption(
        "Overview of examinations processed in this workspace."
    )

    total = len(
        st.session_state.records
    )

    pending = sum(
        1
        for record in st.session_state.records
        if record["status"] == "Pending Review"
    )

    reviewed = sum(
        1
        for record in st.session_state.records
        if record["status"] == "Reviewed"
    )

    flagged = sum(
        1
        for record in st.session_state.records
        if record["flagged"]
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        st.metric(
            "Examinations",
            total,
            "Chest X-ray examinations"
        )

    with c2:

        st.metric(
            "Pending Review",
            pending,
            "Awaiting review"
        )

    with c3:

        st.metric(
            "Reviewed",
            reviewed,
            "Completed examinations"
        )

    with c4:

        st.metric(
            "Flagged Cases",
            flagged,
            "Requires attention"
        )

    st.divider()

    st.subheader(
        "Recent Examinations"
    )

    if not st.session_state.records:

        st.info(
            "No examinations have been saved yet."
        )

        if st.button(
            "Start New Examination",
            type="primary"
        ):

            st.session_state.page = "New Examination"
            st.rerun()

    else:

        for record in reversed(
            st.session_state.records[-5:]
        ):

            with st.container(
                border=True
            ):

                left, middle, right = st.columns(
                    [2, 2, 1]
                )

                with left:

                    st.write(
                        "**Patient**"
                    )

                    st.write(
                        record["patient_name"]
                    )

                with middle:

                    st.write(
                        "**Finding**"
                    )

                    st.write(
                        record["prediction"]
                    )

                with right:

                    st.write(
                        "**Confidence**"
                    )

                    st.write(
                        f"{record['confidence']:.2f}%"
                    )


# ============================================================
# NEW EXAMINATION
# ============================================================

elif st.session_state.page == "New Examination":

    st.header(
        "New Examination"
    )

    st.caption(
        "Upload a chest X-ray and review the generated examination finding."
    )

    if model is None:

        st.error(
            "The Hybrid model could not be found."
        )

        st.code(
            MODEL_PATH
        )

        st.stop()

    patient_col1, patient_col2 = st.columns(2)

    with patient_col1:

        patient_name = st.text_input(
            "Patient Name",
            placeholder="Enter patient name"
        )

    with patient_col2:

        patient_id = st.text_input(
            "Patient ID",
            placeholder="Enter patient ID"
        )

    st.subheader(
        "Chest X-ray"
    )

    uploaded_file = st.file_uploader(
        "Upload chest X-ray image",
        type=[
            "png",
            "jpg",
            "jpeg"
        ]
    )

    if uploaded_file is not None:

        image, original, image_array = prepare_image(
            uploaded_file
        )

        image_col, information_col = st.columns(
            [1.2, 0.8]
        )

        with image_col:

            st.image(
                image,
                caption="Uploaded Chest X-ray",
                use_container_width=True
            )

        with information_col:

            st.info(
                "Image uploaded successfully."
            )

            st.write(
                "**Input size:** 224 × 224"
            )

            st.write(
                "**Image type:** Chest X-ray"
            )

            st.write(
                "**Classification:** 4 categories"
            )

            st.write(
                "**Visual explanation:** Hybrid Grad-CAM"
            )

        st.divider()

        if st.button(
            "Run Examination",
            type="primary",
            use_container_width=True
        ):

            with st.spinner(
                "Analyzing chest X-ray..."
            ):

                (
                    prediction,
                    predicted_index,
                    confidence
                ) = predict_image(
                    image_array
                )

                predicted_class = CLASS_NAMES[
                    predicted_index
                ]

                cam = make_hybrid_gradcam(
                    image_array,
                    predicted_index
                )

                overlay = create_gradcam_image(
                    original,
                    cam
                )

            st.session_state.current_result = {

                "patient_name":
                    patient_name
                    if patient_name
                    else "Unnamed Patient",

                "patient_id":
                    patient_id
                    if patient_id
                    else "Not provided",

                "prediction":
                    predicted_class,

                "confidence":
                    confidence,

                "probabilities":
                    prediction,

                "original":
                    image,

                "overlay":
                    overlay,

                "timestamp":
                    datetime.now().strftime(
                        "%d %b %Y, %I:%M %p"
                    )
            }

            st.success(
                "Examination completed successfully."
            )

    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    result = st.session_state.current_result

    if result is not None:

        st.divider()

        st.header(
            "Examination Result"
        )

        r1, r2, r3 = st.columns(3)

        with r1:

            st.metric(
                "Examination Finding",
                result["prediction"]
            )

        with r2:

            st.metric(
                "Model Confidence",
                f"{result['confidence']:.2f}%"
            )

        with r3:

            if result["confidence"] >= 90:

                st.success(
                    "High Confidence"
                )

            elif result["confidence"] >= 70:

                st.warning(
                    "Moderate Confidence"
                )

            else:

                st.error(
                    "Low Confidence"
                )

        st.subheader(
            "Class Distribution"
        )

        for index, class_name in enumerate(
            CLASS_NAMES
        ):

            probability = (
                float(
                    result["probabilities"][index]
                )
                * 100
            )

            st.progress(
                probability / 100,
                text=(
                    f"{class_name}: "
                    f"{probability:.2f}%"
                )
            )

        st.subheader(
            "Visual Review"
        )

        image1, image2 = st.columns(2)

        with image1:

            st.image(
                result["original"],
                caption="Original X-ray",
                use_container_width=True
            )

        with image2:

            st.image(
                result["overlay"],
                caption="Hybrid Grad-CAM",
                use_container_width=True
            )

        st.info(
            "The highlighted regions represent image areas "
            "that contributed to the model's prediction."
        )

        st.subheader(
            "Examination Actions"
        )

        action1, action2, action3 = st.columns(3)

        with action1:

            if st.button(
                "Save Examination",
                type="primary",
                use_container_width=True
            ):

                record = {

                    "patient_name":
                        result["patient_name"],

                    "patient_id":
                        result["patient_id"],

                    "prediction":
                        result["prediction"],

                    "confidence":
                        result["confidence"],

                    "date":
                        result["timestamp"],

                    "status":
                        "Pending Review",

                    "flagged":
                        result["confidence"] < 70
                }

                st.session_state.records.append(
                    record
                )

                st.success(
                    "Examination saved."
                )

        with action2:

            report = (
                "LUNGAI EXAMINATION REPORT\n"
                "=========================\n\n"
                f"Patient Name: {result['patient_name']}\n"
                f"Patient ID: {result['patient_id']}\n"
                f"Date: {result['timestamp']}\n\n"
                "MODEL FINDING\n"
                "-------------\n"
                f"Predicted Class: {result['prediction']}\n"
                f"Confidence: {result['confidence']:.2f}%\n\n"
                "CLASS DISTRIBUTION\n"
                "------------------\n"
            )

            for index, class_name in enumerate(
                CLASS_NAMES
            ):

                probability = (
                    float(
                        result["probabilities"][index]
                    )
                    * 100
                )

                report += (
                    f"{class_name}: "
                    f"{probability:.2f}%\n"
                )

            report += (
                "\n\n"
                "This application is an academic/research "
                "prototype. Results require qualified clinical "
                "review and should not be treated as a standalone "
                "medical diagnosis."
            )

            st.download_button(
                "Download Report",
                report,
                file_name="lungai_report.txt",
                mime="text/plain",
                use_container_width=True
            )

        with action3:

            if st.button(
                "Clear Examination",
                use_container_width=True
            ):

                st.session_state.current_result = None
                st.rerun()


# ============================================================
# PATIENT RECORDS
# ============================================================

elif st.session_state.page == "Patient Records":

    st.header(
        "Patient Records"
    )

    st.caption(
        "Examinations saved during this application session."
    )

    if not st.session_state.records:

        st.info(
            "No patient records available."
        )

    else:

        for record in reversed(
            st.session_state.records
        ):

            with st.container(
                border=True
            ):

                c1, c2, c3, c4 = st.columns(4)

                with c1:

                    st.write(
                        "**Patient**"
                    )

                    st.write(
                        record["patient_name"]
                    )

                with c2:

                    st.write(
                        "**Patient ID**"
                    )

                    st.write(
                        record["patient_id"]
                    )

                with c3:

                    st.write(
                        "**Finding**"
                    )

                    st.write(
                        record["prediction"]
                    )

                with c4:

                    st.write(
                        "**Confidence**"
                    )

                    st.write(
                        f"{record['confidence']:.2f}%"
                    )


# ============================================================
# REPORTS
# ============================================================

elif st.session_state.page == "Reports":

    st.header(
        "Reports"
    )

    st.caption(
        "Review saved examination summaries."
    )

    if not st.session_state.records:

        st.info(
            "No reports available."
        )

    else:

        for record in reversed(
            st.session_state.records
        ):

            with st.container(
                border=True
            ):

                st.subheader(
                    "Chest X-ray Examination Report"
                )

                st.write(
                    f"**Patient:** "
                    f"{record['patient_name']}"
                )

                st.write(
                    f"**Patient ID:** "
                    f"{record['patient_id']}"
                )

                st.write(
                    f"**Date:** "
                    f"{record['date']}"
                )

                st.write(
                    f"**Finding:** "
                    f"{record['prediction']}"
                )

                st.write(
                    f"**Confidence:** "
                    f"{record['confidence']:.2f}%"
                )


# ============================================================
# MODEL & SYSTEM
# ============================================================

elif st.session_state.page == "Model & System":

    st.header(
        "Model & System"
    )

    st.caption(
        "Technical information about the examination system."
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        st.metric(
            "Architecture",
            "Hybrid"
        )

        st.caption(
            "DenseNet121 + EfficientNetB0"
        )

    with c2:

        st.metric(
            "Input",
            "224 × 224"
        )

        st.caption(
            "RGB chest X-ray"
        )

    with c3:

        st.metric(
            "Classes",
            "4"
        )

        st.caption(
            "Chest X-ray categories"
        )

    with c4:

        st.metric(
            "Validation Accuracy",
            "88.92%"
        )

        st.caption(
            "Hybrid model"
        )

    st.divider()

    st.subheader(
        "Hybrid Classification Model"
    )

    st.write(
        """
        The examination system combines DenseNet121 and
        EfficientNetB0 feature representations. Their
        extracted features are fused before classification.
        """
    )

    model_col1, model_col2 = st.columns(2)

    with model_col1:

        st.write(
            "**DenseNet121 target layer**"
        )

        st.code(
            "conv5_block16_concat"
        )

        st.write(
            "**EfficientNetB0 target layer**"
        )

        st.code(
            "top_activation"
        )

    with model_col2:

        st.write(
            "**Output classes**"
        )

        for class_name in CLASS_NAMES:

            st.write(
                f"• {class_name}"
            )

    st.divider()

    st.subheader(
        "Visual Explanation"
    )

    st.write(
        """
        Hybrid Grad-CAM combines activation information from
        both feature-extraction branches to highlight regions
        that contributed to the predicted class.
        """
    )

    st.divider()

    st.subheader(
        "Validation Performance"
    )

    st.metric(
        "Hybrid Validation Accuracy",
        "88.92%"
    )

    st.write(
        "Validation set: 4,232 chest X-ray images."
    )

    st.warning(
        "This application is an academic/research prototype. "
        "The generated result should not be used as a standalone "
        "medical diagnosis. Final interpretation requires "
        "qualified clinical review."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "LungAI • Radiology Imaging Workspace • "
    "Hybrid DenseNet121 + EfficientNetB0 • "
    "Academic / Research Prototype"
)