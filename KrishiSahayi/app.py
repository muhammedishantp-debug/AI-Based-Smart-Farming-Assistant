
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from utils.translations import T
from utils.disease_advice import ADVICE


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE = Path(__file__).parent
MODELS = BASE / "models"

LEAF_MODELS = Path(r"D:\KrishiSahayi_Data\models")

st.set_page_config(
    page_title="KrishiSahayi",
    page_icon="🌱",
    layout="wide"
)


# --------------------------------------------------
# SESSION AND LANGUAGE
# --------------------------------------------------

if "language" not in st.session_state:
    st.session_state.language = "English"

with st.sidebar:
    st.title("🌱 KrishiSahayi")
    st.caption("AI-Based Smart Farming Assistant for Kerala")

    st.session_state.language = st.radio(
        "Language / ഭാഷ",
        ["English", "Malayalam"],
        index=0 if st.session_state.language == "English" else 1
    )

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Crop recommendation",
            "Leaf disease detection",
            "About"
        ]
    )

lang = st.session_state.language


def tr(key):
    return T[lang].get(key, T["English"].get(key, key))


# --------------------------------------------------
# CROP RECOMMENDATION MODEL
# --------------------------------------------------

@st.cache_resource
def load_crop_model():
    path = MODELS / "crop_model.joblib"

    if path.exists():
        return joblib.load(path)

    return None


# --------------------------------------------------
# LEAF DISEASE MODELS
# --------------------------------------------------

@st.cache_resource
def load_leaf_model(crop):

    path = LEAF_MODELS / crop / f"{crop}_model.keras"

    if not path.exists():
        return None

    import tensorflow as tf

    return tf.keras.models.load_model(path)


@st.cache_data
def load_leaf_labels(crop):

    path = LEAF_MODELS / crop / "class_names.json"

    if not path.exists():
        return None

    return json.loads(
        path.read_text(encoding="utf-8")
    )


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.title(tr("welcome"))
    st.write(tr("intro"))

    a, b = st.columns(2)

    with a:
        st.subheader("🌾 " + tr("crop_title"))
        st.write(tr("crop_desc"))

    with b:
        st.subheader("🍃 " + tr("leaf_title"))
        st.write(tr("leaf_desc"))


# --------------------------------------------------
# CROP RECOMMENDATION
# --------------------------------------------------

elif page == "Crop recommendation":

    st.title("🌾 " + tr("crop_title"))

    st.write(
        "Enter your soil and environmental measurements "
        "to discover suitable crops."
    )

    with st.form("crop_form"):

        st.subheader("Soil Nutrients")

        c1, c2, c3 = st.columns(3)

        with c1:
            n = st.number_input(
                "Nitrogen (N)", 0.0, 300.0, 90.0
            )

        with c2:
            p = st.number_input(
                "Phosphorus (P)", 0.0, 300.0, 42.0
            )

        with c3:
            k = st.number_input(
                "Potassium (K)", 0.0, 300.0, 43.0
            )

        st.subheader("Environmental Conditions")

        c4, c5, c6, c7 = st.columns(4)

        with c4:
            temp = st.number_input(
                "Temperature (°C)", -10.0, 60.0, 25.0
            )

        with c5:
            humidity = st.number_input(
                "Humidity (%)", 0.0, 100.0, 80.0
            )

        with c6:
            ph = st.number_input(
                "Soil pH", 3.0, 10.0, 6.5
            )

        with c7:
            rainfall = st.number_input(
                "Rainfall (mm)", 0.0, 5000.0, 100.0
            )

        submitted = st.form_submit_button(
            "🌱 Recommend Crops",
            use_container_width=True
        )

    if submitted:

        model = load_crop_model()

        if model is None:
            st.error("Crop model not found. Train the model first.")

        else:

            try:
                input_data = pd.DataFrame(
                    [[n, p, k, temp, humidity, ph, rainfall]],
                    columns=[
                        "N", "P", "K",
                        "temperature", "humidity",
                        "ph", "rainfall"
                    ]
                )

                probabilities = model.predict_proba(input_data)[0]
                classes = model.classes_

                order = np.argsort(probabilities)[::-1][:3]

                st.divider()
                st.subheader("🌾 Top 3 Recommended Crops")

                for rank, idx in enumerate(order, start=1):

                    crop_name = classes[idx]
                    confidence = probabilities[idx] * 100

                    st.markdown(
                        f"### {rank}. {crop_name.title()}"
                    )

                    st.progress(float(probabilities[idx]))

                    st.write(
                        f"Model score: **{confidence:.2f}%**"
                    )

                st.info(
                    "These are model-based recommendations, "
                    "not guarantees of crop suitability or yield. "
                    "Verify soil conditions and local farming advice."
                )

            except Exception as exc:
                st.error(f"Prediction error: {exc}")


# --------------------------------------------------
# LEAF DISEASE DETECTION
# --------------------------------------------------

elif page == "Leaf disease detection":

    st.title("🍃 " + tr("leaf_title"))

    st.write(
        "Upload a clear photograph of a Banana or Rice leaf "
        "to check its condition."
    )

    crop_choice = st.selectbox(
        tr("select_crop"),
        ["Banana", "Rice"]
    )

    crop = crop_choice.lower()

    uploaded = st.file_uploader(
        tr("upload"),
        type=["jpg", "jpeg", "png"]
    )

    if uploaded:

        try:
            image = Image.open(uploaded).convert("RGB")

            st.image(
                image,
                caption=f"Uploaded {crop_choice} leaf",
                use_container_width=True
            )

            if st.button(
                tr("analyse"),
                type="primary"
            ):

                with st.spinner("Analyzing leaf image..."):

                    model = load_leaf_model(crop)
                    labels = load_leaf_labels(crop)

                    if model is None:
                        st.error(
                            f"{crop_choice} model not found. "
                            "Please check the model folder."
                        )

                    elif labels is None:
                        st.error(
                            f"{crop_choice} class_names.json not found."
                        )

                    else:

                        # Same preprocessing used during training
                        import tensorflow as tf

                        resized = image.resize((224, 224))

                        arr = np.asarray(
                            resized,
                            dtype=np.float32
                        )

                        arr = tf.keras.applications.mobilenet_v2.preprocess_input(
                            arr
                        )

                        arr = np.expand_dims(arr, axis=0)

                        predictions = model.predict(
                            arr,
                            verbose=0
                        )[0]

                        if len(predictions) != len(labels):
                            st.error(
                                "The number of model outputs does not "
                                "match the saved class labels."
                            )

                        else:

                            idx = int(np.argmax(predictions))
                            confidence = float(predictions[idx])

                            st.divider()
                            st.subheader("🔍 Analysis Result")

                            if confidence < 0.60:

                                st.warning(
                                    "The model is not sufficiently "
                                    "confident about this image."
                                )

                                st.info(
                                    "Please upload a clearer photograph "
                                    "with the leaf fully visible."
                                )

                            else:

                                disease = labels[idx]

                                display_name = (
                                    disease.replace("_", " ")
                                    .replace("___", " - ")
                                    .strip()
                                    .title()
                                )

                                st.success(
                                    f"Prediction: {display_name}"
                                )

                                st.metric(
                                    "Model confidence",
                                    f"{confidence * 100:.2f}%"
                                )

                                st.progress(confidence)

                                # Disease advice
                                advice_data = ADVICE.get(
                                    lang,
                                    ADVICE.get("English", {})
                                )

                                info = advice_data.get(disease, {})

                                if info:

                                    st.subheader("🌿 Disease Information")

                                    st.write(
                                        "**" + tr("symptoms") + ":** "
                                        + info.get("symptoms", "")
                                    )

                                    st.write(
                                        "**" + tr("advice") + ":** "
                                        + info.get("advice", "")
                                    )

                                else:

                                    st.info(
                                        "Disease prediction completed. "
                                        "Reviewed disease-specific advice "
                                        "is not available for this class yet."
                                    )

                                st.warning(
                                    tr("officer_warning")
                                )

        except Exception as exc:

            st.error(
                f"Image processing error: {exc}"
            )


# --------------------------------------------------
# ABOUT PAGE
# --------------------------------------------------

elif page == "About":

    st.title(tr("about"))

    st.write(tr("about_text"))

    st.markdown("""
    - Crop recommendation: Machine Learning classification.
    - Leaf disease detection: TensorFlow and MobileNetV2.
    - Supported leaf crops: Banana and Rice.
    - Data processing: Pandas and NumPy.
    - Interface: Streamlit.
    """)

    st.info(
        "This application is an educational decision-support "
        "tool and is not a substitute for agricultural experts."
    )
