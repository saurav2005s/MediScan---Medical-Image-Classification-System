import io
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
from src.utils import IMG_SIZE, CLASS_NAMES, get_preprocess

st.set_page_config(page_title="MediScan", page_icon="🩻", layout="wide")

st.title("🩻 MediScan")
st.caption("Medical Image Classification — Educational Prototype")

st.warning(
    "Not for clinical diagnosis. This application is a research/education prototype "
    "and must not replace a qualified medical professional."
)

@st.cache_resource
def load_model(model_path):
    return tf.keras.models.load_model(model_path)

def prepare_image(uploaded, model_name):
    raw = uploaded.read()
    name = uploaded.name.lower()
    if name.endswith(".dcm"):
        try:
            import pydicom
            ds = pydicom.dcmread(io.BytesIO(raw))
            arr = ds.pixel_array.astype(np.float32)
            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            image = Image.fromarray(arr.astype(np.uint8))
        except Exception as e:
            raise ValueError(f"DICOM could not be read: {e}")
    else:
        image = Image.open(io.BytesIO(raw)).convert("RGB")

    display = image.copy()
    image = image.resize(IMG_SIZE).convert("RGB")
    arr = np.asarray(image).astype("float32")
    arr = get_preprocess(model_name)(np.expand_dims(arr, 0))
    return display, arr

def predict(model, x):
    p = float(model.predict(x, verbose=0)[0][0])
    idx = 1 if p >= 0.5 else 0
    confidence = p if idx == 1 else 1 - p
    return CLASS_NAMES[idx], confidence, p

def make_gradcam(model, x, display):
    # Find the last Conv2D layer, including nested application layers.
    target = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            target = layer
            break
        if hasattr(layer, "layers"):
            for sub in reversed(layer.layers):
                if isinstance(sub, tf.keras.layers.Conv2D):
                    target = sub
                    break
        if target is not None:
            break
    if target is None:
        return None

    grad_model = tf.keras.models.Model(model.inputs, [target.output, model.output])
    with tf.GradientTape() as tape:
        conv, pred = grad_model(x)
        loss = pred[:, 0]
    grads = tape.gradient(loss, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.reduce_sum(conv[0] * weights[0], axis=-1)
    cam = tf.maximum(cam, 0)
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], IMG_SIZE).numpy().squeeze()
    cam = np.uint8(255 * cam)

    import cv2
    base = np.asarray(display.resize(IMG_SIZE).convert("RGB"))
    heat = cv2.applyColorMap(cam, cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(base, 0.60, heat, 0.40, 0)

model_options = {
    "ResNet50": "models/resnet50_best.keras",
    "EfficientNetB0": "models/efficientnetb0_best.keras",
}
available = {k: v for k, v in model_options.items() if Path(v).exists()}

if not available:
    st.error("No trained model found. Train at least one model first.")
    st.code("python src/train.py --model resnet50 --epochs 15")
    st.stop()

model_label = st.sidebar.selectbox("Model", list(available.keys()))
model_path = available[model_label]
model_name = model_label.lower().replace("efficientnetb0", "efficientnetb0")
model = load_model(model_path)

tab1, tab2, tab3 = st.tabs(["Single Prediction", "Batch Prediction", "Model Metrics"])

with tab1:
    uploaded = st.file_uploader(
        "Upload a chest X-ray", type=["jpg", "jpeg", "png", "webp", "dcm"]
    )
    if uploaded:
        display, x = prepare_image(uploaded, model_name)
        label, confidence, probability = predict(model, x)

        c1, c2 = st.columns(2)
        with c1:
            st.image(display, caption="Input image", use_container_width=True)
        with c2:
            st.metric("Prediction", label)
            st.metric("Confidence", f"{confidence*100:.2f}%")
            st.progress(float(confidence))

        if st.button("Generate Grad-CAM"):
            cam = make_gradcam(model, x, display)
            if cam is not None:
                st.image(cam, caption="Grad-CAM decision-region visualization", use_container_width=True)
            else:
                st.info("Grad-CAM layer could not be located.")

with tab2:
    uploads = st.file_uploader(
        "Upload multiple images", type=["jpg", "jpeg", "png", "webp", "dcm"],
        accept_multiple_files=True
    )
    if uploads:
        rows = []
        for f in uploads:
            try:
                _, x = prepare_image(f, model_name)
                label, confidence, probability = predict(model, x)
                rows.append({
                    "filename": f.name,
                    "prediction": label,
                    "confidence": round(confidence, 4),
                })
            except Exception as e:
                rows.append({"filename": f.name, "prediction": "ERROR", "confidence": str(e)})
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)
        st.download_button(
            "Download results as CSV",
            df.to_csv(index=False).encode("utf-8"),
            "mediscan_predictions.csv",
            "text/csv"
        )

with tab3:
    st.subheader("Evaluation results")
    metrics_file = Path("reports/metrics.json")
    report_file = Path("reports/classification_report.csv")
    cm_file = Path("reports/confusion_matrix.png")
    roc_file = Path("reports/roc_curve.png")

    if metrics_file.exists():
        st.json(__import__("json").loads(metrics_file.read_text()))
    if report_file.exists():
        st.dataframe(pd.read_csv(report_file), use_container_width=True)
    cols = st.columns(2)
    if cm_file.exists():
        cols[0].image(str(cm_file), caption="Confusion Matrix")
    if roc_file.exists():
        cols[1].image(str(roc_file), caption="ROC Curve")

st.sidebar.markdown("---")
st.sidebar.info(
    "Dataset: public chest X-ray dataset. "
    "Use only for educational/research purposes."
)
