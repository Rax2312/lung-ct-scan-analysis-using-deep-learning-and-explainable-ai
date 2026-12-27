from pathlib import Path
import tempfile

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from lungxai import LungXAI, overlay

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "bundle"
CLASS_LABELS = ["Benign", "Malignant", "Normal"]

st.set_page_config(
    page_title="Lung CT Research Explorer",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .main .block-container {max-width: 1320px; padding-top: 2rem; padding-bottom: 3rem;}
      .hero {padding: 1.35rem 1.5rem; border: 1px solid rgba(128,128,128,.25); border-radius: 18px; margin-bottom: 1.2rem;}
      .muted {opacity: .72; font-size: .92rem;}
      .metric-card {padding: 1rem; border: 1px solid rgba(128,128,128,.25); border-radius: 14px;}
      .metric-label {font-size: .86rem; opacity: .72;}
      .metric-value {font-size: 1.55rem; font-weight: 700; margin-top: .25rem;}
      div[data-testid="stAlert"] {border-radius: 12px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading CNN ensemble, YOLO detector and stacker…")
def load_engine(model_dir: str):
    return LungXAI(model_dir)


def draw_yolo_boxes(bgr: np.ndarray, boxes: np.ndarray, confidences: np.ndarray) -> np.ndarray:
    canvas = bgr.copy()
    h, w = canvas.shape[:2]
    for box, conf in zip(boxes, confidences):
        x1, y1, x2, y2 = box
        p1 = (int(round(x1 * w)), int(round(y1 * h)))
        p2 = (int(round(x2 * w)), int(round(y2 * h)))
        cv2.rectangle(canvas, p1, p2, (40, 220, 90), 2)
        cv2.putText(canvas, f"candidate {conf:.2f}", (p1[0], max(20, p1[1] - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 220, 90), 1, cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def pct(value: float) -> str:
    return f"{100.0 * float(value):.1f}%"


with st.sidebar:
    st.title("🫁 Lung CT Explorer")
    st.caption("Research prototype · 3-class image analysis")
    st.divider()
    st.markdown("**Model pipeline**")
    st.markdown("- 5-fold CNN ensemble (224 × 224)\n- YOLO candidate detector (640 × 640)\n- 6-feature logistic stacker")
    st.divider()
    st.markdown("**Input**")
    st.caption("Upload one CT image in PNG, JPG or JPEG format.")
    st.divider()
    st.caption("Model artifacts are loaded from the `bundle/` folder beside this app.")

st.markdown(
    """
    <div class="hero">
      <h1 style="margin:0 0 .35rem 0;">Lung CT Research Explorer</h1>
      <div class="muted">CNN ensemble · YOLO candidate features · stacked classification · Grad-CAM</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "Research/demo use only. This tool is not a medical device and does not diagnose, "
    "exclude or confirm cancer. Predictions, candidate boxes and Grad-CAM must not be "
    "used for clinical decisions. Consult a qualified radiologist for medical interpretation."
)

if not MODEL_DIR.is_dir():
    st.error("The model folder was not found. Place the verified model files in `bundle/` beside `app.py`.")
    st.stop()

required_files = [
    "fold0.keras", "fold1.keras", "fold2.keras", "fold3.keras", "fold4.keras",
    "stacker.joblib", "yolo_nodule_best.pt", "stacker_meta.json", "versions.json",
]
missing = [name for name in required_files if not (MODEL_DIR / name).is_file()]
if missing:
    st.error("Missing required bundle files: " + ", ".join(missing))
    st.stop()

uploaded = st.file_uploader("Upload a lung CT image", type=["png", "jpg", "jpeg"], accept_multiple_files=False)

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.subheader("Input image")
        st.image(image, use_container_width=True)
        st.caption(f"{image.width} × {image.height} pixels")
    with right:
        st.subheader("Run analysis")
        st.write("The uploaded image is processed using the preprocessing and inference implementation in the verified `lungxai.py` bundle.")
        run = st.button("Analyze image", type="primary", use_container_width=True)

    if run:
        try:
            with st.spinner("Running the five CNN folds, YOLO and stacker…"):
                engine = load_engine(str(MODEL_DIR))
                suffix = Path(uploaded.name).suffix.lower() or ".png"
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                    tmp.write(uploaded.getvalue())
                    temp_path = tmp.name
                try:
                    result = engine.analyze(temp_path)
                finally:
                    Path(temp_path).unlink(missing_ok=True)
                cam = engine.gradcam(result["rgb"], cls=1)

            st.divider()
            st.subheader("Stacked model output")
            pred_idx = int(result["pred"])
            probs = np.asarray(result["probs"], dtype=float)
            metric_cols = st.columns(3)
            for idx, col in enumerate(metric_cols):
                with col:
                    st.markdown(
                        f'<div class="metric-card"><div class="metric-label">{CLASS_LABELS[idx]}</div>'
                        f'<div class="metric-value">{pct(probs[idx])}</div></div>',
                        unsafe_allow_html=True,
                    )
            st.markdown("")
            st.info(f"Highest model score: **{CLASS_LABELS[pred_idx]}** ({pct(probs[pred_idx])}). This is a model output, not a diagnosis.")
            prob_table = {"Class": CLASS_LABELS, "Stacked score": [float(x) for x in probs]}
            st.dataframe(prob_table, use_container_width=True, hide_index=True)

            st.subheader("Model and image checks")
            c1, c2, c3 = st.columns(3)
            c1.metric("Body region detected", "Yes" if result["body_found"] else "No — fallback resize")
            c2.metric("YOLO candidates", int(len(result["yolo_conf"])))
            c3.metric("CNN fold agreement", f"{int(result['votes'][pred_idx])}/5")
            if not result["body_found"]:
                st.warning("The body-hull preprocessing step did not find a confident body region. The bundle used its documented full-image resize fallback.")

            tab1, tab2, tab3 = st.tabs(["Visual explanations", "CNN fold outputs", "YOLO features"])
            with tab1:
                a, b = st.columns(2, gap="large")
                with a:
                    st.markdown("**YOLO candidate boxes**")
                    st.image(draw_yolo_boxes(result["bgr640"], result["yolo_boxes"], result["yolo_conf"]), use_container_width=True)
                    st.caption("Boxes indicate detector candidates only; they do not establish malignancy.")
                with b:
                    st.markdown("**Malignant-class Grad-CAM**")
                    cam_rgb = overlay(result["rgb"], cam, alpha=0.45)
                    st.image(cam_rgb, use_container_width=True)
                    st.caption("Grad-CAM is generated from the CNN ensemble for class index 1 (Malignant), not from the stacker or YOLO.")
            with tab2:
                st.markdown("Each fold's CNN probabilities are passed separately through the stacker; the five stacked outputs are then averaged.")
                fold_rows = []
                for i, row in enumerate(np.asarray(result["per_model"])):
                    fold_rows.append({"Fold": f"Fold {i}", **{CLASS_LABELS[j]: float(row[j]) for j in range(3)}})
                st.dataframe(fold_rows, use_container_width=True, hide_index=True)
                cnn_rows = []
                for i, row in enumerate(np.asarray(result["cnn"])):
                    cnn_rows.append({"Fold": f"Fold {i}", **{f"CNN {CLASS_LABELS[j]}": float(row[j]) for j in range(3)}})
                st.markdown("**CNN-only probabilities before stacking**")
                st.dataframe(cnn_rows, use_container_width=True, hide_index=True)
            with tab3:
                feats = np.asarray(result["yolo_feats"], dtype=float)
                names = ["Maximum confidence", "Boxes with confidence ≥ 0.25", "√ maximum normalized box area"]
                st.dataframe([{"Feature": n, "Value": float(v)} for n, v in zip(names, feats)], use_container_width=True, hide_index=True)
                st.caption("The stacker receives these three detector features alongside the three log CNN probabilities.")

        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            st.exception(exc)
else:
    st.info("Upload a CT image to begin. No model inference runs until you click **Analyze image**.")

st.divider()
st.caption("Implementation note: the app calls the verified bundle's `LungXAI.analyze()` and `LungXAI.gradcam()` methods; it does not retrain or modify the saved models.")
