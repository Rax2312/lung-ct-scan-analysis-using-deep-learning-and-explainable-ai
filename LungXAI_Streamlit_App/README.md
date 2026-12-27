# Lung CT Research Explorer (Streamlit)

A research/demo interface for the verified `lung_xai/bundle` inference artifacts. It uses the existing five-fold 224×224 CNN ensemble, YOLO detector, six-feature stacker and CNN Grad-CAM. It does not train or modify any model.

## Folder layout

```text
lungxai_streamlit_app/
├── app.py
├── requirements.txt
├── README.md
└── bundle/
    ├── fold0.keras
    ├── fold1.keras
    ├── fold2.keras
    ├── fold3.keras
    ├── fold4.keras
    ├── lungxai.py
    ├── stacker.joblib
    ├── stacker_meta.json
    ├── versions.json
    └── yolo_nodule_best.pt
```

Copy the **contents** of your verified Google Drive `lung_xai/bundle/` folder into this app's `bundle/` directory. Keep `lungxai.py` unchanged; the app imports it directly.

## Run locally

Use a Python environment compatible with TensorFlow 2.21.0 and the saved model artifacts. Then:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run loads all five CNN models and YOLO weights and may take some time. The app caches the loaded inference engine for the session.

## Notes

- Input: one PNG/JPG/JPEG CT image.
- CNN input: 224×224 RGB body crop (or the bundle's documented resize fallback).
- YOLO input: 640×640 BGR body crop (or the same fallback).
- Stacker: the six features and order defined in `stacker_meta.json`.
- Grad-CAM: CNN ensemble, malignant class index 1; it is not a visualization of the stacker or YOLO.
- This is a research prototype, not a medical device or diagnostic system.
