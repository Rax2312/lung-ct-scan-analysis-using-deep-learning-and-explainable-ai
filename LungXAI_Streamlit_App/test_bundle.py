
from pathlib import Path
import joblib
import tensorflow as tf
from tensorflow import keras
from ultralytics import YOLO

BUNDLE = Path(__file__).resolve().parent / "bundle"

print("\n=== TESTING LUNG XAI BUNDLE ===")

# 1. Load CNN models
for i in range(5):
    path = BUNDLE / f"fold{i}.keras"
    print(f"\nLoading Fold {i}...")
    
    model = keras.models.load_model(path, compile=False)
    print("Loaded successfully")
    print("Input:", model.input_shape)
    print("Output:", model.output_shape)
    print("Grad-CAM layer:", model.get_layer("top_activation").output.shape)

# 2. Load YOLO
print("\nLoading YOLO...")
detector = YOLO(str(BUNDLE / "yolo_nodule_best.pt"))
print("YOLO loaded successfully")

# 3. Load stacker
print("\nLoading stacker...")
stacker = joblib.load(BUNDLE / "stacker.joblib")
print("Stacker loaded successfully")
print("Classes:", stacker.classes_)
print("Expected features:", stacker.n_features_in_)

print("\n=== ALL MODEL ARTIFACTS LOADED ===")
