
from pathlib import Path
import numpy as np
from lungxai import LungXAI

ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "bundle"

# Sample CT image in the project folder.
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}

images = [
    p for p in ROOT.rglob("*")
    if p.suffix.lower() in IMAGE_EXTENSIONS
    and "bundle" not in p.parts
    and ".venv" not in p.parts
    and "venv" not in p.parts
]

if not images:
    raise FileNotFoundError(
        "No sample CT image found. Put one test CT image in a folder named samples."
    )

sample = images[0]
print("Testing image:", sample)

engine = LungXAI(str(BUNDLE))
result = engine.analyze(str(sample))

print("\n=== INFERENCE RESULTS ===")
print("Body region found:", result["body_found"])
print("CNN probabilities:\n", result["cnn"])
print("YOLO features:", result["yolo_feats"])
print("YOLO candidates:", len(result["yolo_conf"]))
print("Stacked probabilities:", result["probs"])
print("Prediction index:", result["pred"])
print("Fold votes:", result["votes"])

assert result["cnn"].shape == (5, 3)
assert result["per_model"].shape == (5, 3)
assert result["probs"].shape == (3,)
assert np.isclose(result["probs"].sum(), 1.0, atol=1e-5)

cam = engine.gradcam(result["rgb"], cls=1)

print("\nGrad-CAM shape:", cam.shape)
print("Grad-CAM range:", float(cam.min()), float(cam.max()))

assert cam.shape == (224, 224)
assert np.isfinite(cam).all()

print("\nSUCCESS: Complete inference pipeline executed.")
