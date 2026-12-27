"""lungxai.py - shared preprocessing, CNN ensemble, YOLO features, stacker and Grad-CAM.
Research prototype, not for clinical use."""
import os
import numpy as np, cv2, joblib
import tensorflow as tf
from tensorflow import keras

CLASS_NAMES = ['Bengin cases', 'Malignant cases', 'Normal cases']   # training order (alphabetical folders)
DISPLAY_NAMES = ['Benign', 'Malignant', 'Normal']
MAL = 1
LAYER = 'top_activation'


def body_hull(bgr):
    """Convex hull of the body (largest bright blob, table split off). None on failure."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.medianBlur(gray, 5)
    thr, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = (g > thr).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < 0.08 * gray.size:
        return None
    pts = np.column_stack(np.where(lab == i))[:, ::-1].astype(np.int32)
    return cv2.convexHull(pts)


def body_crop(bgr, hull, margin=0.03, out=224):
    mask = np.zeros(bgr.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    masked = bgr.copy(); masked[mask == 0] = 0
    x, y, w, h = cv2.boundingRect(hull)
    side = int(max(w, h) * (1 + 2 * margin))
    cy, cx = y + h // 2, x + w // 2
    padded = cv2.copyMakeBorder(masked, side, side, side, side, cv2.BORDER_CONSTANT, value=0)
    ya, xa = cy + side - side // 2, cx + side - side // 2
    return cv2.resize(padded[ya:ya + side, xa:xa + side], (out, out), interpolation=cv2.INTER_AREA)


def load_image(path):
    """Image file -> (224x224 RGB for the CNNs, 640x640 BGR for YOLO, body_found)."""
    bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)   # also works with non-ASCII paths
    if bgr is None:
        raise ValueError(f"Cannot read image: {path}")
    hull = body_hull(bgr)
    ok = hull is not None
    if ok:
        c224, c640 = body_crop(bgr, hull, out=224), body_crop(bgr, hull, out=640)
    else:
        c224 = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA)
        c640 = cv2.resize(bgr, (640, 640), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(c224, cv2.COLOR_BGR2RGB), c640, ok


def preprocess(path):                          # kept for older notebooks
    rgb, _, ok = load_image(path)
    return rgb, ok


def overlay(rgb, cam, alpha=0.45):
    import matplotlib.pyplot as plt
    heat = plt.get_cmap('jet')(cam)[..., :3]
    return np.clip((1 - alpha) * rgb / 255.0 + alpha * heat, 0, 1)


class LungXAI:
    def __init__(self, model_dir):
        from ultralytics import YOLO
        self.stacker = joblib.load(os.path.join(model_dir, 'stacker.joblib'))
        self.det = YOLO(os.path.join(model_dir, 'yolo_nodule_best.pt'))
        self.gms = []
        for i in range(5):
            m = keras.models.load_model(os.path.join(model_dir, f'fold{i}.keras'), compile=False)
            m.layers[-1].activation = keras.activations.linear      # output logits; softmax applied by hand
            self.gms.append(keras.Model(m.input, [m.get_layer(LAYER).output, m.output]))

    def cnn_probs(self, rgb):
        """(5, 3) softmax probabilities, one row per fold model."""
        x = tf.convert_to_tensor(rgb[None].astype('float32'))
        return np.array([tf.nn.softmax(gm([x], training=False)[1][0]).numpy() for gm in self.gms])

    def yolo(self, bgr640):
        """-> (3 stacker features, confidences, normalised xyxy boxes), exactly as in the evaluation."""
        r = self.det.predict([bgr640], conf=0.05, imgsz=640, verbose=False)[0]
        conf, xy = r.boxes.conf.cpu().numpy(), r.boxes.xyxyn.cpu().numpy()
        if len(conf) == 0:
            return np.zeros(3), conf, xy
        area = (xy[:, 2] - xy[:, 0]) * (xy[:, 3] - xy[:, 1])
        return np.array([conf.max(), float((conf >= 0.25).sum()), float(np.sqrt(area.max()))]), conf, xy

    def stacked(self, cnn, feats):
        """Stacker applied to each fold model's output separately, then averaged."""
        X = np.c_[np.log(np.clip(cnn, 1e-4, 1)), np.tile(feats, (len(cnn), 1))]
        per = self.stacker.predict_proba(X)
        return per.mean(axis=0), per

    def analyze(self, path):
        rgb, bgr640, ok = load_image(path)
        feats, conf, xy = self.yolo(bgr640)
        cnn = self.cnn_probs(rgb)
        probs, per = self.stacked(cnn, feats)
        return {'rgb': rgb, 'bgr640': bgr640, 'body_found': ok, 'yolo_feats': feats, 'yolo_conf': conf,
                'yolo_boxes': xy, 'cnn': cnn, 'per_model': per, 'probs': probs,
                'pred': int(probs.argmax()), 'votes': np.bincount(per.argmax(axis=1), minlength=3)}

    def gradcam(self, rgb, cls=MAL):
        """Grad-CAM from the CNN ensemble (not from the stacker or YOLO), 224x224 in [0, 1]."""
        x = tf.convert_to_tensor(rgb[None].astype('float32'))
        cams = []
        for gm in self.gms:
            with tf.GradientTape() as tape:
                conv, logits = gm([x], training=False)
                score = logits[0, cls]
            g = tape.gradient(score, conv)
            w = tf.reduce_mean(g, axis=(1, 2), keepdims=True)
            cam = tf.nn.relu(tf.reduce_sum(w * conv, axis=-1))[0]
            cam = tf.image.resize(cam[..., None], (224, 224)).numpy()[..., 0]
            if cam.max() > 0:
                cams.append(cam / cam.max())
        if not cams:
            return np.zeros((224, 224), 'float32')
        m = np.mean(cams, axis=0)
        return (m / (m.max() + 1e-8)).astype('float32')
