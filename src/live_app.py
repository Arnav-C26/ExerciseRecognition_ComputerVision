# Interactive live exercise classifier: opens your webcam in a window and shows which exercise
# is being performed. 
#Every 0.1 seconds a frame is turned into features: a DINOv2 embedding for Approach 2 (GRU / LogReg), 
# or MediaPipe keypoints for Approach 1 (pose MLP).
# The last 32 samples (3.2 s) go through the selected model
# Window: camera feed and a prediction banner, a side panel with the probability of every exercise,
# a 10 s timeline of recent predictions, and clickable buttons.
# Usage:
# RUN IN THE ROOT OF FOLDER
# `python src/live_app.py`
# `python src/live_app.py --model gru` (DINOv2 + GRU)
# `python src/live_app.py --model mlp` (MediaPipe + MLP, needs models/pose_mlp.joblib)
# `python src/live_app.py --models gru,mlp` 
# `python src/live_app.py --skeleton`
# `python src/live_app.py --video data/sample/stu9_64.mp4` (test on a video file instead of the webcam)
# Controls: m = switch model, s = skeleton on/off, f = mirror on/off (webcam), r = reset, q = quit
# Needs at least one of: models/gru.pt (train_GRU.py), models/baseline_logreg.joblib (train_classifier.py),
# or models/pose_mlp.joblib (train_pose_mlp.py). The Model button switches between the models.
# The GRU / LogReg models read DINOv2 embeddings (torch + transformers) whilethe MLP reads MediaPipe keypoints

import os
import sys
import time
import argparse
import collections
import threading
import traceback
import urllib.request
import cv2
import numpy as np

# pose_features.py lives in src/
# We make it importable whether this file sits in the repo root or inside src/
_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TARGET_FPS = 10        
SMOOTHING = 0.7    
MIN_CONFIDENCE = 0.4    # the tool displays "not sure" if it's below the confidence minimum
STABLE_SAMPLES = 5   
TIMELINE_LEN = 100   
GRU_PATH = "models/gru.pt"
LOGREG_PATH = "models/baseline_logreg.joblib"
MLP_PATH = "models/pose_mlp.joblib"
POSE_MODEL_PATH = "data/models/pose_landmarker_full.task" 
POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_full/float16/latest/pose_landmarker_full.task")

WINDOW_NAME = "Exercise classifier"
MAX_W, MAX_H = 960, 540  # the camera view is scaled to fit inside these dimensions
PANEL_W = 330        
BAR_H = 70            
MIN_CONTENT_H = 560    
MODEL_LABELS = {"gru": "DINOv2 + GRU", "logreg": "DINOv2 + LogReg", "mlp": "MediaPipe + MLP"}
# what each model reads: "dino" = DINOv2 frame embeddings (384 numbers), "pose" = MediaPipe keypoints
KINDS = {"gru": "dino", "logreg": "dino", "mlp": "pose"}
FONT = cv2.FONT_HERSHEY_SIMPLEX
BG = (30, 30, 30)
CLASS_COLORS = [(255, 170, 60), (60, 170, 255), (90, 230, 120), (80, 80, 255),
                (255, 120, 220), (60, 230, 230), (200, 200, 90)]
# MediaPipe landmark connections
CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (15, 17), (15, 19), (15, 21), (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32),
]

# Each loader returns classes, window, predict. Predict takes the last `window` samples:
# an (window, 384) array of DINOv2 embeddings, or for the pose MLP, an (window, 33, 5) array of MediaPipe
# keypoints. It returns the probability of each exercise


def load_gru(path):
    import torch
    import torch.nn as nn

    class GRUClassifier(nn.Module):
        def __init__(self, input_size, hidden_size, num_classes):
            super().__init__()
            self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
            self.dropout = nn.Dropout(0.3)
            self.linear = nn.Linear(hidden_size, num_classes)

        def forward(self, x):
            _, h_n = self.gru(x)
            h = self.dropout(h_n[-1])
            return self.linear(h)

    ckpt = torch.load(path, map_location="cpu", weights_only=False) 
    classes, window = ckpt["classes"], ckpt["window"]
    mean, std = ckpt["mean"], ckpt["std"]
    model = GRUClassifier(384, ckpt["hidden"], len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    def predict(frames):
        x = (frames - mean) / std  # here, we standardize with the training mean/std
        x = torch.tensor(x[None], dtype=torch.float32)
        with torch.no_grad():
            return torch.softmax(model(x), dim=1)[0].numpy()

    return classes, window, predict

def load_logreg(path):
    import joblib
    saved = joblib.load(path)
    model, scaler, classes = saved["model"], saved["scaler"], saved["classes"]

    def predict(frames):
        # same pooling as train_classifier.py: mean + std of the frames -> 768 numbers
        x = np.concatenate([frames.mean(axis=0), frames.std(axis=0)])
        x = scaler.transform([x])
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            return model.predict_proba(x)[0]

# Approach 1: the shallow MLP trained on MediaPipe keypoints
def load_pose_mlp(path):
    import joblib
    from pose_features import window_features
    saved = joblib.load(path)
    model, mean, std = saved["model"], saved["mean"], saved["std"]
    classes, window = saved["classes"], saved["window"]

    def predict(frames):
        x = window_features(frames)
        if x is None:  # no person in (almost) all frames of the window
            return None
        return model.predict_proba([(x - mean) / std])[0]

    return classes, window, predict

# DINOv2 frame embedding, same as embed.py 
def make_embedder():
    import torch
    from transformers import AutoImageProcessor, AutoModel

    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    encoder = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()

    @torch.no_grad()
    def embed(frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB) 
        inputs = processor(images=rgb, return_tensors="pt").to(device)
        return encoder(**inputs).last_hidden_state[:, 0].cpu().numpy()[0]

    return embed


# Here, we create the classifier:

class LiveClassifier:
    def __init__(self, extractors, models, current, kinds):
        self.extractors = extractors
        self.models = models
        self.kinds = kinds
        self.current = current
        self.classes = models[current][0] 
        self.max_window = {k: max(m[1] for n, m in models.items() if kinds[n] == k) for k in set(kinds.values())}
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        with self.lock:
            # one buffer of recent samples for each input kind
            self.buffers = {k: collections.deque(maxlen=w) for k, w in self.max_window.items()}
            self.smooth = None                            
            self.timeline = collections.deque(maxlen=TIMELINE_LEN)   # best class per sample, -1 = not sure
            self.events = collections.deque(maxlen=8)              
            self.shown = None                                     
            self.cand, self.cand_n = None, 0                 
            self.latency = 0.0                               
            self.no_pose = False  # True while the pose model sees no subject

    def current_kind(self):
        with self.lock:
            return self.kinds[self.current]

    def switch_model(self):
        names = list(self.models)
        with self.lock:
            old_kind = self.kinds[self.current]
            self.current = names[(names.index(self.current) + 1) % len(names)]
            if self.kinds[self.current] != old_kind:
                self.buffers[self.kinds[self.current]].clear()  #samples from before the switch are out of date
            self.smooth = None  # don't blend probabilities from two different models
            self.no_pose = False
            self.timeline.clear()
            self.shown, self.cand, self.cand_n = None, None, 0
        return self.current

    # turn a frame into a sample, add it to the buffer, and update the prediction
    def push(self, frame, ts_ms=0):
        t0 = time.time()
        with self.lock:
            kind = self.kinds[self.current]
        sample = self.extractors[kind](frame, ts_ms) 
        with self.lock:
            if self.kinds[self.current] != kind:
                return
            buf = self.buffers[kind]
            buf.append(sample)
            _, window, predict = self.models[self.current]
            if len(buf) >= window:
                probs = predict(np.stack(list(buf)[-window:]))
                if probs is None:
                    # the pose model found no subject
                    self.no_pose = True
                    self.smooth = None
                    self.timeline.append(-1)
                    self.cand, self.cand_n = None, 0
                else:
                    self.no_pose = False
                    self.smooth = probs if self.smooth is None else SMOOTHING * self.smooth + (1 - SMOOTHING) * probs
                    self._update_history()
            self.latency = time.time() - t0

    def _update_history(self):
        best = int(np.argmax(self.smooth))
        sure = self.smooth[best] >= MIN_CONFIDENCE
        self.timeline.append(best if sure else -1)
        label = best if sure else None
        if label is not None and label != self.shown:
            if label == self.cand:
                self.cand_n += 1
            else:
                self.cand, self.cand_n = label, 1
            if self.cand_n >= STABLE_SAMPLES:
                self.shown = label
                self.events.append((time.time(), label))
                self.cand, self.cand_n = None, 0
        else:
            self.cand, self.cand_n = None, 0

    def snapshot(self):
        with self.lock:
            return {
                "current": self.current,
                "n": len(self.buffers[self.kinds[self.current]]),
                "window": self.models[self.current][1],
                "probs": None if self.smooth is None else self.smooth.copy(),
                "no_pose": self.no_pose,
                "timeline": list(self.timeline),
                "events": list(self.events),
                "latency": self.latency,
            }

# MediaPipe pose (Approach 1): the skeleton overlay along with the keypoints that the MLP reads

class PoseOverlay:
    def __init__(self):
        self.landmarker = None
        self.mp = None
        self.points = None  # (33, 2) landmark positions
        self.error = None
        self.last_ts = -1
        self.lock = threading.Lock()

    def _load(self):
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError:
            raise RuntimeError("MediaPipe is not installed: run  pip install mediapipe")
        if not os.path.exists(POSE_MODEL_PATH):
            os.makedirs(os.path.dirname(POSE_MODEL_PATH), exist_ok=True)
            print("downloading pose model...")
            urllib.request.urlretrieve(POSE_MODEL_URL, POSE_MODEL_PATH)
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=POSE_MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
        self.mp = mp
        self.landmarker = vision.PoseLandmarker.create_from_options(options)

    def ensure_loaded(self):
        if self.landmarker is None:
            self._load()

    # run MediaPipe on one frame. Remembers the skeleton for the overlay and returns the keypoints as
    # (33, 5) raw numbers
    def update(self, frame_bgr, ts_ms):
        none = np.full((33, 5), np.nan, dtype=np.float32)
        try:
            from pose_features import to_raw
            self.ensure_loaded()
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            ts_ms = max(ts_ms, self.last_ts + 1) 
            self.last_ts = ts_ms
            result = self.landmarker.detect_for_video(image, ts_ms)
            if result.pose_landmarks:
                kp = np.array([[l.x, l.y, l.z, l.visibility] for l in result.pose_landmarks[0]], dtype=np.float32)
                world = np.array([[l.x, l.y, l.z] for l in result.pose_world_landmarks[0]], dtype=np.float32)
                h, w = frame_bgr.shape[:2]
                raw, pts = to_raw(kp, world, (w, h)), kp[:, :2] 
            else:
                raw, pts = none, None
        except Exception as e:
            self.error = str(e)
            return none
        with self.lock:
            self.points = pts
        return raw

    def get_points(self):
        with self.lock:
            return self.points

    def clear(self):
        with self.lock:
            self.points = None


def draw_skeleton(img, points, mirrored):
    h, w = img.shape[:2]
    pts = [(int((1 - x if mirrored else x) * w), int(y * h)) for x, y in points]
    for a, b in CONNECTIONS:
        cv2.line(img, pts[a], pts[b], (0, 255, 0), 3, cv2.LINE_AA)
    for p in pts[11:]:  # skip the face points
        cv2.circle(img, p, 5, (0, 0, 255), -1, cv2.LINE_AA)

def color_of(i):
    return CLASS_COLORS[i % len(CLASS_COLORS)]

def put(img, text, org, scale=0.6, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


# the simple overlay (prediction banner + one bar per exercise on top of the frame)
def draw(frame, classes, probs, n_frames, window):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 60), (0, 0, 0), -1)
    cv2.rectangle(overlay, (0, h - 30 - 28 * len(classes)), (260, h), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)

    if probs is None:
        text, color = f"Collecting frames... {n_frames}/{window}", (200, 200, 200)
    else:
        best = int(np.argmax(probs))
        if probs[best] < MIN_CONFIDENCE:
            text, color = "Not sure", (0, 200, 255)
        else:
            text, color = f"{classes[best]}  {probs[best] * 100:.0f}%", (0, 255, 0)
    cv2.putText(frame, text, (15, 40), FONT, 1.0, color, 2)

    if probs is not None:
        for i, name in enumerate(classes):
            y = h - 20 - 28 * (len(classes) - 1 - i)
            cv2.rectangle(frame, (110, y - 14), (110 + int(probs[i] * 140), y), (0, 255, 0), -1)
            cv2.putText(frame, name[:9], (8, y - 2), FONT, 0.45, (255, 255, 255), 1)
    return frame

# build the entire window image: video + banner on the left, panel on the right, buttons at the bottom
def render(frame, snap, classes, ui):
    disp_h, disp_w = frame.shape[:2]
    content_h = max(disp_h, MIN_CONTENT_H)
    canvas = np.full((content_h + BAR_H, disp_w + PANEL_W, 3), BG, dtype=np.uint8)
    canvas[:disp_h, :disp_w] = frame

    probs = snap["probs"]
    best = None if probs is None else int(np.argmax(probs))
    sure = best is not None and probs[best] >= MIN_CONFIDENCE

    # prediction banner on top of the video
    canvas[:64, :disp_w] = (canvas[:64, :disp_w] * 0.4).astype(np.uint8)
    if snap.get("no_pose"):
        put(canvas, "No person detected", (16, 46), 1.2, (0, 140, 255), 2)
    elif probs is None:
        put(canvas, f"Collecting frames... {snap['n']}/{snap['window']}", (16, 42), 0.9, (210, 210, 210), 2)
        frac = min(snap["n"] / snap["window"], 1.0)
        cv2.rectangle(canvas, (0, 60), (int(disp_w * frac), 64), (0, 200, 255), -1)
    elif sure:
        put(canvas, f"{classes[best].replace('_', ' ')}  {probs[best] * 100:.0f}%", (16, 46), 1.2, color_of(best), 2)
    else:
        put(canvas, "Not sure", (16, 46), 1.2, (0, 200, 255), 2)
    put(canvas, f"{ui['fps']:.0f} fps | {snap['latency'] * 1000:.0f} ms/frame",
        (disp_w - 230, 24), 0.5, (200, 200, 200))

    if ui["notice"] and time.time() < ui["notice"][1]:
        put(canvas, ui["notice"][0][:95], (12, disp_h - 14), 0.55, (0, 220, 255))

    # side panel: one bar per exercise
    x0 = disp_w + 16
    def ptext(text, org, scale=0.5, color=(255, 255, 255)):
        cv2.putText(canvas, text, org, FONT, scale, color, 1, cv2.LINE_AA)

    ptext("EXERCISE CLASSIFIER", (x0, 34), 0.6, (200, 200, 200))
    ptext(f"Model: {MODEL_LABELS.get(snap['current'], snap['current'])}", (x0, 62), 0.6)
    for i, name in enumerate(classes):
        y = 110 + i * 34
        p = 0.0 if probs is None else float(probs[i])
        active = sure and i == best
        ptext(name.replace("_", " "), (x0, y), 0.5, (255, 255, 255) if active else (190, 190, 190))
        cv2.rectangle(canvas, (x0 + 118, y - 14), (x0 + 248, y + 2), (60, 60, 60), -1)
        cv2.rectangle(canvas, (x0 + 118, y - 14), (x0 + 118 + int(130 * p), y + 2),
                      color_of(i) if active else (120, 120, 120), -1)
        ptext(f"{p * 100:.0f}%", (x0 + 256, y), 0.5, (220, 220, 220))

    # timeline of the last 10 seconds: one colored slice per prediction
    y_t = 110 + len(classes) * 34 + 16
    ptext("Last 10 seconds", (x0, y_t), 0.5, (170, 170, 170))
    strip_w = PANEL_W - 32
    cv2.rectangle(canvas, (x0, y_t + 10), (x0 + strip_w, y_t + 32), (55, 55, 55), -1)
    timeline = snap["timeline"]
    cell = strip_w / TIMELINE_LEN
    for k, c in enumerate(timeline):
        if c < 0:
            continue
        xa = x0 + int((TIMELINE_LEN - len(timeline) + k) * cell)
        xb = x0 + int((TIMELINE_LEN - len(timeline) + k + 1) * cell)
        cv2.rectangle(canvas, (xa, y_t + 10), (max(xb, xa + 1), y_t + 32), color_of(c), -1)

    y_e = y_t + 66
    ptext("Recent changes", (x0, y_e), 0.5, (170, 170, 170))
    now = time.time()
    for j, (t, c) in enumerate(reversed(snap["events"][-5:])):
        y = y_e + 26 + j * 24
        cv2.circle(canvas, (x0 + 6, y - 5), 6, color_of(c), -1)
        ptext(classes[c].replace("_", " "), (x0 + 22, y), 0.5, (230, 230, 230))
        ptext(f"{int(now - t)}s ago", (x0 + 190, y), 0.5, (150, 150, 150))

    items = [("model", f"Model: {MODEL_LABELS.get(snap['current'], snap['current'])}"),
             ("skeleton", f"Skeleton: {'ON' if ui['skeleton'] else 'OFF'}")]
    if ui["webcam"]:
        items.append(("mirror", f"Mirror: {'ON' if ui['mirror'] else 'OFF'}"))
    items += [("reset", "Reset"), ("quit", "Quit")]
    rects = {}
    x, by = 12, content_h + 10
    for key, label in items:
        (tw, _), _ = cv2.getTextSize(label, FONT, 0.55, 1)
        bw = max(170, tw + 24) 
        r = (x, by, x + bw, by + 38)
        rects[key] = r
        on = (key == "skeleton" and ui["skeleton"]) or (key == "mirror" and ui["mirror"])
        cv2.rectangle(canvas, r[:2], r[2:], (0, 140, 60) if on else (80, 80, 80), -1)
        cv2.rectangle(canvas, r[:2], r[2:], (140, 140, 140), 1)
        cv2.putText(canvas, label, (x + (bw - tw) // 2, by + 25), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        x += bw + 12
    cv2.putText(canvas, "Keys: m model | s skeleton | f mirror | r reset | q quit",
                (12, content_h + BAR_H - 10), FONT, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
    return canvas, rects

def on_mouse(event, x, y, flags, param):
    rects, clicks = param
    if event == cv2.EVENT_LBUTTONDOWN:
        for key, (x0, y0, x1, y1) in list(rects.items()):
            if x0 <= x <= x1 and y0 <= y <= y1:
                clicks.append(key)

# A placeholder shown while we wait for the camera so that the window is never blank
def show_waiting(text, wait_ms=1):
    img = np.full((MIN_CONTENT_H + BAR_H, MAX_W + PANEL_W, 3), BG, dtype=np.uint8)
    cv2.putText(img, text, (40, 220), FONT, 1.0, (210, 210, 210), 2, cv2.LINE_AA)
    tips = ["If this stays here:",
            "- macOS may be asking for camera permission: look for the pop-up behind your other windows",
            "- or allow it in System Settings > Privacy & Security > Camera, then quit and reopen VS Code",
            "- close other apps using the camera, and any older live_app.py still running (Ctrl+C in its terminal)",
            "- or try  --camera 1"]
    for i, line in enumerate(tips):
        cv2.putText(img, line, (40, 290 + i * 30), FONT, 0.6, (170, 170, 170), 1, cv2.LINE_AA)
    cv2.imshow(WINDOW_NAME, img)
    cv2.waitKey(wait_ms)

def process_frame(clf, pose, ui, frame, ts_ms):
    # the pose model runs MediaPipe itself (inside clf.push); for the DINOv2 models it only runs for the overlay
    if ui["skeleton"] and clf.current_kind() != "pose":
        pose.update(frame, ts_ms)
    clf.push(frame, ts_ms)

# on the webcam, the slow DINOv2 step runs in this background thread so the video stays smooth
# only the newest frame is kept
class Worker(threading.Thread):
    def __init__(self, clf, pose, ui):
        super().__init__(daemon=True)
        self.clf, self.pose, self.ui = clf, pose, ui
        self.latest = None
        self.stopping = False
        self.cv = threading.Condition()

    def submit(self, frame, ts_ms):
        with self.cv:
            self.latest = (frame, ts_ms)
            self.cv.notify()

    def stop(self):
        with self.cv:
            self.stopping = True
            self.cv.notify()

    def run(self):
        while True:
            with self.cv:
                while self.latest is None and not self.stopping:
                    self.cv.wait()
                if self.stopping:
                    return
                frame, ts_ms = self.latest
                self.latest = None
            try:
                process_frame(self.clf, self.pose, self.ui, frame, ts_ms)
            except Exception:
                traceback.print_exc()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["gru", "logreg", "mlp"], default="logreg",
                        help="model to start with: gru / logreg (Michael, DINOv2) or mlp (Arnav, MediaPipe)")
    parser.add_argument("--models", help="only offer these models in the Model button, e.g. gru,mlp")
    parser.add_argument("--video", help="path to a video file to use instead of the webcam")
    parser.add_argument("--camera", type=int, default=0, help="webcam number (try 1 if 0 is the wrong camera)")
    parser.add_argument("--skeleton", action="store_true", help="start with the MediaPipe skeleton overlay on")
    args = parser.parse_args()

    loaders = {"gru": (GRU_PATH, load_gru), "logreg": (LOGREG_PATH, load_logreg), "mlp": (MLP_PATH, load_pose_mlp)}
    wanted = [n.strip() for n in args.models.split(",")] if args.models else list(loaders)
    unknown = [n for n in wanted if n not in loaders]
    if unknown:
        sys.exit(f"Unknown model(s) {unknown}. Choose from {list(loaders)}.")
    models = {}
    for name in wanted:
        path, loader = loaders[name]
        if os.path.exists(path):
            models[name] = loader(path)
        else:
            print(f"{path} not found, so the {MODEL_LABELS[name]} model is not available")
    if not models:
        sys.exit("No model files found. Put models/gru.pt, models/baseline_logreg.joblib and/or models/pose_mlp.joblib "
                 "in the models folder (made by train_GRU.py, train_classifier.py and train_pose_mlp.py).")
    first_classes = next(iter(models.values()))[0]
    for name in list(models):
        if models[name][0] != first_classes:
            print(f"The {MODEL_LABELS[name]} model was trained on different classes than the others, so it is not used")
            del models[name]
    kinds = {name: KINDS[name] for name in models}

    pose = PoseOverlay()
    if "pose" in kinds.values():
        try:
            pose.ensure_loaded() 
        except Exception as e:
            print(f"The MediaPipe + MLP model can't be used: {e}")
            for name in [n for n, k in kinds.items() if k == "pose"]:
                del models[name], kinds[name]
            if not models:
                sys.exit("No usable model left.")
    current = args.model if args.model in models else next(iter(models))
    if current != args.model:
        print(f"{MODEL_LABELS[args.model]} is not available, starting with {MODEL_LABELS[current]} instead")
    print(f"Models available: {[MODEL_LABELS[n] for n in models]}, using {MODEL_LABELS[current]}")

    extractors = {"pose": lambda frame, ts: pose.update(frame, ts)}
    if "dino" in kinds.values():
        embed = make_embedder() 
        extractors["dino"] = lambda frame, ts: embed(frame)
    clf = LiveClassifier(extractors, models, current, kinds)

    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        sys.exit("Could not open the video source. On a Mac, allow camera access for your terminal/editor "
                 "in System Settings > Privacy & Security > Camera.")

    webcam = not args.video
    # for a video file, keep 1 out of every `step` frames (like embed.py)
    # for a webcam, keep a frame every 1/10 seconds of real time
    video_fps = cap.get(cv2.CAP_PROP_FPS) if args.video else 0
    step = max(round(video_fps / TARGET_FPS), 1) if args.video else 1
    delay = max(int(1000 / video_fps), 1) if args.video and video_fps > 0 else 1

    ui = {"skeleton": args.skeleton, "mirror": True, "webcam": webcam, "fps": 0.0, "notice": None}
    rects, clicks = {}, []
    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse, (rects, clicks))

    print("Opening the camera... macOS may show a permission prompt (look behind your other windows)."
          if webcam else "Opening the video...")
    show_waiting("Opening the camera..." if webcam else "Opening the video...")

    worker = Worker(clf, pose, ui) if webcam else None
    if worker:
        worker.start()

    t_start = time.time()
    last_taken, prev = 0.0, time.time()
    frame_no, failed = -1, 0
    disp_size = None

    while True:
        ret, frame = cap.read()
        if not ret:
            if args.video:
                break 
            failed += 1
            if failed > 100:
                print("The camera opened but gave no frames. On a Mac, allow camera access for VS Code "
                      "(or Terminal) in System Settings > Privacy & Security > Camera, then fully quit and "
                      "reopen it. Also close other apps using the camera, or try --camera 1.")
                break
            show_waiting(f"Waiting for the camera... {failed // 20} s", 50)
            continue
        failed = 0
        if frame_no == -1 and webcam:
            print("Camera is working.")
        frame_no += 1
        now = time.time()

        if disp_size is None:
            h, w = frame.shape[:2]
            scale = min(MAX_W / w, MAX_H / h)
            disp_size = (int(w * scale), int(h * scale))

        # sample the frame for the model
        if webcam:
            take = now - last_taken >= 1 / TARGET_FPS
            ts_ms = int((now - t_start) * 1000)
        else:
            take = frame_no % step == 0
            ts_ms = int(frame_no * 1000 / video_fps) if video_fps > 0 else frame_no * 100
        if take:
            last_taken = now
            if worker:
                worker.submit(frame.copy(), ts_ms)
            else:
                process_frame(clf, pose, ui, frame, ts_ms)
                
        mirrored = webcam and ui["mirror"]
        shown = cv2.flip(frame, 1) if mirrored else frame
        shown = cv2.resize(shown, disp_size)
        if ui["skeleton"]:
            pts = pose.get_points()
            if pts is not None:
                draw_skeleton(shown, pts, mirrored)

        dt = now - prev
        prev = now
        if dt > 0:
            ui["fps"] = 1 / dt if ui["fps"] == 0 else 0.9 * ui["fps"] + 0.1 / dt

        canvas, new_rects = render(shown, clf.snapshot(), clf.classes, ui)
        rects.clear()
        rects.update(new_rects)
        cv2.imshow(WINDOW_NAME, canvas)

        actions = []
        while clicks:
            actions.append(clicks.pop(0))
        key = cv2.waitKey(delay) & 0xFF
        actions += [{ord("q"): "quit", ord("r"): "reset", ord("m"): "model",
                     ord("s"): "skeleton", ord("f"): "mirror"}.get(key)]

        quit_now = False
        for action in actions:
            if action == "quit":
                quit_now = True
            elif action == "reset":
                clf.reset()
                pose.clear()
                ui["notice"] = ("Reset", time.time() + 2)
            elif action == "model":
                name = clf.switch_model()
                ui["notice"] = (f"Switched to {MODEL_LABELS.get(name, name)}", time.time() + 3)
            elif action == "skeleton":
                ui["skeleton"] = not ui["skeleton"]
                if not ui["skeleton"]:
                    pose.clear()
            elif action == "mirror" and webcam:
                ui["mirror"] = not ui["mirror"]
        if quit_now:
            break

        if pose.error:
            ui["skeleton"] = False
            ui["notice"] = (pose.error, time.time() + 8)
            pose.error = None

    if worker:
        worker.stop()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
