# Turn a short window of MediaPipe keypoints into a flat feature vector for the pose MLP
# train_pose_mlp.py (training) and live_app.py (webcam) both import this file, so the model sees
# exactly the same kind of input in both places
# The raw keypoints for one video or window have shape [frames, 33, 5]:
#   column 0, 1 = x, y in pixels
#   column 2, 3, 4 = x, y, z in meters 
# The frames where no person was found are all NaN

import numpy as np
from features import ANGLES, angle, fill_missing 
WINDOW = 32        # frames per window = 3.2 s at 10 fps
SUBSAMPLE = 2      # the MLP gets every 2nd frame of the window 
MIN_DETECTED = 0.5 # a window needs a pose in at least half of its frames
STRIDE = 16    

L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 11, 12, 23, 24
BODY = np.arange(11, 33)  # the first ten landmarks (1 to 10) are the subject's face, which aren't needed

# the left and right landmark pairs are used to mirror
_MIRROR = np.arange(33)
for _a, _b in [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
               (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]:
    _MIRROR[_a], _MIRROR[_b] = _b, _a

FEATURES_PER_FRAME = len(BODY) * 2 + len(ANGLES)     
INPUT_SIZE = (WINDOW // SUBSAMPLE) * FEATURES_PER_FRAME

# kp: [..., 33, 4], world: [..., 33, 3]  
# raw keypoints [..., 33, 5], which are used for the saved .npz training files and for the live frames
def to_raw(kp, world, size):
    width, height = float(size[0]), float(size[1])
    kp, world = np.asarray(kp), np.asarray(world)
    return np.concatenate([kp[..., 0:1] * width, kp[..., 1:2] * height, world], axis=-1).astype(np.float32)

# here we swap the left and right landmarks 
def mirror(raw):
    out = raw[:, _MIRROR].copy()
    out[..., 0] *= -1 
    out[..., 2] *= -1      
    return out
    
''' 
raw window [WINDOW, 33, 5] -> flat feature vector [INPUT_SIZE]
1. we fill frames with no pose by interpolating between the neighbors that have one
2. subtract the hip midpoint to make sure where the subject stands doesn't matter
3. divide by the median shoulder-to-hip length of this window so the camera distance doesn't matter
4. add 8 joint angles from the 3D landmarks (divided by 180, so every feature is roughly 0-1)
5. keep every SUBSAMPLE frame and flatten
'''
def window_features(raw):
    raw = np.asarray(raw, dtype=np.float64)
    detected = ~np.isnan(raw[:, 0, 0])
    if detected.mean() < MIN_DETECTED:
        return None
    if not detected.all():
        raw = fill_missing(raw, detected)

    xy = raw[:, :, :2]
    hips = xy[:, [L_HIP, R_HIP]].mean(axis=1)
    shoulders = xy[:, [L_SHOULDER, R_SHOULDER]].mean(axis=1)
    torso = np.median(np.linalg.norm(shoulders - hips, axis=1))
    xy = np.clip((xy - hips[:, None]) / max(torso, 1e-6), -8, 8) 
    world = raw[:, :, 2:5]
    angles = np.stack([angle(world[:, a], world[:, b], world[:, c]) for a, b, c in ANGLES.values()], axis=1) / 180

    per_frame = np.concatenate([xy[:, BODY].reshape(len(xy), -1), angles], axis=1)
    return per_frame[::SUBSAMPLE].reshape(-1).astype(np.float32)

# A random window frame piece of a video for training 
# The piece is a little shorter or longer than the window and is resampled to the window frames, imitating the same exercise at different speeds (either slower or faster)
def random_window(raw, rng, speed_aug=True):
    n = len(raw)
    span = int(round(WINDOW * rng.uniform(0.8, 1.25))) if speed_aug else WINDOW
    span = max(min(span, n), 1)
    start = int(rng.integers(0, n - span + 1))
    idx = np.round(np.linspace(start, start + span - 1, WINDOW)).astype(int)
    return raw[idx]

def eval_windows(raw, stride=STRIDE):
    n = len(raw)
    starts = [0] if n <= WINDOW else range(0, n - WINDOW + 1, stride)
    return [raw[np.clip(np.arange(s, s + WINDOW), 0, n - 1)] for s in starts]
