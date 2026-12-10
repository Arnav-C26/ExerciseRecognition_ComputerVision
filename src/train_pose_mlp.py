# Approach 1: a shallow MLP on MediaPipe keypoints
# Input: a 3.2 s window (32 frames at 10 fps) of body keypoints + joint angles, flattened into one vector
# Output: exercise classification 
# This uses the same train/validation split, the same 32-frame windows, and the same metrics seen in train_GRU.py

# Usage:
# Run in the roof of the folder, after src/keypoints.py or keypoints_parallel.py has made data/keypoints/ for all videos
# `python src/train_pose_mlp.py`     this trains and then evaluates on train and validation 
# `python src/train_pose_mlp.py --test`    
# Writes: models/pose_mlp.joblib (used by live_app.py), figures/cm_pose_mlp_*.png, figures/pose_mlp_training.png,

import os
import sys
import json
import copy
import time
import argparse
import collections
import numpy as np
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay

from pose_features import (WINDOW, SUBSAMPLE, INPUT_SIZE, to_raw, mirror, window_features,
                           random_window, eval_windows)

MODEL_OUT = "models/pose_mlp.joblib"
SPLIT_NAMES = {"train": {"train"}, "val": {"val", "validation", "valid"}, "test": {"test"}}

# read every video of one split: raw keypoints [frames, 33, 5] along witht its class
def load_split(videos, split, class_ids):
    raws, labels, names = [], [], []
    missing = 0
    for v in videos:
        if v["split"] not in SPLIT_NAMES[split]:
            continue
        path = "data/keypoints/" + v["name"].replace(".mp4", ".npz")
        if not os.path.exists(path):
            missing += 1
            continue
        d = np.load(path)
        raws.append(to_raw(d["kp"], d["world"], d["size"]))
        labels.append(class_ids[v["class"]])
        names.append(v["name"])
    if missing:
        sys.exit(f"{missing} {split} videos have no file in data/keypoints/. "
                 "Run  python src/keypoints_parallel.py  first (it needs every video)")
    return {"raws": raws, "labels": np.array(labels), "names": names}

# the sliding windows of every video of a split: features, which video each window is from
def build_eval(split):
    X, owner = [], []
    for i, raw in enumerate(split["raws"]):
        for w in eval_windows(raw):
            f = window_features(w)
            if f is not None:
                X.append(f)
                owner.append(i)
    return np.array(X, dtype=np.float32).reshape(-1, INPUT_SIZE), np.array(owner, dtype=int)

# one epoch of training data: a few random windows from every training video, where half of them are mirrored
def epoch_data(train, rng, per_video):
    X, y = [], []
    for raw, label in zip(train["raws"], train["labels"]):
        for _ in range(per_video):
            w = random_window(raw, rng)
            if rng.random() < 0.5:
                w = mirror(w)
            f = window_features(w)
            if f is not None:
                X.append(f)
                y.append(label)
    return np.array(X, dtype=np.float32), np.array(y)

# video-level predictions
def evaluate(mlp, mean, std, split, ev, n_classes):
    X, owner = ev
    labels = split["labels"]
    probs = mlp.predict_proba((X - mean) / std) if len(X) else np.zeros((0, n_classes))
    window_acc = float(np.mean(probs.argmax(1) == labels[owner])) if len(X) else 0.0
    video_pred = np.full(len(labels), -1)  # -1 if no window had a subject/person 
    for i in range(len(labels)):
        p = probs[owner == i]
        if len(p):
            video_pred[i] = int(p.mean(axis=0).argmax())
    return {"pred": video_pred, "acc": float(np.mean(video_pred == labels)),
            "macro_f1": float(f1_score(labels, video_pred, labels=range(n_classes), average="macro", zero_division=0)),
            "f1": f1_score(labels, video_pred, labels=range(n_classes), average=None, zero_division=0),
            "window_acc": window_acc, "n_windows": len(X), "n_videos": len(labels),
            "n_no_pose": int(np.sum(video_pred < 0))}

def save_confusion(res, labels, classes, title, path):
    cm = confusion_matrix(labels, res["pred"], labels=range(len(classes)), normalize="true")
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, xticks_rotation=45, values_format=".2f", colorbar=False)
    n_none = int(np.sum(res["pred"] < 0))
    if n_none:    
        title += f"\n({n_none} video(s) with no pose found are not shown)"
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden", default="256", help="hidden layer sizes, e.g. 256 or 256,128")
    parser.add_argument("--alpha", type=float, default=1e-2, help="L2 weight penalty")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--windows-per-video", type=int, default=4, help="random windows per training video per epoch")
    parser.add_argument("--noise", type=float, default=0.1, help="gaussian noise added to the standardized inputs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test", action="store_true", help="also evaluate on the test split (use once, at the end)")
    args = parser.parse_args()

    hidden = tuple(int(h) for h in args.hidden.split(","))
    rng = np.random.default_rng(args.seed)
    videos = json.load(open("data/metadata.json"))
    print("videos per split in metadata.json:", dict(collections.Counter(v["split"] for v in videos)))

    classes = sorted({v["class"] for v in videos})
    class_ids = {c: i for i, c in enumerate(classes)}
    train = load_split(videos, "train", class_ids)
    val = load_split(videos, "val", class_ids)
    if not train["raws"] or not val["raws"]:
        sys.exit("No train or validation videos found. Check the 'split' names printed above.")
    print(f"{len(train['raws'])} train / {len(val['raws'])} validation videos, classes: {classes}")

    ev_train, ev_val = build_eval(train), build_eval(val)
    print(f"input size {INPUT_SIZE} ({WINDOW // SUBSAMPLE} frames x {INPUT_SIZE // (WINDOW // SUBSAMPLE)} features), "
          f"hidden layers {hidden}, {len(ev_val[0])} validation windows")
          
    mlp = MLPClassifier(hidden_layer_sizes=hidden, activation="relu", solver="adam", alpha=args.alpha,
                        batch_size=32, learning_rate_init=1e-3, random_state=args.seed)
    mean = std = None
    best, best_epoch, best_key = None, 0, (-1, -1)
    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        X, y = epoch_data(train, rng, args.windows_per_video)
        if mean is None:  # standardize with the TRAINING data only (the live app reuses these numbers)
            mean, std = X.mean(axis=0), np.maximum(X.std(axis=0), 1e-2)
        Xs = (X - mean) / std + rng.normal(0, args.noise, X.shape)
        mlp.partial_fit(Xs, y, classes=np.arange(len(classes)))
        res = evaluate(mlp, mean, std, val, ev_val, len(classes))
        history.append((mlp.loss_, res["acc"], res["window_acc"]))
        key = (res["acc"], res["window_acc"])
        if key > best_key:  # keep the weights of the best validation epoch (same idea as train_GRU.py)
            best, best_epoch, best_key = copy.deepcopy(mlp), epoch, key
        if epoch == 1 or epoch % 5 == 0:
            print(f"epoch {epoch:3d}  loss {mlp.loss_:.4f}  val acc {res['acc']:.3f}  val window acc {res['window_acc']:.3f}"
                  f"  ({time.time() - t0:.0f}s)")
    mlp = best
    print(f"best validation epoch: {best_epoch}")

    results = {"Train": evaluate(mlp, mean, std, train, ev_train, len(classes)),
               "Validation": evaluate(mlp, mean, std, val, ev_val, len(classes))}
    splits = {"Train": train, "Validation": val}
    if args.test:
        test = load_split(videos, "test", class_ids)
        results["Test"] = evaluate(mlp, mean, std, test, build_eval(test), len(classes))
        splits["Test"] = test

    os.makedirs("models", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    joblib.dump({"model": mlp, "mean": mean, "std": std, "classes": classes, "window": WINDOW,
                 "subsample": SUBSAMPLE, "hidden": hidden}, MODEL_OUT)

    for name, res in results.items():
        save_confusion(res, splits[name]["labels"], classes, f"Pose MLP: {name}",
                       f"figures/cm_pose_mlp_{name.lower()}.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot([h[0] for h in history])
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("training loss")
    axes[1].plot([h[1] for h in history], label="video accuracy")
    axes[1].plot([h[2] for h in history], label="window accuracy")
    axes[1].axvline(best_epoch - 1, color="gray", ls="--", lw=0.8)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("validation")
    axes[1].legend()
    plt.suptitle("Pose MLP training")
    plt.tight_layout()
    plt.savefig("figures/pose_mlp_training.png", dpi=120)
    plt.close(fig)

    tr, va = results["Train"], results["Validation"]
    lines = ["| Model | Train accuracy | Train macro-F1 | Validation accuracy | Validation macro-F1 | Validation window accuracy |",
             "|---|---|---|---|---|---|",
             f"| MediaPipe + MLP | {tr['acc'] * 100:.1f}% | {tr['macro_f1']:.3f} | {va['acc'] * 100:.1f}% | "
             f"{va['macro_f1']:.3f} | {va['window_acc'] * 100:.1f}% |",
             "",
             "| | " + " | ".join(classes) + " |",
             "|---|" + "---|" * len(classes),
             "| MediaPipe + MLP | " + " | ".join(f"{f:.2f}" for f in va["f1"]) + " |"]
    if "Test" in results:
        te = results["Test"]
        lines += ["", f"Test split ({te['n_videos']} videos): accuracy {te['acc'] * 100:.1f}%, macro-F1 {te['macro_f1']:.3f}, "
                      f"window accuracy {te['window_acc'] * 100:.1f}%"]
    note = [f"{n}: {r['n_no_pose']} of {r['n_videos']} videos had no usable pose (counted as wrong)"
            for n, r in results.items() if r["n_no_pose"]]
    lines += [""] + note + [f"hidden layers {hidden}, alpha {args.alpha}, best epoch {best_epoch} of {args.epochs}"]
    text = "\n".join(lines)
    open("figures/pose_mlp_results.md", "w").write(text + "\n")
    print("\n" + text)
    print(f"\nSaved {MODEL_OUT}, figures/cm_pose_mlp_*.png, figures/pose_mlp_training.png, figures/pose_mlp_results.md")


if __name__ == "__main__":
    main()
