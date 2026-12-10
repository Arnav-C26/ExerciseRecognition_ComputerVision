# We extract MediaPipe keypoints for all videos with several processes at once. 
# Videos that already have a file are skipped, so if it is interrupted you can simply run it again.
# Usage:
# Run in the root of the folder:
# `python src/keypoints_parallel.py`   
# `python src/keypoints_parallel.py --workers 8`
# Needs data/metadata.json and the videos to exist.

import os
import sys
import json
import argparse
import multiprocessing as mp
import numpy as np
import keypoints  # keypoints.py in this same folder: its extract() does the real work

def work(path):
    out = "data/keypoints/" + os.path.basename(path).replace(".mp4", ".npz")
    if os.path.exists(out):
        return path, "already done", None
    if not os.path.exists(path):
        return path, "video not found", None
    try:
        res = keypoints.extract(path)
    except Exception as e:
        return path, f"error: {e}", None
    if res is None:
        return path, "could not read the video", None
    kp, world, idx, size = res
    tmp = out[:-4] + ".tmp.npz"                  
    np.savez(tmp, kp=kp, world=world, frame_idx=idx, size=size)
    os.replace(tmp, out)
    return path, "ok", 100 * float(np.mean(~np.isnan(kp[:, 0, 0])))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()

    paths = [video["path"] for video in json.load(open("data/metadata.json"))]
    os.makedirs("data/keypoints", exist_ok=True)
    todo = [p for p in paths if not os.path.exists("data/keypoints/" + os.path.basename(p).replace(".mp4", ".npz"))]
    print(f"{len(paths)} videos, {len(paths) - len(todo)} already done, {len(todo)} to do, {args.workers} processes")
    if not todo:
        sys.exit(0)

    keypoints.get_model()
    problems = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for n, (path, status, found) in enumerate(pool.imap_unordered(work, todo), 1):
            if status == "ok":
                print(f"[{n}/{len(todo)}] {path} (pose found in {found:.0f}% of frames)", flush=True)
            else:
                problems.append((path, status))
                print(f"[{n}/{len(todo)}] {path}: {status}", flush=True)
    print(f"finished. {len(problems)} problems")
    for p, s in problems:
        print("  ", p, s)
