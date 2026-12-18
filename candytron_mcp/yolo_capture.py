"""Collect training photos of the candy table for the YOLO model.

Move candy around under the table camera. Every time the picture has been
still for a moment after something changed, a photo is saved, together with
what the current model sees in it (a starting point for the labels).

    cd candytron_mcp
    uv run python yolo_capture.py                  # the panel's table camera
    uv run python yolo_capture.py --camera brio    # or part of a camera name / index

Keys in the window: Space = save now, q / Esc = quit.
Photos go to captures/<date-time>/NNNN.png with NNNN.json next to each.
Stop CandyTron first: only one program can use the camera.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "face"))
from camera_utils import resolve_camera  # noqa: E402


def panel_table_camera():
    try:
        with open(os.path.expanduser("~/.config/candytron/launcher.json")) as f:
            return json.load(f).get("table_cam")
    except (OSError, ValueError):
        return None


def small_gray(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (160, int(160 * g.shape[0] / g.shape[1])))
    return cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)


def changed_fraction(a, b, level=18):
    return float((np.abs(a - b) > level).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default=None, help="index or part of the name (default: the panel's table camera)")
    ap.add_argument("--model", default=os.path.join(HERE, "models", "best-m.pt"))
    ap.add_argument("--out", default=os.path.join(HERE, "captures"))
    ap.add_argument("--still", type=float, default=1.0, help="seconds the picture must be still before saving")
    args = ap.parse_args()

    spec = args.camera if args.camera is not None else panel_table_camera()
    cap, idx, name = resolve_camera(None if spec is None else str(spec))
    if cap is None:
        sys.exit(f"No working camera for {spec!r}. Is CandyTron still running (it holds the camera)?")
    model = YOLO(args.model)
    out = os.path.join(args.out, datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out, exist_ok=True)
    print(f"Camera {idx} ({name}). Saving to {out}")
    print("Move candy around; a photo is saved when the table is still. Space = save now, q = quit.")

    prev = last_saved = None
    still_since = time.time()
    n = 0
    status = "move some candy"
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            time.sleep(0.05)
            continue
        g = small_gray(frame)
        now = time.time()
        if prev is not None and changed_fraction(g, prev, 12) > 0.002:
            still_since = now
            status = "moving..."
        prev = g

        res = model(frame, conf=0.05, verbose=False)[0]
        view = res.plot(conf=True, line_width=1, font_size=10) if len(res.boxes) else frame.copy()

        is_new = last_saved is None or changed_fraction(g, last_saved) > 0.004
        auto = now - still_since >= args.still and is_new
        key = cv2.waitKey(1) & 0xFF
        if auto or key == ord(" "):
            n += 1
            base = os.path.join(out, f"{n:04d}")
            cv2.imwrite(base + ".png", frame)
            dets = [{"name": res.names[int(b.cls)], "conf": round(float(b.conf), 3),
                     "xyxy": [round(float(v), 1) for v in b.xyxy[0]]} for b in res.boxes]
            with open(base + ".json", "w") as f:
                json.dump({"camera": name, "size": [frame.shape[1], frame.shape[0]],
                           "model": os.path.basename(args.model), "detections": dets}, f, indent=1)
            last_saved = g
            status = f"saved photo {n}"
            print(status)
        elif not is_new and now - still_since >= args.still:
            status = f"saved {n} - move some candy"
        cv2.putText(view, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(view, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("YOLO capture (q = quit)", view)
        if key in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()
    print(f"{n} photos in {out}")


if __name__ == "__main__":
    main()
