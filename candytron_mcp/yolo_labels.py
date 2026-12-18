"""Turn a folder from yolo_capture.py into YOLO training data.

Every box the current model saw (above --conf) becomes a label, renamed to the
candy dataset's class names. Boxes for a NEW candy are not there yet -- the
current model does not know it -- so check and complete the labels afterwards
(Label Studio, or ask Claude Code), see docs/yolo.html.

    uv run python yolo_labels.py captures/20261218-101500 --add Kexchoklad

Writes <folder>/yolo/images, <folder>/yolo/labels and <folder>/yolo/classes.txt:
the layout Label Studio's converter imports and the candy dataset's raw/ uses.
"""
import argparse
import glob
import json
import os
import shutil
from collections import Counter

import yaml

# The running model has three old names for candies the dataset calls otherwise.
ALIASES = {"Pearnut": "NutcremePear", "Whitenut": "Nutcreme", "VanillaFudge": "VanillaToffee"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="a captures/<date-time> folder")
    ap.add_argument("--dataset", default=os.path.expanduser("~/work/candy-yolo11-dataset"),
                    help="the candy-dataset checkout (its data.yaml gives the class order)")
    ap.add_argument("--add", nargs="*", default=[], help="new candy names, added after the existing classes")
    ap.add_argument("--conf", type=float, default=0.4, help="keep the model's boxes from this confidence")
    args = ap.parse_args()

    with open(os.path.join(args.dataset, "data.yaml")) as f:
        classes = list(yaml.safe_load(f)["names"])
    classes += [n for n in args.add if n not in classes]
    out = os.path.join(args.folder, "yolo")
    for d in ("images", "labels"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    with open(os.path.join(out, "classes.txt"), "w") as f:
        f.write("\n".join(classes) + "\n")

    kept, skipped, photos = Counter(), Counter(), 0
    session = os.path.basename(os.path.normpath(args.folder))
    for js in sorted(glob.glob(os.path.join(args.folder, "*.json"))):
        png = js[:-5] + ".png"
        if not os.path.isfile(png):
            continue
        meta = json.load(open(js))
        w, h = meta["size"]
        stem = f"{session}_{os.path.basename(js)[:-5]}"   # unique across sessions
        shutil.copyfile(png, os.path.join(out, "images", stem + ".png"))
        rows = []
        for d in meta["detections"]:
            name = ALIASES.get(d["name"], d["name"])
            if d["conf"] < args.conf:
                continue
            if name not in classes:
                skipped[name] += 1
                continue
            x1, y1, x2, y2 = d["xyxy"]
            rows.append(f"{classes.index(name)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                        f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            kept[name] += 1
        with open(os.path.join(out, "labels", stem + ".txt"), "w") as f:
            f.write("\n".join(rows) + ("\n" if rows else ""))
        photos += 1

    print(f"{photos} photos -> {out}")
    print("boxes from the current model: " + (", ".join(f"{k} {v}" for k, v in kept.most_common()) or "none"))
    if skipped:
        print("not in the class list, left out: " + ", ".join(f"{k} {v}" for k, v in skipped.items()))
    if args.add:
        print(f"Now draw the boxes for {', '.join(args.add)} and check the rest.")


if __name__ == "__main__":
    main()
