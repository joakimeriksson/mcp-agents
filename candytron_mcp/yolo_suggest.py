"""Suggest a box and a name for every candy in the photos from yolo_capture.py.

    uv run python yolo_suggest.py captures/20261218-104359

For each photo that is not yet in <folder>/labels.json it:

1. finds the paper (bright and slightly blue, unlike the table),
2. finds everything on it that differs in colour from the paper, after
   removing thin things (the printed boxes, letters, cables),
3. splits blobs where the current model sees two candies, and adds candies the
   model is sure of that the colour test missed,
4. names each box like the most similar candy in the photos already checked
   (colour histogram), or, with none checked yet, by the current model.

Unsure names get a "?" in front. The suggestions go into labels.json; check
and fix them (review page: yolo_review.py), then run this again for new photos.
Photos already in labels.json are never touched, so checked work is kept.
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

SAME = {"Pearnut": "NutcremePear", "Whitenut": "Nutcreme", "VanillaToffee": "VanillaFudge"}


def paper(im):
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(int)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    m = ((L > 140) & (b > 112) & (b < 129) & (abs(a - 128) < 8)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None, None
    best = 1 + int(np.argmax(st[1:, 4]))
    cnt = max(cv2.findContours((lab_ == best).astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    pm = np.zeros(L.shape, np.uint8)
    cv2.fillPoly(pm, [hull], 255)
    return pm, cv2.boundingRect(hull)


def smooth_surface(ch, mask):
    """The paper's own colour as a smooth surface (it is lit unevenly)."""
    ys, xs = np.nonzero(mask)
    sel = np.random.default_rng(0).choice(len(xs), min(30000, len(xs)), replace=False)
    x, y = xs[sel] / 1000, ys[sel] / 1000
    A = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], 1)
    v = ch[ys[sel], xs[sel]].astype(float)
    for _ in range(3):
        c, *_ = np.linalg.lstsq(A, v, rcond=None)
        r = np.abs(v - A @ c)
        keep = r < max(4, np.percentile(r, 80))
        A, v = A[keep], v[keep]
    H, W = ch.shape
    yy, xx = np.mgrid[0:H, 0:W] / 1000
    return c[0] + c[1] * xx + c[2] * yy + c[3] * xx * xx + c[4] * yy * yy + c[5] * xx * yy


def colour_boxes(im, pm):
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(float)
    inner = cv2.erode(pm, np.ones((31, 31), np.uint8)) > 0
    d = np.sqrt(sum((lab[..., i] - smooth_surface(lab[..., i], inner)) ** 2 for i in range(3)))
    fg = ((d > 22).astype(np.uint8) * 255) & cv2.erode(pm, np.ones((11, 11), np.uint8))
    core = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((13, 13), np.uint8))  # lines, letters, cables go
    grown = core
    for _ in range(6):                                                        # grow back into twisted ends
        grown = cv2.dilate(grown, np.ones((5, 5), np.uint8)) & fg
    grown = cv2.morphologyEx(grown, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(grown)
    return [[int(st[i, 0]), int(st[i, 1]), int(st[i, 0] + st[i, 2]), int(st[i, 1] + st[i, 3])]
            for i in range(1, n) if st[i, 4] > 1500]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u else 0


def centre_in(d, b):
    cx, cy = (d[0] + d[2]) / 2, (d[1] + d[3]) / 2
    return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]


def histogram(im, b):
    x1, y1, x2, y2 = [int(v) for v in b]
    hsv = cv2.cvtColor(im[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] > 50) | (hsv[..., 2] < 150)).astype(np.uint8)   # candy, not paper
    h = cv2.calcHist([hsv], [0, 1, 2], m, [18, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    return (h / (h.sum() + 1e-6)).astype(np.float32)


def suggest(im, detections):
    pm, rect = paper(im)
    if pm is None:
        return []
    model = []
    for d in sorted((d for d in detections if d["conf"] >= 0.12), key=lambda d: -d["conf"]):
        if all(iou(d["xyxy"], k["xyxy"]) < 0.4 for k in model):
            model.append(d)
    boxes = []
    for b in colour_boxes(im, pm):
        inside = [d for d in model if centre_in(d["xyxy"], b)]
        if len(inside) >= 2:                    # two candies touching: the model's boxes split them
            boxes += [[round(v) for v in d["xyxy"]] for d in inside]
        else:
            boxes.append(b)
    for d in model:                             # candy the colour test missed
        if d["conf"] >= 0.3 and not any(centre_in(d["xyxy"], b) for b in boxes):
            boxes.append([round(v) for v in d["xyxy"]])
    top = rect[1] + 0.13 * rect[3]              # the robot's shadow at the top edge of the paper
    out = []
    for b in boxes:
        if b[3] >= top and all(iou(b, k) < 0.6 for k in out):
            out.append(b)
    return out, model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--max-distance", type=float, default=0.55,
                    help="colour distance above which a name gets a '?' (0..1)")
    args = ap.parse_args()
    S = args.folder.rstrip("/")
    path = f"{S}/labels.json"
    L = json.load(open(path)) if os.path.isfile(path) else {}

    refs = []                                   # every box in the photos already checked
    for photo, boxes in L.items():
        if photo.startswith("_"):
            continue
        im = cv2.imread(f"{S}/{photo}")
        refs += [(n, histogram(im, b)) for n, *b in boxes if not n.startswith("?")]

    added = 0
    for png in sorted(glob.glob(f"{S}/*.png")):
        photo = os.path.basename(png)
        if photo in L or not os.path.isfile(png[:-4] + ".json"):
            continue
        im = cv2.imread(png)
        boxes, model = suggest(im, json.load(open(png[:-4] + ".json"))["detections"])
        named = []
        for b in boxes:
            if refs:
                h = histogram(im, b)
                dist, name = min((cv2.compareHist(h, r, cv2.HISTCMP_BHATTACHARYYA), n) for n, r in refs)
                named.append([name if dist < args.max_distance else "?" + name, *b])
            else:
                d = max((d for d in model if iou(d["xyxy"], b) > 0.3), key=lambda d: d["conf"], default=None)
                named.append(["?" + SAME.get(d["name"], d["name"]) if d else "?", *b])
        L[photo] = named
        added += 1
        print(photo, " ".join(n for n, *_ in named))
    json.dump(L, open(path, "w"), indent=1)
    print(f"{added} photos suggested, {len(L)} in {path}. Next: check them, then yolo_review.py")


if __name__ == "__main__":
    main()
