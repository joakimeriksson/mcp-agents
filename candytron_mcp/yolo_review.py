"""Write YOLO training data and a review page from a labels file.

The labels file (captures/<date-time>/labels.json) holds every box, by photo:

    {"0001.png": [["Twix", x1, y1, x2, y2], ...], ...}

It is written while checking the photos (by hand, or by Claude Code) and is
the one place to fix a name or a box. This script turns it into:

    <folder>/yolo/      images/, labels/, classes.txt -- ready for the candy dataset
    <folder>/review/    index.html: every photo with its boxes, and examples of each name

    uv run python yolo_review.py captures/20261218-104359

Class numbers follow the candy dataset's data.yaml; names it does not have yet
are added after it, in alphabetical order. Add them to data.yaml in that order.
"""
import argparse
import colorsys
import html
import json
import os
import shutil
from collections import Counter

import cv2
import numpy as np
import yaml

# Old and new names for the same candy (the running model uses the old ones).
# A label may use either; it gets the dataset's class number, under the label's name.
SAME = {"VanillaFudge": "VanillaToffee", "Pearnut": "NutcremePear", "Whitenut": "Nutcreme"}


def image(folder, photo, boxes, mask_outside_paper):
    """The photo as it goes into training."""
    im = cv2.imread(f"{folder}/{photo}")
    if not mask_outside_paper:
        return im
    from yolo_suggest import paper
    pm, _ = paper(im)
    if pm is None:
        return im
    keep = cv2.dilate(pm, np.ones((25, 25), np.uint8)) > 0
    for _, x1, y1, x2, y2 in boxes:
        keep[max(0, y1 - 6):y2 + 6, max(0, x1 - 6):x2 + 6] = True
    table = np.median(im[~keep], axis=0) if (~keep).any() else (200, 200, 200)
    im[~keep] = table
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--labels", default=None, help="default: <folder>/labels.json")
    ap.add_argument("--dataset", default=os.path.expanduser("~/work/candy-yolo11-dataset"))
    ap.add_argument("--notes", default=None, help="JSON {name: question} shown next to each name")
    args = ap.parse_args()
    S = args.folder.rstrip("/")
    L = json.load(open(args.labels or f"{S}/labels.json"))
    # Photos with unlabelled candy beside the paper (a pile at the edge): everything
    # outside the paper and the labelled boxes is painted over in the training image.
    masked = set(L.pop("_mask_outside_paper", []))
    notes = json.load(open(args.notes)) if args.notes else {}

    known = list(yaml.safe_load(open(os.path.join(args.dataset, "data.yaml")))["names"])
    used = sorted({b[0] for boxes in L.values() for b in boxes})
    classes = list(known)
    for n in used:                       # VanillaFudge takes VanillaToffee's number
        if SAME.get(n) in classes:
            classes[classes.index(SAME[n])] = n
    classes += [n for n in used if n not in classes]
    counts = Counter(b[0] for boxes in L.values() for b in boxes)

    unsure = sorted({p for p, boxes in L.items() for b in boxes if b[0].startswith("?")})
    # YOLO export: only once every name is checked
    out = f"{S}/yolo"
    shutil.rmtree(out, ignore_errors=True)
    session = os.path.basename(S)
    if not unsure:
        for d in ("images", "labels"):
            os.makedirs(f"{out}/{d}")
        with open(f"{out}/classes.txt", "w") as f:
            f.write("\n".join(classes) + "\n")
    for photo, boxes in sorted(L.items()) if not unsure else []:
        im = image(S, photo, boxes, photo in masked)
        h, w = im.shape[:2]
        stem = f"{session}_{photo.rsplit('.', 1)[0]}"
        cv2.imwrite(f"{out}/images/{stem}.png", im)
        with open(f"{out}/labels/{stem}.txt", "w") as f:
            for n, x1, y1, x2, y2 in boxes:
                f.write(f"{classes.index(n)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                        f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")

    # Review page
    rv = f"{S}/review"
    shutil.rmtree(rv, ignore_errors=True)
    os.makedirs(f"{rv}/img")
    col = {n: tuple(int(255 * c) for c in colorsys.hsv_to_rgb(i / max(1, len(used)), 0.9, 0.8))[::-1]
           for i, n in enumerate(used)}
    examples = {n: [] for n in used}
    for i, (photo, boxes) in enumerate(sorted(L.items())):
        im = image(S, photo, boxes, photo in masked)
        for n, x1, y1, x2, y2 in boxes:
            if len(examples[n]) < 4 and (i % 2 == 0 or not examples[n]):
                c = im[max(0, y1 - 8):y2 + 8, max(0, x1 - 8):x2 + 8]
                s = 140 / max(c.shape[:2])
                f = f"img/ex_{n}_{len(examples[n])}.jpg"
                cv2.imwrite(f"{rv}/{f}", cv2.resize(c, None, fx=s, fy=s))
                examples[n].append(f)
        for n, x1, y1, x2, y2 in boxes:
            cv2.rectangle(im, (x1, y1), (x2, y2), col[n], 3)
            for colour, thick in (((255, 255, 255), 6), (col[n], 2)):
                cv2.putText(im, n, (x1, max(28, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, thick)
        s = 1200 / im.shape[1]
        cv2.imwrite(f"{rv}/img/{photo.rsplit('.', 1)[0]}.jpg", cv2.resize(im, None, fx=s, fy=s),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    rows = "".join(
        f"<tr><td><b>{html.escape(n)}</b>{'' if n in known else ' <span class=new>new</span>'}</td>"
        f"<td>{counts[n]}</td><td>{''.join(f'<img src={e} alt>' for e in examples[n])}</td>"
        f"<td>{html.escape(notes.get(n, ''))}</td></tr>" for n in used)
    photos = "".join(
        f"<figure><img src='img/{p.rsplit('.', 1)[0]}.jpg' loading=lazy alt='Photo {p}'>"
        f"<figcaption>{html.escape(p)}: {len(b)} candies</figcaption></figure>" for p, b in sorted(L.items()))
    with open(f"{rv}/index.html", "w") as f:
        f.write(f"""<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>Candy labels to check</title><style>
body{{font:16px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1240px;padding:16px;color:#18263d;background:#fff}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #d5deea;padding:6px 8px;text-align:left}}
td img{{height:70px;margin-right:4px;border-radius:4px}}figure{{margin:0 0 20px}}figure img{{width:100%;border-radius:8px}}
figcaption{{color:#4a5a72}}.new{{background:#e3efff;border-radius:4px;padding:0 5px;font-size:13px}}</style>
<h1>Candy labels to check</h1>
<p>{len(L)} photos in {html.escape(session)}, {sum(counts.values())} boxes. Check the names in the table, then that
every candy in every photo has a tight box with the right name. Fix mistakes in <code>labels.json</code>
(or tell Claude Code), then run <code>yolo_review.py</code> again.</p>
<h2>Names</h2><table><tr><th>Name</th><th>Boxes</th><th>Examples</th><th>Note</th></tr>{rows}</table>
<h2>Photos</h2>{photos}</html>""")
    if unsure:
        print(f"Names with '?' in {len(unsure)} photos ({', '.join(unsure)}): check them; {out} is not written until then.")
        print(f"Review page: {rv}/index.html")
        return
    print(f"{len(L)} photos, {sum(counts.values())} boxes -> {out} and {rv}/index.html")
    renamed = [f"{SAME[n]} -> {n}" for n in classes if SAME.get(n) in known]
    if renamed:
        print("Renamed in data.yaml (same class number): " + ", ".join(renamed))
    new = [n for n in classes if n not in known and SAME.get(n) not in known]
    if new:
        print("New classes, add to data.yaml after the existing ones in this order: " + ", ".join(new))


if __name__ == "__main__":
    main()
