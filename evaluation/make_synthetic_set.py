"""Build a labelled test set with KNOWN edits from your own photos.

For every original photo it writes
  references/<name>.jpg          the "registered" original (what the registry would hold)
  authentic/<name>_<op>.jpg      benign versions that must NOT be flagged (resize, recompress, noise, identical)
  tampered/<name>_<op>.jpg       edited versions that SHOULD be flagged (splice, copy_move, retouch, remove)
  masks/<name>_<op>.png          ground-truth mask of the edited area (white = edited)
  manifest.csv                   image,label,op,ref,mask,area_fraction,group

Usage (from the project root):
  python -m evaluation.make_synthetic_set --originals D:\\my_photos --out D:\\eval_set
  python -m evaluation.make_synthetic_set --demo 6 --out D:\\eval_demo      # procedural images, smoke test only
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageFilter

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
TAMPER_OPS = ("splice", "copy_move", "retouch", "remove")
BENIGN_OPS = ("identical", "resize", "recompress", "noise")


# ------------------------------------------------------------------- helpers
def _rect(rng, W, H, frac):
    aspect = rng.uniform(0.6, 1.7)
    w = int(np.sqrt(frac * W * H * aspect))
    w = min(max(w, 24), W - 2)
    h = min(max(int(frac * W * H / max(w, 1)), 24), H - 2)
    return int(rng.integers(0, W - w)), int(rng.integers(0, H - h)), w, h


def _feather(mask_bool, sigma=1.5):
    return np.clip(cv2.GaussianBlur(mask_bool.astype(np.float32), (0, 0), sigma), 0, 1)[..., None]


def _blend(base, patch, alpha):
    return (base * (1 - alpha) + patch * alpha).clip(0, 255).astype(np.uint8)


MIN_EDIT_STRENGTH = 10.0   # mean |edited - original| (0..255) inside the edited area; below this nobody could see the edit
MAX_TRIES = 25


def edit_strength(orig, edited, mask):
    """Mean absolute pixel change inside the edited area (a no-op edit on flat background scores ~0)."""
    if not mask.any():
        return 0.0
    d = np.abs(edited.astype(np.float32) - orig.astype(np.float32)).mean(axis=2)
    return float(d[mask].mean())


# --------------------------------------------------------------- tamper ops
def op_splice(arr, rng, frac, other):
    H, W = arr.shape[:2]
    x, y, w, h = _rect(rng, W, H, frac)
    ox, oy, _, _ = _rect(rng, W, H, frac)
    src = cv2.resize(other, (W, H), interpolation=cv2.INTER_AREA)
    patch = np.zeros_like(arr)
    ow, oh = min(w, W - ox), min(h, H - oy)
    patch[y:y + oh, x:x + ow] = src[oy:oy + oh, ox:ox + ow]
    m = np.zeros((H, W), bool); m[y:y + oh, x:x + ow] = True
    return _blend(arr.astype(np.float32), patch.astype(np.float32), _feather(m)), m


def op_copy_move(arr, rng, frac):
    H, W = arr.shape[:2]
    x, y, w, h = _rect(rng, W, H, frac)
    for _ in range(30):
        dx, dy, _, _ = _rect(rng, W, H, frac)
        if abs(dx - x) > w or abs(dy - y) > h:
            break
    dw, dh = min(w, W - dx), min(h, H - dy)
    out = arr.copy()
    out[dy:dy + dh, dx:dx + dw] = arr[y:y + dh, x:x + dw]
    m = np.zeros((H, W), bool); m[dy:dy + dh, dx:dx + dw] = True
    return out, m


def op_retouch(arr, rng, frac):
    H, W = arr.shape[:2]
    x, y, w, h = _rect(rng, W, H, frac)
    m = np.zeros((H, W), np.uint8)
    cv2.ellipse(m, (x + w // 2, y + h // 2), (w // 2, h // 2), 0, 0, 360, 1, -1)
    m = m.astype(bool)
    soft = cv2.GaussianBlur(arr, (0, 0), float(rng.uniform(4, 8))).astype(np.float32)
    soft = soft * float(rng.uniform(0.8, 1.25)) + float(rng.uniform(-25, 25))
    return _blend(arr.astype(np.float32), soft, _feather(m)), m


def op_remove(arr, rng, frac):
    H, W = arr.shape[:2]
    x, y, w, h = _rect(rng, W, H, frac)
    m = np.zeros((H, W), np.uint8); m[y:y + h, x:x + w] = 255
    return cv2.inpaint(arr, m, 5, cv2.INPAINT_TELEA), m > 0


# ---------------------------------------------------------------- benign ops
def benign(name, img, rng, path):
    """Save a benign version of `img` (PIL RGB) at `path`."""
    if name == "identical":
        img.save(path, quality=95)
    elif name == "resize":
        s = float(rng.uniform(0.5, 0.9))
        img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS).save(path, quality=int(rng.integers(70, 91)))
    elif name == "recompress":
        img.save(path, quality=int(rng.integers(60, 86)))
    elif name == "noise":
        a = np.asarray(img, np.float32) + rng.normal(0, float(rng.uniform(2, 4)), (img.height, img.width, 3))
        Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(path, quality=85)


# ------------------------------------------------------------- demo originals
def demo_original(seed, size=(640, 480)):
    """Procedural 'photo': coloured blobs + stripes + texture. Only for smoke tests."""
    rng = np.random.default_rng(seed)
    W, H = size
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.zeros((H, W, 3), np.float32) + rng.uniform(60, 190, 3)
    for _ in range(14):
        cx, cy, r = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(40, 160)
        img += np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * r * r))[..., None] * rng.uniform(-90, 90, 3)
    img += 18 * np.sin(x / rng.uniform(15, 40) + y / rng.uniform(15, 40))[..., None]
    img += rng.normal(0, 7, img.shape)
    return Image.fromarray(img.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))


# ----------------------------------------------------------------------- main
def build(originals, out, tamper_per_image=4, benign_per_image=4, seed=0, max_side=1024,
          min_frac=0.03, max_frac=0.20):
    rng = np.random.default_rng(seed)
    for d in ("references", "authentic", "tampered", "masks"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    loaded = []
    for p in originals:
        im = p if isinstance(p, Image.Image) else Image.open(p)
        im = im.convert("RGB")
        if max(im.size) > max_side:
            s = max_side / max(im.size)
            im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        name = f"img{len(loaded):04d}" if isinstance(p, Image.Image) else \
            os.path.splitext(os.path.basename(p))[0].replace(" ", "_")
        loaded.append((name, im))
    rows = []
    skipped = 0
    for i, (name, im) in enumerate(loaded):
        ref_rel = f"references/{name}.jpg"
        im.save(os.path.join(out, ref_rel), quality=95)
        ref_arr = np.asarray(Image.open(os.path.join(out, ref_rel)).convert("RGB"))   # what the registry holds
        ref_im = Image.fromarray(ref_arr)
        for op in list(BENIGN_OPS)[:benign_per_image]:
            rel = f"authentic/{name}_{op}.jpg"
            benign(op, ref_im, rng, os.path.join(out, rel))
            rows.append(dict(image=rel, label=0, op=op, ref=ref_rel, mask="", area_fraction=0.0, group="synthetic"))
        other = np.asarray(loaded[(i + 1) % len(loaded)][1].convert("RGB"))
        for op in list(TAMPER_OPS)[:tamper_per_image]:
            arr = m = None
            for _ in range(MAX_TRIES):
                frac = float(rng.uniform(min_frac, max_frac))
                if op == "splice":
                    a, mm = op_splice(ref_arr, rng, frac, other)
                elif op == "copy_move":
                    a, mm = op_copy_move(ref_arr, rng, frac)
                elif op == "retouch":
                    a, mm = op_retouch(ref_arr, rng, frac)
                else:
                    a, mm = op_remove(ref_arr, rng, frac)
                if edit_strength(ref_arr, a, mm) >= MIN_EDIT_STRENGTH:
                    arr, m = a, mm
                    break
            if arr is None:          # flat image: no placement produced a real edit -> skip, don't label a no-op as tampered
                skipped += 1
                continue
            rel, mrel = f"tampered/{name}_{op}.jpg", f"masks/{name}_{op}.png"
            Image.fromarray(arr).save(os.path.join(out, rel), quality=int(rng.integers(75, 96)))
            Image.fromarray((m * 255).astype(np.uint8)).save(os.path.join(out, mrel))
            rows.append(dict(image=rel, label=1, op=op, ref=ref_rel, mask=mrel,
                             area_fraction=round(float(m.mean()), 4), group="synthetic"))
    with open(os.path.join(out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "label", "op", "ref", "mask", "area_fraction", "group"])
        w.writeheader(); w.writerows(rows)
    if skipped:
        print(f"skipped {skipped} edits that left the image visually unchanged (flat areas)")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--originals", help="folder with your original photos")
    ap.add_argument("--demo", type=int, default=0, help="use N procedural images instead (smoke test only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-originals", type=int, default=0, help="0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-area", type=float, default=0.03, help="smallest edit, as a fraction of the image")
    ap.add_argument("--max-area", type=float, default=0.20, help="largest edit, as a fraction of the image")
    a = ap.parse_args(argv)
    if a.demo:
        originals = [demo_original(s) for s in range(a.demo)]
    elif a.originals:
        originals = sorted(os.path.join(a.originals, f) for f in os.listdir(a.originals)
                           if os.path.splitext(f)[1].lower() in IMG_EXT)
        if a.max_originals:
            originals = originals[:a.max_originals]
    else:
        ap.error("give --originals DIR or --demo N")
    if len(originals) < 2:
        ap.error("need at least 2 originals (splices take their patch from a different image)")
    rows = build(originals, a.out, seed=a.seed, min_frac=a.min_area, max_frac=a.max_area)
    n1 = sum(r["label"] for r in rows)
    print(f"{len(originals)} originals -> {len(rows)} test images ({n1} tampered, {len(rows) - n1} benign). "
          f"Manifest: {os.path.join(a.out, 'manifest.csv')}")


if __name__ == "__main__":
    sys.exit(main())
