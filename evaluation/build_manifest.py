"""Build a manifest.csv for a REAL dataset (CASIA v2, Columbia, ...) laid out as folders.

Examples (from the project root):
  python -m evaluation.build_manifest --name casia --authentic D:\\CASIA2\\Au --tampered D:\\CASIA2\\Tp ^
         --masks D:\\CASIA2_GT --out D:\\eval_casia\\manifest.csv --limit 400
  python -m evaluation.build_manifest --name columbia --authentic D:\\Columbia\\4cam_auth ^
         --tampered D:\\Columbia\\4cam_splc --masks D:\\Columbia\\edgemask --out D:\\eval_col\\manifest.csv

Real datasets have no registered original per image, so `ref` stays empty: evaluate with --mode no_ref.
Image paths in the manifest are written absolute, so the manifest can live anywhere.
`--limit N` takes N authentic + N tampered images at random (seeded), which keeps runs short.
"""
import argparse
import csv
import os
import random
import sys

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MASK_SUFFIXES = ("", "_gt", "_mask", "_edgemask", "_edgemask_3", "_GT", "_Mask", "gt")


def list_images(folder):
    out = []
    for root, _, files in os.walk(folder):
        out += [os.path.join(root, f) for f in files if os.path.splitext(f)[1].lower() in IMG_EXT]
    return sorted(out)


def build_mask_index(folder):
    idx = {}
    for p in list_images(folder):
        idx.setdefault(os.path.splitext(os.path.basename(p))[0].lower(), p)
    return idx


def find_mask(image_path, idx):
    stem = os.path.splitext(os.path.basename(image_path))[0].lower()
    for suf in MASK_SUFFIXES:
        if stem + suf.lower() in idx:
            return idx[stem + suf.lower()]
    for k, p in idx.items():                       # last resort: mask name starts with the image name
        if k.startswith(stem):
            return p
    return ""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="dataset", help="label for the 'group' column")
    ap.add_argument("--authentic", required=True)
    ap.add_argument("--tampered", required=True)
    ap.add_argument("--masks", help="folder with ground-truth masks (optional; needed for localization scores)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="max images per class (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jpeg-only", action="store_true",
                    help="keep only .jpg/.jpeg images (ELA is only meaningful on JPEG; CASIA v2 Tp is mostly .tif)")
    a = ap.parse_args(argv)

    rnd = random.Random(a.seed)
    au, tp = list_images(a.authentic), list_images(a.tampered)
    if a.jpeg_only:
        keep = lambda ps: [p for p in ps if os.path.splitext(p)[1].lower() in (".jpg", ".jpeg")]
        au, tp = keep(au), keep(tp)
    if a.limit:
        rnd.shuffle(au); rnd.shuffle(tp)
        au, tp = sorted(au[:a.limit]), sorted(tp[:a.limit])
    idx = build_mask_index(a.masks) if a.masks else {}
    rows, missing = [], 0
    for p in au:
        rows.append(dict(image=os.path.abspath(p), label=0, op="authentic", ref="", mask="", area_fraction="", group=a.name))
    for p in tp:
        m = find_mask(p, idx) if idx else ""
        missing += (m == "") and bool(idx)
        rows.append(dict(image=os.path.abspath(p), label=1, op="tampered", ref="",
                         mask=os.path.abspath(m) if m else "", area_fraction="", group=a.name))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "label", "op", "ref", "mask", "area_fraction", "group"])
        w.writeheader(); w.writerows(rows)
    print(f"{len(au)} authentic + {len(tp)} tampered -> {a.out}")
    if a.masks:
        print(f"masks matched for {len(tp) - missing}/{len(tp)} tampered images"
              + ("  (CHECK the mask naming if this is low)" if missing else ""))


if __name__ == "__main__":
    sys.exit(main())
