"""Evaluate the tampering barrier on a manifest.csv and write numbers you can put in the report.

  python -m evaluation.run_eval --manifest D:\\eval_set\\manifest.csv --mode both --out D:\\eval_set\\results --workers 4

--mode no_ref    ELA only (what you have for a brand-new image that is not in the registry)
--mode with_ref  ELA + comparison with the registered original (needs the `ref` column)
--mode both      runs the two and reports them side by side

Outputs (in --out): results_<mode>.csv (one row per image), summary_<mode>.json, report.md, roc_<mode>.png,
and failures_<mode>/ (overlay / ELA map / heat-map of the worst false alarms and misses, see --save-failures).
"""
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from evaluation.metrics import confusion, auc, roc_points, localization

FLAGGED = {"suspicious", "tampered"}     # "flagged" = we would warn the user
STRICT = {"tampered"}                    # "strict"  = we would call it tampered
LOC_FIELDS = ("iou", "loc_precision", "loc_recall", "loc_f1", "top1_iou")


# ------------------------------------------------------------------- one image
def _resolve(root, p):
    return p if (not p or os.path.isabs(p)) else os.path.join(root, p)


def _load_gt(path, invert):
    g = np.asarray(Image.open(path).convert("L")) > 127
    return ~g if invert else g


def eval_one(job):
    row, mode, root, invert = job
    from app.services.ela_forensics import analyze          # imported here so worker processes are self-contained
    img = _resolve(root, row["image"])
    ref = _resolve(root, row.get("ref", "")) if mode == "with_ref" and row.get("ref") else None
    out = dict(image=row["image"], label=int(row["label"]), op=row.get("op", ""), group=row.get("group", ""),
               area_fraction=row.get("area_fraction", ""), mode=mode, used_ref=int(bool(ref)),
               status="", score=0.0, ela_score=0.0, region_count=0, flagged_area_fraction=0.0,
               max_region_score=0.0, seconds=0.0, error="")
    for k in LOC_FIELDS:
        out[k] = ""
    t0 = time.time()
    try:
        r = analyze(img, ref)
    except Exception as e:                                   # a bad file must not stop a 10k-image run
        out.update(status="error", error=str(e)[:200], seconds=round(time.time() - t0, 3))
        return out
    out.update(status=r["status"], score=r["score"], ela_score=r["ela_score"], region_count=r["region_count"],
               flagged_area_fraction=r["flagged_area_fraction"], max_region_score=r["max_region_score"],
               seconds=round(time.time() - t0, 3))
    if out["label"] == 1 and row.get("mask"):
        try:
            loc = localization(r["evidence"]["tampered_regions"], _load_gt(_resolve(root, row["mask"]), invert))
            out.update({k: round(float(loc[k]), 4) for k in LOC_FIELDS if loc[k] == loc[k]})
        except Exception as e:
            out["error"] = f"mask: {e}"[:200]
    return out


# --------------------------------------------------------------------- summary
def _f(x):
    return None if x is None or x != x else round(float(x), 4)


def _mean(vals):
    vals = [float(v) for v in vals if v not in ("", None)]
    return round(float(np.mean(vals)), 4) if vals else None


def summarize(rows):
    ok = [r for r in rows if r["status"] != "error"]
    y = [r["label"] for r in ok]
    scores = [r["score"] for r in ok]
    s = dict(n_total=len(rows), n_valid=len(ok), n_errors=len(rows) - len(ok),
             n_tampered=int(sum(y)), n_unmodified=int(len(y) - sum(y)))
    s["auc_score"] = _f(auc(y, scores))
    for name, pos in (("flagged", FLAGGED), ("strict", STRICT)):
        c = confusion(y, [r["status"] in pos for r in ok])
        s[name] = {k: (_f(v) if isinstance(v, float) else v) for k, v in c.items()}
    s["status_counts"] = {st: sum(r["status"] == st for r in ok) for st in sorted({r["status"] for r in ok})}
    s["undecided_rate"] = _f(np.mean([r["status"] in ("inconclusive", "reference_mismatch") for r in ok])) if ok else None
    per_op = {}
    for op in sorted({r["op"] for r in ok}):
        g = [r for r in ok if r["op"] == op]
        per_op[op] = dict(n=len(g), label=g[0]["label"],
                          flagged_rate=_f(np.mean([r["status"] in FLAGGED for r in g])),
                          tampered_rate=_f(np.mean([r["status"] in STRICT for r in g])),
                          mean_score=_f(np.mean([r["score"] for r in g])))
    s["per_op"] = per_op
    loc = [r for r in ok if r["label"] == 1 and r["iou"] != ""]
    s["localization"] = dict(n=len(loc), **{f"mean_{k}": _mean([r[k] for r in loc]) for k in LOC_FIELDS},
                             top1_hit_rate_iou_0_1=_f(np.mean([float(r["top1_iou"]) >= 0.1 for r in loc])) if loc else None)
    s["mean_seconds_per_image"] = _mean([r["seconds"] for r in ok])
    return s


def write_roc(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    ok = [r for r in rows if r["status"] != "error"]
    y, sc = [r["label"] for r in ok], [r["score"] for r in ok]
    if len(set(y)) < 2:
        return False
    f, t = roc_points(y, sc)
    plt.figure(figsize=(4.2, 4.2))
    plt.plot(f, t, lw=2, label=f"AUC = {auc(y, sc):.3f}")
    plt.plot([0, 1], [0, 1], "--", c="gray", lw=1)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(path, dpi=140); plt.close()
    return True


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def md_section(mode, s):
    L = [f"## Mode: {mode}", "",
         f"{s['n_valid']} images evaluated ({s['n_tampered']} tampered, {s['n_unmodified']} unmodified); "
         f"{s['n_errors']} could not be processed. AUC (on `score`): **{s['auc_score']}**. "
         f"Undecided (inconclusive / reference_mismatch): {_pct(s['undecided_rate'])}.", "",
         "| Rule | Accuracy | Precision | Recall | F1 | False-positive rate |", "|---|---|---|---|---|---|"]
    for name, label in (("flagged", "flagged = suspicious or tampered"), ("strict", "strict = tampered only")):
        c = s[name]
        L.append(f"| {label} | {_pct(c['accuracy'])} | {_pct(c['precision'])} | {_pct(c['recall'])} | "
                 f"{c['f1'] if c['f1'] is not None else 'n/a'} | {_pct(c['fpr'])} |")
    L += ["", "| Operation | Type | n | Flagged | Called tampered | Mean score |", "|---|---|---|---|---|---|"]
    for op, d in s["per_op"].items():
        L.append(f"| {op} | {'tampered' if d['label'] else 'unmodified'} | {d['n']} | {_pct(d['flagged_rate'])} | "
                 f"{_pct(d['tampered_rate'])} | {d['mean_score']} |")
    lc = s["localization"]
    if lc["n"]:
        L += ["", f"Localization on {lc['n']} tampered images with masks: mean IoU **{lc['mean_iou']}**, "
                  f"mean pixel F1 {lc['mean_loc_f1']}, top-1 box hits the edit (IoU >= 0.1) in "
                  f"{_pct(lc['top1_hit_rate_iou_0_1'])}."]
    L += ["", f"Mean time per image: {s['mean_seconds_per_image']} s. Statuses: {s['status_counts']}", ""]
    return "\n".join(L)


# ------------------------------------------------------------------------ main
def read_manifest(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_failures(rows, manifest, mode, root, out_dir, n):
    """Re-run the worst false alarms / misses with outputs so you can SEE why they failed."""
    from app.services.ela_forensics import analyze
    ok = [r for r in rows if r["status"] != "error"]
    fp = sorted([r for r in ok if r["label"] == 0 and r["status"] in FLAGGED], key=lambda r: -r["score"])[:n]
    fn = sorted([r for r in ok if r["label"] == 1 and r["status"] not in FLAGGED], key=lambda r: r["score"])[:n]
    d = os.path.join(out_dir, f"failures_{mode}")
    os.makedirs(d, exist_ok=True)
    man = {r["image"]: r for r in manifest}
    lines = []
    for kind, group in (("false_alarm", fp), ("missed", fn)):
        for r in group:
            m = man[r["image"]]
            ref = _resolve(root, m.get("ref", "")) if mode == "with_ref" and m.get("ref") else None
            res = analyze(_resolve(root, r["image"]), ref, output_dir=d)
            lines.append(dict(kind=kind, image=r["image"], status=r["status"], score=r["score"],
                              **{k: v for k, v in res["evidence"]["outputs"].items()}))
    if lines:
        with open(os.path.join(d, "failures.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(lines[0])); w.writeheader(); w.writerows(lines)
    return len(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["no_ref", "with_ref", "both"], default="both")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=0, help="only the first N manifest rows (quick test)")
    ap.add_argument("--invert-masks", action="store_true", help="ground-truth masks are black-on-white")
    ap.add_argument("--save-failures", type=int, default=5, help="save images for the N worst false alarms and misses (0 = off)")
    a = ap.parse_args(argv)

    manifest = read_manifest(a.manifest)
    if a.limit:
        manifest = manifest[:a.limit]
    root = os.path.dirname(os.path.abspath(a.manifest))
    os.makedirs(a.out, exist_ok=True)
    modes = ["no_ref", "with_ref"] if a.mode == "both" else [a.mode]
    if "with_ref" in modes and not any(r.get("ref") for r in manifest):
        print("note: manifest has no `ref` column values; with_ref skipped")
        modes = [m for m in modes if m != "with_ref"]
    report = ["# Tampering barrier: evaluation report", "",
              f"Manifest: `{a.manifest}`  |  images: {len(manifest)}  |  version: "
              + _version(), ""]
    for mode in modes:
        t0 = time.time()
        jobs = [(r, mode, root, a.invert_masks) for r in manifest]
        if a.workers > 1:
            with ProcessPoolExecutor(max_workers=a.workers) as ex:
                rows = []
                for i, res in enumerate(ex.map(eval_one, jobs, chunksize=4), 1):
                    rows.append(res)
                    if i % 100 == 0:
                        print(f"[{mode}] {i}/{len(jobs)}", flush=True)
        else:
            rows = [eval_one(j) for j in jobs]
        with open(os.path.join(a.out, f"results_{mode}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        s = summarize(rows)
        with open(os.path.join(a.out, f"summary_{mode}.json"), "w", encoding="utf-8") as f:
            json.dump(s, f, indent=2)
        has_roc = write_roc(rows, os.path.join(a.out, f"roc_{mode}.png"))
        nfail = save_failures(rows, manifest, mode, root, a.out, a.save_failures) if a.save_failures else 0
        report.append(md_section(mode, s))
        if has_roc:
            report.append(f"![ROC {mode}](roc_{mode}.png)\n")
        print(f"[{mode}] done in {time.time() - t0:.0f}s: AUC={s['auc_score']}, "
              f"flagged-F1={s['flagged']['f1']}, flagged-FPR={s['flagged']['fpr']}, errors={s['n_errors']}, "
              f"failure images saved={nfail}")
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    print("report:", os.path.join(a.out, "report.md"))


def _version():
    try:
        from app.services.ela_forensics import VERSION
        return VERSION
    except Exception:
        return "unknown"


if __name__ == "__main__":
    sys.exit(main())
