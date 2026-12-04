"""Smoke tests for the evaluation toolkit (small and fast)."""
import csv
import json
import os

import numpy as np
from PIL import Image

from evaluation import make_synthetic_set, build_manifest, run_eval


def test_synthetic_set_has_matching_masks_and_labels(tmp_path):
    out = str(tmp_path / "set")
    make_synthetic_set.main(["--demo", "3", "--out", out])
    rows = list(csv.DictReader(open(os.path.join(out, "manifest.csv"), encoding="utf-8")))
    assert len(rows) == 3 * 8 and {r["label"] for r in rows} == {"0", "1"}
    for r in rows:
        assert os.path.exists(os.path.join(out, r["image"])) and os.path.exists(os.path.join(out, r["ref"]))
        if r["label"] == "1":
            m = np.asarray(Image.open(os.path.join(out, r["mask"])))
            img = Image.open(os.path.join(out, r["image"]))
            assert m.shape == (img.height, img.width) and 0.01 < (m > 0).mean() < 0.35   # edit area is real
            assert abs((m > 0).mean() - float(r["area_fraction"])) < 0.01
        else:
            assert r["mask"] == ""


def test_run_eval_end_to_end(tmp_path):
    out = str(tmp_path / "set"); res = str(tmp_path / "res")
    make_synthetic_set.main(["--demo", "3", "--out", out])
    run_eval.main(["--manifest", os.path.join(out, "manifest.csv"), "--out", res, "--mode", "both",
                   "--workers", "1", "--save-failures", "1"])
    for f in ("report.md", "results_no_ref.csv", "results_with_ref.csv", "summary_with_ref.json"):
        assert os.path.exists(os.path.join(res, f))
    s = json.load(open(os.path.join(res, "summary_with_ref.json")))
    assert s["n_errors"] == 0 and s["n_valid"] == 24 and 0 <= s["auc_score"] <= 1
    assert set(s["per_op"]) == {"identical", "resize", "recompress", "noise", "splice", "copy_move", "retouch", "remove"}
    assert s["localization"]["n"] == 12
    # with the registered original, unmodified images (resize / recompress / noise) must not be accused
    assert s["flagged"]["fpr"] == 0.0
    # and the reference helps: splices (the most visible edit) are found
    assert s["per_op"]["splice"]["flagged_rate"] >= 0.6


def test_bad_file_is_reported_not_fatal(tmp_path):
    bad = tmp_path / "broken.jpg"; bad.write_bytes(b"not an image")
    man = tmp_path / "m.csv"
    man.write_text("image,label,op,ref,mask,area_fraction,group\nbroken.jpg,1,tampered,,,,x\n", encoding="utf-8")
    run_eval.main(["--manifest", str(man), "--out", str(tmp_path / "r"), "--mode", "no_ref",
                   "--workers", "1", "--save-failures", "0"])
    s = json.load(open(tmp_path / "r" / "summary_no_ref.json"))
    assert s["n_errors"] == 1 and s["n_valid"] == 0


def test_build_manifest_matches_masks_by_common_naming(tmp_path):
    for d in ("Au", "Tp", "GT"):
        (tmp_path / d).mkdir()
    for n in ("a1", "a2"):
        Image.new("RGB", (64, 64)).save(tmp_path / "Au" / f"{n}.jpg")
    for n in ("t1", "t2"):
        Image.new("RGB", (64, 64)).save(tmp_path / "Tp" / f"{n}.jpg")
    Image.new("L", (64, 64)).save(tmp_path / "GT" / "t1_gt.png")            # CASIA style
    Image.new("L", (64, 64)).save(tmp_path / "GT" / "t2_edgemask_3.png")    # Columbia style
    out = tmp_path / "m.csv"
    build_manifest.main(["--name", "x", "--authentic", str(tmp_path / "Au"), "--tampered", str(tmp_path / "Tp"),
                         "--masks", str(tmp_path / "GT"), "--out", str(out)])
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    t = {os.path.basename(r["image"]): r for r in rows if r["label"] == "1"}
    assert t["t1.jpg"]["mask"].endswith("t1_gt.png") and t["t2.jpg"]["mask"].endswith("t2_edgemask_3.png")
    assert sum(r["label"] == "0" for r in rows) == 2 and all(r["ref"] == "" for r in rows)
