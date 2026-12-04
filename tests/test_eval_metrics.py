import math
import numpy as np
import pytest
from evaluation.metrics import confusion, auc, roc_points, boxes_to_mask, mask_scores, localization


def test_confusion_by_hand():
    c = confusion([1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 0])
    assert (c["tp"], c["fp"], c["tn"], c["fn"]) == (2, 1, 3, 1)
    assert c["accuracy"] == pytest.approx(5 / 7) and c["precision"] == pytest.approx(2 / 3)
    assert c["recall"] == pytest.approx(2 / 3) and c["f1"] == pytest.approx(2 / 3)
    assert c["fpr"] == pytest.approx(1 / 4)


def test_confusion_no_positives_is_nan_not_crash():
    c = confusion([0, 0], [0, 0])
    assert c["fpr"] == 0 and math.isnan(c["recall"]) and math.isnan(c["f1"])


def test_auc_known_values():
    assert auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)   # textbook example
    assert auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5                      # all ties
    assert math.isnan(auc([1, 1], [0.2, 0.3]))


def test_auc_matches_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.random(200) + 0.3 * y, 1)                                  # many ties
    assert auc(y, s) == pytest.approx(sk.roc_auc_score(y, s))


def test_roc_points_endpoints_and_monotonic():
    f, t = roc_points([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    assert (f[0], t[0]) == (0, 0) and (f[-1], t[-1]) == (1, 1)
    assert (np.diff(f) >= 0).all() and (np.diff(t) >= 0).all()


def test_boxes_to_mask_and_scores():
    m = boxes_to_mask([dict(nx=0.5, ny=0.0, nw=0.5, nh=0.5)], (100, 100))
    assert m.sum() == 50 * 50 and m[:50, 50:].all()
    gt = np.zeros((100, 100), bool); gt[0:50, 50:100] = True
    assert mask_scores(m, gt)["iou"] == 1.0
    half = np.zeros((100, 100), bool); half[0:50, 50:75] = True
    s = mask_scores(half, gt)
    assert s["iou"] == pytest.approx(0.5) and s["precision"] == 1.0 and s["recall"] == pytest.approx(0.5)


def test_localization_no_regions_is_a_miss():
    gt = np.zeros((50, 50), bool); gt[10:20, 10:20] = True
    loc = localization([], gt)
    assert loc["iou"] == 0.0 and loc["top1_iou"] == 0.0 and loc["loc_f1"] == 0.0


def test_localization_top1_uses_best_region_only():
    gt = np.zeros((100, 100), bool); gt[0:50, 0:50] = True
    regs = [dict(nx=0, ny=0, nw=0.5, nh=0.5), dict(nx=0.6, ny=0.6, nw=0.3, nh=0.3)]
    loc = localization(regs, gt)
    assert loc["top1_iou"] == 1.0 and loc["iou"] < 1.0 and loc["loc_recall"] == 1.0
