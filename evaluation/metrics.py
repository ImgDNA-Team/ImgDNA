"""Evaluation metrics (numpy only, so they run anywhere the project runs)."""
import numpy as np

NAN = float("nan")


def _div(a, b):
    return a / b if b else NAN


def confusion(y_true, y_pred):
    """Image-level confusion matrix + derived rates. Positive class = tampered."""
    t = np.asarray(y_true, bool)
    p = np.asarray(y_pred, bool)
    tp, fp = int((t & p).sum()), int((~t & p).sum())
    tn, fn = int((~t & ~p).sum()), int((t & ~p).sum())
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, n=int(t.size),
                accuracy=_div(tp + tn, t.size),
                precision=_div(tp, tp + fp),
                recall=_div(tp, tp + fn),
                f1=_div(2 * tp, 2 * tp + fp + fn),
                fpr=_div(fp, fp + tn))          # share of unmodified images wrongly flagged


def auc(y_true, scores):
    """ROC AUC via the rank (Mann-Whitney) formula; ties get average ranks."""
    y = np.asarray(y_true, bool)
    s = np.asarray(scores, float)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return NAN
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    avg_rank = np.cumsum(counts) - (counts - 1) / 2.0
    ranks = avg_rank[inv]
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def roc_points(y_true, scores):
    """(fpr, tpr) arrays, from (0,0) to (1,1)."""
    y = np.asarray(y_true, bool)
    s = np.asarray(scores, float)
    n1, n0 = max(int(y.sum()), 1), max(int((~y).sum()), 1)
    fpr, tpr = [0.0], [0.0]
    for th in sorted(set(s.tolist()), reverse=True):
        pred = s >= th
        tpr.append(float((y & pred).sum() / n1))
        fpr.append(float((~y & pred).sum() / n0))
    return np.array(fpr), np.array(tpr)


# ------------------------------------------------------------------ localization
def boxes_to_mask(regions, size):
    """Rasterize normalized boxes (nx, ny, nw, nh in 0..1) onto a (W, H) canvas."""
    W, H = size
    m = np.zeros((H, W), bool)
    for r in regions:
        x1, y1 = int(round(r["nx"] * W)), int(round(r["ny"] * H))
        x2, y2 = int(round((r["nx"] + r["nw"]) * W)), int(round((r["ny"] + r["nh"]) * H))
        m[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = True
    return m


def mask_scores(pred, gt):
    """Pixel-level IoU / precision / recall / F1 of a predicted mask against ground truth."""
    pred, gt = np.asarray(pred, bool), np.asarray(gt, bool)
    inter = int((pred & gt).sum())
    union = int((pred | gt).sum())
    ps, gs = int(pred.sum()), int(gt.sum())
    return dict(iou=_div(inter, union) if union else NAN,
                precision=_div(inter, ps) if ps else 0.0,
                recall=_div(inter, gs) if gs else NAN,
                f1=_div(2 * inter, ps + gs) if (ps + gs) else NAN)


def localization(regions, gt_mask):
    """Score the detected regions (sorted best first) against a boolean ground-truth mask."""
    H, W = gt_mask.shape
    allm = boxes_to_mask(regions, (W, H))
    s = mask_scores(allm, gt_mask)
    top = mask_scores(boxes_to_mask(regions[:1], (W, H)), gt_mask) if regions else dict(iou=0.0)
    return dict(iou=s["iou"] if regions else 0.0, loc_precision=s["precision"],
                loc_recall=s["recall"], loc_f1=s["f1"] if regions else 0.0, top1_iou=top["iou"])
