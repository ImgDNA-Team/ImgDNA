# Evaluation toolkit (Week 4, Person 3)

Measures how well the tampering barrier (`app/services/ela_forensics.py`) detects edits and locates them.
Run everything from the project root (the folder that contains `app/`). Extra dependency: `pip install -r requirements-eval.txt`.

## 1. Real datasets (CASIA v2, Columbia)  ->  scenario "no reference"
    python -m evaluation.build_manifest --name casia --authentic <CASIA2\Au> --tampered <CASIA2\Tp> --masks <GT folder> --out <work>\casia\manifest.csv --limit 400
    python -m evaluation.run_eval --manifest <work>\casia\manifest.csv --mode no_ref --out <work>\casia\results --workers 4
Check the line "masks matched for X/Y": if it is low, the mask file naming differs; look at a few mask names and tell me.
If masks come out black-on-white, add `--invert-masks`.

## 2. Your own photos  ->  scenario "registered original available" (the real project case)
    python -m evaluation.make_synthetic_set --originals <folder with 30-50 photos> --out <work>\mine
    python -m evaluation.run_eval --manifest <work>\mine\manifest.csv --mode both --out <work>\mine\results
The generator makes unmodified versions (identical, resize, recompress, noise) that must NOT be flagged, and edited
versions (splice, copy_move, retouch, remove) with ground-truth masks.

## Output (`--out`)
`report.md` (tables for the report), `summary_<mode>.json`, `results_<mode>.csv` (one row per image),
`roc_<mode>.png`, and `failures_<mode>/` with overlay / ELA map / heat-map of the worst false alarms and misses.

## How to read the numbers
- **False-positive rate** is the most important one: share of unmodified images wrongly flagged.
- "flagged" counts `suspicious` + `tampered`; "strict" counts `tampered` only.
- Images that could not be decided (`inconclusive`, `reference_mismatch`) count as "not flagged"; their share is reported.
- Localization uses the returned boxes (not exact pixels): IoU of all boxes vs. the ground-truth mask, and whether the top-ranked box hits the edit.
