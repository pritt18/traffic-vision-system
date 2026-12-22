# Evaluation Guide

`evaluate.py` measures **unique-vehicle counting and first-seen timing** by comparing pipeline predictions against manually annotated ground truth.

## Ground Truth Format

Copy `ground_truth_template.csv` to a local file (for example `evaluation/ground_truth.csv`) and add one row per manually verified unique vehicle:

```text
vehicle_class,first_seen_seconds
```

- `vehicle_class`: one of `car`, `motorcycle`, `bus`, `truck`
- `first_seen_seconds`: finite, non-negative timestamp in seconds when that vehicle first appears in the video

The template is intentionally header-only so fictional annotations are never mistaken for real ground truth.

## Running Evaluation

```bash
python evaluation/evaluate.py \
  --predictions outputs/results.csv \
  --ground-truth evaluation/ground_truth.csv \
  --tolerance 2.0
```

- `--predictions`: CSV produced by the pipeline (`vehicle_class,plate_text,first_seen_seconds`).
- `--ground-truth`: manually verified annotation CSV (`vehicle_class,first_seen_seconds`).
- `--tolerance`: maximum absolute timestamp difference (in seconds) allowed for a match (default: `2.0`).

Neither input file is modified.

## Matching & Metric Definitions

- **One-to-one optimal matching:** Predictions and ground-truth vehicles are matched only when they share the same `vehicle_class` and `|pred_time - gt_time| <= tolerance`. Sorted timestamps are matched using deterministic 1D dynamic programming that maximizes the total number of matches and, among maximum-cardinality solutions, minimizes total absolute timestamp difference.
- **Metrics (per class and micro-averaged overall):**
  - `TP`: matched vehicles
  - `FP`: unmatched predictions
  - `FN`: unmatched ground-truth vehicles
  - `Precision = TP / (TP + FP)` (`0.0` when denominator is zero)
  - `Recall = TP / (TP + FN)` (`0.0` when denominator is zero)
  - `F1 = 2 * Precision * Recall / (Precision + Recall)` (`0.0` when denominator is zero)

## Scope & Limitations

- These metrics evaluate **unique-vehicle counting only**. License-plate OCR accuracy is **not** evaluated because plate text ground truth is outside this schema.
- Reported numbers are only meaningful when annotations are manually verified against the actual video.
