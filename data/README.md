# Data Directory

This directory is reserved for local traffic videos, sample frames, and evaluation annotations during development and testing.

## Privacy & Repository Rules

- **Do not commit raw traffic videos or unblurred number-plate images** to Git. Everything inside `data/` except this `README.md` is excluded via `.gitignore`.
- Number plates identify individuals. Any plate images included in documentation or reports must be blurred.
- Do not include footage of private individuals recorded without permission.
- Do not commit model weights or generated CSV outputs.
- Reference public datasets via links or share evaluation data separately in a non-public location.

## Ground-Truth Annotations

- Ground-truth CSV annotations (`vehicle_class,first_seen_seconds`) must be **manually verified** against the corresponding video before reporting evaluation metrics.
- [evaluation/ground_truth_template.csv](../evaluation/ground_truth_template.csv) is a **header-only schema template** and contains no real annotations or labels.

## Provenance Log

Source URLs, licence details, and camera-type notes must be recorded here **before** using any dataset or video clip for formal evaluation. Do not add unverified attributions.

| Local Filename / Folder | Source (URL or Description) | Licence | Camera Type / Notes |
| --- | --- | --- | --- |
| *(none recorded yet)* | — | — | — |

> No datasets, video clips, or pretrained model weights are bundled in this repository.
