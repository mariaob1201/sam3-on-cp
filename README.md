# Quantifying Agreement Between Promptable Segmentation (SAM3) and Landmark-Based Localization (MediaPipe) for Uncertainty-Aware Cleft Lip Segmentation

This repository provides a pipeline for comparing two foundation-model approaches to upper lip localization on cleft lip images: SAM3 (via text-promptable semantic segmentation) and MediaPipe FaceLandmarker (via geometric landmark detection).

## How the comparison works

SAM3 and MediaPipe produce two structurally different kinds of output, and `lip_compare.py`
converts them to a common representation before they can be compared.

**SAM3** (`get_sam3_masks`, via `SAM3SemanticPredictor`) is prompted with a text string (e.g.
`"upper lip"`), which is embedded and matched against dense per-region image features (the same
text/image joint-embedding mechanism CLIP-style open-vocabulary models use — no lip-specific logic
involved). Its output is **dense**: one boolean pixel mask per detected instance,
`masks: np.ndarray[bool]` of shape `(n_instances, H, W)`, plus a `confs: np.ndarray[float]` of
per-instance confidence scores.

Use: 
- https://sam3ai.com/download/ (*being the choise for implementation)
- https://docs.ultralytics.com/models/sam-3

**MediaPipe** (`get_lip_landmarks`, via `FaceLandmarker`) instead returns **sparse** geometry: 22
specific `(x, y)` pixel coordinates (`UPPER_LIP_IDX`) tracing the upper-lip contour of its 478-point
face mesh — `pts: np.ndarray[float]` of shape `(22, 2)`. It says nothing about any pixel that isn't
one of those 22 points.

**Comparison**

A `(H, W)` grid and a `(22, 2)` point list aren't directly comparable, so `mask_landmark_stats`
converts the landmark points into a mask too:

```python
cv2.fillPoly(lm_mask, [pts.astype(np.int32)], 1)  # sparse points -> dense (H, W) polygon mask
```

With both sides now the same `(H, W)` boolean-grid type, two different comparisons become possible:

- **Region overlap** — `iou` / `dice` between `mask_union` (all SAM3 instances OR'd together) and
  `lm_mask` (the filled landmark polygon).
- **Per-point distance** — for each of the original 22 landmark points (not the filled polygon),
  the signed pixel distance to `mask_union`'s boundary via `cv2.pointPolygonTest` (negative =
  inside the mask, positive = outside). This is what revealed a bimodal split on our cleft test
  images — some landmarks sit right at the SAM3 boundary, others 30-55px outside it — that a single
  averaged IoU number would have hidden.

Every case run through `compare_image`/`compare_images` is logged to `results/comparison_log.csv`
with a unique `case_id`, so results accumulate across sessions instead of being overwritten.

## References

Datasets:
1) CLP-NC: Comprehensive Dataset for Machine Learning-Based Morphological Analysis of Cleft Lip and Palate Variants Using Multimodal Medical Imaging
2) https://www.nature.com/articles/s41598-025-86588-6 from Nature

References:
1) https://github.com/Stanford-AIMI/MASS Uses SAM2 to propagate images from 2D to 3D and learn representations of such data Venue: CVPR 26'
2) SAM3


