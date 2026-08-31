"""Helpers for comparing SAM3 text-prompted segmentation against MediaPipe face
landmarks on the upper-lip region of cleft-lip reference images.

Usage in a notebook:

    from lip_compare import *

    sam3 = build_sam3_predictor()
    landmarker = build_landmarker()

    masks, confs = get_sam3_masks(sam3, "data/cleft2.jpg", "upper lip")
    img_rgb, pts = get_lip_landmarks(landmarker, "data/cleft2.jpg")
    df, summary = mask_landmark_stats(np.any(masks, axis=0), pts, img_rgb.shape[:2])
"""

import os
import uuid
from datetime import datetime, timezone

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
from ultralytics.models.sam import SAM3SemanticPredictor

RESULTS_PATH = "results/comparison_log.csv"

# MediaPipe FaceMesh upper-lip contour indices (outer + inner)
UPPER_LIP_IDX = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
                 308, 415, 310, 311, 312, 13, 82, 81, 80, 191, 78]


def build_sam3_predictor(checkpoint="sam3.pt", conf=0.25):
    overrides = dict(conf=conf, task="segment", mode="predict", model=checkpoint, save=False)
    return SAM3SemanticPredictor(overrides=overrides)


def build_landmarker(model_path="face_landmarker.task"):
    # delegate=CPU: mediapipe's default GPU/Metal delegate crashes outside an app bundle on macOS
    base_options = BaseOptions(model_asset_path=model_path, delegate=BaseOptions.Delegate.CPU)
    return vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(base_options=base_options, num_faces=1)
    )


def get_sam3_masks(predictor, image_path, prompt):
    predictor.set_image(image_path)
    r = predictor(text=[prompt])[0]
    if r.masks is None or len(r.masks.data) == 0:
        return np.zeros((0, 0, 0), dtype=bool), np.array([])
    return r.masks.data.cpu().numpy().astype(bool), r.boxes.conf.cpu().numpy()


def get_lip_landmarks(landmarker, image_path, indices=UPPER_LIP_IDX):
    img_bgr = cv2.imread(image_path)
    h, w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb))
    if not result.face_landmarks:
        return img_rgb, np.zeros((0, 2))
    lm = result.face_landmarks[0]
    return img_rgb, np.array([[lm[i].x * w, lm[i].y * h] for i in indices])


def crop_bounds(mask, pts, pad_frac=0.35):
    h, w = mask.shape
    ys, xs = np.where(mask)
    x0, x1 = min(xs.min(), int(pts[:, 0].min())), max(xs.max(), int(pts[:, 0].max()))
    y0, y1 = min(ys.min(), int(pts[:, 1].min())), max(ys.max(), int(pts[:, 1].max()))
    pad = int(pad_frac * max(x1 - x0, y1 - y0))
    return max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)


def plot_overlay(img_rgb, masks, pts, title="", ax=None):
    mask_union = np.any(masks, axis=0) if len(masks) else np.zeros(img_rgb.shape[:2], dtype=bool)
    x0, y0, x1, y1 = crop_bounds(mask_union, pts)
    crop_img, crop_pts = img_rgb[y0:y1, x0:x1], pts - [x0, y0]

    ax = ax or plt.subplots(figsize=(6, 6))[1]
    ax.imshow(crop_img)
    colors = [(1, 0.2, 0.2), (0.2, 0.5, 1), (1, 0.8, 0.1)]
    for i, m in enumerate(masks):
        overlay = np.zeros((*m[y0:y1, x0:x1].shape, 4))
        overlay[m[y0:y1, x0:x1]] = (*colors[i % len(colors)], 0.45)
        ax.imshow(overlay)
    ax.scatter(crop_pts[:, 0], crop_pts[:, 1], c="lime", s=25, edgecolors="black", linewidths=0.5, zorder=3)
    ax.set_title(title)
    ax.axis("off")
    return ax


def mask_landmark_stats(mask_union, pts, img_shape, landmark_ids=UPPER_LIP_IDX):
    h, w = img_shape
    lm_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(lm_mask, [pts.astype(np.int32)], 1)
    lm_mask = lm_mask.astype(bool)

    intersection = np.logical_and(mask_union, lm_mask).sum()
    union = np.logical_or(mask_union, lm_mask).sum()
    iou = intersection / union if union else 0.0
    dice = 2 * intersection / (mask_union.sum() + lm_mask.sum()) if (mask_union.sum() + lm_mask.sum()) else 0.0

    contours, _ = cv2.findContours(mask_union.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    signed_dists = np.full(len(pts), np.nan)
    if contours:
        main_contour = max(contours, key=cv2.contourArea)
        signed_dists = np.array([
            -cv2.pointPolygonTest(main_contour, (float(x), float(y)), True) for x, y in pts
        ])

    df = pd.DataFrame({
        "landmark_id": landmark_ids,
        "x": pts[:, 0], "y": pts[:, 1],
        "dist_to_mask": signed_dists,
        "inside_mask": signed_dists < 0,
    })
    summary = {
        "iou": iou, "dice": dice,
        "sam3_mask_px": int(mask_union.sum()), "landmark_mask_px": int(lm_mask.sum()),
    }
    return df, summary


def plot_distance_distribution(df, title=""):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(df["dist_to_mask"], bins=10, color="steelblue", edgecolor="black")
    axes[0].axvline(0, color="red", linestyle="--", label="mask boundary")
    axes[0].set_xlabel("distance to SAM3 mask (px, + = outside)")
    axes[0].set_ylabel("count")
    axes[0].legend()
    axes[1].boxplot(df["dist_to_mask"])
    axes[1].axhline(0, color="red", linestyle="--")
    axes[1].set_ylabel("distance to SAM3 mask (px)")
    fig.suptitle(title)
    plt.tight_layout()
    return fig


def make_case_id(image_path, prompt):
    """A short, unique, sortable id for one comparison run: <image_stem>__<prompt>__<time>_<rand>."""
    stem = os.path.splitext(os.path.basename(image_path))[0]
    prompt_slug = prompt.strip().lower().replace(" ", "-")
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short_uid = uuid.uuid4().hex[:6]
    return f"{stem}__{prompt_slug}__{ts}_{short_uid}"


def compare_image(sam3, landmarker, image_path, prompt="upper lip"):
    """Run both models on one image and return (summary_row, df, img_rgb, masks, confs, pts).

    summary_row includes a unique "case_id" and "timestamp" so results from separate runs
    can be told apart once logged (see save_results).
    """
    case_id = make_case_id(image_path, prompt)
    timestamp = datetime.now(timezone.utc).isoformat()

    masks, confs = get_sam3_masks(sam3, image_path, prompt)
    img_rgb, pts = get_lip_landmarks(landmarker, image_path)
    if masks.shape[0] == 0 or pts.shape[0] == 0:
        row = {"case_id": case_id, "timestamp": timestamp, "image": image_path, "prompt": prompt,
               "iou": np.nan, "dice": np.nan, "sam3_mask_px": 0, "landmark_mask_px": 0,
               "n_sam3_instances": masks.shape[0], "n_landmarks_found": pts.shape[0]}
        return row, None, img_rgb, masks, confs, pts

    mask_union = np.any(masks, axis=0)
    df, summary = mask_landmark_stats(mask_union, pts, img_rgb.shape[:2])
    row = {"case_id": case_id, "timestamp": timestamp, "image": image_path, "prompt": prompt,
           **summary, "n_sam3_instances": masks.shape[0], "n_landmarks_found": pts.shape[0]}
    return row, df, img_rgb, masks, confs, pts


def compare_images(sam3, landmarker, image_paths, prompt="upper lip"):
    """Run compare_image over a list of images, returning one combined results DataFrame."""
    rows = []
    for path in image_paths:
        row, *_ = compare_image(sam3, landmarker, path, prompt)
        rows.append(row)
    return pd.DataFrame(rows)


def save_results(df, path=RESULTS_PATH):
    """Append rows to a persistent CSV log (creates the file, with header, on first call).

    Safe to call once per run with the full results_df, or per-case with a single-row DataFrame
    (e.g. pd.DataFrame([row])) — every row already carries its own unique case_id.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    write_header = not os.path.exists(path)
    df.to_csv(path, mode="a", header=write_header, index=False)
    return path


def load_results(path=RESULTS_PATH):
    """Load the full history of past logged runs, or an empty DataFrame if none yet."""
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path)
