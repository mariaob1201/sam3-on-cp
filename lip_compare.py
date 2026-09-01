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
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
from ultralytics.models.sam import SAM3SemanticPredictor

RESULTS_PATH = "results/comparison_log.csv"

# config.yaml is hand-edited (sam3/landmarker/dataset settings) and never written by this module,
# so comments in it are never at risk of being silently dropped by a yaml.safe_dump round-trip.
CONFIG_PATH = "config.yaml"

# single_face_images.yaml is machine-managed (written by get_single_face_images) and safe to
# delete/regenerate at any time; kept separate from config.yaml so rewriting it can never touch
# (and silently strip comments from) the hand-edited file.
CACHE_PATH = ".cache/single_face_images.yaml"

# MediaPipe FaceMesh upper-lip contour indices (outer + inner)
UPPER_LIP_IDX = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
                 308, 415, 310, 311, 312, 13, 82, 81, 80, 191, 78]


def list_images(folder, exts=(".jpg", ".jpeg", ".png")):
    """All image files directly inside `folder`, sorted for reproducible ordering."""
    return sorted(
        str(p) for p in Path(folder).iterdir()
        if p.is_file() and p.suffix.lower() in exts
    )


def build_sam3_predictor(checkpoint=None, conf=None, config_path=CONFIG_PATH):
    """Build the SAM3 predictor. Any argument left as None falls back to config.yaml's `sam3:`
    section (see the checked-in config.yaml for the available keys and their defaults)."""
    cfg = load_config(config_path).get("sam3", {})
    checkpoint = checkpoint if checkpoint is not None else cfg.get("checkpoint", "sam3.pt")
    conf = conf if conf is not None else cfg.get("conf", 0.25)

    # Ultralytics predictors are configured via an "overrides" dict rather than kwargs directly
    overrides = dict(
        conf=conf,             # minimum confidence for a detected region to be kept
        task="segment",        # produce masks, not just boxes
        mode="predict",        # inference mode (vs. train/val)
        model=checkpoint,      # local .pt checkpoint file to load
        save=False,            # don't write annotated images to disk automatically
    )
    return SAM3SemanticPredictor(overrides=overrides)  # builds + loads the model on construction


def build_landmarker(model_path=None, max_faces=None, config_path=CONFIG_PATH):
    """Build the MediaPipe FaceLandmarker. Any argument left as None falls back to config.yaml's
    `landmarker:` section (see the checked-in config.yaml for the available keys and their
    defaults)."""
    cfg = load_config(config_path).get("landmarker", {})
    model_path = model_path if model_path is not None else cfg.get("model_path", "face_landmarker.task")
    max_faces = max_faces if max_faces is not None else cfg.get("max_faces", 5)

    # delegate=CPU: mediapipe's default GPU/Metal delegate crashes outside an app bundle on macOS
    # max_faces>1 so multi-face images can actually be detected as such (and skipped), rather
    # than silently returning just one of the faces.
    base_options = BaseOptions(model_asset_path=model_path, delegate=BaseOptions.Delegate.CPU)
    return vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(base_options=base_options, num_faces=max_faces)
    )


def get_sam3_masks(predictor, image_path, prompt):
    predictor.set_image(image_path)  # load + preprocess the image into the model
    r = predictor(text=[prompt])[0]  # run inference with the text prompt; [0] = this one image's result
    if r.masks is None or len(r.masks.data) == 0:
        # no region matched the prompt above the confidence threshold
        return np.zeros((0, 0, 0), dtype=bool), np.array([])
    # r.masks.data: one boolean mask per detected instance, shape (n_instances, H, W)
    # r.boxes.conf: each instance's confidence score, same order as the masks
    # .cpu().numpy(): move off the inference device (mps/cuda) to a plain numpy array
    return r.masks.data.cpu().numpy().astype(bool), r.boxes.conf.cpu().numpy()


def get_lip_landmarks(landmarker, image_path, indices=UPPER_LIP_IDX):
    """Returns (img_rgb, pts, n_faces). pts is empty unless exactly one face was found —
    with 0 or 2+ faces, n_faces tells the caller why, without guessing which face to use."""
    img_bgr = cv2.imread(image_path)
    h, w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb))
    n_faces = len(result.face_landmarks)
    if n_faces != 1:
        return img_rgb, np.zeros((0, 2)), n_faces
    lm = result.face_landmarks[0]
    pts = np.array([[lm[i].x * w, lm[i].y * h] for i in indices])
    return img_rgb, pts, n_faces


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
        "sam3_mask_px": int(mask_union.sum()), 
        "landmark_mask_px": int(lm_mask.sum()),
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


def compare_image(sam3, landmarker, image_path, prompt="upper lip", skip_multi_face=True):
    """Run both models on one image and return (summary_row, df, img_rgb, masks, confs, pts).

    summary_row includes a unique "case_id" and "timestamp" so results from separate runs
    can be told apart once logged (see save_results). If skip_multi_face is True (default),
    images with 0 or 2+ detected faces are skipped without running SAM3 (cheaper, and avoids
    guessing which face is the cleft case in a multi-face photo).
    """
    case_id = make_case_id(image_path, prompt)
    timestamp = datetime.now(timezone.utc).isoformat()

    # face-landmark check first: cheaper than SAM3, and tells us whether to skip at all
    img_rgb, pts, n_faces = get_lip_landmarks(landmarker, image_path)
    if skip_multi_face and n_faces != 1:
        reason = "no face detected" if n_faces == 0 else f"{n_faces} faces detected"
        row = {"case_id": case_id, "timestamp": timestamp, "image": image_path, "prompt": prompt,
               "iou": np.nan, "dice": np.nan, "sam3_mask_px": 0, "landmark_mask_px": 0,
               "n_sam3_instances": np.nan, "n_landmarks_found": pts.shape[0],
               "n_faces": n_faces, "skipped_reason": reason}
        return row, None, img_rgb, np.zeros((0, 0, 0), dtype=bool), np.array([]), pts

    masks, confs = get_sam3_masks(sam3, image_path, prompt)
    if masks.shape[0] == 0 or pts.shape[0] == 0:
        row = {"case_id": case_id, "timestamp": timestamp, "image": image_path, "prompt": prompt,
               "iou": np.nan, "dice": np.nan, "sam3_mask_px": 0, "landmark_mask_px": 0,
               "n_sam3_instances": masks.shape[0], "n_landmarks_found": pts.shape[0],
               "n_faces": n_faces, "skipped_reason": None}
        return row, None, img_rgb, masks, confs, pts

    mask_union = np.any(masks, axis=0)
    df, summary = mask_landmark_stats(mask_union, pts, img_rgb.shape[:2])
    row = {"case_id": case_id, "timestamp": timestamp, "image": image_path, "prompt": prompt,
           **summary, "n_sam3_instances": masks.shape[0], "n_landmarks_found": pts.shape[0],
           "n_faces": n_faces, "skipped_reason": None}
    return row, df, img_rgb, masks, confs, pts


def filter_single_face(landmarker, image_paths):
    """Keep only images where MediaPipe finds exactly one face.

    Cheap pre-filter (landmark detection only, no SAM3) to run before sampling/comparing, so a
    batch of N images isn't mostly wasted on multi-face photos (e.g. before/after composites)
    that compare_image would skip anyway.
    """
    kept = []
    for path in image_paths:
        _, _, n_faces = get_lip_landmarks(landmarker, path)
        if n_faces == 1:
            kept.append(path)
    return kept


def load_config(path=CONFIG_PATH):
    """Load the hand-edited config.yaml (sam3/landmarker/dataset settings, ...). {} if missing."""
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_cache(path=CACHE_PATH):
    """Load the machine-managed single-face-image cache. {} if missing."""
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def save_cache(cache, path=CACHE_PATH):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cache, f, sort_keys=False)
    return path


def get_single_face_images(landmarker, image_paths, dataset_key="default",
                            cache_path=CACHE_PATH, force_refresh=False):
    """Single-face image paths for this set, from the cache file when available.

    The face-count scan (filter_single_face) only needs to run once per dataset: the result is
    cached under single_face_images[dataset_key] in CACHE_PATH and reused on later calls, instead
    of re-scanning every image on every run. Pass force_refresh=True (e.g. after adding new images
    to the dataset) to redo the scan and overwrite the cached list.
    """
    cache = load_cache(cache_path)
    cached = cache.setdefault("single_face_images", {})
    if not force_refresh and dataset_key in cached:
        return cached[dataset_key]

    single_face = filter_single_face(landmarker, image_paths)
    cached[dataset_key] = single_face
    save_cache(cache, cache_path)
    return single_face


def compare_images(sam3, landmarker, image_paths, prompt="upper lip"):
    """Run compare_image over a list of images, returning one combined results DataFrame."""
    rows = []
    for path in image_paths:
        row, *_ = compare_image(sam3, landmarker, path, prompt)
        rows.append(row)
    return pd.DataFrame(rows)


def save_results(df, path=RESULTS_PATH):
    """Merge rows into a persistent CSV log (creates the file on first call).

    Safe to call once per run with the full results_df, or per-case with a single-row DataFrame
    (e.g. pd.DataFrame([row])) — every row already carries its own unique case_id. Reads the
    existing log and concatenates (rather than blindly appending) so that adding a new column
    later doesn't corrupt older rows with a mismatched column count.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if os.path.exists(path):
        existing = pd.read_csv(path)
        combined = pd.concat([existing, df], ignore_index=True, sort=False)
    else:
        combined = df
    combined.to_csv(path, index=False)
    return path


def load_results(path=RESULTS_PATH):
    """Load the full history of past logged runs, or an empty DataFrame if none yet."""
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path)
