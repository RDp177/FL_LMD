"""
preprocess.py — Full preprocessing pipeline for the FL Landslide system.

Replicates the three CAS Landslide pipeline steps in a single standalone script:

  Step 1 — Crop
    Slide a PATCH_SIZE × PATCH_SIZE window (stride = PATCH_STRIDE) across each
    raw image to produce fixed-size tiles. Images already ≤ PATCH_SIZE are used
    as-is (padded if needed).

  Step 2 — Label → Binary Mask conversion
    Raw label files may store class IDs or RGB colours.
    Any non-zero pixel → landslide (1).  Zero → background (0).
    Saves as 8-bit single-channel PNG.

  Step 3 — Quality Control
    Filters out four types of bad patches (mirrors the paper exactly):
      • Boundary fill  : >30 % pure-white pixels  → discard
      • Label ratio    : <0.1 % landslide pixels  → discard
      • Cloud cover    : >80 % very-bright pixels → discard
      • Seam artifact  : sharp brightness line     → discard

Output layout (inside config.PREPROCESSED_DIR):
    preprocessed_data/
    └── <SubDatasetName>/
        ├── img/    — cropped RGB images (.png)
        └── mask/   — binary masks       (.png)

Usage:
    python preprocess.py                          # process all subdatasets
    python preprocess.py --subdataset Wenchuan   # single subdataset
    python preprocess.py --no-qc                 # skip QC (keep all patches)
    python preprocess.py --skip-existing         # skip already-processed subdatasets
"""

import os
import sys
import shutil
import argparse
from typing import Optional
import numpy as np
from PIL import Image
from tqdm import tqdm

import config

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_IMG_EXTS  = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 helpers — Cropping
# ─────────────────────────────────────────────────────────────────────────────

def _pad_to_patch(arr: np.ndarray, patch: int) -> np.ndarray:
    """Pad image/mask array to be at least patch × patch with reflect padding."""
    h, w = arr.shape[:2]
    ph   = max(0, patch - h)
    pw   = max(0, patch - w)
    if ph == 0 and pw == 0:
        return arr
    pad  = [(0, ph), (0, pw)] + ([(0, 0)] if arr.ndim == 3 else [])
    return np.pad(arr, pad, mode="reflect")


def _crop_patches(img_arr: np.ndarray, mask_arr: np.ndarray,
                  patch: int, stride: int) -> list:
    """
    Slide a patch × patch window across img and mask arrays.
    Returns list of (img_patch, mask_patch) numpy arrays.
    """
    img_arr  = _pad_to_patch(img_arr,  patch)
    mask_arr = _pad_to_patch(mask_arr, patch)
    H, W     = img_arr.shape[:2]
    patches  = []

    for y in range(0, H - patch + 1, stride):
        for x in range(0, W - patch + 1, stride):
            ip = img_arr [y: y + patch, x: x + patch]
            mp = mask_arr[y: y + patch, x: x + patch]

            # Skip nearly-empty patches (< MIN_PATCH_COVERAGE non-zero pixels)
            if ip.mean() < 5:          # almost black → no data
                continue
            # Patches with little/no landslide coverage are still kept here —
            # Step 3 QC (_qc_label_ratio) makes the actual keep/reject decision.

            patches.append((ip, mp))

    # Always return at least one patch (centre crop) if none were found
    if not patches:
        cy, cx = max(0, (H - patch) // 2), max(0, (W - patch) // 2)
        patches.append((
            img_arr [cy: cy + patch, cx: cx + patch],
            mask_arr[cy: cy + patch, cx: cx + patch],
        ))

    return patches


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 helpers — Label → binary mask
# ─────────────────────────────────────────────────────────────────────────────

def _to_binary_mask(label_arr: np.ndarray) -> np.ndarray:
    """
    Convert any label format to a binary uint8 mask.
      • Single-channel: any value > 0 → 1
      • RGB:            non-black pixels → 1
      • RGBA:           use alpha channel or RGB non-black
    """
    if label_arr.ndim == 2:
        return (label_arr > 0).astype(np.uint8)

    if label_arr.shape[2] == 4:    # RGBA
        rgb   = label_arr[:, :, :3]
        alpha = label_arr[:, :,  3]
        # Landslide = non-black RGB with non-zero alpha
        return ((rgb.max(axis=2) > 0) & (alpha > 0)).astype(np.uint8)

    # RGB — non-black pixel = landslide
    return (label_arr.max(axis=2) > 0).astype(np.uint8)


def _load_image(path: str) -> np.ndarray:
    """Load image/label/mask from path as numpy array, handling .TIF/.tif."""
    return np.array(Image.open(path))


def _find_file(directory: str, stem: str) -> Optional[str]:
    """
    Find a file in directory matching stem (case-insensitive extension).
    Returns full path or None.
    """
    for ext in [".png", ".tif", ".tiff", ".TIF", ".TIFF", ".jpg"]:
        p = os.path.join(directory, stem + ext)
        if os.path.exists(p):
            return p
    # Brute-force scan for case-insensitive match
    if os.path.isdir(directory):
        stem_lower = stem.lower()
        for fname in os.listdir(directory):
            name, ex = os.path.splitext(fname)
            if name.lower() == stem_lower and ex.lower() in {e.lower() for e in _IMG_EXTS}:
                return os.path.join(directory, fname)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 helpers — Quality Control
# ─────────────────────────────────────────────────────────────────────────────

def _qc_boundary(img_arr: np.ndarray) -> bool:
    """Return True (PASS) if boundary-fill ratio ≤ MAX_BOUNDARY_RATIO."""
    if img_arr.ndim == 3:
        white = np.all(img_arr == 255, axis=2)
    else:
        white = img_arr == 255
    return white.mean() <= config.MAX_BOUNDARY_RATIO


def _qc_label_ratio(mask_arr: np.ndarray) -> bool:
    """Return True (PASS) if landslide proportion ≥ MIN_LABEL_RATIO."""
    return (mask_arr > 0).mean() >= config.MIN_LABEL_RATIO


def _qc_cloud(img_arr: np.ndarray) -> bool:
    """Return True (PASS) if very-bright pixel ratio ≤ MAX_CLOUD_RATIO."""
    if img_arr.ndim == 3:
        brightness = img_arr.mean(axis=2)
    else:
        brightness = img_arr.astype(float)
    return (brightness > 220).mean() <= config.MAX_CLOUD_RATIO


def _qc_seam(img_arr: np.ndarray) -> bool:
    """
    Return True (PASS) if no sharp horizontal/vertical brightness line.
    A seam is detected when any row/column has mean absolute diff > MAX_SEAM_GRADIENT.
    """
    if img_arr.ndim == 3:
        gray = img_arr.mean(axis=2)
    else:
        gray = img_arr.astype(float)

    h_diff = np.abs(np.diff(gray, axis=0))
    v_diff = np.abs(np.diff(gray, axis=1))
    h_max  = h_diff.mean(axis=1).max() if h_diff.size > 0 else 0
    v_max  = v_diff.mean(axis=0).max() if v_diff.size > 0 else 0
    return h_max < config.MAX_SEAM_GRADIENT and v_max < config.MAX_SEAM_GRADIENT


def _passes_qc(img_arr: np.ndarray, mask_arr: np.ndarray) -> tuple:
    """
    Run all four QC checks.
    Returns (passes: bool, reason: str).
    """
    if not _qc_boundary(img_arr):
        return False, "boundary"
    if not _qc_label_ratio(mask_arr):
        return False, "label_ratio"
    if not _qc_cloud(img_arr):
        return False, "cloud"
    if not _qc_seam(img_arr):
        return False, "seam"
    return True, "ok"


# ─────────────────────────────────────────────────────────────────────────────
# Per-subdataset processing
# ─────────────────────────────────────────────────────────────────────────────

def process_subdataset(sub_name: str,
                        raw_base: str,
                        out_base: str,
                        apply_qc: bool = True) -> dict:
    """
    Run Steps 1-2-3 for one subdataset.

    Returns stats dict:
        total_raw, total_patches, kept, rejected_boundary,
        rejected_label, rejected_cloud, rejected_seam
    """
    img_dir   = os.path.join(raw_base, sub_name, "img")
    label_dir = os.path.join(raw_base, sub_name, "label")
    mask_dir  = os.path.join(raw_base, sub_name, "mask")   # may already be binary

    out_img  = os.path.join(out_base, sub_name, "img")
    out_mask = os.path.join(out_base, sub_name, "mask")
    os.makedirs(out_img,  exist_ok=True)
    os.makedirs(out_mask, exist_ok=True)

    if not os.path.isdir(img_dir):
        print(f"  [SKIP] {sub_name}: img/ not found")
        return {}

    # Collect all raw image files
    raw_files = sorted(
        f for f in os.listdir(img_dir)
        if os.path.splitext(f)[1].lower() in _IMG_EXTS
    )

    stats = dict(total_raw=len(raw_files), total_patches=0, kept=0,
                 rejected=dict(boundary=0, label_ratio=0, cloud=0, seam=0))

    patch_idx = 0

    for fname in tqdm(raw_files, desc=f"  {sub_name}", leave=False):
        stem = os.path.splitext(fname)[0]

        # ── Load image ──────────────────────────────────────────────────────
        img_path = os.path.join(img_dir, fname)
        try:
            img_arr = _load_image(img_path)
        except Exception as e:
            print(f"  [warn] Cannot read {img_path}: {e}")
            continue

        if img_arr.ndim == 2:
            img_arr = np.stack([img_arr] * 3, axis=2)   # grayscale → RGB
        img_arr = img_arr[:, :, :3]                       # drop alpha if RGBA

        # ── Step 2: load/convert mask ────────────────────────────────────────
        # Priority: mask/ dir (already binary) → label/ dir (needs conversion)
        mask_arr = None

        # Try mask directory first
        mask_path = _find_file(mask_dir, stem) if os.path.isdir(mask_dir) else None
        if mask_path:
            try:
                raw_mask = _load_image(mask_path)
                mask_arr = _to_binary_mask(raw_mask)
            except Exception:
                mask_arr = None

        # Fall back to label directory
        if mask_arr is None and os.path.isdir(label_dir):
            label_path = _find_file(label_dir, stem)
            if label_path:
                try:
                    raw_label = _load_image(label_path)
                    mask_arr  = _to_binary_mask(raw_label)
                except Exception:
                    mask_arr = None

        if mask_arr is None:
            # No mask available — create all-background mask (image kept but no GT)
            mask_arr = np.zeros(img_arr.shape[:2], dtype=np.uint8)

        # Ensure mask is 2D
        if mask_arr.ndim == 3:
            mask_arr = mask_arr[:, :, 0]

        # ── Step 1: Crop into patches ────────────────────────────────────────
        H, W = img_arr.shape[:2]
        if H <= config.PATCH_SIZE and W <= config.PATCH_SIZE:
            # Small image — pad and use as single patch
            patches = [(_pad_to_patch(img_arr,  config.PATCH_SIZE)[:config.PATCH_SIZE, :config.PATCH_SIZE],
                        _pad_to_patch(mask_arr, config.PATCH_SIZE)[:config.PATCH_SIZE, :config.PATCH_SIZE])]
        else:
            patches = _crop_patches(img_arr, mask_arr,
                                    config.PATCH_SIZE, config.PATCH_STRIDE)

        stats["total_patches"] += len(patches)

        # ── Step 3: QC + save ────────────────────────────────────────────────
        for ip, mp in patches:
            if apply_qc:
                ok, reason = _passes_qc(ip, mp)
                if not ok:
                    stats["rejected"][reason] += 1
                    continue

            out_stem = f"{stem}_{patch_idx:05d}"
            Image.fromarray(ip.astype(np.uint8)).save(
                os.path.join(out_img,  out_stem + ".png"))
            Image.fromarray((mp * 255).astype(np.uint8)).save(
                os.path.join(out_mask, out_stem + ".png"))

            patch_idx         += 1
            stats["kept"]     += 1

    return stats


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def run_preprocessing(raw_data_dir: str = None,
                       out_dir: str = None,
                       subdatasets: list = None,
                       apply_qc: bool = True,
                       skip_existing: bool = False) -> dict:
    """
    Run the full preprocessing pipeline.

    Returns dict mapping subdataset_name → stats dict.
    """
    raw_data_dir = raw_data_dir or config.RAW_DATA_DIR
    out_dir      = out_dir      or config.PREPROCESSED_DIR
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.isdir(raw_data_dir):
        raise FileNotFoundError(
            f"Raw dataset not found: {raw_data_dir}\n"
            f"Set env var RAW_DATA_DIR to the correct path."
        )

    # Discover subdatasets
    all_subs = sorted([
        d for d in os.listdir(raw_data_dir)
        if os.path.isdir(os.path.join(raw_data_dir, d))
        and os.path.isdir(os.path.join(raw_data_dir, d, "img"))
    ])

    if subdatasets:
        all_subs = [s for s in all_subs if s in subdatasets]

    if not all_subs:
        raise RuntimeError(f"No subdatasets found in {raw_data_dir}")

    print("\n" + "=" * 65)
    print("  FL PREPROCESSING PIPELINE")
    print(f"  Raw data  : {raw_data_dir}")
    print(f"  Output    : {out_dir}")
    print(f"  Patch size: {config.PATCH_SIZE} × {config.PATCH_SIZE}  "
          f"stride={config.PATCH_STRIDE}")
    print(f"  QC        : {'enabled' if apply_qc else 'disabled'}")
    print(f"  Subdatasets: {len(all_subs)}")
    print("=" * 65)

    all_stats  = {}
    grand_raw  = grand_patches = grand_kept = 0

    for sub in all_subs:
        out_sub = os.path.join(out_dir, sub, "img")

        if skip_existing and os.path.isdir(out_sub) and \
                len(os.listdir(out_sub)) > 0:
            print(f"  [skip] {sub} — already processed "
                  f"({len(os.listdir(out_sub))} patches)")
            continue

        print(f"\n  Processing: {sub}")
        stats = process_subdataset(sub, raw_data_dir, out_dir, apply_qc)
        if not stats:
            continue

        rej = stats["rejected"]
        print(f"  → raw={stats['total_raw']}  patches={stats['total_patches']}  "
              f"kept={stats['kept']}  "
              f"(boundary={rej['boundary']} label={rej['label_ratio']} "
              f"cloud={rej['cloud']} seam={rej['seam']})")

        all_stats[sub]  = stats
        grand_raw      += stats["total_raw"]
        grand_patches  += stats["total_patches"]
        grand_kept     += stats["kept"]

    removed = grand_patches - grand_kept
    pct     = removed / grand_patches * 100 if grand_patches > 0 else 0

    print("\n" + "=" * 65)
    print(f"  SUMMARY")
    print(f"  Raw images    : {grand_raw}")
    print(f"  Total patches : {grand_patches}")
    print(f"  Kept (passed QC) : {grand_kept}")
    print(f"  Removed by QC    : {removed}  ({pct:.1f}%)")
    print(f"  Saved to      : {out_dir}")
    print("=" * 65 + "\n")

    return all_stats


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Preprocess CAS Landslide Dataset for FL training")
    p.add_argument("--raw-dir",       type=str, default=None,
                   help="Path to raw CAS_Landslide_Dataset")
    p.add_argument("--out-dir",       type=str, default=None,
                   help="Output directory (default: outputs/preprocessed_data)")
    p.add_argument("--subdataset",    type=str, default=None,
                   help="Process only this subdataset (default: all)")
    p.add_argument("--no-qc",         action="store_true",
                   help="Disable quality control filtering")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip subdatasets that already have output patches")
    args = p.parse_args()

    subs = [args.subdataset] if args.subdataset else None
    run_preprocessing(
        raw_data_dir  = args.raw_dir,
        out_dir       = args.out_dir,
        subdatasets   = subs,
        apply_qc      = not args.no_qc,
        skip_existing = args.skip_existing,
    )


if __name__ == "__main__":
    main()
