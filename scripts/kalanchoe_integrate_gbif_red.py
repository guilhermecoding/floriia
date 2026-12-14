"""Integrate visually validated GBIF red Kalanchoe blossfeldiana flowers safely into FloriIA.

Rules strictly enforced:
1. Only photographs in `red_flowers/`, `dark_red_flowers/`, and `crimson_flowers/` are eligible.
   `red_orange_pending/`, `uncertain_pending_review/`, and `rejected/` remain strictly outside training.
2. Creates non-destructive backups of metadata and split manifests before any modification.
3. Never overwrites existing dataset files; verifies zero MD5 duplicates before copying.
4. Preserves untouched val/test sets and guarantees zero group_id leakage across train/val/test.
5. Applies conservative color-preserving train-only Data Augmentation (matching red class factor=1)
   exclusively on newly integrated train images, preserving actual red petal coloration.
6. DOES NOT retrain the model automatically (evaluation/retraining remains an explicit next step).
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bean_disease.data import compute_md5
from bean_disease.utils import write_json
from kalanchoe_ai.augmentation import (
    _apply_conservative_color,
    _apply_geometric,
    _apply_image_quality,
    _apply_lighting_and_shading,
    load_augmentation_config,
)
from kalanchoe_ai.gbif import VALIDATED_RED_BUCKETS


def _safe_backup(src: Path, backup_dir: Path, backup_name: str) -> Path | None:
    if not src.is_file():
        return None
    backup_dir.mkdir(parents=True, exist_ok=True)
    dst = backup_dir / backup_name
    if not dst.exists():
        shutil.copy2(src, dst)
    return dst


def main() -> None:
    gbif_root = ROOT / "data" / "kalanchoe" / "gbif_import" / "GBIF_Kalanchoe_blossfeldiana_Red_Flowers"
    catalog_csv = gbif_root / "metadata" / "gbif_catalog.csv"
    if not catalog_csv.is_file():
        raise FileNotFoundError(f"GBIF catalog not found: {catalog_csv}. Run kalanchoe_import_gbif_red.py first.")

    dataset_root = ROOT / "data" / "kalanchoe" / "dataset"
    red_dir = dataset_root / "red"
    red_dir.mkdir(parents=True, exist_ok=True)

    meta_csv = ROOT / "data" / "kalanchoe" / "metadata.csv"
    aug_root = ROOT / "data" / "kalanchoe" / "augmented"
    split_csv = aug_root / "original_split_index.csv"
    aug_manifest_csv = aug_root / "augmented_manifest.csv"
    backup_dir = ROOT / "data" / "kalanchoe" / "backups"

    # 1. Back up existing metadata & manifests before modifying anything
    _safe_backup(meta_csv, backup_dir, "metadata_pre_gbif_red_backup.csv")
    _safe_backup(split_csv, backup_dir, "original_split_index_pre_gbif_red_backup.csv")
    _safe_backup(aug_manifest_csv, backup_dir, "augmented_manifest_pre_gbif_red_backup.csv")

    # 2. Load existing tables & existing MD5 index
    meta_df = pd.read_csv(meta_csv)
    split_df = pd.read_csv(split_csv)
    aug_df = pd.read_csv(aug_manifest_csv)

    existing_meta_ids = set(meta_df["id"].astype(str).tolist()) if "id" in meta_df.columns else set()
    existing_split_paths = {str(Path(p).resolve()) for p in split_df["path"].astype(str).tolist()} if "path" in split_df.columns else set()
    existing_aug_ids = set(aug_df["id"].astype(str).tolist()) if "id" in aug_df.columns else set()

    # Clean up any partial gbif_* file left by an interrupted prior run not yet committed to metadata.csv
    for orphan in red_dir.glob("gbif_*"):
        if orphan.stem not in existing_meta_ids:
            orphan.unlink()

    red_before_orig = int(len([p for p in red_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]))
    red_aug_dir = aug_root / "train" / "red"
    red_aug_dir.mkdir(parents=True, exist_ok=True)
    red_before_aug = int(len([p for p in red_aug_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]))

    existing_md5: set[str] = set()
    if "md5" in meta_df.columns:
        existing_md5.update(str(m).strip().lower() for m in meta_df["md5"].dropna().tolist() if str(m).strip())
    hash_cache_path = gbif_root / "metadata" / "floriia_hash_cache.json"
    if hash_cache_path.is_file():
        hc = json.loads(hash_cache_path.read_text(encoding="utf-8"))
        existing_md5.update(str(k).strip().lower() for k in (hc.get("md5_map") or {}).keys())

    # Determine canonical integer class index y for `red` from existing split_df
    red_y_vals = split_df.loc[split_df["label"] == "red", "y"].dropna().unique().tolist()
    red_y = int(red_y_vals[0]) if red_y_vals else 3

    # 3. Load validated GBIF red rows ONLY (`red_flowers`, `dark_red_flowers`, `crimson_flowers`)
    with catalog_csv.open("r", encoding="utf-8") as f:
        gbif_rows = list(csv.DictReader(f))

    validated_rows = [
        r
        for r in gbif_rows
        if r.get("subbucket") in VALIDATED_RED_BUCKETS
        and r.get("license_status") == "permitted"
        and r.get("saved_path")
        and Path(str(r["saved_path"])).is_file()
    ]

    aug_cfg = load_augmentation_config(ROOT / "configs" / "kalanchoe_augmentation.yaml")
    g_cfg = aug_cfg.get("geometric", {})
    l_cfg = aug_cfg.get("lighting_and_shading", {})
    c_cfg = aug_cfg.get("color_bounds", {})
    q_cfg = aug_cfg.get("image_quality", {})

    new_meta_rows: list[dict[str, Any]] = []
    new_split_rows: list[dict[str, Any]] = []
    new_aug_rows: list[dict[str, Any]] = []
    integrated_records: list[dict[str, Any]] = []
    skipped_existing = 0

    for idx, r in enumerate(validated_rows, start=1):
        img_id = str(r["image_id"])
        src_path = Path(str(r["saved_path"]))
        dst_path = red_dir / src_path.name
        md5_val = compute_md5(src_path)

        if dst_path.exists() or img_id in existing_meta_ids or md5_val in existing_md5:
            skipped_existing += 1
            continue

        shutil.copy2(src_path, dst_path)
        existing_md5.add(md5_val)

        occ_id = str(r["gbif_occurrence_id"])
        group_id = f"gbif_occ_{occ_id}"
        subbucket = str(r["subbucket"])
        w_px = int(float(r["width"])) if r.get("width") else 0
        h_px = int(float(r["height"])) if r.get("height") else 0
        rel_path_str = str(dst_path.relative_to(ROOT))
        abs_path_str = str(dst_path.resolve())
        dhash_int = int(str(r.get("dhash") or "0"), 16) if r.get("dhash") else 0

        new_meta_rows.append(
            {
                "id": img_id,
                "origin": "gbif_kalanchoe_red",
                "title": f"GBIF {subbucket} ({r.get('source_dataset') or 'GBIF'}) occ:{occ_id}",
                "label": "red",
                "path": rel_path_str,
                "page_url": r.get("gbif_occurrence_url") or f"https://www.gbif.org/occurrence/{occ_id}",
                "download_url": r.get("original_image_url") or "",
                "author": f"{r.get('contributor') or 'Unknown'} ({r.get('publisher') or 'GBIF'})",
                "license": r.get("license") or "",
                "width": w_px,
                "height": h_px,
                "md5": md5_val,
                "dhash": dhash_int,
                "group_id": group_id,
                "verification_note": f"gbif_validated_{subbucket} ({r.get('reason') or ''})",
                "hsv_petal_fraction": r.get("red_pixel_fraction") or "",
                "status": "verified",
                "labels": "red",
                "acquisition_date": r.get("acquisition_date") or datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                "is_augmented": False,
                "parent_image_id": "",
                "validation_status": "verified",
            }
        )

        if abs_path_str not in existing_split_paths:
            new_split_rows.append(
                {
                    "path": abs_path_str,
                    "label": "red",
                    "labels": "red",
                    "num_labels": 1,
                    "width": w_px,
                    "height": h_px,
                    "md5": md5_val,
                    "group_id": group_id,
                    "author": r.get("contributor") or "Unknown",
                    "license": r.get("license") or "",
                    "page_url": r.get("gbif_occurrence_url") or f"https://www.gbif.org/occurrence/{occ_id}",
                    "y": red_y,
                    "split": "train",
                }
            )
            existing_split_paths.add(abs_path_str)

        # Conservative color-preserving train-only augmentation (1x matching existing red factor=1)
        aug_id = f"{img_id}_aug01"
        aug_dst = red_aug_dir / f"{aug_id}.jpg"
        if aug_id not in existing_aug_ids and not aug_dst.exists():
            with Image.open(dst_path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                rgb.thumbnail((512, 512), Image.Resampling.BILINEAR)
            rng = np.random.default_rng(77000 + idx * 101)
            img_aug = rgb.copy()
            ops: list[str] = []
            img_aug, o1 = _apply_geometric(img_aug, rng, g_cfg)
            ops.extend(o1)
            img_aug, o2 = _apply_lighting_and_shading(img_aug, rng, l_cfg)
            ops.extend(o2)
            img_aug, o3 = _apply_conservative_color(img_aug, rng, c_cfg, "red")
            ops.extend(o3)
            img_aug, o4 = _apply_image_quality(img_aug, rng, q_cfg)
            ops.extend(o4)
            img_aug.save(aug_dst, format="JPEG", quality=92, optimize=True)
            aw, ah = img_aug.size

            new_aug_rows.append(
                {
                    "id": aug_id,
                    "parent_image_id": img_id,
                    "parent_path": abs_path_str,
                    "group_id": group_id,
                    "split": "train",
                    "label": "red",
                    "labels": "red",
                    "path": str(aug_dst.resolve()),
                    "width": aw,
                    "height": ah,
                    "is_augmented": True,
                    "transformations": "; ".join(ops),
                    "validation_status": "verified_augmented",
                }
            )
            existing_aug_ids.add(aug_id)

        integrated_records.append(
            {
                "image_id": img_id,
                "gbif_occurrence_id": occ_id,
                "subbucket": subbucket,
                "license": r.get("license"),
                "contributor": r.get("contributor"),
                "publisher": r.get("publisher"),
                "dataset_path": rel_path_str,
                "augmented_path": str(aug_dst.relative_to(ROOT)),
                "split": "train",
                "group_id": group_id,
            }
        )

    if new_meta_rows:
        meta_df = pd.concat([meta_df, pd.DataFrame(new_meta_rows)], ignore_index=True)
        meta_df.to_csv(meta_csv, index=False, encoding="utf-8")

    if new_split_rows:
        split_df = pd.concat([split_df, pd.DataFrame(new_split_rows)], ignore_index=True)
        split_df.to_csv(split_csv, index=False, encoding="utf-8")

    if new_aug_rows:
        aug_df = pd.concat([aug_df, pd.DataFrame(new_aug_rows)], ignore_index=True)
        aug_df.to_csv(aug_manifest_csv, index=False, encoding="utf-8")

    # 4. Strict Zero-Leakage Assertion across train / val / test group_ids
    train_groups = set(split_df.loc[split_df["split"] == "train", "group_id"].astype(str))
    val_groups = set(split_df.loc[split_df["split"] == "val", "group_id"].astype(str))
    test_groups = set(split_df.loc[split_df["split"] == "test", "group_id"].astype(str))
    aug_groups = set(aug_df["group_id"].astype(str))

    leak_tv = len(train_groups & val_groups)
    leak_tt = len(train_groups & test_groups)
    leak_vt = len(val_groups & test_groups)
    leak_aug_val = len(aug_groups & val_groups)
    leak_aug_test = len(aug_groups & test_groups)
    assert leak_tv == 0 and leak_tt == 0 and leak_vt == 0, f"Split leakage detected: {leak_tv}, {leak_tt}, {leak_vt}"
    assert leak_aug_val == 0 and leak_aug_test == 0, f"Augmentation leakage detected: val={leak_aug_val}, test={leak_aug_test}"

    red_after_orig = int(len([p for p in red_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]))
    red_after_aug = int(len([p for p in red_aug_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]))

    report = {
        "integrated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_retrained_automatically": False,
        "gbif_originals_added": len(new_meta_rows),
        "gbif_train_augmented_added": len(new_aug_rows),
        "skipped_already_present": skipped_existing,
        "red_class_before": {
            "original_images": red_before_orig,
            "augmented_images": red_before_aug,
            "total_images": red_before_orig + red_before_aug,
        },
        "red_class_after": {
            "original_images": red_after_orig,
            "augmented_images": red_after_aug,
            "total_images": red_after_orig + red_after_aug,
        },
        "group_leakage_audit": {
            "train_val_overlap": leak_tv,
            "train_test_overlap": leak_tt,
            "val_test_overlap": leak_vt,
            "aug_val_overlap": leak_aug_val,
            "aug_test_overlap": leak_aug_test,
        },
        "integrated_records": integrated_records,
    }
    write_json(ROOT / "outputs" / "kalanchoe" / "gbif_red_integration_report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
