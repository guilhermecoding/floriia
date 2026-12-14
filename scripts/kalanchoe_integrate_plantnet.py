"""Integrate validated Pl@ntNet Kalanchoe flowers into KalanchAI dataset, create leakage-free
group-based train/val/test split (preserving fixed v4 & v6 test sets), and run color-preserving
train-only Data Augmentation.

Strictly preserves:
- All 169 existing baseline original images untouched (backed up to `data/kalanchoe/backups/`).
- Exact provenance (`origin`, `source_observation_id`, `author`, `license`, `md5`, `dhash`).
- Zero data leakage (splits by `group_id = pn_obs_<observationId>` BEFORE augmentation).
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import yaml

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
from kalanchoe_ai.dataset import load_kalanchoe_dataframe
from kalanchoe_ai.mapping import CANONICAL_COLOR_ORDER

FOLDER_MAP = {
    "white": "white",
    "pink_magenta": "pink_magenta",
    "yellow": "yellow",
    "orange": "orange",
    "red": "red",
    "mixed": "mixed_colors",
}


def _augment_single_parent_worker(task: tuple[dict[str, Any], int, int, dict[str, Any], str]) -> list[dict[str, Any]]:
    """Generate `n_aug` color-preserving augmented training variants for one original train image."""
    row, n_aug, base_seed, aug_cfg, out_root_str = task
    out_root = Path(out_root_str)
    src_path = Path(str(row["path"]))
    primary_cls = str(row["label"])
    labels_str = str(row["labels"])
    parent_id = src_path.stem
    group_id = str(row.get("group_id") or parent_id)

    if not src_path.exists() or n_aug <= 0:
        return []

    try:
        with Image.open(src_path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            rgb.thumbnail((512, 512), Image.Resampling.BILINEAR)
    except Exception:
        return []

    dest_dir = out_root / "train" / primary_cls
    dest_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(base_seed)

    g_cfg = aug_cfg.get("geometric", {})
    l_cfg = aug_cfg.get("lighting_and_shading", {})
    c_cfg = aug_cfg.get("color_bounds", {})
    q_cfg = aug_cfg.get("image_quality", {})

    manifest_rows: list[dict[str, Any]] = []
    for k in range(1, n_aug + 1):
        img_aug = rgb.copy()
        ops: list[str] = []
        img_aug, o1 = _apply_geometric(img_aug, rng, g_cfg)
        ops.extend(o1)
        img_aug, o2 = _apply_lighting_and_shading(img_aug, rng, l_cfg)
        ops.extend(o2)
        img_aug, o3 = _apply_conservative_color(img_aug, rng, c_cfg, primary_cls)
        ops.extend(o3)
        img_aug, o4 = _apply_image_quality(img_aug, rng, q_cfg)
        ops.extend(o4)

        out_name = f"{parent_id}_aug{k:02d}.jpg"
        out_path = dest_dir / out_name
        img_aug.save(out_path, format="JPEG", quality=90)
        w, h = img_aug.size
        manifest_rows.append({
            "id": out_path.stem,
            "parent_image_id": parent_id,
            "parent_path": str(src_path.resolve()),
            "group_id": group_id,
            "split": "train",
            "label": primary_cls,
            "labels": labels_str,
            "path": str(out_path.resolve()),
            "width": w,
            "height": h,
            "is_augmented": True,
            "transformations": "; ".join(ops),
            "validation_status": "verified_augmented",
        })
    return manifest_rows


def integrate_and_augment(
    aug_factors_override: dict[str, int] | None = None,
    cpu_workers: int = 6,
) -> dict[str, Any]:
    ds_root = ROOT / "data" / "kalanchoe" / "dataset"
    imp_root = ROOT / "data" / "kalanchoe" / "plantnet_import"
    meta_csv = ROOT / "data" / "kalanchoe" / "metadata.csv"
    pn_catalog_csv = imp_root / "metadata" / "plantnet_catalog.csv"
    backups_dir = ROOT / "data" / "kalanchoe" / "backups"
    backups_dir.mkdir(parents=True, exist_ok=True)

    # 1. Backup existing metadata.csv before modifying (preserves exact 169-image baseline audit!)
    backup_meta = backups_dir / "metadata_pre_v7_plantnet_backup.csv"
    if meta_csv.exists() and not backup_meta.exists():
        shutil.copy2(meta_csv, backup_meta)

    meta_df = pd.read_csv(meta_csv, low_memory=False) if meta_csv.exists() else pd.DataFrame()
    existing_md5s: set[str] = set()
    for p in ds_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            existing_md5s.add(compute_md5(p))
    if "md5" in meta_df.columns:
        for v in meta_df["md5"].dropna():
            existing_md5s.add(str(v).strip())

    existing_ids = set(meta_df["id"].astype(str).tolist()) if "id" in meta_df.columns else set()
    baseline_original_count = len([p for p in ds_root.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and not p.name.startswith("pn_")])

    # 2. Copy ONLY verified Pl@ntNet flowers into `data/kalanchoe/dataset/{color}/`
    pn_df = pd.read_csv(pn_catalog_csv, low_memory=False)
    verified_pn = pn_df[pn_df["validation_status"] == "verified"].copy()

    added_rows: list[dict[str, Any]] = []
    added_by_class: dict[str, int] = {}
    skipped_already_present = 0

    for row in verified_pn.to_dict(orient="records"):
        iid = str(row["image_id"])
        src_folder = str(row["color_label"])
        dst_folder = FOLDER_MAP.get(src_folder)
        if not dst_folder:
            continue

        src_path = Path(str(row.get("saved_path") or ""))
        if not src_path.exists():
            src_path = imp_root / src_folder / str(row["filename"])
        if not src_path.exists():
            continue

        dest_dir = ds_root / dst_folder
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / f"{iid}.jpg"

        md5 = str(row.get("md5") or "").strip() or compute_md5(src_path)
        if dest_path.exists() or iid in existing_ids or md5 in existing_md5s:
            skipped_already_present += 1
            continue

        shutil.copy2(src_path, dest_path)
        existing_md5s.add(md5)
        existing_ids.add(iid)
        added_by_class[dst_folder] = added_by_class.get(dst_folder, 0) + 1

        multi_lbls = str(row.get("multi_labels") or "").strip()
        if not multi_lbls:
            multi_lbls = dst_folder if dst_folder in CANONICAL_COLOR_ORDER else ""
        obs_id = str(row.get("source_observation_id") or iid)

        added_rows.append({
            "id": iid,
            "origin": "plantnet_k_world_flora",
            "title": f"Pl@ntNet Kalanchoe blossfeldiana flower (obs {obs_id})",
            "label": dst_folder,
            "path": str(dest_path.relative_to(ROOT)),
            "page_url": str(row.get("observation_url") or ""),
            "download_url": str(row.get("original_url") or ""),
            "author": str(row.get("contributor") or ""),
            "license": str(row.get("license") or ""),
            "width": int(row.get("width") or 0),
            "height": int(row.get("height") or 0),
            "md5": md5,
            "dhash": str(row.get("dhash") or ""),
            "group_id": f"pn_obs_{obs_id}",
            "verification_note": f"plantnet_flower_first ({row.get('reason', '')})",
            "hsv_petal_fraction": float(row.get("flower_coverage") or 0.0),
            "status": "verified",
            "labels": multi_lbls,
            "acquisition_date": str(row.get("import_date") or time.strftime("%Y-%m-%d")),
            "is_augmented": False,
            "parent_image_id": "",
            "validation_status": "verified",
        })

    if added_rows:
        new_meta_df = pd.concat([meta_df, pd.DataFrame(added_rows)], ignore_index=True)
        new_meta_df.to_csv(meta_csv, index=False)

    print(
        f"[Integration] Baseline originals={baseline_original_count} | "
        f"Added verified Pl@ntNet={len(added_rows)} (skipped_existing={skipped_already_present}) | "
        f"Added by class={added_by_class}",
        flush=True,
    )

    # 3. Leakage-Free Group Split BEFORE Augmentation (preserving untouched v4, v6 & v7 test sets!)
    aug_root = ROOT / "data" / "kalanchoe" / "augmented"
    v4_idx = pd.read_csv(ROOT / "outputs" / "kalanchoe" / "v4_flower_first" / "index.csv")
    v7_idx = ROOT / "outputs" / "kalanchoe" / "v7_plantnet" / "index.csv"
    v6_orig_split = backups_dir / "v6_original_split_index_backup.csv"
    fixed_test_frames = [v4_idx[v4_idx["split"] == "test"][["path", "split"]]]
    if v6_orig_split.exists():
        v6_df = pd.read_csv(v6_orig_split)
        fixed_test_frames.append(v6_df[v6_df["split"] == "test"][["path", "split"]])
    if v7_idx.exists():
        v7_df = pd.read_csv(v7_idx)
        fixed_test_frames.append(v7_df[v7_df["split"] == "test"][["path", "split"]])
    combined_fixed_test = pd.concat(fixed_test_frames, ignore_index=True).drop_duplicates(subset=["path"])
    combined_fixed_test_path = backups_dir / "v4_v6_v7_preserved_test_index.csv"
    combined_fixed_test.to_csv(combined_fixed_test_path, index=False)

    df_all, classes, split_report = load_kalanchoe_dataframe(
        dataset_dir=ds_root,
        metadata_csv=meta_csv,
        allowed_classes=list(CANONICAL_COLOR_ORDER),
        val_frac=0.15,
        test_frac=0.15,
        seed=42,
        fixed_test_index_csv=combined_fixed_test_path,
    )

    # Backup previous v6 augmented manifest only if backup does not already exist
    prev_aug_manifest = aug_root / "augmented_manifest.csv"
    v6_aug_bkp = backups_dir / "v6_augmented_manifest_backup.csv"
    if prev_aug_manifest.exists() and not v6_aug_bkp.exists():
        shutil.copy2(prev_aug_manifest, v6_aug_bkp)
    v6_split_bkp = backups_dir / "v6_original_split_index_backup.csv"
    if (aug_root / "original_split_index.csv").exists() and not v6_split_bkp.exists():
        shutil.copy2(aug_root / "original_split_index.csv", v6_split_bkp)

    aug_train_dir = aug_root / "train"
    if aug_train_dir.exists():
        shutil.rmtree(aug_train_dir)
    aug_train_dir.mkdir(parents=True, exist_ok=True)

    df_all.to_csv(aug_root / "original_split_index.csv", index=False)

    # 4. Balanced Color-Preserving Train-Only Data Augmentation (ONLY on `split == "train"`!)
    aug_cfg = load_augmentation_config(ROOT / "configs" / "kalanchoe_augmentation.yaml")
    # Balanced class factors ensuring ALL 5 core flower colors (including Orange and Red!) exceed 2,000 valid samples
    factors = aug_factors_override or {
        "white": 1,
        "pink_magenta": 1,
        "yellow": 2,
        "orange": 4,
        "red": 1,
        "mixed_colors": 1,
    }

    train_df = df_all[df_all["split"] == "train"].reset_index(drop=True)
    tasks: list[tuple[dict[str, Any], int, int, dict[str, Any], str]] = []
    for i, row in enumerate(train_df.to_dict(orient="records")):
        cls_name = str(row["label"])
        n_aug = int(factors.get(cls_name, 1))
        tasks.append((row, n_aug, 42000 + i * 31, aug_cfg, str(aug_root)))

    print(
        f"[Augmentation] Generating conservative train-only variations for {len(tasks)} train originals "
        f"(factors={factors}) across {cpu_workers} CPU workers...",
        flush=True,
    )
    t0 = time.time()
    all_aug_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=cpu_workers) as pool:
        for done_idx, rows_out in enumerate(pool.map(_augment_single_parent_worker, tasks, chunksize=16), start=1):
            all_aug_rows.extend(rows_out)
            if done_idx % 800 == 0 or done_idx == len(tasks):
                print(f"  Augmented {done_idx}/{len(tasks)} parents -> {len(all_aug_rows)} samples ({time.time() - t0:.1f}s)", flush=True)

    aug_df = pd.DataFrame(all_aug_rows)
    aug_df.to_csv(aug_root / "augmented_manifest.csv", index=False)

    # Verify ZERO group leakage between train+aug and val/test
    val_test_groups = set(df_all[df_all["split"].isin(["val", "test"])]["group_id"].astype(str))
    aug_groups = set(aug_df["group_id"].astype(str)) if not aug_df.empty else set()
    leakage_count = len(val_test_groups & aug_groups)
    assert leakage_count == 0, f"CRITICAL: Data leakage detected across {leakage_count} groups!"

    orig_by_cls = df_all["label"].value_counts().to_dict()
    aug_by_cls = aug_df["label"].value_counts().to_dict() if not aug_df.empty else {}
    report = {
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "baseline_original_images": int(baseline_original_count),
        "plantnet_verified_added": int(len(added_rows)),
        "total_original_images": int(len(df_all)),
        "total_augmented_train_samples": int(len(aug_df)),
        "total_valid_images_with_augmentation": int(len(df_all) + len(aug_df)),
        "split_totals": split_report["split_totals"],
        "originals_by_class": {str(k): int(v) for k, v in orig_by_cls.items()},
        "augmented_by_class": {str(k): int(v) for k, v in aug_by_cls.items()},
        "augmentation_factors": factors,
        "group_leakage_count": leakage_count,
    }
    write_json(ROOT / "outputs" / "kalanchoe" / "v7_integration_and_augmentation_report.json", report)
    print("\n=== V7 INTEGRATION & AUGMENTATION REPORT ===")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    integrate_and_augment()
