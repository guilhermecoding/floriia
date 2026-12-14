"""Safe User Image Batch Validation, Visual QC, and Integration Pipeline for FloriIA.

Modes:
  --mode audit      Extract ZIP, deduplicate (MD5 + 64-bit dHash vs existing FloriIA dataset + intra-batch),
                    validate optical quality & floral content (Flower-First + v7.1_refined + CIELAB),
                    generate visual QC contact sheets, and write audit CSV/JSON without touching dataset/.
  --mode integrate  After visual QC review (with optional overrides JSON), back up metadata/manifests,
                    copy validated unique originals into data/kalanchoe/dataset/<class>/ without overwrites,
                    update metadata.csv + original_split_index.csv (zero leakage), and add conservative
                    train-only augmentation (1x) while preserving original quality.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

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
from kalanchoe_ai.flower_detector import detect_and_count_flowers
from kalanchoe_ai.gbif import extract_petal_hsv_and_lab_stats, load_existing_floriia_hashes
from kalanchoe_ai.mapping import CANONICAL_COLOR_ORDER
from kalanchoe_ai.plantnet import (
    classify_detections_consensus,
    compute_dhash,
    compute_laplacian_sharpness,
    hamming_distance,
)
from kalanchoe_ai.predictor import KalanchoePredictor

SUPPORTED_IN_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".avif"}
DATASET_NATIVE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VALID_CLASSES = ("white", "pink_magenta", "yellow", "orange", "red", "mixed_colors")


def _render_batch_qc_sheet(
    rows: list[dict[str, Any]],
    out_path: Path,
    title: str,
    cols: int = 5,
    max_per_sheet: int = 35,
) -> list[str]:
    valid = [r for r in rows if r.get("raw_path") and Path(str(r["raw_path"])).is_file()]
    if not valid:
        return []
    out_paths: list[str] = []
    num_sheets = math.ceil(len(valid) / max_per_sheet)
    for s_idx in range(num_sheets):
        chunk = valid[s_idx * max_per_sheet : (s_idx + 1) * max_per_sheet]
        c = min(cols, max(1, len(chunk)))
        r = math.ceil(len(chunk) / c)
        fig, axes = plt.subplots(r, c, figsize=(c * 3.6, r * 3.9), squeeze=False)
        suffix = f" ({s_idx + 1}/{num_sheets})" if num_sheets > 1 else ""
        fig.suptitle(f"{title} — {len(valid)} imgs{suffix}", fontsize=13, fontweight="bold", y=0.995)
        for idx in range(r * c):
            ax = axes[idx // c][idx % c]
            ax.axis("off")
            if idx >= len(chunk):
                continue
            item = chunk[idx]
            try:
                with Image.open(item["raw_path"]) as im:
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                    rgb.thumbnail((320, 320), Image.Resampling.BILINEAR)
                    ax.imshow(rgb)
            except Exception:
                continue
            ax.set_title(
                f"{item['batch_id']} | {item['assigned_class']}\n"
                f"{item['width']}x{item['height']} | {item['cnn_top']}={item['cnn_top_prob']}\n"
                f"det={item['det_folder']} ({item['reason'][:22]})",
                fontsize=7.5,
                pad=3,
            )
        plt.tight_layout(rect=(0, 0, 1, 0.97))
        sheet_path = (
            out_path
            if num_sheets == 1
            else out_path.with_name(f"{out_path.stem}_p{s_idx + 1}{out_path.suffix}")
        )
        sheet_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(sheet_path, dpi=125)
        plt.close(fig)
        out_paths.append(str(sheet_path))
    return out_paths


def run_audit(zip_path: Path, batch_root: Path, batch_prefix: str) -> dict[str, Any]:
    raw_dir = batch_root / "raw"
    qc_dir = batch_root / "qc_sheets"
    meta_dir = batch_root / "metadata"
    for d in (raw_dir, qc_dir, meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Extract preserving original bytes
    extracted_files: list[tuple[str, Path]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for idx, info in enumerate(sorted(zf.infolist(), key=lambda x: x.filename), start=1):
            if info.is_dir():
                continue
            orig_name = Path(info.filename).name
            ext = Path(orig_name).suffix.lower()
            if ext not in SUPPORTED_IN_EXTS:
                continue
            out_name = f"{batch_prefix}_{idx:04d}{ext}"
            out_path = raw_dir / out_name
            if not out_path.exists():
                out_path.write_bytes(zf.read(info))
            extracted_files.append((orig_name, out_path))

    print(f"[Batch Audit] Extracted {len(extracted_files)} image files to {raw_dir}")

    # 2. Index all existing FloriIA dataset hashes (reusing cache if up-to-date)
    dataset_root = ROOT / "data" / "kalanchoe" / "dataset"
    hash_cache = meta_dir / "floriia_hash_cache.json"
    existing_md5, existing_dhash = load_existing_floriia_hashes(dataset_root, cache_path=hash_cache)
    print(f"[Batch Audit] Indexed {len(existing_md5)} existing FloriIA dataset originals.")

    seen_md5: dict[str, str] = dict(existing_md5)
    seen_dhash: list[tuple[int, str]] = list(existing_dhash)

    predictor = KalanchoePredictor(
        checkpoint_path=str(ROOT / "checkpoints" / "kalanchoe" / "best.pt"),
        mapping_path=str(ROOT / "configs" / "kalanchoe_mapping.json"),
        device="cpu",
    )

    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {
        "total_extracted": len(extracted_files),
        "corrupted": 0,
        "duplicates_exact_md5": 0,
        "duplicates_near_dhash": 0,
        "low_resolution": 0,
        "severe_blur": 0,
        "rejected_non_flower": 0,
        "pending_review": 0,
        "valid_total": 0,
        "white": 0,
        "pink_magenta": 0,
        "yellow": 0,
        "orange": 0,
        "red": 0,
        "mixed_colors": 0,
    }

    for idx, (orig_name, raw_path) in enumerate(extracted_files, start=1):
        batch_id = raw_path.stem
        row: dict[str, Any] = {
            "batch_id": batch_id,
            "original_filename": orig_name,
            "raw_path": str(raw_path),
            "ext": raw_path.suffix.lower(),
            "file_bytes": raw_path.stat().st_size,
            "width": 0,
            "height": 0,
            "md5": "",
            "dhash": "",
            "duplicate_of": "",
            "sharpness": 0.0,
            "flower_count": 0,
            "avg_verifier_prob": 0.0,
            "det_folder": "",
            "cnn_top": "",
            "cnn_top_prob": 0.0,
            "p_red": 0.0,
            "p_orange": 0.0,
            "p_yellow": 0.0,
            "p_pink": 0.0,
            "p_white": 0.0,
            "petal_lab_l": "",
            "petal_lab_a": "",
            "petal_lab_b": "",
            "petal_hue_ab": "",
            "assigned_class": "",
            "status": "",
            "reason": "",
        }

        raw_bytes = raw_path.read_bytes()
        md5_hex = hashlib.md5(raw_bytes).hexdigest()
        row["md5"] = md5_hex

        if md5_hex in seen_md5:
            counts["duplicates_exact_md5"] += 1
            row["duplicate_of"] = seen_md5[md5_hex]
            row["assigned_class"] = "rejected"
            row["status"] = "duplicate_md5"
            row["reason"] = f"exact_md5_dup:{seen_md5[md5_hex]}"
            rows.append(row)
            continue

        try:
            with Image.open(raw_path) as im:
                im.load()
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                w_px, h_px = rgb.size
        except (UnidentifiedImageError, OSError, Exception) as exc:
            counts["corrupted"] += 1
            row["assigned_class"] = "rejected"
            row["status"] = "corrupted"
            row["reason"] = f"decode_error:{type(exc).__name__}"
            rows.append(row)
            continue

        row["width"] = w_px
        row["height"] = h_px
        dh = compute_dhash(rgb)
        row["dhash"] = f"{dh:016x}"

        near_dup = ""
        for prev_dh, prev_ref in seen_dhash:
            if hamming_distance(dh, prev_dh) <= 4:
                near_dup = prev_ref
                break
        if near_dup:
            counts["duplicates_near_dhash"] += 1
            row["duplicate_of"] = near_dup
            row["assigned_class"] = "rejected"
            row["status"] = "duplicate_dhash"
            row["reason"] = f"near_dhash_dup:{near_dup}"
            rows.append(row)
            continue

        seen_md5[md5_hex] = batch_id
        seen_dhash.append((dh, batch_id))

        sharp = compute_laplacian_sharpness(rgb)
        row["sharpness"] = round(sharp, 1)
        if min(w_px, h_px) < 180:
            counts["low_resolution"] += 1
            row["assigned_class"] = "rejected"
            row["status"] = "rejected_low_res"
            row["reason"] = f"low_res:{w_px}x{h_px}"
            rows.append(row)
            continue
        if sharp < 20.0:
            counts["severe_blur"] += 1
            row["assigned_class"] = "rejected"
            row["status"] = "rejected_blur"
            row["reason"] = f"blur:{sharp:.1f}"
            rows.append(row)
            continue

        # Flower-First detection + v7.1_refined CNN + petal CIELAB
        work_rgb = rgb.copy()
        work_rgb.thumbnail((512, 512), Image.Resampling.BILINEAR)
        fc = detect_and_count_flowers(
            img=work_rgb,
            model=predictor.model,
            transform=predictor.transform,
            classes=predictor.classes,
            mapping=predictor.mapping,
            device=predictor.device,
            task_type=predictor.task_type,
            flower_verifier=predictor.flower_verifier,
            ood_stats=predictor.ood_stats,
            arch=predictor.arch,
            class_thresholds=predictor.class_thresholds,
        )
        dets = fc.get("detections") or []
        verified_dets = [
            d
            for d in dets
            if d.get("class_id") in CANONICAL_COLOR_ORDER
            and float(d.get("flower_verifier_prob", 0.0)) >= 0.62
        ]
        row["flower_count"] = len(verified_dets)
        avg_vprob = float(np.mean([float(d.get("flower_verifier_prob", 0.0)) for d in verified_dets])) if verified_dets else 0.0
        row["avg_verifier_prob"] = round(avg_vprob, 3)

        pred = predictor.predict_pil(work_rgb)
        probs = {
            str(item["class_id"]): float(item["probability"])
            for item in (pred.get("probabilities") or [])
            if isinstance(item, dict) and item.get("class_id")
        }
        row["p_red"] = round(probs.get("red", 0.0), 3)
        row["p_orange"] = round(probs.get("orange", 0.0), 3)
        row["p_yellow"] = round(probs.get("yellow", 0.0), 3)
        row["p_pink"] = round(probs.get("pink_magenta", 0.0), 3)
        row["p_white"] = round(probs.get("white", 0.0), 3)

        ordered_probs = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        top_c, top_p = ordered_probs[0] if ordered_probs else ("", 0.0)
        sec_c, sec_p = ordered_probs[1] if len(ordered_probs) > 1 else ("", 0.0)
        row["cnn_top"] = top_c
        row["cnn_top_prob"] = round(top_p, 3)

        det_folder, det_labels, det_reason, _ = classify_detections_consensus(fc)
        if det_folder == "mixed":
            det_folder = "mixed_colors"
        row["det_folder"] = det_folder

        petal_stats = extract_petal_hsv_and_lab_stats(work_rgb, verified_dets) if verified_dets else {}
        row["petal_lab_l"] = petal_stats.get("petal_lab_l", "")
        row["petal_lab_a"] = petal_stats.get("petal_lab_a", "")
        row["petal_lab_b"] = petal_stats.get("petal_lab_b", "")
        row["petal_hue_ab"] = petal_stats.get("petal_hue_ab_deg", "")

        # Decision rule combining Flower-First detector consensus + v7.1_refined CNN
        if len(verified_dets) == 0 and top_p < 0.65:
            counts["rejected_non_flower"] += 1
            row["assigned_class"] = "rejected"
            row["status"] = "rejected_non_flower"
            row["reason"] = f"no_flower(top={top_c}:{top_p:.2f})"
        elif det_folder == "mixed_colors" and sec_p >= 0.45:
            counts["mixed_colors"] += 1
            counts["valid_total"] += 1
            row["assigned_class"] = "mixed_colors"
            row["status"] = "validated"
            row["reason"] = f"consensus_mixed:{det_reason}"
        elif det_folder in VALID_CLASSES and det_folder == top_c and top_p >= 0.55:
            counts[det_folder] += 1
            counts["valid_total"] += 1
            row["assigned_class"] = det_folder
            row["status"] = "validated"
            row["reason"] = f"double_agree:{det_folder}({top_p:.2f})"
        elif top_c in VALID_CLASSES and top_p >= 0.80 and avg_vprob >= 0.65 and sec_p < 0.35:
            counts[top_c] += 1
            counts["valid_total"] += 1
            row["assigned_class"] = top_c
            row["status"] = "validated"
            row["reason"] = f"high_conf_cnn:{top_c}({top_p:.2f})"
        elif top_c in VALID_CLASSES and top_p >= 0.60 and sec_p >= 0.55 and len(verified_dets) >= 2:
            # Check if genuinely multi-color (non-adjacent pair)
            pair = frozenset({top_c, sec_c})
            adj = {frozenset({"red", "orange"}), frozenset({"red", "pink_magenta"}), frozenset({"yellow", "orange"})}
            if pair not in adj:
                counts["mixed_colors"] += 1
                counts["valid_total"] += 1
                row["assigned_class"] = "mixed_colors"
                row["status"] = "validated"
                row["reason"] = f"multi_cnn:{top_c}+{sec_c}"
            else:
                counts["pending_review"] += 1
                row["assigned_class"] = "pending_review"
                row["status"] = "pending_review"
                row["reason"] = f"adjacent_boundary:{top_c}({top_p:.2f})/{sec_c}({sec_p:.2f})"
        else:
            counts["pending_review"] += 1
            row["assigned_class"] = "pending_review"
            row["status"] = "pending_review"
            row["reason"] = f"needs_qc:det={det_folder},cnn={top_c}({top_p:.2f})"

        rows.append(row)
        if idx % 25 == 0 or idx == len(extracted_files):
            print(f"[Batch Audit] Processed {idx}/{len(extracted_files)} images...")

    # Save audit CSV
    csv_path = meta_dir / "batch_catalog.csv"
    if rows:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # Render visual QC contact sheets for every bucket
    qc_sheets: dict[str, list[str]] = {}
    for bucket in (*VALID_CLASSES, "pending_review", "rejected"):
        sub = [r for r in rows if r["assigned_class"] == bucket and r["status"] not in {"duplicate_md5", "duplicate_dhash", "corrupted"}]
        if sub:
            qc_sheets[bucket] = _render_batch_qc_sheet(
                sub,
                qc_dir / f"batch_{bucket}_qc.png",
                title=f"User Batch — {bucket}",
            )

    summary = {
        "audited_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zip_path": str(zip_path),
        "batch_root": str(batch_root),
        "counts": counts,
        "qc_sheets": qc_sheets,
    }
    write_json(meta_dir / "batch_audit.json", summary)
    print("\n=== USER BATCH AUDIT SUMMARY ===")
    print(json.dumps(summary["counts"], indent=2))
    print("\n=== QC SHEETS ===")
    print(json.dumps(summary["qc_sheets"], indent=2))
    return summary


def run_integrate(batch_root: Path, overrides_path: Path | None = None, origin_tag: str = "user_batch_20261214") -> dict[str, Any]:
    meta_dir = batch_root / "metadata"
    csv_path = meta_dir / "batch_catalog.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Run --mode audit first: missing {csv_path}")

    overrides: dict[str, str] = {}
    if overrides_path and overrides_path.is_file():
        overrides = json.loads(overrides_path.read_text(encoding="utf-8"))

    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    dataset_root = ROOT / "data" / "kalanchoe" / "dataset"
    meta_csv = ROOT / "data" / "kalanchoe" / "metadata.csv"
    aug_root = ROOT / "data" / "kalanchoe" / "augmented"
    split_csv = aug_root / "original_split_index.csv"
    aug_manifest_csv = aug_root / "augmented_manifest.csv"
    backup_dir = ROOT / "data" / "kalanchoe" / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)

    for src, bname in [
        (meta_csv, f"metadata_pre_{origin_tag}_backup.csv"),
        (split_csv, f"original_split_index_pre_{origin_tag}_backup.csv"),
        (aug_manifest_csv, f"augmented_manifest_pre_{origin_tag}_backup.csv"),
    ]:
        dst = backup_dir / bname
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)

    meta_df = pd.read_csv(meta_csv)
    split_df = pd.read_csv(split_csv)
    aug_df = pd.read_csv(aug_manifest_csv)

    existing_ids = set(meta_df["id"].astype(str).tolist())
    existing_md5 = set(str(m).strip().lower() for m in meta_df["md5"].dropna().tolist() if str(m).strip())
    existing_split_paths = {str(Path(p).resolve()) for p in split_df["path"].astype(str).tolist()}
    existing_aug_ids = set(aug_df["id"].astype(str).tolist())

    # Canonical class index map y from existing split_df
    label_to_y: dict[str, int] = {}
    for lbl in VALID_CLASSES:
        vals = split_df.loc[split_df["label"] == lbl, "y"].dropna().unique().tolist()
        if vals:
            label_to_y[lbl] = int(vals[0])

    aug_cfg = load_augmentation_config(ROOT / "configs" / "kalanchoe_augmentation.yaml")
    g_cfg = aug_cfg.get("geometric", {})
    l_cfg = aug_cfg.get("lighting_and_shading", {})
    c_cfg = aug_cfg.get("color_bounds", {})
    q_cfg = aug_cfg.get("image_quality", {})

    new_meta_rows: list[dict[str, Any]] = []
    new_split_rows: list[dict[str, Any]] = []
    new_aug_rows: list[dict[str, Any]] = []
    added_by_class: dict[str, int] = {c: 0 for c in VALID_CLASSES}
    aug_by_class: dict[str, int] = {c: 0 for c in VALID_CLASSES}
    skipped_dup_or_existing = 0
    avif_converted_count = 0

    acq_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    for idx, r in enumerate(rows, start=1):
        bid = str(r["batch_id"])
        final_cls = str(overrides.get(bid, r["assigned_class"])).strip()
        if final_cls not in VALID_CLASSES:
            continue
        if r.get("status") in {"duplicate_md5", "duplicate_dhash", "corrupted"}:
            continue

        raw_path = Path(str(r["raw_path"]))
        if not raw_path.is_file():
            continue

        class_dir = dataset_root / final_cls
        class_dir.mkdir(parents=True, exist_ok=True)

        # Preserve exact original bytes for native formats; lossless/Q95 conversion only for .avif
        ext = raw_path.suffix.lower()
        if ext in DATASET_NATIVE_EXTS:
            dst_path = class_dir / f"{bid}{ext}"
            if dst_path.exists() or bid in existing_ids:
                skipped_dup_or_existing += 1
                continue
            md5_val = compute_md5(raw_path)
            if md5_val in existing_md5:
                skipped_dup_or_existing += 1
                continue
            shutil.copy2(raw_path, dst_path)
        else:
            # AVIF -> high-quality JPEG (Q=95, subsampling=0) in dataset/ while keeping original .avif in user_uploads/raw/
            dst_path = class_dir / f"{bid}.jpg"
            if dst_path.exists() or bid in existing_ids:
                skipped_dup_or_existing += 1
                continue
            with Image.open(raw_path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                rgb.save(dst_path, format="JPEG", quality=95, subsampling=0, optimize=True)
            md5_val = compute_md5(dst_path)
            if md5_val in existing_md5:
                dst_path.unlink(missing_ok=True)
                skipped_dup_or_existing += 1
                continue
            avif_converted_count += 1

        existing_md5.add(md5_val)
        existing_ids.add(bid)

        with Image.open(dst_path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            w_px, h_px = rgb.size
            dhash_int = compute_dhash(rgb)

        group_id = f"{origin_tag}_{bid}"
        rel_path = str(dst_path.relative_to(ROOT))
        abs_path = str(dst_path.resolve())
        labels_str = final_cls if final_cls != "mixed_colors" else "red|yellow"
        num_labels = len(labels_str.split("|"))

        new_meta_rows.append(
            {
                "id": bid,
                "origin": origin_tag,
                "title": str(r.get("original_filename") or bid),
                "label": final_cls,
                "path": rel_path,
                "page_url": "",
                "download_url": "",
                "author": "User Submitted (GEPIT)",
                "license": "User Submitted (GEPIT Academic)",
                "width": w_px,
                "height": h_px,
                "md5": md5_val,
                "dhash": dhash_int,
                "group_id": group_id,
                "verification_note": f"visual_qc_validated:{final_cls} ({r.get('reason') or ''})",
                "hsv_petal_fraction": "",
                "status": "verified",
                "labels": labels_str,
                "acquisition_date": acq_date,
                "is_augmented": False,
                "parent_image_id": "",
                "validation_status": "verified",
            }
        )
        added_by_class[final_cls] += 1

        if abs_path not in existing_split_paths:
            new_split_rows.append(
                {
                    "path": abs_path,
                    "label": final_cls,
                    "labels": labels_str,
                    "num_labels": num_labels,
                    "width": w_px,
                    "height": h_px,
                    "md5": md5_val,
                    "group_id": group_id,
                    "author": "User Submitted (GEPIT)",
                    "license": "User Submitted (GEPIT Academic)",
                    "page_url": "",
                    "y": label_to_y.get(final_cls, 3),
                    "split": "train",
                }
            )
            existing_split_paths.add(abs_path)

        # Conservative color-preserving 1x train-only augmentation
        aug_id = f"{bid}_aug01"
        aug_dir = aug_root / "train" / final_cls
        aug_dir.mkdir(parents=True, exist_ok=True)
        aug_dst = aug_dir / f"{aug_id}.jpg"
        if aug_id not in existing_aug_ids and not aug_dst.exists():
            work = rgb.copy()
            work.thumbnail((512, 512), Image.Resampling.BILINEAR)
            rng = np.random.default_rng(88000 + idx * 73)
            img_aug = work.copy()
            ops: list[str] = []
            img_aug, o1 = _apply_geometric(img_aug, rng, g_cfg)
            ops.extend(o1)
            img_aug, o2 = _apply_lighting_and_shading(img_aug, rng, l_cfg)
            ops.extend(o2)
            img_aug, o3 = _apply_conservative_color(img_aug, rng, c_cfg, final_cls)
            ops.extend(o3)
            img_aug, o4 = _apply_image_quality(img_aug, rng, q_cfg)
            ops.extend(o4)
            img_aug.save(aug_dst, format="JPEG", quality=92, optimize=True)
            aw, ah = img_aug.size

            new_aug_rows.append(
                {
                    "id": aug_id,
                    "parent_image_id": bid,
                    "parent_path": abs_path,
                    "group_id": group_id,
                    "split": "train",
                    "label": final_cls,
                    "labels": labels_str,
                    "path": str(aug_dst.resolve()),
                    "width": aw,
                    "height": ah,
                    "is_augmented": True,
                    "transformations": "; ".join(ops),
                    "validation_status": "verified_augmented",
                }
            )
            existing_aug_ids.add(aug_id)
            aug_by_class[final_cls] += 1

    if new_meta_rows:
        meta_df = pd.concat([meta_df, pd.DataFrame(new_meta_rows)], ignore_index=True)
        meta_df.to_csv(meta_csv, index=False, encoding="utf-8")
    if new_split_rows:
        split_df = pd.concat([split_df, pd.DataFrame(new_split_rows)], ignore_index=True)
        split_df.to_csv(split_csv, index=False, encoding="utf-8")
    if new_aug_rows:
        aug_df = pd.concat([aug_df, pd.DataFrame(new_aug_rows)], ignore_index=True)
        aug_df.to_csv(aug_manifest_csv, index=False, encoding="utf-8")

    # Zero-leakage assertion
    train_g = set(split_df.loc[split_df["split"] == "train", "group_id"].astype(str))
    val_g = set(split_df.loc[split_df["split"] == "val", "group_id"].astype(str))
    test_g = set(split_df.loc[split_df["split"] == "test", "group_id"].astype(str))
    aug_g = set(aug_df["group_id"].astype(str))
    assert len(train_g & val_g) == 0 and len(train_g & test_g) == 0 and len(val_g & test_g) == 0
    assert len(aug_g & val_g) == 0 and len(aug_g & test_g) == 0

    report = {
        "integrated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "origin_tag": origin_tag,
        "originals_added": len(new_meta_rows),
        "augmented_added": len(new_aug_rows),
        "avif_converted_to_q95_jpeg": avif_converted_count,
        "skipped_duplicate_or_existing": skipped_dup_or_existing,
        "added_by_class": added_by_class,
        "augmented_by_class": aug_by_class,
        "group_leakage_count": 0,
    }
    write_json(meta_dir / "batch_integration_report.json", report)
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["audit", "integrate"], required=True)
    parser.add_argument("--zip", default="")
    parser.add_argument(
        "--batch-root",
        default=str(ROOT / "data" / "kalanchoe" / "user_uploads" / "batch_flores_vermelhas_20261214"),
    )
    parser.add_argument("--prefix", default="usr_20261214")
    parser.add_argument("--overrides", default="")
    args = parser.parse_args()

    batch_root = Path(args.batch_root)
    if args.mode == "audit":
        run_audit(Path(args.zip), batch_root, args.prefix)
    else:
        ov = Path(args.overrides) if args.overrides else None
        run_integrate(batch_root, overrides_path=ov)


if __name__ == "__main__":
    main()
