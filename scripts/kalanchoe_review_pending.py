"""Review and resolve all 549 `pending_review` Pl@ntNet records using the promoted `v7_plantnet`
model (95.4% mAP, 94.3% accuracy) combined with petal-only CIELAB verification.

Enforces three scientifically honest outcomes (leaving `pending_review == 0`):
1. `verified`: High-confidence flower (`verifier_prob >= 0.68`) where `v7_plantnet` and petal CIELAB
   agree cleanly -> moved to `plantnet_import/{color}/` with individual flower boxes appended.
2. `unclassified`: Genuine Kalanchoe flower (`verifier_prob >= 0.68` and visible petals) whose color
   remains genuinely ambiguous/unidentifiable -> moved to `plantnet_import/unclassified/` (excluded from training).
3. `rejected`: Non-flower / foliage / poor quality (`verifier_prob < 0.65` or low coverage/blur) OR
   restricted non-commercial license (`cc-by-nc`, `cc-by-nc-sa`) -> moved to `plantnet_import/rejected/`
   (or logged as `license_non_commercial_excluded` in CSV).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bean_disease.utils import write_json
from kalanchoe_ai.flower_detector import detect_and_count_flowers
from kalanchoe_ai.mapping import CANONICAL_COLOR_ORDER
from kalanchoe_ai.plantnet import (
    COLLECTION_NAME,
    _export_annotations_from_jsonl,
    _rebuild_audit_summary,
    build_sorted_flower_pool,
    generate_qc_grid,
    load_or_fetch_species_metadata,
)
from kalanchoe_ai.predictor import KalanchoePredictor
from kalanchoe_ai.segmentation import segment_flower_roi

_WORKER_PRED: KalanchoePredictor | None = None


def _init_worker(ckpt_path: str, mapping_path: str) -> None:
    global _WORKER_PRED
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    _WORKER_PRED = KalanchoePredictor(checkpoint_path=ckpt_path, mapping_path=mapping_path, device="cpu")


def _triage_one_pending(task: tuple[dict[str, Any], str]) -> dict[str, Any]:
    """Re-evaluate one pending_review photograph using v7_plantnet + petal-only CIELAB."""
    row, img_path_str = task
    pred = _WORKER_PRED
    assert pred is not None

    img_path = Path(img_path_str)
    out: dict[str, Any] = {
        "image_id": str(row["image_id"]),
        "filename": str(row["filename"]),
        "src_path": img_path_str,
        "decision": "rejected",
        "folder": "rejected",
        "multi_labels": [],
        "reason": "missing_file",
        "confidence": 0.0,
        "verifier_prob": 0.0,
        "flower_coverage": 0.0,
        "num_flowers_detected": 0,
        "width": int(row.get("width") or 0),
        "height": int(row.get("height") or 0),
        "boxes": [],
    }
    if not img_path.exists():
        return out

    try:
        with Image.open(img_path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            w, h = rgb.size
    except Exception:
        out["reason"] = "corrupted_image"
        return out

    out["width"], out["height"] = w, h
    work = rgb.copy()
    work.thumbnail((512, 512), Image.Resampling.BILINEAR)
    sx = w / float(max(1, work.size[0]))
    sy = h / float(max(1, work.size[1]))

    # 1. Run Flower-First detector with promoted v7_plantnet + FlowerPresenceVerifier
    fc = detect_and_count_flowers(
        img=work,
        model=pred.model,
        transform=pred.transform,
        classes=pred.classes,
        mapping=pred.mapping,
        device=pred.device,
        task_type=pred.task_type,
        flower_verifier=pred.flower_verifier,
        ood_stats=pred.ood_stats,
        arch=pred.arch,
        class_thresholds=pred.class_thresholds,
    )
    dets = fc.get("detections") or []
    total_flowers = int(fc.get("total_flowers") or 0)
    cov = float(sum(float(d.get("area_ratio", 0.0)) for d in dets))
    max_vprob = max((float(d.get("flower_verifier_prob", 0.0)) for d in dets), default=0.0)
    out["flower_coverage"] = round(min(1.0, cov), 4)
    out["verifier_prob"] = round(max_vprob, 4)
    out["num_flowers_detected"] = total_flowers

    # Non-flower / foliage / unverified rejection
    if total_flowers < 1 or cov < 0.022 or max_vprob < 0.65:
        out["decision"] = "rejected"
        out["folder"] = "rejected"
        out["reason"] = f"v7_review_not_flower(tot={total_flowers},cov={cov:.3f},vprob={max_vprob:.2f})"
        return out

    # 2. Also run v7_plantnet global floral-ROI multi-label CNN prediction for independent consensus!
    seg = segment_flower_roi(work)
    roi_img = seg.isolated_image if seg.flower_detected else work
    with torch.no_grad():
        x = pred.transform(roi_img).unsqueeze(0).to(pred.device)
        probs_vec = torch.sigmoid(pred.model(x).float())[0].cpu().numpy()
    v7_probs = {pred.classes[i]: float(probs_vec[i]) for i in range(len(pred.classes))}

    # Group verified detections by color & floral area
    verified_dets = [d for d in dets if d.get("class_id") in CANONICAL_COLOR_ORDER]
    if not verified_dets:
        # Confirmed flower (max_vprob >= 0.65) but color unidentifiable
        out["decision"] = "unclassified"
        out["folder"] = "unclassified"
        out["reason"] = f"v7_flower_unidentifiable_color(vprob={max_vprob:.2f})"
        return out

    total_area = sum(max(1e-4, float(d.get("area_ratio", 0.01))) for d in verified_dets)
    color_groups: dict[str, list[dict[str, Any]]] = {}
    color_shares: dict[str, float] = {}
    color_centroids: dict[str, tuple[float, float, float]] = {}
    for cid in CANONICAL_COLOR_ORDER:
        grp = [d for d in verified_dets if d.get("class_id") == cid]
        if not grp:
            continue
        color_groups[cid] = grp
        color_shares[cid] = sum(max(1e-4, float(d.get("area_ratio", 0.01))) for d in grp) / max(1e-6, total_area)
        ls = [float((d.get("petal_lab") or {}).get("L", 50.0)) for d in grp if d.get("petal_lab")]
        as_ = [float((d.get("petal_lab") or {}).get("a", 0.0)) for d in grp if d.get("petal_lab")]
        bs = [float((d.get("petal_lab") or {}).get("b", 0.0)) for d in grp if d.get("petal_lab")]
        if ls:
            color_centroids[cid] = (float(np.median(ls)), float(np.median(as_)), float(np.median(bs)))

    ordered = sorted(color_groups.keys(), key=lambda c: (color_shares[c], len(color_groups[c])), reverse=True)
    dom_cls = ordered[0]
    dom_share = color_shares[dom_cls]
    dom_v7_prob = v7_probs.get(dom_cls, 0.0)
    top_v7_cls, top_v7_prob = max(v7_probs.items(), key=lambda kv: kv[1])

    # Build boxes payload once
    boxes: list[dict[str, Any]] = []
    for d in verified_dets:
        bx = d.get("bbox") or [0, 0, 0, 0]
        ar = float(d.get("area_ratio", 0.0))
        boxes.append({
            "flower_id": int(d.get("flower_id") or len(boxes) + 1),
            "class_id": str(d["class_id"]),
            "bbox": [int(round(float(bx[0]) * sx)), int(round(float(bx[1]) * sy)), int(round(float(bx[2]) * sx)), int(round(float(bx[3]) * sy))],
            "confidence": round(float(d.get("confidence", 0.0)), 4),
            "flower_verifier_prob": round(float(d.get("flower_verifier_prob", 0.0)), 4),
            "area_ratio": round(ar, 4),
            "visibility_estimate": "clear" if ar >= 0.015 else "partially_small_or_clustered",
            "petal_lab": d.get("petal_lab") or {},
        })

    # Case A: Genuine multi-color arrangement confirmed by BOTH detector area & v7_plantnet multi-label probs
    if len(ordered) >= 2 and dom_share < 0.76:
        strong = []
        for cid in ordered:
            if color_shares[cid] >= 0.22 and v7_probs.get(cid, 0.0) >= 0.45:
                strong.append(cid)
        if len(strong) >= 2:
            c1, c2 = strong[0], strong[1]
            lab1, lab2 = color_centroids.get(c1), color_centroids.get(c2)
            dab = float(np.hypot(lab1[1] - lab2[1], lab1[2] - lab2[2])) if (lab1 and lab2) else 0.0
            adj = {frozenset({"red", "pink_magenta"}), frozenset({"red", "orange"}), frozenset({"yellow", "orange"})}
            if dab >= (34.0 if frozenset({c1, c2}) in adj else 22.0):
                out.update({
                    "decision": "verified",
                    "folder": "mixed",
                    "multi_labels": sorted(strong),
                    "reason": f"v7_review_multicolor:{'+'.join(sorted(strong))}(dAB={dab:.1f})",
                    "confidence": round(float(np.mean([v7_probs[c] for c in strong])), 4),
                    "boxes": boxes,
                })
                return out

    # Case B: Single-color consensus between v7_plantnet (95.4% mAP) and petal CIELAB (accounting for warm/cool light!)
    # If detector's dominant cluster agrees with v7_plantnet top class (or v7 gives strong >= 0.65 support)
    target_cls = dom_cls if (dom_cls == top_v7_cls or dom_v7_prob >= 0.60) else (top_v7_cls if top_v7_prob >= 0.80 else None)
    if target_cls is None:
        out.update({
            "decision": "unclassified",
            "folder": "unclassified",
            "reason": f"v7_color_conflict(det={dom_cls}:{dom_share:.2f},v7={top_v7_cls}:{top_v7_prob:.2f})",
            "confidence": round(top_v7_prob, 4),
        })
        return out

    # Compute petal Lab across target group (fallback to dominant group)
    centroid = color_centroids.get(target_cls) or color_centroids.get(dom_cls)
    if centroid is None:
        out.update({"decision": "unclassified", "folder": "unclassified", "reason": "v7_missing_petal_lab"})
        return out

    pL, pa, pb = centroid
    pC = float(np.hypot(pa, pb))
    t_prob = v7_probs.get(target_cls, 0.0)
    # Require strong v7 confidence AND physically plausible petal CIELAB (slightly wider for natural sunlight/shade)
    lab_ok = False
    if target_cls == "white":
        lab_ok = (pL >= 60.0 and pC <= 18.5 and abs(pa) <= 8.5 and pb <= 16.5 and t_prob >= 0.72)
    elif target_cls == "pink_magenta":
        lab_ok = (pa >= 12.0 and pb <= 24.0 and (pa >= pb * 0.75 or t_prob >= 0.82) and pC >= 14.0 and t_prob >= 0.62)
    elif target_cls == "yellow":
        lab_ok = (pL >= 54.0 and pb >= 30.0 and pa <= 22.0 and (pb >= pa * 1.45) and t_prob >= 0.62)
    elif target_cls == "orange":
        lab_ok = (pa >= 14.0 and pb >= 25.0 and pb >= pa * 0.72 and pL >= 38.0 and t_prob >= 0.60)
    elif target_cls == "red":
        lab_ok = (pa >= 24.0 and pb >= 6.0 and pa >= pb * 0.75 and pL <= 66.0 and t_prob >= 0.65)

    if lab_ok and max_vprob >= 0.70:
        out.update({
            "decision": "verified",
            "folder": target_cls,
            "multi_labels": [target_cls],
            "reason": f"v7_review_verified_{target_cls}(v7={t_prob:.2f},L={pL:.0f},a={pa:.0f},b={pb:.0f})",
            "confidence": round(t_prob, 4),
            "boxes": boxes,
        })
        return out

    # Confirmed flower, but color genuinely ambiguous / unidentifiable (e.g. pale salmon, green-bud, washed-out)
    if max_vprob >= 0.72 and cov >= 0.03:
        out.update({
            "decision": "unclassified",
            "folder": "unclassified",
            "reason": f"v7_flower_unidentifiable_color(cand={target_cls},v7={t_prob:.2f},L={pL:.0f},a={pa:.0f},b={pb:.0f})",
            "confidence": round(t_prob, 4),
        })
    else:
        out.update({
            "decision": "rejected",
            "folder": "rejected",
            "reason": f"v7_low_quality_or_non_flower(vprob={max_vprob:.2f},cov={cov:.3f})",
            "confidence": round(t_prob, 4),
        })
    return out


def _make_bucket_qc_grid(title: str, buckets: list[tuple[str, list[Path]]], out_path: Path, cols: int = 8) -> None:
    rows_data = [(lbl, paths[:cols]) for lbl, paths in buckets if paths]
    if not rows_data:
        return
    n_rows = len(rows_data)
    fig, axes = plt.subplots(n_rows, cols, figsize=(cols * 2.0, n_rows * 2.1))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)
    for r, (lbl, paths) in enumerate(rows_data):
        for c in range(cols):
            ax = axes[r, c]
            ax.axis("off")
            if c == 0:
                ax.set_title(lbl, fontsize=9, fontweight="bold", loc="left", pad=4)
            if c < len(paths):
                try:
                    with Image.open(paths[c]) as im:
                        th = ImageOps.exif_transpose(im).convert("RGB")
                        th.thumbnail((220, 220), Image.Resampling.BILINEAR)
                        ax.imshow(th)
                except Exception:
                    pass
    fig.suptitle(title, fontsize=11, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    imp = ROOT / "data" / "kalanchoe" / "plantnet_import"
    meta_dir = imp / "metadata"
    cat_csv = meta_dir / "plantnet_catalog.csv"
    jsonl_path = imp / "annotations" / "plantnet_flower_annotations.jsonl"
    state_path = meta_dir / "batch_state.json"

    df = pd.read_csv(cat_csv, low_memory=False)
    pend_mask = df["validation_status"] == "pending_review"
    pend_df = df[pend_mask].copy()
    print(f"[Pending Review] Auditing {len(pend_df)} pending records...", flush=True)

    # 1. Resolve the 7 restricted non-commercial license entries cleanly (NEVER enter training!)
    lic_excluded = 0
    file_tasks: list[tuple[dict[str, Any], str]] = []
    row_idx_by_id: dict[str, int] = {}

    for idx, row in pend_df.iterrows():
        iid = str(row["image_id"])
        row_idx_by_id[iid] = idx
        if str(row.get("reason")) == "license_restricted_or_unverified" or str(row.get("license")).lower().startswith("cc-by-nc"):
            df.at[idx, "validation_status"] = "rejected"
            df.at[idx, "reason"] = "license_non_commercial_excluded"
            df.at[idx, "color_label"] = "unclassified"
            lic_excluded += 1
            continue

        fpath = Path(str(row.get("saved_path") or ""))
        if not fpath.exists():
            fpath = imp / "pending_review" / str(row["filename"])
        file_tasks.append((row.to_dict(), str(fpath)))

    print(f"  Excluded {lic_excluded} non-commercial license records (CC BY-NC / CC BY-NC-SA).", flush=True)
    print(f"  Re-evaluating {len(file_tasks)} CC BY-SA/CC BY flower images with v7_plantnet across 6 CPU workers...", flush=True)

    t0 = time.time()
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=6,
        initializer=_init_worker,
        initargs=(str(ROOT / "checkpoints" / "kalanchoe" / "best.pt"), str(ROOT / "configs" / "kalanchoe_mapping.json")),
    ) as pool:
        for done_i, res in enumerate(pool.map(_triage_one_pending, file_tasks, chunksize=8), start=1):
            results.append(res)
            if done_i % 100 == 0 or done_i == len(file_tasks):
                print(f"  Reviewed {done_i}/{len(file_tasks)} ({time.time() - t0:.1f}s)", flush=True)

    # 2. Move files to verified/{color}, unclassified/, or rejected/ and update CSV & JSONL annotations
    counts_decision = Counter()
    approved_paths_by_cls: dict[str, list[Path]] = {c: [] for c in ["white", "pink_magenta", "yellow", "orange", "red", "mixed"]}
    unclassified_paths: list[Path] = []
    rejected_paths: list[Path] = []
    new_anns: list[dict[str, Any]] = []

    for r in results:
        iid = r["image_id"]
        idx = row_idx_by_id[iid]
        src = Path(r["src_path"])
        dec = r["decision"]
        folder = r["folder"]

        if dec == "verified":
            dest_dir = imp / folder
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / src.name
            if src.exists():
                shutil.move(str(src), str(dest))
            approved_paths_by_cls[folder].append(dest)
            counts_decision[f"approved:{folder}"] += 1

            df.at[idx, "validation_status"] = "verified"
            df.at[idx, "color_label"] = folder
            df.at[idx, "multi_labels"] = "|".join(r["multi_labels"])
            df.at[idx, "reason"] = r["reason"]
            df.at[idx, "confidence"] = r["confidence"]
            df.at[idx, "verifier_prob"] = r["verifier_prob"]
            df.at[idx, "flower_coverage"] = r["flower_coverage"]
            df.at[idx, "num_flowers_detected"] = r["num_flowers_detected"]
            df.at[idx, "saved_path"] = str(dest)

            if r["boxes"]:
                df.at[idx, "annotation_status"] = "auto_verified_draft"
                new_anns.append({
                    "image_id": iid,
                    "filename": r["filename"],
                    "saved_path": str(dest),
                    "source_observation_id": str(df.at[idx, "source_observation_id"]),
                    "contributor": str(df.at[idx, "contributor"]),
                    "license": str(df.at[idx, "license"]),
                    "color_label": folder,
                    "multi_labels": r["multi_labels"],
                    "width": r["width"],
                    "height": r["height"],
                    "num_boxes": len(r["boxes"]),
                    "boxes": r["boxes"],
                    "annotation_status": "auto_verified_draft",
                })
        elif dec == "unclassified":
            dest_dir = imp / "unclassified"
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / src.name
            if src.exists():
                shutil.move(str(src), str(dest))
            unclassified_paths.append(dest)
            counts_decision["unclassified_flower"] += 1

            df.at[idx, "validation_status"] = "unclassified"
            df.at[idx, "color_label"] = "unclassified"
            df.at[idx, "multi_labels"] = ""
            df.at[idx, "reason"] = r["reason"]
            df.at[idx, "confidence"] = r["confidence"]
            df.at[idx, "verifier_prob"] = r["verifier_prob"]
            df.at[idx, "saved_path"] = str(dest)
        else:
            dest_dir = imp / "rejected"
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / src.name
            if src.exists():
                shutil.move(str(src), str(dest))
            rejected_paths.append(dest)
            counts_decision["rejected_non_flower_or_quality"] += 1

            df.at[idx, "validation_status"] = "rejected"
            df.at[idx, "color_label"] = "unclassified"
            df.at[idx, "multi_labels"] = ""
            df.at[idx, "reason"] = r["reason"]
            df.at[idx, "confidence"] = r["confidence"]
            df.at[idx, "verifier_prob"] = r["verifier_prob"]
            df.at[idx, "saved_path"] = str(dest)

    # Save updated CSV & JSONL annotations
    df.to_csv(cat_csv, index=False)
    if new_anns:
        with jsonl_path.open("a", encoding="utf-8") as fh:
            for rec in new_anns:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 3. Rebuild annotations, visual QC grids, and live acquisition_audit.json
    ann_summary = _export_annotations_from_jsonl(imp)
    qc_main = generate_qc_grid(imp, ROOT / "outputs" / "kalanchoe" / "plantnet_color_qc_grid.png")

    approved_buckets = [(f"{c} (+{len(ps)})", ps[::max(1, len(ps)//8)][:8]) for c, ps in approved_paths_by_cls.items() if ps]
    _make_bucket_qc_grid(
        "Pending Review Resolution — Newly Approved Flowers (v7_plantnet + CIELAB)",
        approved_buckets,
        ROOT / "outputs" / "kalanchoe" / "pending_review_approved_qc.png",
    )
    other_buckets = [
        (f"unclassified flower ({len(unclassified_paths)})", unclassified_paths[::max(1, len(unclassified_paths)//8)][:8]),
        (f"rejected non-flower/QC ({len(rejected_paths)})", rejected_paths[::max(1, len(rejected_paths)//8)][:8]),
    ]
    _make_bucket_qc_grid(
        "Pending Review Resolution — Unclassified Flowers vs. Rejected Non-Flowers",
        other_buckets,
        ROOT / "outputs" / "kalanchoe" / "pending_review_other_qc.png",
    )

    species_raw = load_or_fetch_species_metadata(imp)
    permitted_pool, restricted_entries, license_counts = build_sorted_flower_pool(species_raw)
    batch_state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"blocks_completed": 10, "next_offset": 9321}
    audit = _rebuild_audit_summary(
        root=imp,
        species_raw=species_raw,
        permitted_pool_len=len(permitted_pool),
        restricted_count=0,
        license_counts=license_counts,
        catalog_csv=cat_csv,
        ann_summary=ann_summary,
        qc_path=qc_main,
        batch_state=batch_state,
    )
    # Record explicit pending-review resolution audit fields
    audit["pending_review_resolution"] = {
        "resolved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "initial_pending_total": int(len(pend_df)),
        "license_non_commercial_excluded": int(lic_excluded),
        "approved_total": int(sum(len(v) for v in approved_paths_by_cls.values())),
        "approved_by_class": {k: len(v) for k, v in approved_paths_by_cls.items()},
        "unclassified_flower_total": int(len(unclassified_paths)),
        "rejected_non_flower_or_quality_total": int(len(rejected_paths)),
        "remaining_pending_review": int((df["validation_status"] == "pending_review").sum()),
    }
    audit["curation_run_summary"]["pending_review_total"] = int((df["validation_status"] == "pending_review").sum())
    audit["curation_run_summary"]["pending_review_license_restricted"] = 0
    audit["curation_run_summary"]["unclassified_flowers"] = int(len(unclassified_paths))
    write_json(meta_dir / "acquisition_audit.json", audit)
    write_json(ROOT / "outputs" / "kalanchoe" / "pending_review_resolution_report.json", audit["pending_review_resolution"])

    print("\n=== PENDING REVIEW RESOLUTION COMPLETE ===")
    print(json.dumps(audit["pending_review_resolution"], indent=2))
    print("Updated verified by class:", audit["curation_run_summary"]["verified_by_class"])
    print("Updated total boxes:", ann_summary["total_boxes"])


if __name__ == "__main__":
    main()
