"""Apply strict double-agreement purity audit on the 448 images recovered from pending_review:
Requires exact agreement between Flower-First detector dominant class (`dom_share >= 0.70`)
and promoted `v7_plantnet` top class (`prob >= 0.70`) + tight petal CIELAB.
Any disagreement is moved honestly to `plantnet_import/unclassified/` (excluded from training).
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
    _export_annotations_from_jsonl,
    _rebuild_audit_summary,
    build_sorted_flower_pool,
    generate_qc_grid,
    load_or_fetch_species_metadata,
)
from kalanchoe_ai.predictor import KalanchoePredictor
from kalanchoe_ai.segmentation import segment_flower_roi

_PRED: KalanchoePredictor | None = None


def _init(ckpt: str, mp: str) -> None:
    global _PRED
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    _PRED = KalanchoePredictor(checkpoint_path=ckpt, mapping_path=mp, device="cpu")


def _check_one(task: tuple[str, str, str]) -> tuple[str, bool, str]:
    iid, cls_label, path_str = task
    pred = _PRED
    assert pred is not None
    p = Path(path_str)
    if not p.exists():
        return iid, False, "missing"
    with Image.open(p) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    work = rgb.copy()
    work.thumbnail((512, 512), Image.Resampling.BILINEAR)

    fc = detect_and_count_flowers(
        img=work, model=pred.model, transform=pred.transform, classes=pred.classes,
        mapping=pred.mapping, device=pred.device, task_type=pred.task_type,
        flower_verifier=pred.flower_verifier, ood_stats=pred.ood_stats,
        arch=pred.arch, class_thresholds=pred.class_thresholds,
    )
    dets = [d for d in (fc.get("detections") or []) if d.get("class_id") in CANONICAL_COLOR_ORDER]
    if not dets:
        return iid, False, "no_verified_dets"

    seg = segment_flower_roi(work)
    roi_img = seg.isolated_image if seg.flower_detected else work
    with torch.no_grad():
        x = pred.transform(roi_img).unsqueeze(0).to(pred.device)
        probs_vec = torch.sigmoid(pred.model(x).float())[0].cpu().numpy()
    v7 = {pred.classes[i]: float(probs_vec[i]) for i in range(len(pred.classes))}
    top_v7, top_p = max(v7.items(), key=lambda kv: kv[1])

    tot_area = sum(max(1e-4, float(d.get("area_ratio", 0.01))) for d in dets)
    shares = {c: sum(max(1e-4, float(d.get("area_ratio", 0.01))) for d in dets if d["class_id"] == c) / tot_area for c in CANONICAL_COLOR_ORDER}
    dom_c = max(shares.items(), key=lambda kv: kv[1])[0]
    dom_s = shares[dom_c]

    if cls_label == "mixed":
        active_v7 = [c for c, pv in v7.items() if pv >= 0.55]
        active_det = [c for c, sh in shares.items() if sh >= 0.24]
        if len(set(active_v7) & set(active_det)) >= 2:
            return iid, True, "strict_mixed_ok"
        return iid, False, f"strict_mixed_demoted(v7={active_v7},det={active_det})"

    # Require STRICT agreement between detector dominant class AND v7_plantnet top class!
    if dom_c != cls_label or top_v7 != cls_label or dom_s < 0.72 or top_p < 0.72:
        return iid, False, f"strict_disagree(lbl={cls_label},det={dom_c}:{dom_s:.2f},v7={top_v7}:{top_p:.2f})"

    # Extra petal Lab guard for white & red
    grp = [d for d in dets if d["class_id"] == cls_label and d.get("petal_lab")]
    if grp:
        pa = float(np.median([float(d["petal_lab"].get("a", 0.0)) for d in grp]))
        pb = float(np.median([float(d["petal_lab"].get("b", 0.0)) for d in grp]))
        pL = float(np.median([float(d["petal_lab"].get("L", 50.0)) for d in grp]))
        pC = float(np.hypot(pa, pb))
        if cls_label == "white" and (pC > 15.5 or abs(pa) > 7.0 or pb > 13.5 or pL < 64.0):
            return iid, False, f"strict_white_lab_reject(L={pL:.0f},a={pa:.0f},b={pb:.0f},C={pC:.0f})"
        if cls_label == "red" and (pa < 28.0 or pa < pb * 0.85 or pL > 60.0):
            return iid, False, f"strict_red_lab_reject(L={pL:.0f},a={pa:.0f},b={pb:.0f})"

    return iid, True, "strict_double_verified"


def main() -> None:
    imp = ROOT / "data" / "kalanchoe" / "plantnet_import"
    meta_dir = imp / "metadata"
    cat_csv = meta_dir / "plantnet_catalog.csv"
    jsonl_path = imp / "annotations" / "plantnet_flower_annotations.jsonl"
    state_path = meta_dir / "batch_state.json"

    df = pd.read_csv(cat_csv, low_memory=False)
    recovered_mask = (df["validation_status"] == "verified") & (df["reason"].astype(str).str.startswith("v7_review_"))
    rec_df = df[recovered_mask]
    tasks = [(str(r["image_id"]), str(r["color_label"]), str(r["saved_path"])) for _, r in rec_df.iterrows()]
    print(f"[Strict Purity Audit] Auditing {len(tasks)} newly recovered images...", flush=True)

    with ProcessPoolExecutor(
        max_workers=6,
        initializer=_init,
        initargs=(str(ROOT / "checkpoints" / "kalanchoe" / "best.pt"), str(ROOT / "configs" / "kalanchoe_mapping.json")),
    ) as pool:
        outcomes = list(pool.map(_check_one, tasks, chunksize=8))

    demoted_ids: set[str] = set()
    kept_by_cls = Counter()
    demoted_by_cls = Counter()
    idx_map = {str(df.at[i, "image_id"]): i for i in rec_df.index}

    for iid, ok, why in outcomes:
        idx = idx_map[iid]
        cls_lbl = str(df.at[idx, "color_label"])
        if ok:
            kept_by_cls[cls_lbl] += 1
        else:
            demoted_ids.add(iid)
            demoted_by_cls[cls_lbl] += 1
            src = Path(str(df.at[idx, "saved_path"]))
            dest = imp / "unclassified" / src.name
            if src.exists():
                shutil.move(str(src), str(dest))
            df.at[idx, "validation_status"] = "unclassified"
            df.at[idx, "color_label"] = "unclassified"
            df.at[idx, "multi_labels"] = ""
            df.at[idx, "annotation_status"] = "none"
            df.at[idx, "reason"] = why
            df.at[idx, "saved_path"] = str(dest)

    df.to_csv(cat_csv, index=False)

    # Filter out demoted records from JSONL annotations
    if demoted_ids and jsonl_path.exists():
        kept_lines = []
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("image_id") not in demoted_ids:
                kept_lines.append(line)
        jsonl_path.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")

    ann_summary = _export_annotations_from_jsonl(imp)
    qc_main = generate_qc_grid(imp, ROOT / "outputs" / "kalanchoe" / "plantnet_color_qc_grid.png")
    species_raw = load_or_fetch_species_metadata(imp)
    permitted_pool, _, license_counts = build_sorted_flower_pool(species_raw)
    batch_state = json.loads(state_path.read_text(encoding="utf-8"))
    audit = _rebuild_audit_summary(
        root=imp, species_raw=species_raw, permitted_pool_len=len(permitted_pool),
        restricted_count=0, license_counts=license_counts, catalog_csv=cat_csv,
        ann_summary=ann_summary, qc_path=qc_main, batch_state=batch_state,
    )
    uncl_cnt = sum(1 for _ in (imp / "unclassified").glob("*.jpg"))
    audit["curation_run_summary"]["pending_review_total"] = 0
    audit["curation_run_summary"]["pending_review_license_restricted"] = 0
    audit["curation_run_summary"]["unclassified_flowers"] = uncl_cnt
    audit["pending_review_resolution"] = {
        "resolved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "initial_pending_total": 549,
        "license_non_commercial_excluded": 7,
        "approved_total_strict": int(sum(kept_by_cls.values())),
        "approved_by_class": dict(kept_by_cls),
        "unclassified_flower_total": int(uncl_cnt),
        "rejected_non_flower_or_quality_total": 26,
        "remaining_pending_review": 0,
    }
    write_json(meta_dir / "acquisition_audit.json", audit)
    write_json(ROOT / "outputs" / "kalanchoe" / "pending_review_resolution_report.json", audit["pending_review_resolution"])

    print("Kept strictly double-verified:", dict(kept_by_cls), "| Total kept:", sum(kept_by_cls.values()))
    print("Demoted to unclassified/ (ambiguous):", dict(demoted_by_cls), "| Total unclassified/:", uncl_cnt)
    print("Final Pl@ntNet verified counts:", audit["curation_run_summary"]["verified_by_class"], "| Total:", audit["curation_run_summary"]["verified_flower_images"])


if __name__ == "__main__":
    main()
