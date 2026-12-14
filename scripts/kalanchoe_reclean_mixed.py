"""Re-apply refined petal-consensus rules to existing `mixed/` Pl@ntNet records using saved JSONL boxes."""

from __future__ import annotations

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kalanchoe_ai.plantnet import classify_detections_consensus


def main() -> None:
    imp = ROOT / "data" / "kalanchoe" / "plantnet_import"
    cat_csv = imp / "metadata" / "plantnet_catalog.csv"
    jsonl_path = imp / "annotations" / "plantnet_flower_annotations.jsonl"

    ann_by_id: dict[str, dict] = {}
    all_anns: list[dict] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        ann_by_id[rec["image_id"]] = rec
        all_anns.append(rec)

    df = pd.read_csv(cat_csv, low_memory=False)
    moved = Counter()

    for idx, row in df.iterrows():
        if str(row.get("color_label")) != "mixed" or str(row.get("validation_status")) != "verified":
            continue
        iid = str(row["image_id"])
        rec = ann_by_id.get(iid)
        if not rec or not rec.get("boxes"):
            continue
        boxes = rec["boxes"]
        # Reconstruct minimal fc dict matching classify_detections_consensus
        counts = Counter(b["class_id"] for b in boxes)
        ordered = [c for c, _ in counts.most_common()]
        fc = {
            "detections": boxes,
            "total_flowers": len(boxes),
            "color_summary": {
                "main_flower_color": {"class_id": ordered[0]} if ordered else None,
                "additional_flower_colors": [{"class_id": c} for c in ordered[1:]],
                "uncertain_flower_count": 0,
            },
        }
        new_folder, new_multi, new_reason, new_conf = classify_detections_consensus(fc)
        src_path = Path(str(row["saved_path"]))
        if not src_path.exists():
            src_path = imp / "mixed" / str(row["filename"])
        if not src_path.exists():
            continue

        if new_folder == "mixed":
            moved["kept_mixed"] += 1
            df.at[idx, "reason"] = new_reason
            df.at[idx, "multi_labels"] = "|".join(new_multi)
            continue

        dest_dir = imp / ("pending_review" if new_folder == "pending_review" else new_folder)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / src_path.name
        shutil.move(str(src_path), str(dest_path))
        moved[new_folder] += 1

        df.at[idx, "saved_path"] = str(dest_path)
        df.at[idx, "reason"] = new_reason
        df.at[idx, "confidence"] = new_conf
        if new_folder == "pending_review":
            df.at[idx, "color_label"] = "unclassified"
            df.at[idx, "multi_labels"] = ""
            df.at[idx, "validation_status"] = "pending_review"
            df.at[idx, "annotation_status"] = "none"
            rec["_drop"] = True
        else:
            df.at[idx, "color_label"] = new_folder
            df.at[idx, "multi_labels"] = "|".join(new_multi)
            rec["color_label"] = new_folder
            rec["multi_labels"] = new_multi
            rec["saved_path"] = str(dest_path)

    df.to_csv(cat_csv, index=False)
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in all_anns:
            if not rec.get("_drop"):
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("Reclassification of Blocks 1-3 `mixed` bucket:", dict(moved))
    live = {c: sum(1 for _ in (imp / c).glob("*.jpg")) for c in ["white", "pink_magenta", "yellow", "orange", "red", "mixed", "pending_review"]}
    print("Clean Blocks 1-3 counts:", live, "| Verified total:", sum(live[c] for c in ["white", "pink_magenta", "yellow", "orange", "red", "mixed"]))


if __name__ == "__main__":
    main()
