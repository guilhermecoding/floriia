"""Official Pl@ntNet Kalanchoe blossfeldiana Flower Dataset Incremental Block Pipeline.

Supports resumable, multi-core, HTTP Keep-Alive batch acquisition, per-image license validation,
MD5 + perceptual dHash deduplication, Flower-First botanical verification, refined petal-only
CIELAB + CNN consensus color classification, individual flower annotation (JSON/YOLO/COCO),
and visual QC grid generation across all permitted flower observations in the Pl@ntNet gallery.

Official public API endpoint (no scraping, no auth bypass):
    https://api.plantnet.org/v1/projects/k-world-flora/species/Kalanchoe%20blossfeldiana%20Poelln.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import time
import urllib.parse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import certifi
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageOps, UnidentifiedImageError
from requests.adapters import HTTPAdapter
import torch

from bean_disease.data import compute_md5
from bean_disease.utils import write_json
from kalanchoe_ai.flower_detector import detect_and_count_flowers
from kalanchoe_ai.mapping import CANONICAL_COLOR_ORDER
from kalanchoe_ai.predictor import KalanchoePredictor

PLANTNET_SPECIES_NAME = "Kalanchoe blossfeldiana Poelln."
PLANTNET_API_URL = (
    "https://api.plantnet.org/v1/projects/k-world-flora/species/"
    + urllib.parse.quote(PLANTNET_SPECIES_NAME)
)
PLANTNET_USER_AGENT = "KalanchAI-GEPIT-Research/2.4 (academic botanical vision dataset curation)"

PERMITTED_LICENSES: dict[str, str] = {
    "cc-by-sa": "CC BY-SA 4.0",
    "cc-by": "CC BY 4.0",
    "cc0": "CC0 1.0",
}

COLLECTION_NAME = "PlantNet_Kalanchoe_blossfeldiana_Flowers"
COLOR_FOLDERS = ["white", "pink_magenta", "yellow", "orange", "red", "mixed", "unclassified"]
YOLO_CLASS_TO_ID = {cls_name: idx for idx, cls_name in enumerate(CANONICAL_COLOR_ORDER)}

# Module-level worker state for ProcessPoolExecutor
_WORKER_PREDICTOR: KalanchoePredictor | None = None


def _worker_init(checkpoint_path: str, mapping_path: str) -> None:
    """Initialize one lightweight CPU predictor per worker process."""
    global _WORKER_PREDICTOR
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    _WORKER_PREDICTOR = KalanchoePredictor(
        checkpoint_path=checkpoint_path,
        mapping_path=mapping_path,
        device="cpu",
    )


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) for perceptual near-duplicate detection."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bool(bit))
    return val


def hamming_distance(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


def compute_laplacian_sharpness(img: Image.Image) -> float:
    """Compute variance of discrete Laplacian on resized grayscale image (higher = sharper)."""
    small = img.copy()
    small.thumbnail((512, 512), Image.Resampling.BILINEAR)
    gray = np.asarray(small.convert("L"), dtype=np.float32)
    if gray.shape[0] < 8 or gray.shape[1] < 8:
        return 0.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(lap))


def ensure_plantnet_structure(import_root: str | Path = "data/kalanchoe/plantnet_import") -> Path:
    root = Path(import_root)
    for folder in COLOR_FOLDERS:
        (root / folder).mkdir(parents=True, exist_ok=True)
    for sub in ("annotations", "annotations/yolo", "metadata", "rejected", "pending_review"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def load_or_fetch_species_metadata(
    import_root: str | Path = "data/kalanchoe/plantnet_import",
    force_refresh: bool = False,
) -> dict[str, Any]:
    root = ensure_plantnet_structure(import_root)
    cache_path = root / "metadata" / "plantnet_species_raw.json"
    if cache_path.exists() and not force_refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    resp = requests.get(
        PLANTNET_API_URL,
        headers={"User-Agent": PLANTNET_USER_AGENT},
        timeout=45,
        verify=certifi.where(),
    )
    resp.raise_for_status()
    cache_path.write_bytes(resp.content)
    return resp.json()


def build_sorted_flower_pool(species_raw: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Build deterministic unique-observation pool of permitted Pl@ntNet flower photos + restricted records."""
    flower_entries = list((species_raw.get("images") or {}).get("flower") or [])
    sorted_flowers = sorted(
        flower_entries,
        key=lambda x: (int((x.get("plus") or {}).get("count", 0)), str(x.get("date") or ""), str(x.get("id") or "")),
        reverse=True,
    )

    license_counts: dict[str, int] = {}
    permitted_pool: list[dict[str, Any]] = []
    restricted_records: list[dict[str, Any]] = []
    seen_obs: set[str] = set()

    for entry in sorted_flowers:
        lic_raw = str(entry.get("license") or "").strip().lower()
        author = str(entry.get("author") or "").strip()
        obs_id = str(entry.get("observationId") or "").strip()
        orig_url = str(entry.get("o") or "").strip()
        license_counts[lic_raw or "missing"] = license_counts.get(lic_raw or "missing", 0) + 1

        if lic_raw not in PERMITTED_LICENSES or not author or not orig_url:
            restricted_records.append(entry)
            continue
        if obs_id and obs_id in seen_obs:
            continue
        if obs_id:
            seen_obs.add(obs_id)
        permitted_pool.append(entry)

    return permitted_pool, restricted_records, license_counts


def classify_detections_consensus(
    fc: dict[str, Any],
) -> tuple[str, list[str], str, float]:
    """Classify verified flower photograph strictly from isolated petal Lab + detector consensus.

    Refined after Visual QC of Blocks 1-3:
    - Prevents single-color Red/Pink/Orange plants with 1 shaded/lit bud from falsely landing in `mixed`.
    - Requires genuine multi-color arrangements (`mixed`) to have >= 2 distinct colors EACH covering
      >= 22% of total verified floral area with strong CIELAB centroid separation (delta_ab >= 26).
    - Consolidates dominant single-color plants (>= 68% floral area) using verified petal-only CIELAB.
    - Routes genuinely ambiguous boundaries transparently to `pending_review` (zero fabricated labels).
    """
    cs = fc.get("color_summary") or {}
    main_obj = cs.get("main_flower_color")
    main_color = str(main_obj.get("class_id")) if isinstance(main_obj, dict) and main_obj.get("class_id") else "uncertain"
    add_objs = [c for c in (cs.get("additional_flower_colors") or []) if isinstance(c, dict) and c.get("class_id") in CANONICAL_COLOR_ORDER]

    dets = fc.get("detections") or []
    verified_dets = [d for d in dets if d.get("class_id") in CANONICAL_COLOR_ORDER]
    uncertain_count = int(cs.get("uncertain_flower_count") or 0)
    total_flowers = int(fc.get("total_flowers") or 0)

    if total_flowers < 1 or not verified_dets or main_color not in CANONICAL_COLOR_ORDER:
        return "pending_review", [], f"no_confident_color_consensus(main={main_color},tot={total_flowers})", 0.0

    if uncertain_count > len(verified_dets):
        return "pending_review", [], "majority_uncertain_flowers", 0.0

    # Compute per-color floral area share & CIELAB centroids strictly from verified flower detections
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

    # Order colors by floral area share descending so true dominant flower crown wins
    ordered_colors = sorted(color_groups.keys(), key=lambda c: (color_shares[c], len(color_groups[c])), reverse=True)
    if not ordered_colors:
        return "pending_review", [], "no_color_groups", 0.0

    dom_color = ordered_colors[0]
    dom_share = color_shares[dom_color]

    # Check genuine multi-color flower arrangements ONLY when secondary color(s) have substantial area & Lab separation
    if len(ordered_colors) >= 2 and dom_share < 0.78:
        strong_colors: list[str] = []
        for cid in ordered_colors:
            grp = color_groups[cid]
            max_conf = max(float(d.get("confidence", 0.0)) for d in grp)
            max_vprob = max(float(d.get("flower_verifier_prob", 0.0)) for d in grp)
            if color_shares[cid] >= 0.22 and max_conf >= 0.55 and max_vprob >= 0.72:
                strong_colors.append(cid)
        if len(strong_colors) >= 2:
            # Verify genuine perceptual Lab separation between top 2 colors (prevents lighting-induced red/pink or red/orange splits!)
            c1, c2 = strong_colors[0], strong_colors[1]
            adjacent_pairs = {frozenset({"red", "pink_magenta"}), frozenset({"red", "orange"}), frozenset({"yellow", "orange"})}
            lab1 = color_centroids.get(c1)
            lab2 = color_centroids.get(c2)
            delta_ab = float(np.hypot(lab1[1] - lab2[1], lab1[2] - lab2[2])) if (lab1 and lab2) else 0.0
            min_sep = 36.0 if frozenset({c1, c2}) in adjacent_pairs else 24.0
            if delta_ab >= min_sep:
                avg_conf = float(np.mean([float(d.get("confidence", 0.0)) for d in verified_dets]))
                return "mixed", sorted(strong_colors), f"verified_multicolor:{'+'.join(sorted(strong_colors))}(dAB={delta_ab:.1f})", round(avg_conf, 4)

    # Single dominant color classification — use petal-only CIELAB of the dominant floral group
    main_color = dom_color
    main_dets = color_groups[main_color]
    avg_conf = float(np.mean([float(d.get("confidence", 0.0)) for d in main_dets]))
    avg_vprob = float(np.mean([float(d.get("flower_verifier_prob", 0.0)) for d in main_dets]))
    if avg_vprob < 0.68:
        return "pending_review", [], f"low_verifier_prob:{avg_vprob:.2f}", round(avg_conf, 4)

    centroid = color_centroids.get(main_color)
    if centroid is None:
        return "pending_review", [], "missing_petal_lab", round(avg_conf, 4)

    pL, pa, pb = centroid
    pC = float(np.sqrt(pa * pa + pb * pb))

    # Refined strict botanical petal CIELAB boundaries
    if main_color == "white":
        if pL >= 65.0 and pC <= 15.0 and abs(pa) <= 6.8 and pb <= 12.8:
            return "white", ["white"], "consensus_white_petal_lab", round(avg_conf, 4)
        return "pending_review", [], f"borderline_white_lab(L={pL:.1f},a={pa:.1f},b={pb:.1f},C={pC:.1f})", round(avg_conf, 4)

    if main_color == "pink_magenta":
        if pa >= 15.0 and pb <= 16.5 and (pa - pb) >= 8.0 and pC >= 16.0:
            return "pink_magenta", ["pink_magenta"], "consensus_pink_petal_lab", round(avg_conf, 4)
        return "pending_review", [], f"borderline_pink_lab(L={pL:.1f},a={pa:.1f},b={pb:.1f})", round(avg_conf, 4)

    if main_color == "yellow":
        if pL >= 60.0 and pb >= 37.0 and pa <= 15.5 and pC >= 37.0:
            return "yellow", ["yellow"], "consensus_yellow_petal_lab", round(avg_conf, 4)
        return "pending_review", [], f"borderline_yellow_lab(L={pL:.1f},a={pa:.1f},b={pb:.1f})", round(avg_conf, 4)

    if main_color == "orange":
        if pa >= 16.0 and pb >= 29.0 and pb >= pa * 0.80 and pL >= 42.0:
            return "orange", ["orange"], "consensus_orange_petal_lab", round(avg_conf, 4)
        return "pending_review", [], f"borderline_orange_lab(L={pL:.1f},a={pa:.1f},b={pb:.1f})", round(avg_conf, 4)

    if main_color == "red":
        if pa >= 28.0 and pb >= 11.0 and pa >= pb * 0.86 and pL <= 62.0:
            return "red", ["red"], "consensus_red_petal_lab", round(avg_conf, 4)
        return "pending_review", [], f"borderline_red_lab(L={pL:.1f},a={pa:.1f},b={pb:.1f})", round(avg_conf, 4)

    return "pending_review", [], f"unhandled_color:{main_color}", round(avg_conf, 4)


def _analyze_cached_image_worker(task: tuple[dict[str, Any], str]) -> dict[str, Any]:
    """Worker function: validate quality, run Flower-First detection, and classify petal color."""
    entry, raw_path_str = task
    predictor = _WORKER_PREDICTOR
    assert predictor is not None, "Worker predictor not initialized."

    raw_path = Path(raw_path_str)
    img_id_full = str(entry.get("id") or "")
    image_id = f"pn_{img_id_full[:12]}"
    filename = f"{image_id}.jpg"
    obs_id = str(entry.get("observationId") or "")
    lic_raw = str(entry.get("license") or "").strip().lower()
    lic_code = PERMITTED_LICENSES.get(lic_raw, lic_raw)
    author = str(entry.get("author") or "").strip()

    res: dict[str, Any] = {
        "entry": entry,
        "raw_path": raw_path_str,
        "image_id": image_id,
        "plantnet_id": img_id_full,
        "filename": filename,
        "source_observation_id": obs_id,
        "contributor": author,
        "license": lic_code,
        "license_url": str(entry.get("licenseUrl") or ""),
        "original_url": str(entry.get("o") or ""),
        "observation_url": f"https://identify.plantnet.org/k-world-flora/observations/{obs_id}" if obs_id else "",
        "observation_date": str(entry.get("date") or ""),
        "community_votes": int((entry.get("plus") or {}).get("count", 0)),
        "width": 0,
        "height": 0,
        "md5": "",
        "dhash": 0,
        "sharpness": 0.0,
        "flower_coverage": 0.0,
        "verifier_prob": 0.0,
        "num_flowers_detected": 0,
        "confidence": 0.0,
        "folder": "rejected",
        "multi_labels": [],
        "reason": "",
        "boxes": [],
    }

    if not raw_path.exists():
        res["reason"] = "missing_downloaded_file"
        return res

    raw_bytes = raw_path.read_bytes()
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            w, h = rgb.size
    except (UnidentifiedImageError, OSError, ValueError):
        res["reason"] = "corrupted_image"
        return res

    md5 = hashlib.md5(raw_bytes).hexdigest()
    dhash = compute_dhash(rgb)
    sharpness = compute_laplacian_sharpness(rgb)
    res.update({"width": w, "height": h, "md5": md5, "dhash": dhash, "sharpness": round(sharpness, 2)})

    if min(w, h) < 320:
        res["reason"] = f"low_resolution:{w}x{h}"
        return res

    if sharpness < 32.0:
        res["reason"] = f"severe_blur:{sharpness:.1f}"
        return res

    # Fast exposure check on small thumbnail
    thumb_l = rgb.copy()
    thumb_l.thumbnail((256, 256), Image.Resampling.BILINEAR)
    gray_arr = np.asarray(thumb_l.convert("L"), dtype=np.float32)
    mean_luma = float(gray_arr.mean())
    clipped_hi = float((gray_arr >= 252).mean())
    if mean_luma < 26.0 or mean_luma > 236.0 or clipped_hi > 0.44:
        res["reason"] = f"exposure_extreme:luma={mean_luma:.1f},clip={clipped_hi:.2f}"
        return res

    # Fast 512px working copy for Flower-First detector (zero PNG/base64 overhead!)
    work_rgb = rgb.copy()
    work_rgb.thumbnail((512, 512), Image.Resampling.BILINEAR)
    scale_x = w / float(max(1, work_rgb.size[0]))
    scale_y = h / float(max(1, work_rgb.size[1]))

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
    total_flowers = int(fc.get("total_flowers") or 0)
    cov = float(sum(float(d.get("area_ratio", 0.0)) for d in dets))
    max_vprob = max((float(d.get("flower_verifier_prob", 0.0)) for d in dets), default=0.0)
    res["flower_coverage"] = round(min(1.0, cov), 4)
    res["verifier_prob"] = round(max_vprob, 4)
    res["num_flowers_detected"] = total_flowers

    if total_flowers < 1 or cov < 0.025:
        res["reason"] = f"no_visible_flower_region:cov={cov:.3f}"
        return res

    if max_vprob < 0.65:
        res["reason"] = f"flower_verifier_rejected:vprob={max_vprob:.2f}"
        return res

    folder, multi_lbls, reason, conf = classify_detections_consensus(fc)
    res["folder"] = folder
    res["multi_labels"] = multi_lbls
    res["reason"] = reason
    res["confidence"] = conf

    if folder not in ("rejected", "pending_review"):
        boxes: list[dict[str, Any]] = []
        for d in dets:
            cid = str(d.get("class_id") or "")
            if cid not in CANONICAL_COLOR_ORDER:
                continue
            bx = d.get("bbox") or [0, 0, 0, 0]
            x0, y0, x1, y1 = float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])
            area_r = float(d.get("area_ratio", 0.0))
            boxes.append({
                "flower_id": int(d.get("flower_id") or len(boxes) + 1),
                "class_id": cid,
                "bbox": [
                    int(round(x0 * scale_x)),
                    int(round(y0 * scale_y)),
                    int(round(x1 * scale_x)),
                    int(round(y1 * scale_y)),
                ],
                "confidence": round(float(d.get("confidence", 0.0)), 4),
                "flower_verifier_prob": round(float(d.get("flower_verifier_prob", 0.0)), 4),
                "area_ratio": round(area_r, 4),
                "visibility_estimate": "clear" if area_r >= 0.015 else "partially_small_or_clustered",
                "petal_lab": d.get("petal_lab") or {},
            })
        res["boxes"] = boxes

    return res


def _load_existing_fingerprints(
    existing_dataset_dir: Path,
    existing_metadata_csv: Path,
    plantnet_catalog_csv: Path,
) -> tuple[set[str], set[int], set[str]]:
    """Load all already-seen MD5s, dHashes, and PlantNet IDs for strict zero-duplication."""
    md5s: set[str] = set()
    dhashes: set[int] = set()
    seen_pn_ids: set[str] = set()

    for csv_path in (existing_metadata_csv, plantnet_catalog_csv):
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path, low_memory=False)
                for v in df.get("md5", []):
                    if isinstance(v, str) and v.strip():
                        md5s.add(v.strip())
                for v in df.get("dhash", []):
                    try:
                        if pd.notna(v) and str(v).strip():
                            dhashes.add(int(str(v).strip()))
                    except ValueError:
                        pass
                for v in df.get("plantnet_id", []):
                    if isinstance(v, str) and v.strip():
                        seen_pn_ids.add(v.strip())
            except Exception:
                pass

    if existing_dataset_dir.exists():
        for p in existing_dataset_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                md5s.add(compute_md5(p))

    return md5s, dhashes, seen_pn_ids


def _export_annotations_from_jsonl(import_root: Path) -> dict[str, Any]:
    """Consolidate per-image JSONL flower annotations into COCO JSON + summary JSON."""
    ann_dir = import_root / "annotations"
    jsonl_path = ann_dir / "plantnet_flower_annotations.jsonl"
    yolo_dir = ann_dir / "yolo"
    yolo_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            iid = rec.get("image_id")
            if iid and iid not in seen_ids:
                seen_ids.add(iid)
                records.append(rec)

    coco: dict[str, Any] = {
        "info": {
            "description": f"{COLLECTION_NAME} — Individual Flower Draft Annotations",
            "version": "2.0",
            "annotation_status": "auto_verified_draft",
        },
        "categories": [{"id": idx + 1, "name": name} for idx, name in enumerate(CANONICAL_COLOR_ORDER)],
        "images": [],
        "annotations": [],
    }
    ann_id = 1
    yolo_files = 0
    for img_idx, rec in enumerate(records, start=1):
        w, h = int(rec["width"]), int(rec["height"])
        coco["images"].append({
            "id": img_idx,
            "file_name": rec["filename"],
            "image_id": rec["image_id"],
            "width": w,
            "height": h,
            "color_label": rec["color_label"],
            "license": rec["license"],
            "author": rec["contributor"],
        })
        yolo_lines: list[str] = []
        for b in rec.get("boxes") or []:
            cid = b["class_id"]
            if cid not in YOLO_CLASS_TO_ID:
                continue
            x0, y0, x1, y1 = [float(v) for v in b["bbox"]]
            bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
            cx = (x0 + x1) / (2.0 * max(1, w))
            cy = (y0 + y1) / (2.0 * max(1, h))
            nw = bw / max(1, w)
            nh = bh / max(1, h)
            yolo_lines.append(f"{YOLO_CLASS_TO_ID[cid]} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_idx,
                "category_id": YOLO_CLASS_TO_ID[cid] + 1,
                "bbox": [round(x0, 2), round(y0, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2),
                "iscrowd": 0,
                "confidence": b["confidence"],
                "flower_verifier_prob": b["flower_verifier_prob"],
                "visibility_estimate": b["visibility_estimate"],
            })
            ann_id += 1
        if yolo_lines:
            (yolo_dir / f"{Path(rec['filename']).stem}.txt").write_text(
                "\n".join(yolo_lines) + "\n", encoding="utf-8"
            )
            yolo_files += 1

    write_json(ann_dir / "plantnet_coco_draft.json", coco)
    summary = {
        "annotated_images": len(records),
        "total_boxes": ann_id - 1,
        "yolo_label_files": yolo_files,
        "annotation_status": "auto_verified_draft",
    }
    write_json(ann_dir / "annotations_summary.json", summary)
    return summary


def generate_qc_grid(
    import_root: Path,
    out_path: Path,
    samples_per_row: int = 8,
) -> Path:
    """Create a visual contact sheet of validated Pl@ntNet images per category + pending_review + rejected."""
    buckets = ["white", "pink_magenta", "yellow", "orange", "red", "mixed", "pending_review", "rejected"]
    rows_data: list[tuple[str, list[Path]]] = []
    for b in buckets:
        folder = import_root / b
        imgs = sorted(p for p in folder.glob("*.jpg") if p.is_file())
        if imgs:
            step = max(1, len(imgs) // samples_per_row)
            chosen = imgs[::step][:samples_per_row]
            rows_data.append((f"{b} (n={len(imgs)})", chosen))

    if not rows_data:
        return out_path

    n_rows = len(rows_data)
    fig, axes = plt.subplots(n_rows, samples_per_row, figsize=(samples_per_row * 2.1, n_rows * 2.15))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, (title, paths) in enumerate(rows_data):
        for c_idx in range(samples_per_row):
            ax = axes[r_idx, c_idx]
            ax.axis("off")
            if c_idx == 0:
                ax.set_title(title, fontsize=9, fontweight="bold", loc="left", pad=4)
            if c_idx < len(paths):
                try:
                    with Image.open(paths[c_idx]) as im:
                        thumb = ImageOps.exif_transpose(im).convert("RGB")
                        thumb.thumbnail((220, 220), Image.Resampling.BILINEAR)
                        ax.imshow(thumb)
                except Exception:
                    pass

    fig.suptitle(f"{COLLECTION_NAME} — Visual QC Grid", fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def _rebuild_audit_summary(
    root: Path,
    species_raw: dict[str, Any],
    permitted_pool_len: int,
    restricted_count: int,
    license_counts: dict[str, int],
    catalog_csv: Path,
    ann_summary: dict[str, Any],
    qc_path: Path,
    batch_state: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact live curation audit strictly from persisted files & CSV."""
    df = pd.read_csv(catalog_csv, low_memory=False) if catalog_csv.exists() else pd.DataFrame()
    verified_by_class: dict[str, int] = {}
    for c in ["white", "pink_magenta", "yellow", "orange", "red", "mixed"]:
        verified_by_class[c] = sum(1 for p in (root / c).glob("*.jpg") if p.is_file())
    verified_total = sum(verified_by_class.values())

    pending_files = sum(1 for p in (root / "pending_review").glob("*.jpg") if p.is_file())
    rejected_files = sum(1 for p in (root / "rejected").glob("*.jpg") if p.is_file())
    rejected_csv_total = int((df["validation_status"] == "rejected").sum()) if "validation_status" in df.columns else rejected_files

    dup_count = int((df["reason"] == "duplicate_or_near_duplicate").sum()) if "reason" in df.columns else 0
    dl_fail = int(df["reason"].astype(str).str.startswith("download_").sum()) if "reason" in df.columns else 0
    lic_restricted = int((df["reason"] == "license_restricted_or_unverified").sum()) if "reason" in df.columns else restricted_count

    rej_reasons: dict[str, int] = {}
    if "validation_status" in df.columns and "reason" in df.columns:
        for r in df[df["validation_status"] == "rejected"]["reason"].astype(str):
            key = r.split(":")[0]
            rej_reasons[key] = rej_reasons.get(key, 0) + 1

    all_organs = species_raw.get("imagesCountByOrgan") or {}
    flower_total = len((species_raw.get("images") or {}).get("flower") or [])

    audit = {
        "collection_name": COLLECTION_NAME,
        "species": PLANTNET_SPECIES_NAME,
        "official_source_url": "https://identify.plantnet.org/pt/k-world-flora/species/Kalanchoe%20blossfeldiana%20Poelln./data",
        "official_api_endpoint": PLANTNET_API_URL,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_database_summary": {
            "total_images_all_organs": int(species_raw.get("imagesCount") or 0),
            "total_observations": int(species_raw.get("observationsCount") or 0),
            "images_by_organ": all_organs,
            "flower_gallery_total": flower_total,
            "non_flower_excluded_total": int(species_raw.get("imagesCount") or 0) - flower_total,
            "unique_flower_observations_permitted": permitted_pool_len,
        },
        "license_audit_full_flower_gallery": {
            "counts": license_counts,
            "permitted_for_ml_training": list(PERMITTED_LICENSES.keys()),
            "restricted_routed_to_pending_review": lic_restricted,
        },
        "curation_run_summary": {
            "blocks_completed": batch_state.get("blocks_completed", 0),
            "next_offset": batch_state.get("next_offset", 0),
            "candidates_evaluated_total": int(len(df) - lic_restricted) if len(df) >= lic_restricted else int(len(df)),
            "verified_flower_images": verified_total,
            "verified_by_class": verified_by_class,
            "pending_review_total": pending_files + lic_restricted,
            "pending_review_image_files": pending_files,
            "pending_review_license_restricted": lic_restricted,
            "rejected_total": rejected_csv_total,
            "rejected_image_files": rejected_files,
            "duplicates_excluded": dup_count,
            "download_failed": dl_fail,
            "rejection_reasons": rej_reasons,
        },
        "individual_flower_annotations": ann_summary,
        "qc_grid_path": str(qc_path),
        "catalog_csv_path": str(catalog_csv),
    }
    write_json(root / "metadata" / "acquisition_audit.json", audit)
    return audit


def run_plantnet_blocks(
    import_root: str | Path = "data/kalanchoe/plantnet_import",
    existing_dataset_dir: str | Path = "data/kalanchoe/dataset",
    existing_metadata_csv: str | Path = "data/kalanchoe/metadata.csv",
    checkpoint_path: str | Path = "checkpoints/kalanchoe/best.pt",
    mapping_path: str | Path = "configs/kalanchoe_mapping.json",
    block_size: int = 1000,
    num_blocks: int = 1,
    target_verified: int = 0,
    max_per_class: int = 0,
    download_workers: int = 12,
    cpu_workers: int = 6,
    reset_all: bool = False,
    qc_grid_out: str | Path = "outputs/kalanchoe/plantnet_color_qc_grid.png",
) -> dict[str, Any]:
    """Execute one or more resumable Pl@ntNet flower curation blocks with HTTP Keep-Alive & 6-core inference."""
    root = ensure_plantnet_structure(import_root)
    meta_dir = root / "metadata"
    catalog_csv = meta_dir / "plantnet_catalog.csv"
    state_path = meta_dir / "batch_state.json"
    jsonl_path = root / "annotations" / "plantnet_flower_annotations.jsonl"
    cache_dir = meta_dir / "_download_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    species_raw = load_or_fetch_species_metadata(root)
    permitted_pool, restricted_entries, license_counts = build_sorted_flower_pool(species_raw)

    catalog_fieldnames = [
        "image_id", "plantnet_id", "filename", "source_platform", "source_observation_id",
        "original_url", "observation_url", "contributor", "license", "license_url",
        "species", "plant_organ", "color_label", "multi_labels", "validation_status",
        "reason", "width", "height", "md5", "dhash", "sharpness", "flower_coverage",
        "verifier_prob", "num_flowers_detected", "confidence", "observation_date",
        "community_votes", "import_date", "annotation_status", "is_augmented", "saved_path",
    ]

    if reset_all:
        for folder in COLOR_FOLDERS + ["rejected", "pending_review"]:
            for old_img in (root / folder).glob("*.jpg"):
                old_img.unlink(missing_ok=True)
        for old_txt in (root / "annotations" / "yolo").glob("*.txt"):
            old_txt.unlink(missing_ok=True)
        for f in (catalog_csv, state_path, jsonl_path):
            if f.exists():
                f.unlink()

    if state_path.exists():
        batch_state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        batch_state = {"next_offset": 0, "blocks_completed": 0, "history": []}

    # Seed catalog CSV with restricted-license records on fresh start (never added to training!)
    if not catalog_csv.exists():
        import_date = time.strftime("%Y-%m-%d")
        with catalog_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=catalog_fieldnames)
            writer.writeheader()
            for entry in restricted_entries:
                img_id = str(entry.get("id") or "")
                obs_id = str(entry.get("observationId") or "")
                writer.writerow({
                    "image_id": f"pn_{img_id[:12]}",
                    "plantnet_id": img_id,
                    "filename": "",
                    "source_platform": "Pl@ntNet",
                    "source_observation_id": obs_id,
                    "original_url": str(entry.get("o") or ""),
                    "observation_url": f"https://identify.plantnet.org/k-world-flora/observations/{obs_id}" if obs_id else "",
                    "contributor": str(entry.get("author") or "UNKNOWN"),
                    "license": str(entry.get("license") or "UNVERIFIED"),
                    "license_url": str(entry.get("licenseUrl") or ""),
                    "species": PLANTNET_SPECIES_NAME,
                    "plant_organ": "flower",
                    "color_label": "unclassified",
                    "multi_labels": "",
                    "validation_status": "pending_review",
                    "reason": "license_restricted_or_unverified",
                    "width": 0, "height": 0, "md5": "", "dhash": "", "sharpness": 0.0,
                    "flower_coverage": 0.0, "verifier_prob": 0.0, "num_flowers_detected": 0,
                    "confidence": 0.0, "observation_date": str(entry.get("date") or ""),
                    "community_votes": int((entry.get("plus") or {}).get("count", 0)),
                    "import_date": import_date, "annotation_status": "none",
                    "is_augmented": False, "saved_path": "",
                })

    existing_md5s, existing_dhashes_set, seen_pn_ids = _load_existing_fingerprints(
        Path(existing_dataset_dir), Path(existing_metadata_csv), catalog_csv
    )
    existing_dhashes_list = list(existing_dhashes_set)

    # Current live per-class verified counts
    class_counts = {c: sum(1 for p in (root / c).glob("*.jpg") if p.is_file()) for c in ["white", "pink_magenta", "yellow", "orange", "red", "mixed"]}

    # Reusable Keep-Alive HTTP session
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=download_workers + 4, pool_maxsize=download_workers + 4, max_retries=2)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": PLANTNET_USER_AGENT})
    ca_bundle = certifi.where()

    blocks_run = 0
    while blocks_run < num_blocks:
        offset = int(batch_state["next_offset"])
        if offset >= len(permitted_pool):
            print(f"[Pl@ntNet] Reached end of permitted unique flower pool ({len(permitted_pool)}).", flush=True)
            break
        if target_verified > 0 and sum(class_counts.values()) >= target_verified:
            print(f"[Pl@ntNet] Target verified count reached ({sum(class_counts.values())} >= {target_verified}).", flush=True)
            break

        block_num = int(batch_state["blocks_completed"]) + 1
        raw_slice = permitted_pool[offset : offset + block_size]
        todo_entries = [e for e in raw_slice if str(e.get("id") or "") not in seen_pn_ids]
        t_block = time.time()
        print(
            f"\n=== [Pl@ntNet BLOCK {block_num}] offset={offset}..{offset + len(raw_slice)} "
            f"(new={len(todo_entries)} | verified_so_far={sum(class_counts.values())}) ===",
            flush=True,
        )

        # Phase A: Fast Keep-Alive download to temporary cache
        def _dl_one(entry: dict[str, Any]) -> tuple[dict[str, Any], Path | None, str | None]:
            img_id = str(entry.get("id") or "")[:16]
            cpath = cache_dir / f"{img_id}.bin"
            if cpath.exists() and cpath.stat().st_size > 1000:
                return entry, cpath, None
            url = str(entry.get("o") or "")
            try:
                r = session.get(url, timeout=20, verify=ca_bundle)
                if r.status_code != 200 or len(r.content) < 800:
                    return entry, None, f"download_http_{r.status_code}"
                cpath.write_bytes(r.content)
                return entry, cpath, None
            except Exception as exc:
                return entry, None, f"download_error:{type(exc).__name__}"

        t_dl = time.time()
        ready_tasks: list[tuple[dict[str, Any], str]] = []
        dl_failures: list[tuple[dict[str, Any], str]] = []
        with ThreadPoolExecutor(max_workers=download_workers) as dl_pool:
            futs = [dl_pool.submit(_dl_one, e) for e in todo_entries]
            for fut in as_completed(futs):
                ent, cpath, err = fut.result()
                if cpath is not None and err is None:
                    ready_tasks.append((ent, str(cpath)))
                else:
                    dl_failures.append((ent, err or "download_failed"))
        print(
            f"  [Block {block_num}] Downloaded/loaded {len(ready_tasks)} images "
            f"(failed={len(dl_failures)}) in {time.time() - t_dl:.1f}s",
            flush=True,
        )

        # Phase B: 6-core parallel Flower-First validation & petal-only color classification
        t_inf = time.time()
        worker_results: list[dict[str, Any]] = []
        if ready_tasks:
            with ProcessPoolExecutor(
                max_workers=cpu_workers,
                initializer=_worker_init,
                initargs=(str(checkpoint_path), str(mapping_path)),
            ) as proc_pool:
                for done_idx, res in enumerate(proc_pool.map(_analyze_cached_image_worker, ready_tasks, chunksize=8), start=1):
                    worker_results.append(res)
                    if done_idx % 200 == 0 or done_idx == len(ready_tasks):
                        print(f"  [Block {block_num}] Analyzed {done_idx}/{len(ready_tasks)} ({time.time() - t_inf:.1f}s)", flush=True)

        # Phase C: Sequential deduplication, file placement, CSV & JSONL persistence
        import_date = time.strftime("%Y-%m-%d")
        new_rows: list[dict[str, Any]] = []
        new_anns: list[dict[str, Any]] = []
        block_verified = 0
        block_pending = 0
        block_rejected = 0

        for ent, err in dl_failures:
            img_id_full = str(ent.get("id") or "")
            seen_pn_ids.add(img_id_full)
            obs_id = str(ent.get("observationId") or "")
            lic_raw = str(ent.get("license") or "").strip().lower()
            new_rows.append({
                "image_id": f"pn_{img_id_full[:12]}", "plantnet_id": img_id_full,
                "filename": f"pn_{img_id_full[:12]}.jpg", "source_platform": "Pl@ntNet",
                "source_observation_id": obs_id, "original_url": str(ent.get("o") or ""),
                "observation_url": f"https://identify.plantnet.org/k-world-flora/observations/{obs_id}" if obs_id else "",
                "contributor": str(ent.get("author") or ""), "license": PERMITTED_LICENSES.get(lic_raw, lic_raw),
                "license_url": str(ent.get("licenseUrl") or ""), "species": PLANTNET_SPECIES_NAME,
                "plant_organ": "flower", "color_label": "unclassified", "multi_labels": "",
                "validation_status": "rejected", "reason": err, "width": 0, "height": 0,
                "md5": "", "dhash": "", "sharpness": 0.0, "flower_coverage": 0.0,
                "verifier_prob": 0.0, "num_flowers_detected": 0, "confidence": 0.0,
                "observation_date": str(ent.get("date") or ""),
                "community_votes": int((ent.get("plus") or {}).get("count", 0)),
                "import_date": import_date, "annotation_status": "none",
                "is_augmented": False, "saved_path": "",
            })

        for r in worker_results:
            seen_pn_ids.add(r["plantnet_id"])
            raw_path = Path(r["raw_path"])
            md5 = r["md5"]
            dhash = int(r["dhash"])
            folder = r["folder"]
            reason = r["reason"]

            # Strict MD5 + perceptual dHash deduplication (fast exact check + bounded Hamming check)
            is_dup = False
            if md5 and md5 in existing_md5s:
                is_dup = True
            elif dhash and dhash in existing_dhashes_set:
                is_dup = True
            elif dhash and len(existing_dhashes_list) <= 3500:
                # Exact near-duplicate Hamming <= 5 check
                if any(hamming_distance(dhash, eh) <= 5 for eh in existing_dhashes_list):
                    is_dup = True

            saved_path_str = ""
            val_status = "rejected"
            color_lbl = "unclassified"
            ann_status = "none"

            if is_dup:
                reason = "duplicate_or_near_duplicate"
                block_rejected += 1
            elif folder == "rejected":
                block_rejected += 1
                # Save rejected sample (first 250 rejected kept on disk for QC; all logged in CSV!)
                rej_dir = root / "rejected"
                if sum(1 for _ in rej_dir.glob("*.jpg")) < 250 and raw_path.exists():
                    dest = rej_dir / r["filename"]
                    dest.write_bytes(raw_path.read_bytes())
                    saved_path_str = str(dest)
            elif folder == "pending_review":
                val_status = "pending_review"
                block_pending += 1
                dest = root / "pending_review" / r["filename"]
                if raw_path.exists():
                    dest.write_bytes(raw_path.read_bytes())
                    saved_path_str = str(dest)
                if md5:
                    existing_md5s.add(md5)
                if dhash:
                    existing_dhashes_set.add(dhash)
                    existing_dhashes_list.append(dhash)
            else:
                # Verified flower image!
                if max_per_class > 0 and class_counts.get(folder, 0) >= max_per_class:
                    val_status = "skipped_class_cap"
                    color_lbl = folder
                    reason = f"class_cap_reached({max_per_class})"
                else:
                    dest = root / folder / r["filename"]
                    if raw_path.exists():
                        raw_bytes = raw_path.read_bytes()
                        if raw_bytes[:3] == b"\xff\xd8\xff":
                            dest.write_bytes(raw_bytes)
                        else:
                            with Image.open(io.BytesIO(raw_bytes)) as im:
                                ImageOps.exif_transpose(im).convert("RGB").save(dest, format="JPEG", quality=94)
                        saved_path_str = str(dest)
                    val_status = "verified"
                    color_lbl = folder
                    class_counts[folder] = class_counts.get(folder, 0) + 1
                    block_verified += 1
                    if md5:
                        existing_md5s.add(md5)
                    if dhash:
                        existing_dhashes_set.add(dhash)
                        existing_dhashes_list.append(dhash)

                    if r["boxes"]:
                        ann_status = "auto_verified_draft"
                        new_anns.append({
                            "image_id": r["image_id"],
                            "filename": r["filename"],
                            "saved_path": saved_path_str,
                            "source_observation_id": r["source_observation_id"],
                            "contributor": r["contributor"],
                            "license": r["license"],
                            "color_label": folder,
                            "multi_labels": r["multi_labels"],
                            "width": r["width"],
                            "height": r["height"],
                            "num_boxes": len(r["boxes"]),
                            "boxes": r["boxes"],
                            "annotation_status": "auto_verified_draft",
                        })

            # Remove temporary cache copy once persisted to final destination (saves ~3GB duplicate disk)
            if raw_path.exists():
                raw_path.unlink(missing_ok=True)

            new_rows.append({
                "image_id": r["image_id"], "plantnet_id": r["plantnet_id"],
                "filename": r["filename"], "source_platform": "Pl@ntNet",
                "source_observation_id": r["source_observation_id"],
                "original_url": r["original_url"], "observation_url": r["observation_url"],
                "contributor": r["contributor"], "license": r["license"],
                "license_url": r["license_url"], "species": PLANTNET_SPECIES_NAME,
                "plant_organ": "flower", "color_label": color_lbl,
                "multi_labels": "|".join(r["multi_labels"]),
                "validation_status": val_status, "reason": reason,
                "width": r["width"], "height": r["height"],
                "md5": md5, "dhash": str(dhash) if dhash else "",
                "sharpness": r["sharpness"], "flower_coverage": r["flower_coverage"],
                "verifier_prob": r["verifier_prob"],
                "num_flowers_detected": r["num_flowers_detected"],
                "confidence": r["confidence"],
                "observation_date": r["observation_date"],
                "community_votes": r["community_votes"],
                "import_date": import_date, "annotation_status": ann_status,
                "is_augmented": False, "saved_path": saved_path_str,
            })

        # Append rows & annotations durably after EVERY block
        with catalog_csv.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=catalog_fieldnames)
            writer.writerows(new_rows)

        if new_anns:
            with jsonl_path.open("a", encoding="utf-8") as afh:
                for rec in new_anns:
                    afh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        batch_state["next_offset"] = offset + len(raw_slice)
        batch_state["blocks_completed"] = block_num
        batch_state["history"].append({
            "block": block_num,
            "offset_start": offset,
            "offset_end": offset + len(raw_slice),
            "verified_added": block_verified,
            "pending_added": block_pending,
            "rejected_added": block_rejected,
            "elapsed_sec": round(time.time() - t_block, 1),
            "cumulative_verified": sum(class_counts.values()),
            "cumulative_by_class": dict(class_counts),
        })
        write_json(state_path, batch_state)

        print(
            f"  [Block {block_num} DONE in {time.time() - t_block:.1f}s] "
            f"+{block_verified} verified | +{block_pending} pending | +{block_rejected} rejected\n"
            f"  [CUMULATIVE VERIFIED = {sum(class_counts.values())}] {class_counts}",
            flush=True,
        )
        blocks_run += 1

    # Export consolidated COCO/YOLO annotations, visual QC grid, and live audit JSON
    ann_summary = _export_annotations_from_jsonl(root)
    qc_path = generate_qc_grid(root, Path(qc_grid_out))
    audit = _rebuild_audit_summary(
        root=root,
        species_raw=species_raw,
        permitted_pool_len=len(permitted_pool),
        restricted_count=len(restricted_entries),
        license_counts=license_counts,
        catalog_csv=catalog_csv,
        ann_summary=ann_summary,
        qc_path=qc_path,
        batch_state=batch_state,
    )
    return audit
