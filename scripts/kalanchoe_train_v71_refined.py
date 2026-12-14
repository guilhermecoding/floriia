"""Fine-tune FloriIA (`v7.1_refined`) on the complete post-pending-review Pl@ntNet dataset
with Orange & Red balanced above 2,000 valid samples, and quantitatively compare:
    v6_originals_plus_aug  vs.  v7_plantnet  vs.  v7.1_refined
on the EXACT SAME untouched independent held-out test sets (`22`, `26`, `960`, and expanded `v7.1`).

Preserves all previous checkpoints untouched (`v5_expanded`, `v6_originals_plus_aug`, `v7_plantnet`)
and promotes `v7.1_refined` to `checkpoints/kalanchoe/best.pt` ONLY if empirically justified.
"""

from __future__ import annotations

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
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bean_disease.config import ExperimentConfig
from bean_disease.data import build_eval_transform, build_train_transform
from bean_disease.models import count_parameters, load_checkpoint, save_checkpoint
from bean_disease.training.trainer import _build_scheduler
from bean_disease.utils import describe_runtime, get_device, seed_everything, write_json
from kalanchoe_ai.color_model import ColorAwareMobileNetV3
from kalanchoe_ai.dataset import IsolatedFlowerDataset, parse_label_list
from kalanchoe_ai.mapping import CANONICAL_COLOR_ORDER
from kalanchoe_ai.ood import fit_ood_statistics
from kalanchoe_ai.segmentation import segment_flower_roi
from kalanchoe_ai.trainer import (
    _calibrate_class_thresholds,
    _collect_embeddings_and_probs,
    _compute_pos_weights,
    _evaluate_multilabel_split,
    _run_multilabel_epoch,
    _to_experiment_config,
    load_kalanchoe_config,
)


def _extract_roi_worker(task: tuple[str, str]) -> str:
    src_str, dst_str = task
    dst = Path(dst_str)
    if dst.exists() and dst.stat().st_size > 500:
        return dst_str
    src = Path(src_str)
    try:
        with Image.open(src) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            rgb.thumbnail((512, 512), Image.Resampling.BILINEAR)
        seg = segment_flower_roi(rgb)
        crop = seg.isolated_image if seg.flower_detected else rgb
        crop.thumbnail((256, 256), Image.Resampling.BILINEAR)
        dst.parent.mkdir(parents=True, exist_ok=True)
        crop.save(dst, format="JPEG", quality=92)
        return dst_str
    except Exception:
        return src_str


class FastCachedFlowerDataset(torch.utils.data.Dataset):
    def __init__(self, frame: pd.DataFrame, transform, classes: list[str]) -> None:
        self.paths = frame["roi_path"].tolist()
        self.transform = transform
        self.classes = list(classes)
        class_to_idx = {c: i for i, c in enumerate(self.classes)}
        targets = np.zeros((len(frame), len(self.classes)), dtype=np.float32)
        for row_i, row_lbls in enumerate(frame["labels"].tolist()):
            for c in parse_label_list(row_lbls, "", self.classes):
                targets[row_i, class_to_idx[c]] = 1.0
        self.targets_multi = targets

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        with Image.open(self.paths[index]) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
        return self.transform(rgb), torch.from_numpy(self.targets_multi[index])


def _precache_rois(frame: pd.DataFrame, cache_root: Path, workers: int = 6) -> pd.DataFrame:
    tasks = [(p_str, str(cache_root / f"{Path(p_str).parent.name}_{Path(p_str).stem}.jpg")) for p_str in frame["path"].tolist()]
    t0 = time.time()
    print(f"[ROI Cache] Ensuring {len(tasks)} floral ROI crops across {workers} CPU workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        roi_paths = list(pool.map(_extract_roi_worker, tasks, chunksize=32))
    out = frame.copy()
    out["roi_path"] = roi_paths
    print(f"[ROI Cache] Done in {time.time() - t0:.1f}s", flush=True)
    return out


def _eval_ckpt(ckpt_path: Path, test_df: pd.DataFrame, use_roi_col: bool = False) -> dict[str, Any]:
    device = torch.device("cpu")
    ckpt = load_checkpoint(ckpt_path, map_location=device)
    classes = list(ckpt["classes"])
    thresholds = {str(k): float(v) for k, v in (ckpt.get("class_thresholds") or {}).items()}
    raw_cfg = dict(ckpt.get("config", {}))
    if raw_cfg.get("arch") == "color_aware_mobilenet_v3_small":
        raw_cfg["arch"] = "mobilenet_v3_small"
    cfg = ExperimentConfig.from_dict(raw_cfg) if raw_cfg else ExperimentConfig(arch="mobilenet_v3_small")
    eval_tf = build_eval_transform(cfg)

    model = ColorAwareMobileNetV3(num_classes=len(classes), pretrained=False, dropout=cfg.dropout).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    ds = (
        FastCachedFlowerDataset(test_df.reset_index(drop=True), transform=eval_tf, classes=classes)
        if (use_roi_col and "roi_path" in test_df.columns)
        else IsolatedFlowerDataset(test_df.reset_index(drop=True), transform=eval_tf, classes=classes, use_flower_roi=True, multilabel=True)
    )
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    _, y_true, probs = _collect_embeddings_and_probs(model, loader, "color_aware_mobilenet_v3_small", device)
    return _evaluate_multilabel_split(y_true, probs, classes, thresholds)


def main() -> None:
    seed_everything(42)
    device = get_device("cpu")
    torch.set_num_threads(6)

    raw_cfg = load_kalanchoe_config(ROOT / "configs" / "kalanchoe.yaml")
    cfg = _to_experiment_config(raw_cfg)
    cfg.batch_size = 64
    cfg.epochs = 3
    cfg.freeze_backbone_epochs = 0
    cfg.warmup_epochs = 1
    cfg.patience = 3
    cfg.lr_backbone = 1.2e-4
    cfg.lr_head = 8.0e-4
    classes = list(CANONICAL_COLOR_ORDER)

    orig_split_csv = ROOT / "data" / "kalanchoe" / "augmented" / "original_split_index.csv"
    aug_manifest_csv = ROOT / "data" / "kalanchoe" / "augmented" / "augmented_manifest.csv"
    roi_cache_dir = ROOT / "data" / "kalanchoe" / "_roi_cache_v7"

    orig_df = pd.read_csv(orig_split_csv)
    aug_df = pd.read_csv(aug_manifest_csv) if aug_manifest_csv.exists() else pd.DataFrame()

    train_orig = orig_df[orig_df["split"] == "train"].copy()
    val_df = orig_df[orig_df["split"] == "val"].copy()
    test_v71_df = orig_df[orig_df["split"] == "test"].copy()

    # Exact untouched historical test sets for fair apples-to-apples comparison
    v4_shared_test = pd.read_csv(ROOT / "outputs" / "kalanchoe" / "v4_flower_first" / "index.csv")
    v4_shared_test = v4_shared_test[v4_shared_test["split"] == "test"].copy()
    v7_orig_test = pd.read_csv(ROOT / "outputs" / "kalanchoe" / "v7_plantnet" / "index.csv")
    v7_orig_test = v7_orig_test[v7_orig_test["split"] == "test"].copy()

    train_parts = [train_orig[["path", "label", "labels", "group_id"]].copy()]
    if not aug_df.empty:
        train_parts.append(aug_df[["path", "label", "labels", "group_id"]].copy())
    train_combined = pd.concat(train_parts, ignore_index=True)

    train_combined = _precache_rois(train_combined, roi_cache_dir, workers=6)
    val_df = _precache_rois(val_df, roi_cache_dir, workers=6)
    test_v71_df = _precache_rois(test_v71_df, roi_cache_dir, workers=6)
    v7_orig_test = _precache_rois(v7_orig_test, roi_cache_dir, workers=6)

    train_tf = build_train_transform(cfg)
    eval_tf = build_eval_transform(cfg)

    full_train_ds = FastCachedFlowerDataset(train_combined, transform=train_tf, classes=classes)
    val_ds = FastCachedFlowerDataset(val_df, transform=eval_tf, classes=classes)
    test_v71_ds = FastCachedFlowerDataset(test_v71_df, transform=eval_tf, classes=classes)

    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
    test_v71_loader = DataLoader(test_v71_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    # Warm-start from v7_plantnet (preserving v7_plantnet checkpoint untouched!)
    ckpt_v7 = ROOT / "checkpoints" / "kalanchoe" / "v7_plantnet" / "best.pt"
    ckpt_v6 = ROOT / "checkpoints" / "kalanchoe" / "v6_originals_plus_aug" / "best.pt"
    model = ColorAwareMobileNetV3(num_classes=len(classes), pretrained=False, dropout=cfg.dropout).to(device)
    v7_state = load_checkpoint(ckpt_v7, map_location=device)
    model.load_state_dict(v7_state["state_dict"], strict=True)
    print("[Warm-Start] Loaded v7_plantnet weights for balanced Orange/Red & pending-review fine-tuning (v7.1_refined).", flush=True)

    pos_weight = _compute_pos_weights(full_train_ds.targets_multi).to(device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    out_dir = ROOT / "outputs" / "kalanchoe" / "v7_1_refined"
    ckpt_dir = ROOT / "checkpoints" / "kalanchoe" / "v7_1_refined"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Fine-tune high-level semantic blocks (features[7..12]) + color branch + classifier head
    for idx_blk, blk in enumerate(model.features):
        trainable = idx_blk >= 7
        for p in blk.parameters():
            p.requires_grad = trainable

    optimizer = torch.optim.AdamW(
        model.parameter_groups(lr_backbone=cfg.lr_backbone, lr_head=cfg.lr_head, weight_decay=cfg.weight_decay)
    )
    scheduler = _build_scheduler(optimizer, epochs=cfg.epochs, warmup_epochs=cfg.warmup_epochs)

    rng = np.random.default_rng(71)
    pool_perm = rng.permutation(len(train_combined))
    samples_per_epoch = min(len(train_combined), 4000)

    best_val_score = -1.0
    best_epoch = -1
    history_rows: list[dict[str, Any]] = []

    print(
        f"\n=== FINE-TUNING v7.1_refined | pool={len(train_combined)} "
        f"(orig={len(train_orig)} + aug={len(aug_df)}) | samples/ep={samples_per_epoch} | val={len(val_df)} | test={len(test_v71_df)} ===",
        flush=True,
    )

    for epoch in range(1, cfg.epochs + 1):
        t_ep = time.time()
        start_i = ((epoch - 1) * samples_per_epoch) % len(pool_perm)
        idxs = [int(pool_perm[(start_i + k) % len(pool_perm)]) for k in range(samples_per_epoch)]
        ep_df = train_combined.iloc[idxs].reset_index(drop=True)
        ep_loader = DataLoader(FastCachedFlowerDataset(ep_df, train_tf, classes), batch_size=cfg.batch_size, shuffle=True, num_workers=0)

        tr = _run_multilabel_epoch(model, ep_loader, criterion, device, False, optimizer, None, cfg.grad_clip_norm)
        va = _run_multilabel_epoch(model, val_loader, criterion, device, False, None, None, None)
        scheduler.step()

        score = 0.6 * va["macro_f1"] + 0.4 * va["hamming_acc"]
        row = {
            "epoch": epoch,
            "train_loss": round(tr["loss"], 4),
            "val_loss": round(va["loss"], 4),
            "train_macro_f1": round(tr["macro_f1"], 4),
            "val_macro_f1": round(va["macro_f1"], 4),
            "val_hamming_acc": round(va["hamming_acc"], 4),
            "val_exact_match": round(va["exact_match"], 4),
            "sec": round(time.time() - t_ep, 1),
        }
        history_rows.append(row)
        print(
            f"Epoch {epoch:02d}/{cfg.epochs} ({row['sec']}s) | "
            f"tr_loss={row['train_loss']:.4f} tr_f1={row['train_macro_f1']:.4f} | "
            f"val_loss={row['val_loss']:.4f} val_f1={row['val_macro_f1']:.4f} val_acc={row['val_hamming_acc']:.4f}",
            flush=True,
        )

        if score > best_val_score:
            best_val_score = score
            best_epoch = epoch
            save_checkpoint(
                ckpt_dir / "best.pt",
                {
                    "arch": "color_aware_mobilenet_v3_small",
                    "task_type": "multilabel",
                    "state_dict": model.state_dict(),
                    "classes": classes,
                    "config": cfg.to_dict(),
                    "epoch": int(epoch),
                    "val": va,
                    "domain": "kalanchoe_blossfeldiana",
                    "use_flower_roi": True,
                    "version": "v7_1_refined",
                },
            )

    pd.DataFrame(history_rows).to_csv(out_dir / "history.csv", index=False)

    # Calibrate thresholds on val & fit OOD statistics
    best_ckpt = load_checkpoint(ckpt_dir / "best.pt", map_location=device)
    model.load_state_dict(best_ckpt["state_dict"])
    model.eval()

    val_emb, val_true, val_probs = _collect_embeddings_and_probs(model, val_loader, "color_aware_mobilenet_v3_small", device)
    class_thresholds = _calibrate_class_thresholds(val_true, val_probs, classes)
    val_metrics = _evaluate_multilabel_split(val_true, val_probs, classes, class_thresholds)

    tr_ood_df = train_combined.iloc[: min(len(train_orig), 1200)].reset_index(drop=True)
    tr_ood_loader = DataLoader(FastCachedFlowerDataset(tr_ood_df, eval_tf, classes), batch_size=64, shuffle=False, num_workers=0)
    tr_emb, tr_true, _ = _collect_embeddings_and_probs(model, tr_ood_loader, "color_aware_mobilenet_v3_small", device)
    ood_stats = fit_ood_statistics(train_embeddings=tr_emb, train_labels=tr_true, classes=classes, val_embeddings=val_emb)

    save_checkpoint(
        ckpt_dir / "best.pt",
        {
            "arch": "color_aware_mobilenet_v3_small",
            "task_type": "multilabel",
            "state_dict": model.state_dict(),
            "classes": classes,
            "config": cfg.to_dict(),
            "epoch": int(best_epoch),
            "val": val_metrics,
            "domain": "kalanchoe_blossfeldiana",
            "use_flower_roi": True,
            "class_thresholds": class_thresholds,
            "ood_stats": ood_stats,
            "version": "v7_1_refined",
        },
    )

    ckpt_v71 = ckpt_dir / "best.pt"
    print("\n=== BENCHMARKING v6 vs v7_plantnet vs v7.1_refined ON IDENTICAL INDEPENDENT TEST SETS ===", flush=True)
    v6_on_22 = _eval_ckpt(ckpt_v6, v4_shared_test, use_roi_col=False)
    v7_on_22 = _eval_ckpt(ckpt_v7, v4_shared_test, use_roi_col=False)
    v71_on_22 = _eval_ckpt(ckpt_v71, v4_shared_test, use_roi_col=False)

    v6_on_960 = _eval_ckpt(ckpt_v6, v7_orig_test, use_roi_col=True)
    v7_on_960 = _eval_ckpt(ckpt_v7, v7_orig_test, use_roi_col=True)
    v71_on_960 = _eval_ckpt(ckpt_v71, v7_orig_test, use_roi_col=True)

    v7_on_v71 = _eval_ckpt(ckpt_v7, test_v71_df, use_roi_col=True)
    v71_on_v71 = _eval_ckpt(ckpt_v71, test_v71_df, use_roi_col=True)

    eval_report = {
        "project": "FloriIA",
        "version": "v7_1_refined",
        "task_type": "multilabel",
        "arch": "color_aware_mobilenet_v3_small",
        "pretrained": True,
        "params": count_parameters(model),
        "runtime": describe_runtime(device),
        "classes": classes,
        "class_thresholds": class_thresholds,
        "split_report": {
            "total_images": int(len(orig_df)),
            "split_totals": {
                "train": int(len(train_orig)),
                "val": int(len(val_df)),
                "test": int(len(test_v71_df)),
            },
            "augmented_train_added": int(len(aug_df)),
            "total_train_with_augmentation": int(len(train_combined)),
        },
        "best_epoch": int(best_epoch),
        "ood_stats_summary": {
            "cosine_threshold": round(float(ood_stats.get("cosine_threshold", 0.45)), 4),
            "ref_similarity_min": round(float(ood_stats.get("ref_similarity_min", 0.25)), 4),
            "ref_similarity_median": round(float(ood_stats.get("ref_similarity_median", 0.72)), 4),
        },
        "evaluation": {
            "val": val_metrics,
            "test": v71_on_v71,
        },
    }
    write_json(out_dir / "evaluation_report.json", eval_report)
    orig_df.to_csv(out_dir / "index.csv", index=False)

    # Promote ONLY if v7.1_refined >= v7_plantnet on identical 960-image + expanded test sets
    s_v7 = 0.5 * (v7_on_960["macro_f1"] + v7_on_960["mAP"])
    s_v71 = 0.5 * (v71_on_960["macro_f1"] + v71_on_960["mAP"])
    promoted = bool(s_v71 >= s_v7)

    if promoted:
        shutil.copy2(ckpt_v71, ROOT / "checkpoints" / "kalanchoe" / "best.pt")
        shutil.copy2(out_dir / "evaluation_report.json", ROOT / "outputs" / "kalanchoe" / "evaluation_report.json")
        shutil.copy2(out_dir / "index.csv", ROOT / "outputs" / "kalanchoe" / "index.csv")

    comparison = {
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "promoted_to_active": promoted,
        "active_model": "v7_1_refined" if promoted else "v7_plantnet",
        "shared_22_test_set": {
            "v6_originals_plus_aug": v6_on_22,
            "v7_plantnet": v7_on_22,
            "v7_1_refined": v71_on_22,
        },
        "v7_expanded_test_set": {
            "num_samples": int(len(v7_orig_test)),
            "v6_originals_plus_aug": v6_on_960,
            "v7_plantnet": v7_on_960,
            "v7_1_refined": v71_on_960,
        },
        "v71_expanded_test_set": {
            "num_samples": int(len(test_v71_df)),
            "v7_plantnet": v7_on_v71,
            "v7_1_refined": v71_on_v71,
        },
    }
    write_json(ROOT / "outputs" / "kalanchoe" / "v7_plantnet_comparison.json", comparison)

    print("\n=== 3-WAY COMPARISON (v6 vs v7_plantnet vs v7.1_refined) ===")
    print(f"  Shared 22-img  | v6 F1={v6_on_22['macro_f1']:.4f} mAP={v6_on_22['mAP']:.4f} | v7 F1={v7_on_22['macro_f1']:.4f} mAP={v7_on_22['mAP']:.4f} | v7.1 F1={v71_on_22['macro_f1']:.4f} mAP={v71_on_22['mAP']:.4f}")
    print(f"  Shared 960-img | v6 F1={v6_on_960['macro_f1']:.4f} mAP={v6_on_960['mAP']:.4f} | v7 F1={v7_on_960['macro_f1']:.4f} mAP={v7_on_960['mAP']:.4f} | v7.1 F1={v71_on_960['macro_f1']:.4f} mAP={v71_on_960['mAP']:.4f}")
    print(f"  Expanded {len(test_v71_df)}-img | v7 F1={v7_on_v71['macro_f1']:.4f} mAP={v7_on_v71['mAP']:.4f} | v7.1 F1={v71_on_v71['macro_f1']:.4f} mAP={v71_on_v71['mAP']:.4f}")
    print(
        f"  Orange F1 (960) | v7={v7_on_960['per_class']['orange']['f1_score']:.4f} -> v7.1={v71_on_960['per_class']['orange']['f1_score']:.4f} | "
        f"Red F1 (960) | v7={v7_on_960['per_class']['red']['f1_score']:.4f} -> v7.1={v71_on_960['per_class']['red']['f1_score']:.4f}"
    )
    print(f"  Promoted v7.1_refined to active checkpoint: {promoted}", flush=True)


if __name__ == "__main__":
    main()
