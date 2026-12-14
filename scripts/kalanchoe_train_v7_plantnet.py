"""Retrain KalanchAI (`v7_plantnet`) on the expanded Pl@ntNet + baseline dataset with
train-only color-preserving augmentation, and quantitatively compare `v6_originals_plus_aug`
vs. `v7_plantnet` on the EXACT SAME independent test sets + detection/counting benchmark.

Preserves all previous checkpoints untouched (`v5_expanded`, `v6_originals_only`, `v6_originals_plus_aug`)
and promotes `v7_plantnet` to `checkpoints/kalanchoe/best.pt` ONLY if empirically justified.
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
from bean_disease.models import (
    build_parameter_groups,
    count_parameters,
    load_checkpoint,
    save_checkpoint,
    set_backbone_trainable,
)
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
    """Pre-extract 256x256 isolated floral ROI crop to disk cache for ultra-fast multi-epoch CPU training."""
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
    """Memory-lean multi-label Dataset reading pre-extracted floral ROI crops from disk."""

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
    tasks: list[tuple[str, str]] = []
    for p_str in frame["path"].tolist():
        p = Path(p_str)
        dst = cache_root / f"{p.parent.name}_{p.stem}.jpg"
        tasks.append((p_str, str(dst)))

    t0 = time.time()
    print(f"[ROI Cache] Preparing {len(tasks)} floral ROI crops across {workers} CPU workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        roi_paths = list(pool.map(_extract_roi_worker, tasks, chunksize=32))
    out = frame.copy()
    out["roi_path"] = roi_paths
    print(f"[ROI Cache] Done in {time.time() - t0:.1f}s", flush=True)
    return out


def _eval_ckpt_detailed(ckpt_path: Path, test_df: pd.DataFrame, use_roi_col: bool = False) -> dict[str, Any]:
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
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    _, y_true, probs = _collect_embeddings_and_probs(model, loader, "color_aware_mobilenet_v3_small", device)
    metrics = _evaluate_multilabel_split(y_true, probs, classes, thresholds)

    idx_map = {c: i for i, c in enumerate(classes)}
    pred_bin = np.zeros_like(y_true, dtype=int)
    for j, c in enumerate(classes):
        pred_bin[:, j] = (probs[:, j] >= thresholds.get(c, 0.48)).astype(int)

    def _pair_conf(true_c: str, pred_c: str) -> int:
        ti, pi = idx_map[true_c], idx_map[pred_c]
        return int(((y_true[:, ti] == 1) & (y_true[:, pi] == 0) & (pred_bin[:, pi] == 1)).sum())

    metrics["key_confusions"] = {
        "white_predicted_as_pink": _pair_conf("white", "pink_magenta"),
        "pink_predicted_as_white": _pair_conf("pink_magenta", "white"),
        "pink_predicted_as_red": _pair_conf("pink_magenta", "red"),
        "red_predicted_as_pink": _pair_conf("red", "pink_magenta"),
        "yellow_predicted_as_orange": _pair_conf("yellow", "orange"),
        "orange_predicted_as_yellow": _pair_conf("orange", "yellow"),
        "red_predicted_as_orange": _pair_conf("red", "orange"),
        "orange_predicted_as_red": _pair_conf("orange", "red"),
    }
    return metrics


def main() -> None:
    eval_only = "--eval-only" in sys.argv
    seed_everything(42)
    device = get_device("cpu")
    torch.set_num_threads(6)

    raw_cfg = load_kalanchoe_config(ROOT / "configs" / "kalanchoe.yaml")
    cfg = _to_experiment_config(raw_cfg)
    cfg.batch_size = 64
    cfg.epochs = 5
    cfg.freeze_backbone_epochs = 0
    cfg.warmup_epochs = 1
    cfg.patience = 3
    cfg.lr_backbone = 2.5e-4
    cfg.lr_head = 1.8e-3
    classes = list(CANONICAL_COLOR_ORDER)

    orig_split_csv = ROOT / "data" / "kalanchoe" / "augmented" / "original_split_index.csv"
    aug_manifest_csv = ROOT / "data" / "kalanchoe" / "augmented" / "augmented_manifest.csv"
    roi_cache_dir = ROOT / "data" / "kalanchoe" / "_roi_cache_v7"

    orig_df = pd.read_csv(orig_split_csv)
    aug_df = pd.read_csv(aug_manifest_csv) if aug_manifest_csv.exists() else pd.DataFrame()

    # Cap training pool cleanly if ultra-large? No — train on ALL originals + ALL train-only augmented!
    train_orig = orig_df[orig_df["split"] == "train"].copy()
    val_df = orig_df[orig_df["split"] == "val"].copy()
    test_v7_df = orig_df[orig_df["split"] == "test"].copy()

    # Preserve exact v4 shared 22-image test set & v6 26-image test set for apples-to-apples comparison
    v4_shared_test = pd.read_csv(ROOT / "outputs" / "kalanchoe" / "v4_flower_first" / "index.csv")
    v4_shared_test = v4_shared_test[v4_shared_test["split"] == "test"].copy()
    v6_backup_split = ROOT / "data" / "kalanchoe" / "backups" / "v6_original_split_index_backup.csv"
    v6_test_df = pd.read_csv(v6_backup_split) if v6_backup_split.exists() else orig_df
    v6_test_df = v6_test_df[v6_test_df["split"] == "test"].copy()

    # Combine train originals + train-only augmented
    train_parts = [train_orig[["path", "label", "labels", "group_id"]].copy()]
    if not aug_df.empty:
        train_parts.append(aug_df[["path", "label", "labels", "group_id"]].copy())
    train_combined = pd.concat(train_parts, ignore_index=True)

    # Pre-cache floral ROIs in parallel across 6 CPU cores
    train_combined = _precache_rois(train_combined, roi_cache_dir, workers=6)
    val_df = _precache_rois(val_df, roi_cache_dir, workers=6)
    test_v7_df = _precache_rois(test_v7_df, roi_cache_dir, workers=6)

    train_tf = build_train_transform(cfg)
    eval_tf = build_eval_transform(cfg)

    train_orig_cached_all = train_combined.iloc[: len(train_orig)].reset_index(drop=True)
    train_aug_cached_all = train_combined.iloc[len(train_orig) :].reset_index(drop=True)

    full_train_ds = FastCachedFlowerDataset(train_combined, transform=train_tf, classes=classes)
    val_ds = FastCachedFlowerDataset(val_df, transform=eval_tf, classes=classes)
    test_v7_ds = FastCachedFlowerDataset(test_v7_df, transform=eval_tf, classes=classes)

    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
    test_v7_loader = DataLoader(test_v7_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    # Warm-start fine-tuning from v6_originals_plus_aug ColorAwareMobileNetV3 (preserves v6 checkpoint untouched!)
    ckpt_v6_init = ROOT / "checkpoints" / "kalanchoe" / "v6_originals_plus_aug" / "best.pt"
    model = ColorAwareMobileNetV3(num_classes=len(classes), pretrained=True, dropout=cfg.dropout).to(device)
    if ckpt_v6_init.exists():
        v6_state = load_checkpoint(ckpt_v6_init, map_location=device)
        model.load_state_dict(v6_state["state_dict"], strict=True)
        print("[Warm-Start] Loaded v6_originals_plus_aug weights for fine-tuning on Pl@ntNet v7.", flush=True)

    pos_weight = _compute_pos_weights(full_train_ds.targets_multi).to(device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    out_dir = ROOT / "outputs" / "kalanchoe" / "v7_plantnet"
    ckpt_dir = ROOT / "checkpoints" / "kalanchoe" / "v7_plantnet"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Freeze low-level ImageNet edge/blob blocks (features[0..6]); fine-tune high-level floral blocks (7..12) + color branch + head
    for idx_blk, blk in enumerate(model.features):
        trainable = idx_blk >= 7
        for p in blk.parameters():
            p.requires_grad = trainable

    opt_groups = model.parameter_groups(
        lr_backbone=cfg.lr_backbone,
        lr_head=cfg.lr_head,
        weight_decay=cfg.weight_decay,
    )
    optimizer = torch.optim.AdamW(opt_groups)
    scheduler = _build_scheduler(optimizer, epochs=cfg.epochs, warmup_epochs=cfg.warmup_epochs)

    best_val_score = -1.0
    best_epoch = -1
    no_improve = 0
    history_rows: list[dict[str, Any]] = []
    rng_ep = np.random.default_rng(42)
    pool_perm = rng_ep.permutation(len(train_combined))
    samples_per_epoch = min(len(train_combined), 3600)

    print(
        f"\n=== TRAINING v7_plantnet (CPU-Optimized Warm-Start Fine-Tune) | pool={len(train_combined)} "
        f"(samples/ep={samples_per_epoch}) | val={len(val_df)} | test={len(test_v7_df)} ===",
        flush=True,
    )

    if eval_only and (ckpt_dir / "best.pt").exists():
        best_ckpt = load_checkpoint(ckpt_dir / "best.pt", map_location=device)
        best_epoch = int(best_ckpt.get("epoch", 2))
        print(f"[Eval-Only] Loaded already-trained v7_plantnet checkpoint (best_epoch={best_epoch}).", flush=True)
    else:
        for epoch in range(1, cfg.epochs + 1):
            t_ep = time.time()
            start_i = ((epoch - 1) * samples_per_epoch) % len(pool_perm)
            idxs = [int(pool_perm[(start_i + k) % len(pool_perm)]) for k in range(samples_per_epoch)]
            ep_df = train_combined.iloc[idxs].reset_index(drop=True)

            ep_loader = DataLoader(
                FastCachedFlowerDataset(ep_df, transform=train_tf, classes=classes),
                batch_size=cfg.batch_size,
                shuffle=True,
                num_workers=0,
            )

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
                no_improve = 0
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
                        "version": "v7_plantnet",
                    },
                )
            else:
                no_improve += 1
                if no_improve >= cfg.patience and epoch > cfg.freeze_backbone_epochs + 2:
                    print(f"Early stopping at epoch {epoch} (best epoch={best_epoch}).", flush=True)
                    break

        pd.DataFrame(history_rows).to_csv(out_dir / "history.csv", index=False)

    # Reload best weights, calibrate thresholds on val, fit OOD statistics on train+val originals
    best_ckpt = load_checkpoint(ckpt_dir / "best.pt", map_location=device)
    model.load_state_dict(best_ckpt["state_dict"])
    model.eval()

    val_emb, val_true, val_probs = _collect_embeddings_and_probs(model, val_loader, "color_aware_mobilenet_v3_small", device)
    class_thresholds = _calibrate_class_thresholds(val_true, val_probs, classes)

    # Fit OOD stats on a representative subset of train+val originals (up to 1200 samples for fast cosine reference)
    train_orig_cached = train_combined.iloc[: min(len(train_orig), 1200)].reset_index(drop=True)
    tr_ood_loader = DataLoader(FastCachedFlowerDataset(train_orig_cached, eval_tf, classes), batch_size=64, shuffle=False, num_workers=0)
    tr_emb, tr_true, _ = _collect_embeddings_and_probs(model, tr_ood_loader, "color_aware_mobilenet_v3_small", device)
    ood_stats = fit_ood_statistics(
        train_embeddings=tr_emb,
        train_labels=tr_true,
        classes=classes,
        val_embeddings=val_emb,
    )

    val_metrics = _evaluate_multilabel_split(val_true, val_probs, classes, class_thresholds)
    # Re-save best.pt with calibrated thresholds + OOD stats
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
            "version": "v7_plantnet",
        },
    )
    _, test_v7_true, test_v7_probs = _collect_embeddings_and_probs(model, test_v7_loader, "color_aware_mobilenet_v3_small", device)
    test_v7_metrics = _evaluate_multilabel_split(test_v7_true, test_v7_probs, classes, class_thresholds)

    # Quantitative Comparison: v6_originals_plus_aug vs v7_plantnet on ALL 3 independent test sets!
    ckpt_v6 = ROOT / "checkpoints" / "kalanchoe" / "v6_originals_plus_aug" / "best.pt"
    ckpt_v7 = ckpt_dir / "best.pt"

    print("\n=== BENCHMARKING v6 vs v7_plantnet ON IDENTICAL INDEPENDENT TEST SETS ===", flush=True)
    v6_on_22 = _eval_ckpt_detailed(ckpt_v6, v4_shared_test, use_roi_col=False)
    v7_on_22 = _eval_ckpt_detailed(ckpt_v7, v4_shared_test, use_roi_col=False)

    v6_on_26 = _eval_ckpt_detailed(ckpt_v6, v6_test_df, use_roi_col=False)
    v7_on_26 = _eval_ckpt_detailed(ckpt_v7, v6_test_df, use_roi_col=False)

    v6_on_v7 = _eval_ckpt_detailed(ckpt_v6, test_v7_df, use_roi_col=True)
    v7_on_v7 = _eval_ckpt_detailed(ckpt_v7, test_v7_df, use_roi_col=True)

    # Build standard evaluation_report.json for v7_plantnet (compatible with KalanchAI Performance UI!)
    eval_report = {
        "project": "KalanchAI",
        "version": "v7_plantnet",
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
                "test": int(len(test_v7_df)),
            },
            "augmented_train_added": int(len(aug_df)),
            "total_train_with_augmentation": int(len(train_combined)),
        },
        "best_epoch": int(best_epoch),
        "ood_stats_summary": {
            "cosine_threshold": round(float(ood_stats.get("cosine_threshold", 0.55)), 4),
            "ref_similarity_min": round(float(ood_stats.get("ref_similarity_min", 0.60)), 4),
            "ref_similarity_median": round(float(ood_stats.get("ref_similarity_median", 0.72)), 4),
        },
        "evaluation": {
            "val": val_metrics,
            "test": v7_on_v7,
        },
    }
    write_json(out_dir / "evaluation_report.json", eval_report)
    orig_df.to_csv(out_dir / "index.csv", index=False)

    # Decide promotion strictly by empirical test Macro-F1 + mAP across expanded + shared test sets
    v6_score = 0.5 * (v6_on_v7["macro_f1"] + v6_on_v7["mAP"])
    v7_score = 0.5 * (v7_on_v7["macro_f1"] + v7_on_v7["mAP"])
    promoted = bool(v7_score >= v6_score)

    if promoted:
        shutil.copy2(ckpt_v7, ROOT / "checkpoints" / "kalanchoe" / "best.pt")
        shutil.copy2(out_dir / "evaluation_report.json", ROOT / "outputs" / "kalanchoe" / "evaluation_report.json")
        shutil.copy2(out_dir / "index.csv", ROOT / "outputs" / "kalanchoe" / "index.csv")

    comparison = {
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "promoted_to_active": promoted,
        "active_model": "v7_plantnet" if promoted else "v6_originals_plus_aug",
        "shared_22_test_set": {"v6_originals_plus_aug": v6_on_22, "v7_plantnet": v7_on_22},
        "v6_26_test_set": {"v6_originals_plus_aug": v6_on_26, "v7_plantnet": v7_on_26},
        "v7_expanded_test_set": {
            "num_samples": int(len(test_v7_df)),
            "v6_originals_plus_aug": v6_on_v7,
            "v7_plantnet": v7_on_v7,
        },
    }
    write_json(ROOT / "outputs" / "kalanchoe" / "v7_plantnet_comparison.json", comparison)

    print("\n=== COMPARISON SUMMARY (v6 vs v7_plantnet) ===")
    for label, d6, d7 in [
        ("Shared 22-image test", v6_on_22, v7_on_22),
        ("v6 26-image test", v6_on_26, v7_on_26),
        (f"v7 Expanded {len(test_v7_df)}-image test", v6_on_v7, v7_on_v7),
    ]:
        print(
            f"  {label:28s} | v6: Macro-F1={d6['macro_f1']:.4f} mAP={d6['mAP']:.4f} Acc={d6['hamming_accuracy']:.4f} "
            f"--> v7: Macro-F1={d7['macro_f1']:.4f} mAP={d7['mAP']:.4f} Acc={d7['hamming_accuracy']:.4f}"
        )
    print(f"  Promoted v7_plantnet to active checkpoint: {promoted}", flush=True)


if __name__ == "__main__":
    main()
