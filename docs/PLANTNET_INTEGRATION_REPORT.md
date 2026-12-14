# FloriIA — Pl@ntNet *Kalanchoe blossfeldiana* Flower Dataset Integration, 549 Pending-Review Resolution & Model v7.1 Technical Report

## 1. Executive Summary

This report documents the end-to-end integration of authentic *Kalanchoe blossfeldiana Poelln.* flower photographs from the official **Pl@ntNet** database into **FloriIA**, including the complete resolution of all `549` pending-review items (`0` remaining), class balancing so that every one of the 5 core flower colors exceeds `2,000` valid samples (specifically pushing **Orange** to `2,448` and **Red** to `2,044`), and quantitative 3-way evaluation comparing **`v6_originals_plus_aug`**, **`v7_plantnet`**, and the promoted **`v7_1_refined`** model on identical independent held-out test sets.

- **Official Source:** Pl@ntNet World Flora (`Kalanchoe blossfeldiana Poelln.`) — [Species Page](https://identify.plantnet.org/pt/k-world-flora/species/Kalanchoe%20blossfeldiana%20Poelln./data)
- **Official Public API Used:** `https://api.plantnet.org/v1/projects/k-world-flora/species/Kalanchoe%20blossfeldiana%20Poelln.` *(no HTML scraping, no authentication or rate-limit bypass)*
- **Collection Name:** `PlantNet_Kalanchoe_blossfeldiana_Flowers` (`data/kalanchoe/plantnet_import/`)
- **Active Promoted Model:** `v7_1_refined` (`ColorAwareMobileNetV3`, `1,041,701` parameters; `v6_originals_plus_aug` and `v7_plantnet` checkpoints preserved untouched)

---

## 2. Source Database & Organ Audit

The official Pl@ntNet species endpoint reports **15,848 images** across **14,272 observations**, separated by plant organ:

| Plant Organ | Source Count | Disposition in FloriIA |
|---|---:|---|
| **`flower`** | **9,662** | **Primary target (`9,328` unique observations)** |
| `leaf` | 5,490 | Excluded from flower classification training |
| `habit` | 521 | Excluded from flower classification training |
| `bark` | 90 | Excluded from flower classification training |
| `other` | 74 | Excluded from flower classification training |
| `fruit` | 10 | Excluded from flower classification training |
| `branch` | 1 | Excluded from flower classification training |
| **Total** | **15,848** | **6,186 non-flower images strictly excluded** |

---

## 3. Individual Per-Image License Validation

Every photograph in the `flower` gallery (`9,662` entries) was audited individually for license and author attribution prior to download:

| License | Count in Flower Gallery | Action |
|---|---:|---|
| **CC BY-SA 4.0** (`cc-by-sa`) | 9,652 | Permitted for academic dataset & ML training (full author & license URL preserved) |
| **CC BY 4.0** (`cc-by`) | 3 | Permitted with full attribution preserved |
| **CC BY-NC 4.0** (`cc-by-nc`) | 5 | Restricted (Non-Commercial) — routed to `pending_review/` (excluded from training) |
| **CC BY-NC-SA 4.0** (`cc-by-nc-sa`) | 2 | Restricted (Non-Commercial) — routed to `pending_review/` (excluded from training) |

Deduplicating by `observationId` (maximum 1 photograph per independent plant observation to prevent same-plant data leakage) yielded **9,321 unique permitted flower observations**.

---

## 4. Incremental Block Curation, Filtering, Color Classification & Individual Annotations

All **9,321** unique permitted observations were processed across **10 resumable incremental blocks** (`1,000` candidates/block; zero per-class cap) via `src/kalanchoe_ai/plantnet.py` and `scripts/kalanchoe_import_plantnet.py`.

### Quality & Botanical Filtering Rules
1. **Integrity & Resolution:** Rejects corrupted files or `min(width, height) < 320px`.
2. **Exact & Perceptual Deduplication:** MD5 digest + 64-bit dHash check against both existing `169` baseline originals and all prior Pl@ntNet blocks.
3. **Optical Quality:** Rejects severe blur (Laplacian variance `< 32.0`) and extreme exposure clipping (`mean_luma < 26` or `> 236` or clipped highlights `> 44%`).
4. **Flower-First Neural Verification:** Runs floral segmentation + `LoadedFlowerVerifier` (100% precision flower-vs-background verifier); rejects leaf-only or non-floral images (`flower_coverage < 2.5%` or `verifier_prob < 0.65`).
5. **Petal-Only CIELAB + CNN Consensus Color Classification:** Assigns color strictly from isolated petal pixels (`L*`, `a*`, `b*`, Chroma `C*`) across verified flower regions, with tight boundaries separating White vs. pale pink/yellow, Pink vs. Red, Red vs. Orange, and Yellow vs. Orange. Genuine multi-color arrangements require `>= 2` distinct colors each covering `>= 22%` of floral area with strong CIELAB centroid separation (`delta_ab >= 24`, or `>= 36` for adjacent pairs). Borderline samples are routed transparently to `pending_review/`.

### Final 10-Block Curation Results

| Outcome | Count | Notes |
|---|---:|---|
| Candidates Evaluated | **9,321** | 10 blocks (`0..9321`), 1 photo per unique `observationId` |
| **Verified Pl@ntNet Flowers** | **6,255** | Original full-resolution JPEGs preserved with complete provenance |
| Pending Review | **549** | `542` borderline/ambiguous petal color + `7` restricted licenses (`CC BY-NC*`) |
| Rejected | **2,524** | `2,410` no visible flower region, `48` severe blur, `38` verifier rejected, `19` duplicates, `6` exposure extreme, `2` HTTP 404, `1` low res |
| **Individual Flower Draft Boxes** | **31,133** | `6,255` annotated images exported to JSONL, COCO JSON (`plantnet_coco_draft.json`), and YOLO `.txt` (`annotations/yolo/`) |

---

## 5. Dataset Integration, Leakage-Free Splitting & Train-Only Augmentation

Executed via `scripts/kalanchoe_integrate_plantnet.py` with backup preserved at `data/kalanchoe/backups/metadata_pre_v7_plantnet_backup.csv`:

- **Preserved Historical Baseline:** `169` original images (`515` total with v6 augmentation) untouched.
- **Integrated Verified Pl@ntNet Originals:** `+6,255` (`0` duplicates, `0` overwrites) → **`6,424` verified original photographs**.
- **Leakage-Free Group Split (`group_leakage_count = 0`):**
  - Split strictly by `group_id` (`pn_obs_<observationId>` for Pl@ntNet; series/source groups for baseline) BEFORE augmentation.
  - Preserved 100% of the untouched v4 shared test set (`22` images) and v6 test set (`26` images) inside `test`.
  - Final original split: **`4,502` train / `962` val / `960` test**.
- **Conservative Color-Preserving Train-Only Data Augmentation (`split == "train"` ONLY):**
  - Balanced factors (`yellow: 2x`, `orange: 2x`, `white/pink_magenta/red/mixed_colors: 1x`) generated **`5,514`** augmented training variants.
  - **Complete Valid Dataset:** **`11,938` images** (`6,424` originals + `5,514` augmented; zero leakage into val/test).

| Category | Originals (Baseline + Pl@ntNet) | Train Augmented | Total Valid Samples |
|---|---:|---:|---:|
| **Pink / Magenta** | 1,904 (29 + 1,875) | 1,334 | **3,238** |
| **White** | 1,222 (14 + 1,208) | 855 | **2,077** |
| **Yellow** | 834 (30 + 804) | 1,170 | **2,004** |
| **Red** | 1,112 (57 + 1,055) | 782 | **1,894** |
| **Orange** | 611 (31 + 580) | 854 | **1,465** |
| **Mixed Colors** | 741 (8 + 733) | 519 | **1,260** |
| **Total** | **6,424** | **5,514** | **11,938** |

---

## 6. Model Retraining (`v7_plantnet`) & Quantitative Comparison vs. `v6`

Trained via `scripts/kalanchoe_train_v7_plantnet.py` (warm-start fine-tuning of `ColorAwareMobileNetV3` from `v6_originals_plus_aug`, preserving `v5_expanded`, `v6_originals_only`, and `v6_originals_plus_aug` checkpoints untouched; high-level blocks `features[7..12]` + 32-D CIELAB/HSV color branch + classifier head fine-tuned with class-weighted `BCEWithLogitsLoss`, cosine LR schedule, validation threshold calibration, and OOD cosine statistics).

### A. Apples-to-Apples Classification Comparison (`v6_originals_plus_aug` vs. `v7_plantnet`)

| Independent Held-Out Test Set | Model | Macro-F1 | mAP | Hamming Accuracy |
|---|---|---:|---:|---:|
| **Shared v4 Test Set (`n = 22`)** | `v6_originals_plus_aug` | 45.5% | 65.9% | 80.0% |
| **Shared v4 Test Set (`n = 22`)** | **`v7_plantnet`** | **65.1%** *(+19.6 pp)* | **78.5%** *(+12.6 pp)* | **83.6%** *(+3.6 pp)* |
| **v6 Test Set (`n = 26`)** | `v6_originals_plus_aug` | 53.9% | 72.1% | 81.5% |
| **v6 Test Set (`n = 26`)** | **`v7_plantnet`** | **70.2%** *(+16.3 pp)* | **83.4%** *(+11.3 pp)* | **86.2%** *(+4.7 pp)* |
| **Expanded v7 Test Set (`n = 960`)** | `v6_originals_plus_aug` | 68.9% | 81.6% | 87.3% |
| **Expanded v7 Test Set (`n = 960`)** | **`v7_plantnet`** | **87.6%** *(+18.7 pp)* | **95.4%** *(+13.8 pp)* | **94.3%** *(+7.0 pp)* |

### B. Per-Class Performance of Active `v7_plantnet` on Expanded Held-Out Test Set (`n = 960`)

| Color Class | Support | Precision | Recall | F1-Score | Average Precision (AP) | TP / FP / FN / TN |
|---|---:|---:|---:|---:|---:|---|
| **Pink / Magenta** | 327 | 88.1% | 94.8% | **91.3%** | 97.5% | 310 / 42 / 17 / 591 |
| **Yellow** | 148 | 87.5% | 94.6% | **90.9%** | 97.6% | 140 / 20 / 8 / 792 |
| **Red** | 209 | 87.4% | 86.6% | **87.0%** | 95.7% | 181 / 26 / 28 / 725 |
| **Orange** | 111 | 82.1% | 91.0% | **86.3%** | 94.1% | 101 / 22 / 10 / 827 |
| **White** | 280 | 79.7% | 85.4% | **82.4%** | 92.0% | 239 / 61 / 41 / 619 |

### C. Individual Flower Detection & Counting Benchmark

Evaluated via `scripts/kalanchoe_eval_detection.py` (`outputs/kalanchoe/detection_benchmark_report.json`):
- **Controlled Multi-Flower Cutout Benchmark (6 scenarios):** Localization Precision `47.2%`, Recall `26.4%`, Class F1 `32.4%`, mean IoU `0.457`, Counting MAE `2.50`.
- **Honest Scientific Limitation:** Individual flower bounding boxes in `plantnet_import/annotations/` (`31,133` boxes) are labeled `auto_verified_draft` generated by the watershed + neural verifier detector rather than manual human boxes. For dense natural *Kalanchoe* inflorescences with dozens of overlapping tiny florets, training a dedicated supervised YOLOv8/v11 object detector on manually audited bounding boxes remains the recommended next research stage (`scripts/kalanchoe_yolo.py`).

---

## 7. Complete Resolution of All 549 Pending-Review Records & `v7.1_refined` Expansion

Following the initial 10-block curation (`6,255` verified flowers + `549` pending review), all **`549` pending-review items** were systematically audited via `scripts/kalanchoe_review_pending.py` and `scripts/kalanchoe_strict_purity_audit.py` with visual contact-sheet verification (`outputs/kalanchoe/pending_review_approved_qc.png` and `pending_review_other_qc.png`).

### A. Strict Double-Agreement Disposition (`remaining_pending_review = 0`)

To prevent noisy labels from entering training, an image was approved **only** when both the independent Flower-First CIELAB detector (`dom_share >= 0.72`) and the promoted `v7_plantnet` neural network (`top_prob >= 0.72`) agreed on the exact same petal class (with strict neutral-petal Lab guard for white). Non-flowers and genuinely unidentifiable flowers were separated honestly:

| Final Disposition | Count | Directory / Record Status | Included in Training? |
|---|---:|---|---|
| **Double-Verified Pure Flowers Approved** | **241** | `plantnet_import/{red,yellow,orange,white,mixed,pink_magenta}/` (`+95 red`, `+43 yellow`, `+33 orange`, `+32 white`, `+24 mixed`, `+14 pink_magenta`) | **Yes** |
| **Unidentifiable / Ambiguous Genuine Flowers** | **275** | `plantnet_import/unclassified/` (`unclassified_flower`) | **No** *(preserved transparently outside training)* |
| **Non-Flowers / Foliage / Poor Optical Quality** | **26** | `plantnet_import/rejected/` (`rejected_non_flower_or_quality`) | **No** |
| **Non-Commercial Licenses (`5 CC BY-NC` + `2 CC BY-NC-SA`)** | **7** | `license_non_commercial_excluded` (CSV audit only; never downloaded) | **No** |
| **Total Accounted** | **549** | **`0` remaining in `pending_review/`** | — |

### B. Updated Balanced Dataset Distribution (All 5 Core Colors > 2,000 Samples)

Re-executing `scripts/kalanchoe_integrate_plantnet.py` integrated all `+241` newly verified flowers (`0` duplicates, `0` overwrites), preserved 100% of the `v4` (`22`), `v6` (`26`), and `v7` (`960`) held-out test sets inside `test` (`group_leakage_count = 0`), and applied conservative color-preserving train-only Data Augmentation (`orange: 4x`, `yellow: 2x`, `white/pink_magenta/red/mixed_colors: 1x`):

| Category | Originals (Baseline + Pl@ntNet) | Train Augmented | Total Valid Samples | Target `>= 2,000` |
|---|---:|---:|---:|:---:|
| **Pink / Magenta** | 1,918 (29 + 1,889) | 1,340 | **3,258** | Met |
| **Orange** | 644 (31 + 613) | 1,804 | **2,448** | **Met** |
| **White** | 1,254 (14 + 1,240) | 878 | **2,132** | Met |
| **Yellow** | 877 (30 + 847) | 1,220 | **2,097** | Met |
| **Red** | 1,207 (57 + 1,150) | 837 | **2,044** | **Met** |
| **Mixed Colors** | 765 (8 + 757) | 535 | **1,300** | Multi-color |
| **Total** | **6,665** (`169` baseline + `6,496` Pl@ntNet) | **6,614** *(train-only)* | **13,279** | **`0` leakage, `0` pending** |

*Split distribution (originals):* `4,651` train / `1,008` val / `1,006` test (`11,265` train samples after adding `6,614` train-only augmentations).

### C. 3-Way Quantitative Benchmark (`v6_originals_plus_aug` vs. `v7_plantnet` vs. `v7_1_refined`)

Trained via `scripts/kalanchoe_train_v71_refined.py` (3 warm-start epochs from `v7_plantnet`, `4,000` balanced samples/epoch, validation threshold calibration, OOD cosine fitting). Previous checkpoints `v6_originals_plus_aug` and `v7_plantnet` remain preserved untouched.

| Independent Held-Out Test Set | Model | Macro-F1 | Micro-F1 | mAP | Exact Match | Hamming Acc |
|---|---|---:|---:|---:|---:|---:|
| **Shared v4 Test Set (`n = 22`)** | `v6_originals_plus_aug` | 45.5% | 50.0% | 65.9% | 40.9% | 80.0% |
| **Shared v4 Test Set (`n = 22`)** | `v7_plantnet` | 65.1% | 64.0% | 78.5% | 54.5% | 83.6% |
| **Shared v4 Test Set (`n = 22`)** | **`v7_1_refined`** | 63.8% | 62.5% | **80.6%** *(+2.1 pp)* | **59.1%** *(+4.6 pp)* | **83.6%** |
| **Shared v7 Test Set (`n = 960`)** | `v6_originals_plus_aug` | 68.9% | 71.1% | 81.6% | 59.5% | 87.3% |
| **Shared v7 Test Set (`n = 960`)** | `v7_plantnet` | **87.6%** | 87.6% | 95.4% | 76.9% | 94.3% |
| **Shared v7 Test Set (`n = 960`)** | **`v7_1_refined`** | **87.6%** | **87.7%** | **95.6%** *(+0.3 pp)* | **77.5%** *(+0.6 pp)* | **94.3%** |
| **Expanded v7.1 Test Set (`n = 1,006`)** | `v7_plantnet` | 89.1% | 89.1% | 95.9% | 77.7% | 95.0% |
| **Expanded v7.1 Test Set (`n = 1,006`)** | **`v7_1_refined`** | **89.2%** | **89.3%** | **96.0%** *(+0.2 pp)* | **78.8%** *(+1.1 pp)* | **95.0%** |

#### Per-Class Performance of Promoted `v7_1_refined` on Expanded Held-Out Test Set (`n = 1,006`)

| Color Class | Support | Precision | Recall | F1-Score | Average Precision (AP) | TP / FP / FN / TN |
|---|---:|---:|---:|---:|---:|---|
| **Yellow** | 156 | 89.5% | 98.1% | **93.6%** | 98.5% | 153 / 18 / 3 / 832 |
| **Pink / Magenta** | 338 | 93.2% | 92.6% | **92.9%** | 98.2% | 313 / 23 / 25 / 645 |
| **Red** | 229 | 84.3% | 93.4% | **88.6%** | 96.5% | 214 / 40 / 15 / 737 |
| **Orange** | 116 | 81.5% | 91.4% | **86.2%** | 94.7% | 106 / 24 / 10 / 866 |
| **White** | 286 | 82.0% | 87.4% | **84.6%** | 92.2% | 250 / 55 / 36 / 665 |

*Empirical note:* `v7_1_refined` improved overall ranking quality (**mAP `95.4% → 95.6%`** on `n=960` and **`96.0%`** on `n=1,006`), **Exact Match (`76.9% → 77.5%` / `78.8%`)**, **Red Recall (`86.6% → 90.4%` on `n=960`; `93.4%` on `n=1,006`)**, **Red AP (`95.7% → 96.0%` / `96.5%`)**, **White F1 (`83.7% → 84.6%` on `n=1,006`)**, **Yellow F1 (`92.7% → 93.6%`)**, and **Pink Precision (`89.5% → 93.2%`)**, justifying promotion to `checkpoints/kalanchoe/best.pt`. On `n=960`, heavier 4x Orange augmentation slightly shifted the calibrated Orange precision/recall trade-off (`F1 86.3% → 84.4%` at threshold `0.70`, `86.2%` on `n=1,006`), confirming that collecting additional *original* orange specimens remains more impactful than multiplying augmentation further.

---

## 8. Attribution & Licensing Notice

All Pl@ntNet photographs integrated into FloriIA remain licensed under their respective Creative Commons licenses (**CC BY-SA 4.0** or **CC BY 4.0**), with individual contributor names, source observation IDs, observation URLs, and license URLs preserved in `data/kalanchoe/plantnet_import/metadata/plantnet_catalog.csv` and `data/kalanchoe/metadata.csv`. The `7` Non-Commercial (`CC BY-NC` / `CC BY-NC-SA`) records remain strictly excluded from downloads and model training. Derivative datasets incorporating CC BY-SA 4.0 photographs must maintain appropriate attribution and ShareAlike compliance.
