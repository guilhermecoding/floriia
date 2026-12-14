# FloriIA — GBIF Red *Kalanchoe blossfeldiana* Flower Collection & Dataset Expansion Report

## 1. Executive Summary

This report documents the structured exploration, taxonomic verification, individual per-image license audit, cross-dataset deduplication, Flower-First petal color validation, visual quality control, and leakage-free integration of authentic red-flowered ***Kalanchoe blossfeldiana Poelln.*** photographs from the official **Global Biodiversity Information Facility (GBIF)** into **FloriIA**.

- **Official GBIF Species Page:** [gbif.org/species/2985944](https://www.gbif.org/species/2985944)
- **Official Public API Queried:** `https://api.gbif.org/v1/species/2985944` & `https://api.gbif.org/v1/occurrence/search?taxonKey=2985944&mediaType=StillImage`
- **Accepted Scientific Name Enforced:** `Kalanchoe blossfeldiana Poelln.` *(strictly excluding taxonomic synonyms and other species)*
- **Dedicated Collection Directory:** `data/kalanchoe/gbif_import/GBIF_Kalanchoe_blossfeldiana_Red_Flowers/`
- **Licensing Policy Applied:** Commercial-safe open licenses only (`CC0 1.0`, `CC BY 4.0`, `CC BY 3.0`, `CC BY-SA 4.0`). All `CC BY-NC*`, `Usage Conditions Apply`, and non-canonical license strings were routed to `uncertain_pending_review/` and excluded from downloads and training.
- **Model Retraining Status:** **Not retrained automatically** (`model_retrained_automatically = false`), adhering strictly to the requirement to validate imported data before running any comparative model training or making performance claims.

---

## 2. Quantitative Audit Funnel (Records Inspected vs. Usable Photographs)

Every single one of the **183 GBIF occurrence records** (`229` associated `StillImage` media records) is 100% accounted for in `data/kalanchoe/gbif_import/GBIF_Kalanchoe_blossfeldiana_Red_Flowers/metadata/gbif_catalog.csv`:

| Audit Stage / Disposition | Count | Percentage of 229 Media | Notes |
|---|---:|---:|---|
| **Total GBIF Occurrences Inspected (`taxonKey=2985944`)** | **183** | — | Identical for `taxonKey` and `speciesKey` |
| **Total `StillImage` Media Records Inspected** | **229** | **100.0%** | Some occurrences include 2–5 photographs |
| Accepted `Kalanchoe blossfeldiana Poelln.` Media | 222 | 96.9% | `7` taxonomic synonym records excluded (`5` *K. globulifera var. coccinea*, `2` *K. coccinea*) |
| Dried Herbarium Specimens (`PRESERVED_SPECIMEN` / `MATERIAL_SAMPLE`) | 111 | 48.5% | Excluded — dried pressed vouchers lack live fresh red petal coloration |
| Live Observation Photographs (`HUMAN_OBSERVATION` + `MACHINE_OBSERVATION`) | 111 | 48.5% | Field/cultivation photographs (`iNaturalist`, `NMNH`, `NABU|naturgucker`) |
| **Pending-License Images (`uncertain_pending_review/`)** | **86** | **37.6%** | `80` `CC BY-NC 4.0` + `4` `Usage Conditions Apply` + `2` non-canonical `(cc-by-sa)` strings |
| Restricted Copyright Images (`rejected`) | 2 | 0.9% | `Copyright by the creator` (NABU\|naturgucker) — never downloaded |
| **Permitted Commercial-Safe Live Photos Downloaded & Evaluated** | **23** | **10.0%** | `0` download errors; original full-resolution bytes preserved |
| **Duplicates Excluded (MD5 + 64-bit dHash vs. `6,665` FloriIA Originals)** | **8** | **3.5%** | All 8 verified exact/near-exact matches (`dHash = 0` on 7, `dHash = 1` on 1) already present in FloriIA baseline |
| **Unique Live Photos Evaluated for Flowers** | **15** | **6.6%** | `23 - 8 = 15` unique new photographs |
| **Photographs Detected as Genuine *Kalanchoe* Flowers** | **8** | **3.5%** | `7` foliage-only / building / out-of-focus photos rejected by Flower-First verifier |
| **Genuinely Red Flowers Validated (`validated_red_total`)** | **3** | **1.3%** | **`2` `red_flowers` + `1` `dark_red_flowers` + `0` `crimson_flowers`** (100% visually confirmed) |
| **Red-Orange Flowers — Pending Color Validation (`red_orange_pending/`)** | **1** | **0.4%** | `gbif_4458424397_5` (`p_red=0.98, p_ora=0.41`) kept outside training pending manual validation |
| **Uncertain Color Pending Review (`uncertain_pending_review/`)** | **1** | **0.4%** | `gbif_4458424397_2` (side profile of calyxes/petals; total in `uncertain_pending_review`: `86 + 1 = 87`) |
| **Non-Red / Non-Flower / Herbarium / Synonym / Copyright / Duplicates Rejected** | **138** | **60.3%** | Includes `1` pure orange (`occ:6163114219`, `O=0.996`), `1` magenta/pink (`occ:5062880267`, `P=0.535`), `1` non-red foliage, `7` no flower, `8` duplicates, `2` copyright, `7` synonyms, `111` herbarium |
| **Successfully Integrated into FloriIA `dataset/red/`** | **3** | **1.3%** | **`3` originals + `3` color-preserving train-only augmentations (`0` leakage)** |

*Exact accounting check across all 229 media records:* `3` validated red + `1` `red_orange_pending` + `87` `uncertain_pending_review` (`86` pending-license + `1` ambiguous) + `138` `rejected` = **`229` (100.0%)**.

---

## 3. Complete License Distribution (All 229 Inspected Media Records)

| Normalized Individual Image License | Media Count | Policy Disposition |
|---|---:|---|
| `CC BY-NC 4.0` | 108 | Excluded / `pending_license_review` (Non-Commercial) |
| `CC BY 4.0` | 57 | Permitted (Commercial + Academic; attribution preserved) |
| `CC0 1.0` | 30 | Permitted (Public Domain) |
| `Conditional / Unclear` (`Usage Conditions Apply` / BGBM partial terms) | 11 | Excluded / `pending_license_review` |
| `CC BY-NC-SA 3.0` | 7 | Excluded / `pending_license_review` (Non-Commercial) |
| `CC BY-NC-SA 4.0` | 5 | Excluded / `pending_license_review` (Non-Commercial) |
| `CC BY-SA 4.0` | 3 | Permitted (Attribution + ShareAlike) |
| `Unverified (Harvard HUH Public Domain URL)` | 3 | Herbarium voucher (excluded) |
| `Copyright (Restricted)` (NABU\|naturgucker) | 2 | Rejected — never downloaded |
| `Unverified (free-text cc-by-sa creator strings)` | 2 | Routed to `pending_license_review` |
| `CC BY 3.0` | 1 | Permitted (Herbarium voucher — excluded as specimen) |
| **Total** | **229** | — |

---

## 4. Validated & Integrated Red *Kalanchoe blossfeldiana* Photographs (Source Attribution)

All **3** integrated photographs were visually verified on high-resolution contact sheet `data/kalanchoe/gbif_import/GBIF_Kalanchoe_blossfeldiana_Red_Flowers/qc_sheets/gbif_red_verified_qc.png` and confirmed as authentic, sharp, high-resolution red *Kalanchoe blossfeldiana Poelln.* flowers with verified `CC BY 4.0` licenses:

| Image ID | GBIF Occurrence | Sub-Bucket | Resolution | Contributor | Publisher / Source Dataset | License | Observation Date | Petal CIELAB (`L*, a*, b*`, `h_ab`) | `v7.1` Probs (`R / O / P`) |
|---|---|---|---|---|---|---|---|---|---|
| `gbif_6481479596_4` | [6481479596](https://www.gbif.org/occurrence/6481479596) | **`dark_red_flowers`** | `1542×2048` | Sebastián Ordóñez | iNaturalist.org (`iNaturalist research-grade observations`) | **CC BY 4.0** | `2026-07-29` | `L*=34.0, a*=34.5, b*=17.8` (`27.3°`) | `0.520 / 0.021 / 0.117` |
| `gbif_4500459978_1` | [4500459978](https://www.gbif.org/occurrence/4500459978) | **`red_flowers`** | `1536×2048` | birdzilla | iNaturalist.org (`iNaturalist research-grade observations`) | **CC BY 4.0** | `2023-02-26` | `L*=48.4, a*=40.6, b*=25.2` (`31.8°`) | `0.995 / 0.022 / 0.010` |
| `gbif_4458424397_1` | [4458424397](https://www.gbif.org/occurrence/4458424397) | **`red_flowers`** | `2048×1538` | Thomas Mesaglio | iNaturalist.org (`iNaturalist research-grade observations`) | **CC BY 4.0** | `2023-11-18` | `L*=58.4, a*=63.0, b*=47.7` (`37.2°`) | `0.991 / 0.239 / 0.006` |

### Cross-Dataset Duplicates Prevented (`8` Exact/Near-Exact Matches)
Cross-indexing MD5 and 64-bit perceptual dHash against all `6,665` existing FloriIA originals prevented `8` silent duplicates from entering the dataset (`dHash = 0` on 7 records, `dHash = 1` on 1 record), including `gbif_4500459978_2` (exact match to `red/wm_cat_main_075.jpg`) and 7 iNaturalist images already captured in the baseline catalog.

---

## 5. Dataset Integration, Red Class Balance & Training Readiness (Zero Leakage)

Executed via `scripts/kalanchoe_integrate_gbif_red.py` with full backups saved in `data/kalanchoe/backups/`:

| Metric | Before GBIF Integration | After GBIF Integration | Delta |
|---|---:|---:|---:|
| **Red Class — Original Photographs** | 1,207 | **1,210** | `+3` |
| **Red Class — Train-Only Augmented Samples** | 837 | **840** | `+3` *(conservative red-preserving 1×)* |
| **Red Class — Total Valid Samples** | 2,044 | **2,050** | `+6` |
| **FloriIA Provenance — Baseline Originals** | 169 | **169** | `0` *(preserved untouched; `515` w/ v6 aug ref)* |
| **FloriIA Provenance — Pl@ntNet Originals** | 6,496 | **6,496** | `0` |
| **FloriIA Provenance — GBIF Originals** | 0 | **3** | `+3` |
| **FloriIA Total Original Images** | 6,665 | **6,668** | `+3` |
| **FloriIA Total Train-Only Augmented Samples** | 6,614 | **6,617** | `+3` |
| **FloriIA Complete Valid Dataset** | **13,279** | **13,285** | **`+6`** |
| **Group Leakage Across `train / val / test`** | 0 | **0** | Verified by automated assertion |

### Scientific Integrity & Next Step
- **Active Model Unchanged:** `v7_1_refined` (`89.2%` Macro-F1, `96.0%` mAP, `95.0%` Hamming Accuracy on `n=1,006`) remains untouched. No model performance gain is claimed from these 3 added training images prior to controlled re-evaluation.
- **Note on GBIF Volume vs. License Scope:** Because `111` of the `222` accepted *K. blossfeldiana* images on GBIF are dried herbarium sheets and `80` of the `111` live field observations carry `CC BY-NC 4.0` licenses, enforcing commercial-safe open licenses strictly limits usable GBIF additions to `3` museum-grade new red photographs (plus `8` exact duplicates already in FloriIA). Should the project ever formally adopt a non-commercial research-only license policy, those `80` `CC BY-NC 4.0` records are already cataloged in `metadata/gbif_catalog.csv` and can be evaluated via `python scripts/kalanchoe_import_gbif_red.py --allow-non-commercial`.
