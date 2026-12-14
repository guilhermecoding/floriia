# FloriIA — Official Brand Rebranding & Migration Documentation

## 1. Brand Overview

- **Official Application Name:** **FloriIA** (`F` uppercase, `lori` lowercase, `IA` uppercase)
- **Official Concept:** *Intelligence that flourishes* (*Inteligência que floresce*)
- **Previous Application Names Retired from UI:** `KalanchAI`, `Kalanch AI`, `Kalanchoe AI`, `FlorIA`
- **Release Version:** `v2.5.0`

## 2. Visual Identity & Official Brand Assets

Generated reproducibly from the supplied official reference artwork via `scripts/prepare_floriia_brand_assets.py` without distorting or redrawing the five-petal flower symbol or typography:

| Asset | Path | Purpose |
|---|---|---|
| Light-theme wordmark | `app/kalanchoe_ui/static/assets/floriia-wordmark-light.png` | Header & Dashboard lockup in Light Mode (botanical dark green `Flori` + vibrant green `IA`) |
| Dark-theme wordmark | `app/kalanchoe_ui/static/assets/floriia-wordmark-dark.png` | Header & Dashboard lockup in Dark Mode (high-contrast mint-white `Flori` + bright green `IA`) |
| Official symbol badge | `app/kalanchoe_ui/static/assets/floriia-symbol-badge.png` | Preserved 5-petal flower + green scanning arcs + dark-green camera brackets in Header, Dashboard, Empty States, Loading/Scan overlays, and Footer |
| Transparent symbol | `app/kalanchoe_ui/static/assets/floriia-symbol.png` | Standalone transparent symbol |
| Favicons | `app/kalanchoe_ui/static/assets/favicon.png`, `favicon.ico` | Browser tab & bookmark icons served at `/favicon.ico` and `/static/assets/favicon.png` |

## 3. Scope of Migration & Preserved Architecture

### Updated (User-Facing & Metadata)
- `app/kalanchoe_ui/static/index.html`: Browser title, favicons, header lockup, Dashboard welcome lockup, empty states, loading indicators, Settings badge (`FloriIA v2.5`), footer, and cache-busting query string (`?v=14`).
- `app/kalanchoe_ui/static/i18n/pt-BR.js` & `en-US.js`: Complete bilingual translation migration to `FloriIA` with 100% key parity (`pt-BR` default, `en-US` via header switcher).
- `app/kalanchoe_ui/static/i18n/i18n.js` & `app/kalanchoe_ui/static/app.js`: Migrated persistence keys to `floriia_language` and `floriia_theme` with automatic backward-compatible fallback read from legacy `kalanchai_*` keys; camera captures named `floriia_cam_<timestamp>.jpg`.
- `app/kalanchoe_ui/server.py`: FastAPI title, `/api/status` (`app_title: "FloriIA"`, `brand_concept: "Intelligence that flourishes"`, `version: "2.5.0"`), and API error messages.
- `configs/kalanchoe_mapping.json`, `src/kalanchoe_ai/annotations.py`, `src/kalanchoe_ai/optical/quality.py`, `scripts/build_hf_space_bundle.py`: Updated platform names, disclaimers, COCO export metadata, and Hugging Face Spaces metadata.

### Strictly Preserved (Zero Breaking Changes)
- Internal Python packages (`src/kalanchoe_ai/`, `src/bean_disease/`, `app/kalanchoe_ui/`), REST API routes, model checkpoints (`v5`, `v6`, promoted `v7_plantnet`), Optical Module, Pl@ntNet dataset (`6,255` validated flowers + `169` preserved baseline originals = `6,424` originals / `11,938` total with train-only augmentation), and preserved historical baseline reference (`169` originals / `515` total with v6 augmentation).

## 4. Verification Checklist

1. Zero user-facing references to `KalanchAI` or `Kalanchoe AI` in HTML, PT-BR/EN-US dictionaries, and `/api/status`.
2. Automated test suite (`pytest -v`) passes `26/26`, including brand asset HTTP 200 checks and 100% i18n parity.
3. Hugging Face Spaces bundle (`deploy/hf_space/`) rebuilt with FloriIA branding and README.
4. Live browser verification confirms crisp rendering in Portuguese & English and Light & Dark themes with zero console errors.
