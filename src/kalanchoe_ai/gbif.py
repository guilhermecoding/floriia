"""Official GBIF Kalanchoe blossfeldiana Red Flower Curation & Validation Pipeline.

Queries the official GBIF public REST API for taxonKey=2985944 (Kalanchoe blossfeldiana Poelln.),
audits taxonomy, basisOfRecord, and individual per-image licenses, downloads permitted original
full-resolution photographs, deduplicates via MD5 + 64-bit dHash against all existing FloriIA
originals and intra-GBIF records, validates actual Kalanchoe blossfeldiana flowers using the
Flower-First detector + neural verifier, classifies genuine red petal shades strictly from
isolated petal pixels (HSV + CIELAB + v7.1_refined consensus), and organizes images into:

    data/kalanchoe/gbif_import/GBIF_Kalanchoe_blossfeldiana_Red_Flowers/
        red_flowers/
        dark_red_flowers/
        crimson_flowers/
        red_orange_pending/
        uncertain_pending_review/
        rejected/
        annotations/
        metadata/
        qc_sheets/
"""

from __future__ import annotations

import csv
import io
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import certifi
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from PIL import Image, ImageOps, UnidentifiedImageError
from requests.adapters import HTTPAdapter

from bean_disease.data import compute_md5
from bean_disease.utils import write_json
from kalanchoe_ai.flower_detector import detect_and_count_flowers
from kalanchoe_ai.mapping import CANONICAL_COLOR_ORDER
from kalanchoe_ai.plantnet import compute_dhash, compute_laplacian_sharpness, hamming_distance
from kalanchoe_ai.predictor import KalanchoePredictor
from kalanchoe_ai.segmentation import _rgb_to_hsv, _rgb_to_lab_pixelwise

GBIF_TAXON_KEY = 2985944
GBIF_ACCEPTED_NAME = "Kalanchoe blossfeldiana Poelln."
GBIF_SPECIES_API = f"https://api.gbif.org/v1/species/{GBIF_TAXON_KEY}"
GBIF_OCCURRENCE_API = "https://api.gbif.org/v1/occurrence/search"
GBIF_DATASET_API = "https://api.gbif.org/v1/dataset"
GBIF_ORG_API = "https://api.gbif.org/v1/organization"
GBIF_USER_AGENT = "FloriIA-GEPIT-Research/2.5 (academic botanical vision dataset curation)"

COLLECTION_NAME = "GBIF_Kalanchoe_blossfeldiana_Red_Flowers"
GBIF_SUBFOLDERS = (
    "red_flowers",
    "dark_red_flowers",
    "crimson_flowers",
    "red_orange_pending",
    "uncertain_pending_review",
    "rejected",
    "annotations",
    "annotations/yolo",
    "metadata",
    "qc_sheets",
)
VALIDATED_RED_BUCKETS = ("red_flowers", "dark_red_flowers", "crimson_flowers")
YOLO_CLASS_TO_ID = {cls_name: idx for idx, cls_name in enumerate(CANONICAL_COLOR_ORDER)}


def build_http_session() -> requests.Session:
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=12, pool_maxsize=12, max_retries=2)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": GBIF_USER_AGENT})
    return session


def ensure_gbif_structure(
    collection_root: str | Path = "data/kalanchoe/gbif_import/GBIF_Kalanchoe_blossfeldiana_Red_Flowers",
) -> Path:
    root = Path(collection_root)
    for sub in GBIF_SUBFOLDERS:
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def normalize_gbif_license(
    media_license: str | None,
    occurrence_license: str | None = None,
    allow_non_commercial: bool = False,
) -> dict[str, Any]:
    """Audit individual image license string strictly without assumptions.

    Returns:
        {
            "raw_license": str,
            "normalized_license": str,
            "license_source": "media" | "occurrence_inherited" | "missing",
            "status": "permitted" | "pending_license" | "restricted_copyright",
            "commercial_use_allowed": bool,
            "reason": str,
        }
    """
    m_raw = str(media_license or "").strip()
    o_raw = str(occurrence_license or "").strip()
    if m_raw:
        raw = m_raw
        src = "media"
    elif o_raw:
        raw = o_raw
        src = "occurrence_inherited"
    else:
        return {
            "raw_license": "",
            "normalized_license": "MISSING",
            "license_source": "missing",
            "status": "pending_license",
            "commercial_use_allowed": False,
            "reason": "missing_license_metadata",
        }

    low = raw.lower().strip()

    # Explicit proprietary / all-rights-reserved copyright -> restricted
    if "copyright by the creator" in low or "all rights reserved" in low:
        return {
            "raw_license": raw,
            "normalized_license": "Copyright (Restricted)",
            "license_source": src,
            "status": "restricted_copyright",
            "commercial_use_allowed": False,
            "reason": "proprietary_copyright",
        }

    # Ambiguous or conditional usage terms -> pending_license
    if "usage conditions apply" in low or "partial images" in low or "contact us" in low:
        return {
            "raw_license": raw,
            "normalized_license": "Conditional / Unclear",
            "license_source": src,
            "status": "pending_license",
            "commercial_use_allowed": False,
            "reason": "ambiguous_usage_conditions",
        }

    # Non-Commercial Creative Commons (CC BY-NC / CC BY-NC-SA / CC BY-NC-ND)
    if (
        "creativecommons.org/licenses/by-nc-nd" in low
        or "cc-by-nc-nd" in low
        or "cc by-nc-nd" in low
    ):
        return {
            "raw_license": raw,
            "normalized_license": "CC BY-NC-ND",
            "license_source": src,
            "status": "pending_license",
            "commercial_use_allowed": False,
            "reason": "non_commercial_no_derivatives",
        }

    if (
        "creativecommons.org/licenses/by-nc-sa" in low
        or "cc-by-nc-sa" in low
        or "cc by-nc-sa" in low
        or "cc_by_nc_sa" in low
    ):
        ver = "3.0" if "/3.0" in low or "3.0" in low else "4.0"
        return {
            "raw_license": raw,
            "normalized_license": f"CC BY-NC-SA {ver}",
            "license_source": src,
            "status": "permitted" if allow_non_commercial else "pending_license",
            "commercial_use_allowed": False,
            "reason": "permitted_non_commercial" if allow_non_commercial else "non_commercial_excluded_by_policy",
        }

    if (
        "creativecommons.org/licenses/by-nc" in low
        or "cc-by-nc" in low
        or "cc by-nc" in low
        or "cc_by_nc" in low
    ):
        ver = "3.0" if "/3.0" in low or "3.0" in low else "4.0"
        return {
            "raw_license": raw,
            "normalized_license": f"CC BY-NC {ver}",
            "license_source": src,
            "status": "permitted" if allow_non_commercial else "pending_license",
            "commercial_use_allowed": False,
            "reason": "permitted_non_commercial" if allow_non_commercial else "non_commercial_excluded_by_policy",
        }

    # Commercial-safe CC0 / Public Domain
    if (
        "creativecommons.org/publicdomain/zero/1.0" in low
        or low in {"cc0", "cc0 1.0", "cc0_1_0"}
        or "publicdomain/mark/1.0" in low
    ):
        return {
            "raw_license": raw,
            "normalized_license": "CC0 1.0",
            "license_source": src,
            "status": "permitted",
            "commercial_use_allowed": True,
            "reason": "public_domain_cc0",
        }

    # Commercial-safe CC BY-SA (unambiguous URL only; free-text creator strings routed to pending_license)
    if "creativecommons.org/licenses/by-sa/" in low or low in {"cc-by-sa", "cc by-sa 4.0", "cc_by_sa_4_0"}:
        ver = "3.0" if "/3.0" in low else "4.0"
        return {
            "raw_license": raw,
            "normalized_license": f"CC BY-SA {ver}",
            "license_source": src,
            "status": "permitted",
            "commercial_use_allowed": True,
            "reason": "permitted_cc_by_sa",
        }

    # Commercial-safe CC BY (unambiguous URL or standard code)
    if "creativecommons.org/licenses/by/" in low or low in {"cc-by", "cc by 4.0", "cc_by_4_0"}:
        ver = "3.0" if "/3.0" in low else "4.0"
        return {
            "raw_license": raw,
            "normalized_license": f"CC BY {ver}",
            "license_source": src,
            "status": "permitted",
            "commercial_use_allowed": True,
            "reason": "permitted_cc_by",
        }

    # Free-text strings mentioning cc-by-sa without canonical license URI -> pending verification
    if "cc-by-sa" in low or "cc by" in low or "public-domain" in low:
        return {
            "raw_license": raw,
            "normalized_license": f"Unverified ({raw[:48]})",
            "license_source": src,
            "status": "pending_license",
            "commercial_use_allowed": False,
            "reason": "non_canonical_license_string_needs_verification",
        }

    return {
        "raw_license": raw,
        "normalized_license": f"Unknown ({raw[:48]})",
        "license_source": src,
        "status": "pending_license",
        "commercial_use_allowed": False,
        "reason": "unrecognized_license_string",
    }


def is_accepted_kalanchoe_blossfeldiana(scientific_name: str | None) -> bool:
    """Return True strictly for accepted Kalanchoe blossfeldiana (excluding synonyms & other species)."""
    text = str(scientific_name or "").strip().lower()
    return text.startswith("kalanchoe blossfeldiana")


def fetch_gbif_occurrences(
    collection_root: Path,
    session: requests.Session | None = None,
    force_refresh: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, str]]]:
    """Fetch official GBIF species metadata + all StillImage occurrences for taxonKey=2985944."""
    meta_dir = collection_root / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    cache_path = meta_dir / "gbif_raw_occurrences.json"

    if cache_path.is_file() and not force_refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return (
            cached.get("species", {}),
            cached.get("occurrences", []),
            cached.get("dataset_registry", {}),
        )

    sess = session or build_http_session()
    sp_resp = sess.get(GBIF_SPECIES_API, timeout=25, verify=certifi.where())
    sp_resp.raise_for_status()
    species_info = sp_resp.json()

    occurrences: list[dict[str, Any]] = []
    offset = 0
    limit = 200
    while True:
        resp = sess.get(
            GBIF_OCCURRENCE_API,
            params={
                "taxonKey": GBIF_TAXON_KEY,
                "mediaType": "StillImage",
                "limit": limit,
                "offset": offset,
            },
            timeout=30,
            verify=certifi.where(),
        )
        resp.raise_for_status()
        payload = resp.json()
        batch = payload.get("results") or []
        occurrences.extend(batch)
        if payload.get("endOfRecords", True) or not batch:
            break
        offset += len(batch)

    # Resolve dataset titles and publisher names for full attribution traceability
    dataset_registry: dict[str, dict[str, str]] = {}
    org_cache: dict[str, str] = {}
    unique_ds_keys = sorted({str(r.get("datasetKey") or "") for r in occurrences if r.get("datasetKey")})
    for ds_key in unique_ds_keys:
        ds_title = ""
        pub_name = ""
        pub_key = ""
        try:
            r_ds = sess.get(f"{GBIF_DATASET_API}/{ds_key}", timeout=15, verify=certifi.where())
            if r_ds.status_code == 200:
                dj = r_ds.json()
                ds_title = str(dj.get("title") or "").strip()
                pub_key = str(dj.get("publishingOrganizationKey") or "").strip()
        except Exception:
            pass
        if pub_key:
            if pub_key not in org_cache:
                try:
                    r_org = sess.get(f"{GBIF_ORG_API}/{pub_key}", timeout=15, verify=certifi.where())
                    if r_org.status_code == 200:
                        org_cache[pub_key] = str(r_org.json().get("title") or "").strip()
                except Exception:
                    org_cache[pub_key] = ""
            pub_name = org_cache.get(pub_key, "")
        dataset_registry[ds_key] = {
            "dataset_title": ds_title or ds_key,
            "publisher_title": pub_name,
            "publishing_org_key": pub_key,
        }

    write_json(
        cache_path,
        {
            "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "taxon_key": GBIF_TAXON_KEY,
            "species_url": f"https://www.gbif.org/species/{GBIF_TAXON_KEY}",
            "species": {
                "key": species_info.get("key"),
                "scientificName": species_info.get("scientificName"),
                "canonicalName": species_info.get("canonicalName"),
                "taxonomicStatus": species_info.get("taxonomicStatus"),
                "family": species_info.get("family"),
            },
            "occurrence_count": len(occurrences),
            "dataset_registry": dataset_registry,
            "occurrences": occurrences,
        },
    )
    return species_info, occurrences, dataset_registry


def load_existing_floriia_hashes(
    dataset_root: Path,
    cache_path: Path | None = None,
) -> tuple[dict[str, str], list[tuple[int, str]]]:
    """Index MD5 and 64-bit dHash for all existing original images in FloriIA to prevent duplicates."""
    md5_map: dict[str, str] = {}
    dhash_list: list[tuple[int, str]] = []
    if not dataset_root.exists():
        return md5_map, dhash_list

    exts = {".jpg", ".jpeg", ".png", ".webp"}
    files = [p for p in sorted(dataset_root.rglob("*")) if p.is_file() and p.suffix.lower() in exts]

    if cache_path is not None and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if int(cached.get("file_count", -1)) == len(files):
                return (
                    dict(cached.get("md5_map") or {}),
                    [(int(dh), str(rel)) for dh, rel in (cached.get("dhash_list") or [])],
                )
        except Exception:
            pass

    for path in files:
        try:
            digest = compute_md5(path)
            rel = str(path.relative_to(dataset_root))
            md5_map[digest] = rel
            with Image.open(path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                dhash_list.append((compute_dhash(rgb), rel))
        except Exception:
            continue

    if cache_path is not None:
        try:
            write_json(
                cache_path,
                {"file_count": len(files), "md5_map": md5_map, "dhash_list": dhash_list},
            )
        except Exception:
            pass
    return md5_map, dhash_list


def extract_petal_hsv_and_lab_stats(
    rgb: Image.Image,
    detections: list[dict[str, Any]],
) -> dict[str, float]:
    """Compute petal-only HSV and CIELAB statistics exclusively over verified floral regions.

    Excludes green foliage, dark shadow, and near-white specular highlight pixels inside each
    detected flower box so leaves, pots, tables, and backgrounds cannot skew petal coloration.
    """
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    h_img, w_img = arr.shape[:2]
    if not detections:
        return {}

    hsv_h_vals: list[np.ndarray] = []
    hsv_s_vals: list[np.ndarray] = []
    hsv_v_vals: list[np.ndarray] = []
    lab_l_vals: list[np.ndarray] = []
    lab_a_vals: list[np.ndarray] = []
    lab_b_vals: list[np.ndarray] = []

    for d in detections:
        bx = d.get("bbox")
        if not bx or len(bx) != 4:
            continue
        x0 = max(0, min(w_img - 1, int(bx[0])))
        y0 = max(0, min(h_img - 1, int(bx[1])))
        x1 = max(x0 + 1, min(w_img, int(bx[2])))
        y1 = max(y0 + 1, min(h_img, int(bx[3])))
        crop = arr[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        ch, cs, cv = _rgb_to_hsv(crop)
        cl, ca, cb, c_chroma = _rgb_to_lab_pixelwise(crop)
        # Exclude green foliage, neutral rocks/soil/skin, deep shadows, and blown highlights
        not_green = ~((ch >= 68.0) & (ch <= 168.0) & (cs >= 0.16))
        # Priority 1: vivid floral petal pixels (high saturation + CIELAB chroma separates petals from soil/rocks/skin)
        petal_mask = not_green & (cs >= 0.42) & (c_chroma >= 28.0) & (cv >= 0.16) & (cl >= 14.0) & (cl <= 84.0)
        if int(petal_mask.sum()) < 20:
            petal_mask = not_green & (cs >= 0.30) & (c_chroma >= 20.0) & (cv >= 0.14) & (cl >= 14.0) & (cl <= 88.0)
        if int(petal_mask.sum()) < 12:
            petal_mask = not_green & (cs >= 0.22) & (cv >= 0.12)
        if int(petal_mask.sum()) < 8:
            continue
        hsv_h_vals.append(ch[petal_mask])
        hsv_s_vals.append(cs[petal_mask])
        hsv_v_vals.append(cv[petal_mask])
        lab_l_vals.append(cl[petal_mask])
        lab_a_vals.append(ca[petal_mask])
        lab_b_vals.append(cb[petal_mask])

    if not lab_l_vals:
        # Fallback to detector's already-extracted petal_lab centroids
        ls = [float((d.get("petal_lab") or {}).get("L", 50.0)) for d in detections if d.get("petal_lab")]
        as_ = [float((d.get("petal_lab") or {}).get("a", 0.0)) for d in detections if d.get("petal_lab")]
        bs = [float((d.get("petal_lab") or {}).get("b", 0.0)) for d in detections if d.get("petal_lab")]
        if not ls:
            return {}
        mL, ma, mb = float(np.median(ls)), float(np.median(as_)), float(np.median(bs))
        return {
            "petal_lab_l": round(mL, 2),
            "petal_lab_a": round(ma, 2),
            "petal_lab_b": round(mb, 2),
            "petal_chroma": round(float(math.hypot(ma, mb)), 2),
            "petal_hue_ab_deg": round(float(math.degrees(math.atan2(mb, ma))), 2),
            "petal_hsv_h_deg": -1.0,
            "petal_hsv_s": -1.0,
            "petal_hsv_v": -1.0,
            "red_pixel_fraction": 0.0,
        }

    all_h = np.concatenate(hsv_h_vals)  # degrees [0, 360)
    all_s = np.concatenate(hsv_s_vals)
    all_v = np.concatenate(hsv_v_vals)
    all_l = np.concatenate(lab_l_vals)
    all_a = np.concatenate(lab_a_vals)
    all_b = np.concatenate(lab_b_vals)

    # Circular mean hue in degrees [0, 360)
    angles = np.radians(all_h)
    mean_h_rad = math.atan2(float(np.mean(np.sin(angles))), float(np.mean(np.cos(angles))))
    mean_h_deg = (math.degrees(mean_h_rad) + 360.0) % 360.0

    # Fraction of petal pixels in red HSV arc (H <= 18 deg or H >= 338 deg)
    red_arc = ((all_h <= 18.0) | (all_h >= 338.0)) & (all_s >= 0.40)

    mL = float(np.median(all_l))
    ma = float(np.median(all_a))
    mb = float(np.median(all_b))
    hue_ab = float(math.degrees(math.atan2(mb, ma)))

    return {
        "petal_lab_l": round(mL, 2),
        "petal_lab_a": round(ma, 2),
        "petal_lab_b": round(mb, 2),
        "petal_chroma": round(float(math.hypot(ma, mb)), 2),
        "petal_hue_ab_deg": round(hue_ab, 2),
        "petal_hsv_h_deg": round(mean_h_deg, 2),
        "petal_hsv_s": round(float(np.median(all_s)), 3),
        "petal_hsv_v": round(float(np.median(all_v)), 3),
        "red_pixel_fraction": round(float(np.mean(red_arc)), 3),
    }


def classify_gbif_red_petal_candidate(
    petal_stats: dict[str, float],
    cnn_probs: dict[str, float],
    detector_main_color: str,
    detector_color_shares: dict[str, float],
    avg_verifier_prob: float,
) -> tuple[str, str]:
    """Classify a verified Kalanchoe blossfeldiana flower photo into GBIF red sub-buckets.

    Returns `(folder, reason)` where `folder` is one of:
        - `red_flowers`
        - `dark_red_flowers`
        - `crimson_flowers`
        - `red_orange_pending`
        - `uncertain_pending_review`
        - `rejected`
    """
    p_red = float(cnn_probs.get("red", 0.0))
    p_orange = float(cnn_probs.get("orange", 0.0))
    p_pink = float(cnn_probs.get("pink_magenta", 0.0))
    p_yellow = float(cnn_probs.get("yellow", 0.0))
    p_white = float(cnn_probs.get("white", 0.0))

    # Reject clear non-flower foliage false alarms where no flower color has CNN support
    if max(p_red, p_orange, p_pink, p_yellow, p_white) < 0.38:
        return "rejected", f"no_flower_cnn_support(max_p={max(p_red, p_orange, p_pink, p_yellow, p_white):.2f})"

    if avg_verifier_prob < 0.65 or not petal_stats:
        return "uncertain_pending_review", f"low_verifier_or_missing_petals(vprob={avg_verifier_prob:.2f})"

    # Multi-color plant check (e.g. red + yellow/white/pink flowers together)
    significant_colors = [c for c, sh in detector_color_shares.items() if sh >= 0.24]
    if len(significant_colors) >= 2 and "red" in significant_colors:
        non_adj = [c for c in significant_colors if c not in {"red", "orange"}]
        if non_adj:
            return (
                "uncertain_pending_review",
                f"multi_color_arrangement({'+'.join(sorted(significant_colors))})",
            )

    # Clearly non-red Kalanchoe flower colors -> reject from Red-only collection
    if (
        detector_main_color in {"white", "yellow"}
        and p_red < 0.30
        and max(p_white, p_yellow) >= 0.55
    ):
        return "rejected", f"non_red_flower_color({detector_main_color},p_red={p_red:.2f})"

    if detector_main_color == "pink_magenta" and p_pink >= 0.65 and p_red < 0.35:
        return "rejected", f"non_red_pink_magenta(p_pink={p_pink:.2f},p_red={p_red:.2f})"

    if detector_main_color == "orange" and p_orange >= 0.65 and p_red < 0.35:
        return "rejected", f"non_red_pure_orange(p_orange={p_orange:.2f},p_red={p_red:.2f})"

    pL = float(petal_stats.get("petal_lab_l", 50.0))
    pa = float(petal_stats.get("petal_lab_a", 0.0))
    pb = float(petal_stats.get("petal_lab_b", 0.0))
    h_ab = float(petal_stats.get("petal_hue_ab_deg", 90.0))
    hsv_h = float(petal_stats.get("petal_hsv_h_deg", 120.0))
    hsv_s = float(petal_stats.get("petal_hsv_s", 0.0))
    hsv_v = float(petal_stats.get("petal_hsv_v", 0.0))
    red_frac = float(petal_stats.get("red_pixel_fraction", 0.0))

    # Warm orange-red boundary -> red_orange_pending (do NOT force into final red class!)
    is_orange_boundary = (
        (38.0 < h_ab <= 55.0 and pa >= 22.0 and pb >= 24.0)
        or (16.0 < hsv_h <= 29.0 and p_red >= 0.35)
        or (p_red >= 0.40 and p_orange >= 0.40)
    )
    if is_orange_boundary:
        return (
            "red_orange_pending",
            f"red_orange_boundary(h_ab={h_ab:.1f},H={hsv_h:.1f},p_red={p_red:.2f},p_ora={p_orange:.2f})",
        )

    # Strict verified Red petals require positive +a* dominance, high saturation, red HSV arc, AND CNN red dominance
    in_red_hsv = (hsv_h <= 16.0 or hsv_h >= 340.0) if hsv_h >= 0 else True
    red_cnn_confident = (
        (p_red >= 0.60 and p_orange < 0.42 and p_pink < 0.45)
        or (p_red >= 0.48 and p_orange < 0.15 and p_pink < 0.20 and red_frac >= 0.55)
    )
    if (
        pa >= 26.0
        and red_cnn_confident
        and in_red_hsv
        and hsv_s >= 0.42
        and (red_frac >= 0.45 or hsv_h < 0)
    ):
        # 1. Dark Red Flowers: deep/dark red petals (lower lightness L* < 40)
        if pL < 40.0 and 5.0 <= h_ab <= 38.0 and hsv_v >= 0.14:
            return (
                "dark_red_flowers",
                f"verified_dark_red(L={pL:.1f},a={pa:.1f},b={pb:.1f},h_ab={h_ab:.1f},p_red={p_red:.2f})",
            )
        # 2. Crimson Flowers: cool carmine/crimson red (strictly separated from pink/magenta)
        if -8.0 <= h_ab < 15.0 and pa >= 32.0 and pb >= -6.0 and pL <= 56.0 and p_pink < 0.35:
            return (
                "crimson_flowers",
                f"verified_crimson(L={pL:.1f},a={pa:.1f},b={pb:.1f},h_ab={h_ab:.1f},p_red={p_red:.2f})",
            )
        # 3. Standard / Bright Red Flowers
        if 15.0 <= h_ab <= 38.0 and pa >= 30.0 and pL <= 62.0:
            return (
                "red_flowers",
                f"verified_red(L={pL:.1f},a={pa:.1f},b={pb:.1f},h_ab={h_ab:.1f},p_red={p_red:.2f})",
            )

    # Reject clear non-flower foliage false alarms where no flower color has CNN support
    if max(p_red, p_orange, p_pink, p_yellow, p_white) < 0.38:
        return "rejected", f"no_flower_cnn_support(max_p={max(p_red, p_orange, p_pink, p_yellow, p_white):.2f})"

    # Reject clearly pink/magenta flowers even if detector hesitated
    if p_pink >= 0.48 and p_pink > p_red * 1.35:
        return "rejected", f"non_red_pink_magenta(p_pink={p_pink:.2f},p_red={p_red:.2f})"

    # Borderline pink-red or ambiguous illumination -> uncertain_pending_review
    if p_red >= 0.35 or detector_main_color == "red" or (pa >= 24.0 and -12.0 <= h_ab <= 45.0):
        return (
            "uncertain_pending_review",
            f"ambiguous_red_boundary(L={pL:.1f},a={pa:.1f},b={pb:.1f},h_ab={h_ab:.1f},p_red={p_red:.2f},p_pink={p_pink:.2f},p_ora={p_orange:.2f})",
        )

    return "rejected", f"non_red_flower(main={detector_main_color},h_ab={h_ab:.1f},p_red={p_red:.2f})"


def render_qc_contact_sheet(
    items: list[dict[str, Any]],
    out_path: Path,
    title: str,
    cols: int = 4,
) -> Path | None:
    """Render a high-resolution visual QC contact sheet for manual/visual inspection."""
    valid = [it for it in items if it.get("saved_path") and Path(str(it["saved_path"])).is_file()]
    if not valid:
        return None
    n = len(valid)
    c = min(cols, max(1, n))
    r = math.ceil(n / c)
    fig, axes = plt.subplots(r, c, figsize=(c * 4.2, r * 4.4), squeeze=False)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.995)

    for idx in range(r * c):
        ax = axes[idx // c][idx % c]
        ax.axis("off")
        if idx >= n:
            continue
        it = valid[idx]
        try:
            with Image.open(it["saved_path"]) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                rgb.thumbnail((420, 420), Image.Resampling.BILINEAR)
                ax.imshow(rgb)
        except Exception:
            continue
        occ_id = it.get("gbif_occurrence_id", "")
        sub = it.get("subbucket", "")
        lic = it.get("license", "")
        p_red = it.get("v71_red_prob", "")
        p_ora = it.get("v71_orange_prob", "")
        p_pnk = it.get("v71_pink_prob", "")
        h_ab = it.get("petal_hue_ab_deg", "")
        pL = it.get("petal_lab_l", "")
        ax.set_title(
            f"occ:{occ_id} | {sub}\n{lic} | L={pL} h_ab={h_ab}\nR={p_red} O={p_ora} P={p_pnk}",
            fontsize=8.5,
            pad=4,
        )

    plt.tight_layout(rect=(0, 0, 1, 0.97))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=135)
    plt.close(fig)
    return out_path


def run_gbif_red_curation(
    collection_root: str | Path = "data/kalanchoe/gbif_import/GBIF_Kalanchoe_blossfeldiana_Red_Flowers",
    existing_dataset_root: str | Path = "data/kalanchoe/dataset",
    checkpoint_path: str | Path = "checkpoints/kalanchoe/best.pt",
    mapping_path: str | Path = "configs/kalanchoe_mapping.json",
    allow_non_commercial: bool = False,
    strict_accepted_name_only: bool = True,
    exclude_herbarium_specimens: bool = True,
    force_refresh_api: bool = False,
) -> dict[str, Any]:
    """Execute complete GBIF Kalanchoe blossfeldiana red flower collection and audit."""
    root = ensure_gbif_structure(collection_root)
    # Clean previous classification bucket outputs so re-runs stay 100% deterministic
    for bucket in (
        "red_flowers",
        "dark_red_flowers",
        "crimson_flowers",
        "red_orange_pending",
        "uncertain_pending_review",
        "rejected",
        "qc_sheets",
    ):
        for old_f in (root / bucket).glob("*"):
            if old_f.is_file():
                old_f.unlink()
    sess = build_http_session()

    print(f"[GBIF] Fetching official species & StillImage occurrences for taxonKey={GBIF_TAXON_KEY}...")
    species_info, occurrences, dataset_registry = fetch_gbif_occurrences(
        root, session=sess, force_refresh=force_refresh_api
    )
    print(f"[GBIF] Loaded {len(occurrences)} StillImage occurrences for {species_info.get('scientificName')}.")

    print(f"[GBIF] Indexing MD5 + 64-bit dHash of existing FloriIA originals in {existing_dataset_root}...")
    existing_md5, existing_dhash = load_existing_floriia_hashes(
        Path(existing_dataset_root),
        cache_path=root / "metadata" / "floriia_hash_cache.json",
    )
    print(f"[GBIF] Indexed {len(existing_md5)} existing FloriIA images for cross-dataset deduplication.")

    predictor = KalanchoePredictor(
        checkpoint_path=str(checkpoint_path),
        mapping_path=str(mapping_path),
        device="cpu",
    )

    seen_md5: dict[str, str] = dict(existing_md5)
    seen_dhash: list[tuple[int, str]] = list(existing_dhash)
    seen_urls: set[str] = set()

    catalog_rows: list[dict[str, Any]] = []
    annotations_jsonl_path = root / "annotations" / "gbif_flower_annotations.jsonl"
    annotation_records: list[dict[str, Any]] = []

    counts: dict[str, int] = {
        "occurrences_inspected": len(occurrences),
        "still_image_records_inspected": 0,
        "accepted_kalanchoe_blossfeldiana_images": 0,
        "synonym_excluded_images": 0,
        "herbarium_specimen_excluded_images": 0,
        "live_observation_images": 0,
        "permitted_license_live_images": 0,
        "pending_license_images": 0,
        "restricted_copyright_images": 0,
        "downloaded_and_evaluated_images": 0,
        "flower_photographs_detected": 0,
        "duplicates_excluded": 0,
        "red_flowers": 0,
        "dark_red_flowers": 0,
        "crimson_flowers": 0,
        "validated_red_total": 0,
        "red_orange_pending": 0,
        "uncertain_pending_review": 0,
        "rejected_total": 0,
        "download_errors": 0,
    }
    license_distribution: dict[str, int] = {}
    disposition_reasons: dict[str, int] = {}

    acq_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    for occ in occurrences:
        occ_id = str(occ.get("key") or occ.get("gbifID") or "")
        sci_name = str(occ.get("scientificName") or occ.get("species") or "").strip()
        bor = str(occ.get("basisOfRecord") or "UNKNOWN").strip()
        occ_lic = str(occ.get("license") or "").strip()
        ds_key = str(occ.get("datasetKey") or "").strip()
        ds_meta = dataset_registry.get(ds_key, {})
        ds_name = str(occ.get("datasetName") or ds_meta.get("dataset_title") or ds_key).strip()
        publisher = str(occ.get("publisher") or ds_meta.get("publisher_title") or "").strip()
        obs_date = str(occ.get("eventDate") or occ.get("year") or "").strip()
        occ_contributor = str(occ.get("recordedBy") or occ.get("rightsHolder") or "").strip()

        media_list = [
            m
            for m in (occ.get("media") or [])
            if str(m.get("type") or "").lower() == "stillimage" and m.get("identifier")
        ]

        for m_idx, media in enumerate(media_list, start=1):
            counts["still_image_records_inspected"] += 1
            img_url = str(media.get("identifier") or "").strip()
            contributor = str(
                media.get("creator") or media.get("rightsHolder") or occ_contributor or "Unknown"
            ).strip()
            lic_info = normalize_gbif_license(
                media.get("license"),
                occurrence_license=occ_lic,
                allow_non_commercial=allow_non_commercial,
            )
            norm_lic = lic_info["normalized_license"]
            license_distribution[norm_lic] = license_distribution.get(norm_lic, 0) + 1

            base_row: dict[str, Any] = {
                "image_id": f"gbif_{occ_id}_{m_idx}",
                "gbif_occurrence_id": occ_id,
                "gbif_occurrence_url": f"https://www.gbif.org/occurrence/{occ_id}",
                "scientific_name": sci_name,
                "accepted_scientific_name": GBIF_ACCEPTED_NAME,
                "basis_of_record": bor,
                "original_image_url": img_url,
                "contributor": contributor,
                "publisher": publisher,
                "source_dataset": ds_name,
                "dataset_key": ds_key,
                "license": norm_lic,
                "raw_license": lic_info["raw_license"],
                "license_source": lic_info["license_source"],
                "license_status": lic_info["status"],
                "commercial_use_allowed": bool(lic_info["commercial_use_allowed"]),
                "observation_date": obs_date,
                "acquisition_date": acq_date,
                "width": "",
                "height": "",
                "md5": "",
                "dhash": "",
                "duplicate_of": "",
                "sharpness": "",
                "flower_count": 0,
                "flower_verifier_prob": "",
                "detector_main_color": "",
                "petal_lab_l": "",
                "petal_lab_a": "",
                "petal_lab_b": "",
                "petal_hue_ab_deg": "",
                "petal_hsv_h_deg": "",
                "petal_hsv_s": "",
                "petal_hsv_v": "",
                "red_pixel_fraction": "",
                "v71_red_prob": "",
                "v71_orange_prob": "",
                "v71_pink_prob": "",
                "v71_yellow_prob": "",
                "v71_white_prob": "",
                "subbucket": "",
                "final_disposition": "",
                "reason": "",
                "saved_path": "",
            }

            def _record(folder: str, disp: str, reason: str) -> None:
                base_row["subbucket"] = folder
                base_row["final_disposition"] = disp
                base_row["reason"] = reason
                disposition_reasons[reason.split("(")[0]] = disposition_reasons.get(reason.split("(")[0], 0) + 1
                catalog_rows.append(base_row)

            # 1. Strict Taxonomic Filter: ONLY accepted Kalanchoe blossfeldiana
            if strict_accepted_name_only and not is_accepted_kalanchoe_blossfeldiana(sci_name):
                counts["synonym_excluded_images"] += 1
                counts["rejected_total"] += 1
                _record("rejected", "rejected_taxonomic_synonym", f"non_accepted_name:{sci_name}")
                continue
            counts["accepted_kalanchoe_blossfeldiana_images"] += 1

            # 2. BasisOfRecord Filter: exclude dried pressed herbarium vouchers
            if exclude_herbarium_specimens and bor in {"PRESERVED_SPECIMEN", "MATERIAL_SAMPLE"}:
                counts["herbarium_specimen_excluded_images"] += 1
                counts["rejected_total"] += 1
                _record("rejected", "rejected_herbarium_specimen", f"basis_of_record:{bor}")
                continue
            counts["live_observation_images"] += 1

            # 3. Strict Individual Per-Image License Validation (before any download!)
            if lic_info["status"] == "restricted_copyright":
                counts["restricted_copyright_images"] += 1
                counts["rejected_total"] += 1
                _record("rejected", "rejected_restricted_copyright", lic_info["reason"])
                continue
            if lic_info["status"] != "permitted":
                counts["pending_license_images"] += 1
                counts["uncertain_pending_review"] += 1
                _record("uncertain_pending_review", "pending_license_review", lic_info["reason"])
                continue
            counts["permitted_license_live_images"] += 1

            # 4. Exact URL deduplication across repeated occurrence records
            if img_url in seen_urls:
                counts["duplicates_excluded"] += 1
                counts["rejected_total"] += 1
                base_row["duplicate_of"] = "duplicate_url_in_gbif"
                _record("rejected", "rejected_duplicate_url", "duplicate_media_url")
                continue
            seen_urls.add(img_url)

            # 5. Download original full-resolution image cleanly
            try:
                resp = sess.get(img_url, timeout=25, verify=certifi.where())
                if resp.status_code != 200 or len(resp.content) < 2048:
                    counts["download_errors"] += 1
                    counts["rejected_total"] += 1
                    _record("rejected", "rejected_download_error", f"http_{resp.status_code}")
                    continue
                raw_bytes = resp.content
            except Exception as exc:
                counts["download_errors"] += 1
                counts["rejected_total"] += 1
                _record("rejected", "rejected_download_error", f"download_exception:{type(exc).__name__}")
                continue

            # Verify valid image + original dimensions
            try:
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    im.load()
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                    w_px, h_px = rgb.size
            except (UnidentifiedImageError, OSError, Exception) as exc:
                counts["rejected_total"] += 1
                _record("rejected", "rejected_corrupted_image", f"decode_error:{type(exc).__name__}")
                continue

            base_row["width"] = w_px
            base_row["height"] = h_px
            counts["downloaded_and_evaluated_images"] += 1

            # Exact MD5 & perceptual 64-bit dHash deduplication against all 6,665 existing FloriIA + GBIF images
            import hashlib

            md5_hex = hashlib.md5(raw_bytes).hexdigest()
            dhash_val = compute_dhash(rgb)
            base_row["md5"] = md5_hex
            base_row["dhash"] = f"{dhash_val:016x}"

            if md5_hex in seen_md5:
                counts["duplicates_excluded"] += 1
                counts["rejected_total"] += 1
                base_row["duplicate_of"] = seen_md5[md5_hex]
                _record("rejected", "rejected_duplicate_md5", "exact_md5_duplicate")
                continue

            near_dup = ""
            for prev_dh, prev_ref in seen_dhash:
                if hamming_distance(dhash_val, prev_dh) <= 5:
                    near_dup = prev_ref
                    break
            if near_dup:
                counts["duplicates_excluded"] += 1
                counts["rejected_total"] += 1
                base_row["duplicate_of"] = near_dup
                _record("rejected", "rejected_near_duplicate_dhash", "perceptual_dhash_duplicate")
                continue

            seen_md5[md5_hex] = base_row["image_id"]
            seen_dhash.append((dhash_val, base_row["image_id"]))

            # Preserve exact original bytes on disk in target folder once classified
            ext = ".png" if img_url.lower().endswith(".png") else ".jpg"
            filename = f"{base_row['image_id']}{ext}"

            def _save_original(folder: str) -> str:
                dst = root / folder / filename
                dst.write_bytes(raw_bytes)
                base_row["saved_path"] = str(dst)
                return str(dst)

            # 6. Optical quality gate (resolution + blur + exposure)
            sharp = compute_laplacian_sharpness(rgb)
            base_row["sharpness"] = round(sharp, 1)
            if min(w_px, h_px) < 320:
                _save_original("rejected")
                counts["rejected_total"] += 1
                _record("rejected", "rejected_low_resolution", f"low_res:{w_px}x{h_px}")
                continue
            if sharp < 32.0:
                _save_original("rejected")
                counts["rejected_total"] += 1
                _record("rejected", "rejected_severe_blur", f"blur_laplacian:{sharp:.1f}")
                continue

            # 7. Flower-First Detection + Neural Verifier + v7.1_refined Multi-Label CNN
            work_rgb = rgb.copy()
            work_rgb.thumbnail((512, 512), Image.Resampling.BILINEAR)
            scale_x = w_px / float(max(1, work_rgb.size[0]))
            scale_y = h_px / float(max(1, work_rgb.size[1]))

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
                and float(d.get("flower_verifier_prob", 0.0)) >= 0.65
            ]
            total_flowers = len(verified_dets)
            base_row["flower_count"] = total_flowers

            # Run full-image v7.1_refined predictor for independent neural consensus
            pred = predictor.predict_pil(work_rgb)
            cnn_probs = {
                str(item["class_id"]): float(item["probability"])
                for item in (pred.get("probabilities") or [])
                if isinstance(item, dict) and item.get("class_id")
            }
            base_row["v71_red_prob"] = round(cnn_probs.get("red", 0.0), 3)
            base_row["v71_orange_prob"] = round(cnn_probs.get("orange", 0.0), 3)
            base_row["v71_pink_prob"] = round(cnn_probs.get("pink_magenta", 0.0), 3)
            base_row["v71_yellow_prob"] = round(cnn_probs.get("yellow", 0.0), 3)
            base_row["v71_white_prob"] = round(cnn_probs.get("white", 0.0), 3)

            if total_flowers < 1 or not verified_dets:
                _save_original("rejected")
                counts["rejected_total"] += 1
                _record("rejected", "rejected_no_flower_detected", "no_verified_flower_region")
                continue

            counts["flower_photographs_detected"] += 1
            avg_vprob = float(np.mean([float(d.get("flower_verifier_prob", 0.0)) for d in verified_dets]))
            base_row["flower_verifier_prob"] = round(avg_vprob, 3)

            # Compute per-color floral area shares from verified boxes
            total_area = sum(max(1e-4, float(d.get("area_ratio", 0.01))) for d in verified_dets)
            color_shares: dict[str, float] = {}
            for cid in CANONICAL_COLOR_ORDER:
                grp = [d for d in verified_dets if d.get("class_id") == cid]
                if grp:
                    color_shares[cid] = sum(max(1e-4, float(d.get("area_ratio", 0.01))) for d in grp) / max(
                        1e-6, total_area
                    )
            cs = fc.get("color_summary") or {}
            main_obj = cs.get("main_flower_color")
            det_main = (
                str(main_obj.get("class_id"))
                if isinstance(main_obj, dict) and main_obj.get("class_id")
                else max(color_shares, key=color_shares.get)
            )
            base_row["detector_main_color"] = det_main

            # Extract petal-only HSV + CIELAB statistics on working image matching detection boxes
            petal_stats = extract_petal_hsv_and_lab_stats(work_rgb, verified_dets)
            for k, v in petal_stats.items():
                if k in base_row:
                    base_row[k] = v

            # Scale detection boxes back to original full-resolution pixel coordinates for annotations
            for d in verified_dets:
                bx = d.get("bbox")
                if bx and len(bx) == 4:
                    d["bbox"] = [
                        int(round(bx[0] * scale_x)),
                        int(round(bx[1] * scale_y)),
                        int(round(bx[2] * scale_x)),
                        int(round(bx[3] * scale_y)),
                    ]

            # Classify strictly into red sub-buckets vs red-orange pending vs uncertain vs rejected
            target_folder, reason = classify_gbif_red_petal_candidate(
                petal_stats=petal_stats,
                cnn_probs=cnn_probs,
                detector_main_color=det_main,
                detector_color_shares=color_shares,
                avg_verifier_prob=avg_vprob,
            )
            _save_original(target_folder)

            if target_folder in VALIDATED_RED_BUCKETS:
                counts[target_folder] += 1
                counts["validated_red_total"] += 1
                _record(target_folder, f"validated_{target_folder}", reason)
            elif target_folder == "red_orange_pending":
                counts["red_orange_pending"] += 1
                _record(target_folder, "pending_red_orange_validation", reason)
            elif target_folder == "uncertain_pending_review":
                counts["uncertain_pending_review"] += 1
                _record(target_folder, "pending_color_review", reason)
            else:
                counts["rejected_total"] += 1
                _record("rejected", "rejected_non_red_or_quality", reason)

            # Save individual flower annotations (JSONL + YOLO) for verified / pending flowers
            if target_folder != "rejected":
                yolo_lines: list[str] = []
                boxes_out: list[dict[str, Any]] = []
                for d in verified_dets:
                    bx = d["bbox"]
                    cid = str(d["class_id"])
                    x0, y0, x1, y1 = int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3])
                    xc = ((x0 + x1) / 2.0) / max(1, w_px)
                    yc = ((y0 + y1) / 2.0) / max(1, h_px)
                    bw = (x1 - x0) / max(1, w_px)
                    bh = (y1 - y0) / max(1, h_px)
                    if cid in YOLO_CLASS_TO_ID:
                        yolo_lines.append(f"{YOLO_CLASS_TO_ID[cid]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                    boxes_out.append(
                        {
                            "bbox": [x0, y0, x1, y1],
                            "class_id": cid,
                            "confidence": d.get("confidence"),
                            "flower_verifier_prob": d.get("flower_verifier_prob"),
                            "petal_lab": d.get("petal_lab"),
                        }
                    )
                if yolo_lines:
                    (root / "annotations" / "yolo" / f"{base_row['image_id']}.txt").write_text(
                        "\n".join(yolo_lines) + "\n", encoding="utf-8"
                    )
                annotation_records.append(
                    {
                        "image_id": base_row["image_id"],
                        "gbif_occurrence_id": occ_id,
                        "subbucket": target_folder,
                        "width": w_px,
                        "height": h_px,
                        "boxes": boxes_out,
                    }
                )

    # Write full CSV catalog with every required metadata & provenance column
    catalog_csv = root / "metadata" / "gbif_catalog.csv"
    if catalog_rows:
        fieldnames = list(catalog_rows[0].keys())
        with catalog_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(catalog_rows)

    # Write individual flower annotations JSONL
    with annotations_jsonl_path.open("w", encoding="utf-8") as f:
        for rec in annotation_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Generate visual QC contact sheets for direct visual verification
    qc_paths: dict[str, str] = {}
    validated_rows = [r for r in catalog_rows if r["subbucket"] in VALIDATED_RED_BUCKETS]
    ro_rows = [r for r in catalog_rows if r["subbucket"] == "red_orange_pending"]
    unc_rows = [r for r in catalog_rows if r["subbucket"] == "uncertain_pending_review" and r["saved_path"]]
    rej_downloaded_rows = [r for r in catalog_rows if r["subbucket"] == "rejected" and r["saved_path"]]

    for key, subset, title, fname in [
        (
            "validated_red_qc",
            validated_rows,
            f"GBIF Validated Red Kalanchoe blossfeldiana ({len(validated_rows)} images)",
            "gbif_red_verified_qc.png",
        ),
        (
            "red_orange_pending_qc",
            ro_rows,
            f"GBIF Red-Orange Pending Validation ({len(ro_rows)} images)",
            "gbif_red_orange_pending_qc.png",
        ),
        (
            "uncertain_qc",
            unc_rows,
            f"GBIF Uncertain / Pending Review ({len(unc_rows)} downloaded images)",
            "gbif_uncertain_qc.png",
        ),
        (
            "rejected_downloaded_qc",
            rej_downloaded_rows,
            f"GBIF Rejected Live Observations ({len(rej_downloaded_rows)} images)",
            "gbif_rejected_live_qc.png",
        ),
    ]:
        p = render_qc_contact_sheet(subset, root / "qc_sheets" / fname, title=title)
        if p is not None:
            qc_paths[key] = str(p)

    audit_summary = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "collection_name": COLLECTION_NAME,
        "species_url": f"https://www.gbif.org/species/{GBIF_TAXON_KEY}",
        "taxon_key": GBIF_TAXON_KEY,
        "accepted_scientific_name": GBIF_ACCEPTED_NAME,
        "policy": {
            "allow_non_commercial": allow_non_commercial,
            "strict_accepted_name_only": strict_accepted_name_only,
            "exclude_herbarium_specimens": exclude_herbarium_specimens,
        },
        "counts": counts,
        "license_distribution": dict(sorted(license_distribution.items(), key=lambda kv: -kv[1])),
        "disposition_reasons": dict(sorted(disposition_reasons.items(), key=lambda kv: -kv[1])),
        "qc_sheets": qc_paths,
        "validated_red_records": [
            {
                "image_id": r["image_id"],
                "gbif_occurrence_id": r["gbif_occurrence_id"],
                "subbucket": r["subbucket"],
                "license": r["license"],
                "contributor": r["contributor"],
                "publisher": r["publisher"],
                "source_dataset": r["source_dataset"],
                "observation_date": r["observation_date"],
                "dimensions": f"{r['width']}x{r['height']}",
                "petal_lab": [r["petal_lab_l"], r["petal_lab_a"], r["petal_lab_b"]],
                "petal_hue_ab_deg": r["petal_hue_ab_deg"],
                "v71_probs": {
                    "red": r["v71_red_prob"],
                    "orange": r["v71_orange_prob"],
                    "pink": r["v71_pink_prob"],
                },
                "saved_path": r["saved_path"],
            }
            for r in validated_rows
        ],
    }
    write_json(root / "metadata" / "gbif_audit.json", audit_summary)
    return audit_summary
