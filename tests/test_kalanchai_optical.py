"""Unit and API integration tests for the KalanchAI Optical Module and official rebranding."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
import sys

import httpx
import numpy as np
from PIL import Image, ImageFilter
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from app.kalanchoe_ui.server import create_app
from bean_disease.models.checkpoint import save_checkpoint
from kalanchoe_ai.color_model import ColorAwareMobileNetV3
from kalanchoe_ai.ood import fit_ood_statistics
from kalanchoe_ai.optical import (
    BrowserCameraFrameSource,
    FileUploadAcquisitionSource,
    HardwareCameraAdapter,
    OpticalPreprocessConfig,
    assess_optical_quality,
    calibrate_camera_intrinsics,
    calibrate_color_chart,
    calibrate_illumination_profile,
    calibrate_white_balance_neutral_card,
    hardware_compatibility_info,
    load_calibration_history,
    load_calibration_profile,
    preprocess_optical_image,
    reset_calibration_profile,
)


def _make_floral_scene(
    petal_rgb: tuple[int, int, int],
    bg_rgb: tuple[int, int, int] = (232, 232, 228),
    size: tuple[int, int] = (420, 420),
    seed: int = 11,
) -> Image.Image:
    """Create a realistic synthetic Kalanchoe blossom over green leaves and neutral background."""
    rng = np.random.default_rng(seed)
    w, h = size
    arr = np.zeros((h, w, 3), dtype=np.float32)
    arr[:, :] = np.array(bg_rgb, dtype=np.float32)

    yy, xx = np.ogrid[:h, :w]
    # Green foliage ring below/around flower
    leaf_mask = ((xx - w * 0.5) ** 2 + (yy - h * 0.65) ** 2) < (min(w, h) * 0.34) ** 2
    arr[leaf_mask] = np.array([48.0, 118.0, 52.0], dtype=np.float32)

    # Textured blossom cluster in upper-center
    cx, cy = w * 0.5, h * 0.42
    r_main = min(w, h) * 0.24
    blossom_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) < r_main**2
    petal_tex = rng.normal(0.0, 14.0, size=(h, w, 3))
    arr[blossom_mask] = np.clip(np.array(petal_rgb, dtype=np.float32) + petal_tex[blossom_mask], 0, 255)
    # Add fine petal-edge detail
    rings = (np.sin(xx * 0.35) * np.cos(yy * 0.35)) * 18.0
    arr[blossom_mask] = np.clip(arr[blossom_mask] + rings[blossom_mask, None], 0, 255)
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


def _pil_to_jpeg_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def test_acquisition_preserves_untouched_original_and_hardware_honesty(tmp_path: Path) -> None:
    img = _make_floral_scene((235, 50, 140), seed=5)
    raw = _pil_to_jpeg_bytes(img)

    up_src = FileUploadAcquisitionSource()
    assert up_src.is_available() is True
    rgb_u, rec_u = up_src.acquire_bytes(raw, "pink_specimen.jpg", tmp_path)
    assert rec_u.source_type == "upload"
    assert rec_u.original_path.is_file()
    assert rec_u.original_path.read_bytes() == raw
    assert rgb_u.size == (420, 420)

    cam_src = BrowserCameraFrameSource()
    assert cam_src.is_available() is True
    _, rec_c = cam_src.acquire_bytes(raw, "cam_frame.jpg", tmp_path)
    assert rec_c.source_type == "camera"
    assert rec_c.original_path.read_bytes() == raw
    assert rec_c.session_id != rec_u.session_id

    # Honest hardware compatibility: no physical microscope/camera driver claimed connected
    hw_adapter = HardwareCameraAdapter()
    assert hw_adapter.is_available() is False
    info = hardware_compatibility_info()
    assert info["future_hardware_extension"]["status"] == "not_connected_or_tested"
    assert len(info["operational_sources"]) == 2


def test_optical_preprocessing_preserves_color_fidelity_and_aspect_ratio() -> None:
    # White, Pink/Magenta, Yellow, Orange, Red synthetic blossoms
    palette = {
        "white": (242, 241, 238),
        "pink_magenta": (228, 52, 146),
        "yellow": (245, 215, 32),
        "orange": (242, 128, 24),
        "red": (218, 34, 34),
    }
    cfg = OpticalPreprocessConfig(resize_max_side=512, white_balance=True, brightness_norm=True, contrast_enhance=True, denoise=True)

    for name, rgb in palette.items():
        orig = _make_floral_scene(rgb, size=(800, 600), seed=len(name) + 10)
        res = preprocess_optical_image(orig, cfg)
        assert res.original_dimensions == (800, 600)
        # Aspect ratio preserved (4:3 -> 512x384)
        assert res.processed_dimensions == (512, 384)
        assert len(res.operations_log) >= 5
        assert res.color_fidelity["color_preserved"] is True, f"Color fidelity failed for {name}: {res.color_fidelity}"


def test_optical_quality_assessment_distinguishes_good_vs_degraded() -> None:
    sharp_flower = _make_floral_scene((226, 40, 40), size=(640, 640), seed=31)
    q_good = assess_optical_quality(sharp_flower)
    assert q_good["status"] in {"suitable", "suitable_with_limitations"}
    assert q_good["metrics"]["width"] == 640
    assert q_good["metrics"]["flower_visible"] is True
    assert q_good["can_proceed"] is True

    # Severely blurred + dark + tiny image -> insufficient
    bad_img = sharp_flower.resize((120, 120), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=6))
    dark_bad = Image.fromarray((np.asarray(bad_img, dtype=np.float32) * 0.15).astype(np.uint8), mode="RGB")
    q_bad = assess_optical_quality(dark_bad)
    assert q_bad["status"] == "insufficient"
    assert q_bad["score_pct"] < 45
    assert len(q_bad["issues"]) >= 2
    assert len(q_bad["recommendations"]) >= 2


def test_kalanchai_optical_api_end_to_end(tmp_path: Path) -> None:
    classes = ["orange", "pink_magenta", "red", "white", "yellow"]
    model = ColorAwareMobileNetV3(num_classes=len(classes), pretrained=False)
    rng = np.random.default_rng(17)
    fake_emb = rng.normal(size=(25, 576)).astype(np.float32)
    fake_emb /= np.linalg.norm(fake_emb, axis=1, keepdims=True)
    ood_stats = fit_ood_statistics(fake_emb, np.array([i % len(classes) for i in range(25)]), classes)

    ckpt_path = tmp_path / "best.pt"
    save_checkpoint(
        ckpt_path,
        {
            "arch": "color_aware_mobilenet_v3_small",
            "task_type": "multilabel",
            "state_dict": model.state_dict(),
            "classes": classes,
            "class_thresholds": {c: 0.48 for c in classes},
            "epoch": 2,
            "ood_stats": ood_stats,
            "use_flower_roi": True,
        },
    )

    app = create_app(
        checkpoint_path=ckpt_path,
        mapping_path=ROOT / "configs" / "kalanchoe_mapping.json",
        data_root=tmp_path / "dataset",
        staging_dir=tmp_path / "staging",
        metadata_csv=tmp_path / "metadata.csv",
        eval_report_path=tmp_path / "eval.json",
        yolo_root=tmp_path / "yolo",
        optical_sessions_dir=tmp_path / "optical_sessions",
        calibration_dir=tmp_path / "optical_calibration",
    )

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Official FloriIA rebranding on UI and /api/status
            r_home = await client.get("/")
            assert r_home.status_code == 200
            assert "FloriIA" in r_home.text
            assert "KalanchAI" not in r_home.text
            assert "Kalanchoe AI" not in r_home.text
            assert "Floral Analysis" in r_home.text
            assert 'id="tab-optical"' not in r_home.text
            assert 'id="btnModeCamera"' in r_home.text
            assert 'id="optCalibrationPanel"' in r_home.text
            assert 'id="btnLangSwitch"' in r_home.text

            for asset in ("/static/i18n/pt-BR.js", "/static/i18n/en-US.js", "/static/i18n/i18n.js"):
                r_asset = await client.get(asset)
                assert r_asset.status_code == 200, f"Failed to serve {asset}"

            r_status = await client.get("/api/status")
            assert r_status.status_code == 200
            st = r_status.json()
            assert st["app_title"] == "FloriIA"
            assert "hardware_compatibility" in st

            # 2. Optical Hardware endpoint
            r_hw = await client.get("/api/optical/hardware")
            assert r_hw.status_code == 200
            assert r_hw.json()["future_hardware_extension"]["status"] == "not_connected_or_tested"

            # 3. Optical Prepare (camera source)
            raw_bytes = _pil_to_jpeg_bytes(_make_floral_scene((220, 38, 38), size=(560, 420), seed=7))
            r_prep = await client.post(
                "/api/optical/prepare",
                files={"file": ("cam_red.jpg", raw_bytes, "image/jpeg")},
                data={
                    "source_type": "camera",
                    "white_balance": "true",
                    "brightness_norm": "true",
                    "contrast_enhance": "true",
                    "denoise": "true",
                },
            )
            assert r_prep.status_code == 200
            prep = r_prep.json()
            sid = prep["session_id"]
            assert prep["acquisition"]["source_type"] == "camera"
            assert Path(prep["acquisition"]["original_path"]).read_bytes() == raw_bytes
            assert Path(prep["processed_path"]).is_file()
            assert prep["preprocessing"]["color_fidelity"]["color_preserved"] is True
            assert prep["quality"]["status"] in {"suitable", "suitable_with_limitations", "insufficient"}

            # 4. Optical Reprocess (toggle white_balance off on preserved original)
            r_re = await client.post(
                f"/api/optical/reprocess/{sid}",
                data={"white_balance": "false", "brightness_norm": "true", "contrast_enhance": "false", "denoise": "false"},
            )
            assert r_re.status_code == 200
            assert r_re.json()["status"] == "reprocessed"

            # 5. Forward Approved Optical Session -> KalanchAI Flower-First Analysis + Traceability
            r_an = await client.post(f"/api/optical/analyze/{sid}", data={"use_processed": "true"})
            assert r_an.status_code == 200
            an = r_an.json()
            assert "optical_context" in an
            assert an["optical_context"]["session_id"] == sid
            assert an["optical_context"]["source_type"] == "camera"
            assert "trace_record_path" in an["optical_context"]
            assert Path(an["optical_context"]["trace_record_path"]).is_file()
            assert "color_summary" in an
            assert "flower_counting" in an

            # 6. Verify persistent traceable analyses endpoint + Calibration API lifecycle
            r_tr = await client.get("/api/optical/analyses")
            assert r_tr.status_code == 200
            assert len(r_tr.json()["items"]) == 1

            r_cal0 = await client.get("/api/optical/calibration")
            assert r_cal0.status_code == 200
            assert r_cal0.json()["active_profile"]["overall_status"] == "uncalibrated"

            warm_card = _pil_to_jpeg_bytes(
                Image.fromarray(np.full((240, 320, 3), [220, 198, 174], dtype=np.uint8), mode="RGB")
            )
            r_wb = await client.post(
                "/api/optical/calibration/white-balance",
                files={"file": ("gray_card.jpg", warm_card, "image/jpeg")},
                data={"mode": "neutral_card"},
            )
            assert r_wb.status_code == 200
            assert r_wb.json()["active_profile"]["white_balance_color"]["calibrated"] is True
            assert r_wb.json()["active_profile"]["overall_status"] == "partially_calibrated"

            r_ill = await client.post(
                "/api/optical/calibration/illumination",
                files={"file": ("illum.jpg", warm_card, "image/jpeg")},
            )
            assert r_ill.status_code == 200
            assert r_ill.json()["active_profile"]["illumination"]["calibrated"] is True
            assert r_ill.json()["active_profile"]["overall_status"] == "calibrated"

            r_rst = await client.post("/api/optical/calibration/reset")
            assert r_rst.status_code == 200
            assert r_rst.json()["active_profile"]["overall_status"] == "uncalibrated"

            # 7. Dynamic dataset counters: original vs augmented totals, deduplication & unclassified
            ds_root = tmp_path / "dataset"
            aug_train = tmp_path / "augmented" / "train"
            (ds_root / "white").mkdir(parents=True, exist_ok=True)
            (ds_root / "red").mkdir(parents=True, exist_ok=True)
            (ds_root / "unknown_bucket").mkdir(parents=True, exist_ok=True)
            (aug_train / "white").mkdir(parents=True, exist_ok=True)
            (aug_train / "red").mkdir(parents=True, exist_ok=True)
            img_w = _pil_to_jpeg_bytes(_make_floral_scene((240, 240, 238), seed=41))
            img_r = _pil_to_jpeg_bytes(_make_floral_scene((220, 35, 35), seed=42))
            img_u = _pil_to_jpeg_bytes(_make_floral_scene((180, 180, 180), seed=43))
            img_w_aug1 = _pil_to_jpeg_bytes(_make_floral_scene((236, 236, 234), seed=51))
            img_w_aug2 = _pil_to_jpeg_bytes(_make_floral_scene((234, 234, 232), seed=52))
            img_r_aug1 = _pil_to_jpeg_bytes(_make_floral_scene((212, 38, 38), seed=53))
            (ds_root / "white" / "w1.jpg").write_bytes(img_w)
            (ds_root / "white" / "w1_dup.jpg").write_bytes(img_w)  # exact duplicate -> must NOT double count
            (ds_root / "red" / "r1.jpg").write_bytes(img_r)
            (ds_root / "unknown_bucket" / "u1.jpg").write_bytes(img_u)
            (aug_train / "white" / "w1_aug1.jpg").write_bytes(img_w_aug1)
            (aug_train / "white" / "w1_aug2.jpg").write_bytes(img_w_aug2)
            (aug_train / "red" / "r1_aug1.jpg").write_bytes(img_r_aug1)

            r_ds = await client.get("/api/dataset/summary")
            assert r_ds.status_code == 200
            ds = r_ds.json()
            assert ds["counts_by_class"]["white"] == 1
            assert ds["counts_by_class"]["red"] == 1
            assert ds["augmented_by_class"]["white"] == 2
            assert ds["augmented_by_class"]["red"] == 1
            assert ds["total_by_class"]["white"] == 3
            assert ds["total_by_class"]["red"] == 2
            assert ds["unclassified_count"] == 1
            assert ds["duplicates_excluded"] == 1
            assert ds["original_images"] == 3
            assert ds["augmented_images"] == 3
            assert ds["total_images_with_augmentation"] == 6
            assert ds["total_images"] == 3
            assert 'id="proxyMappingBar"' in r_home.text
            assert 'id="datasetSummaryCard"' in r_home.text
            assert "floriia-symbol-badge.png" in r_home.text
            assert "floriia-wordmark-light.png" in r_home.text
            assert "floriia-wordmark-dark.png" in r_home.text

            # 8. Official FloriIA brand assets & favicon routes serve HTTP 200
            for asset_url in (
                "/favicon.ico",
                "/static/assets/favicon.png",
                "/static/assets/floriia-symbol-badge.png",
                "/static/assets/floriia-wordmark-light.png",
                "/static/assets/floriia-wordmark-dark.png",
            ):
                r_asset = await client.get(asset_url)
                assert r_asset.status_code == 200, f"Brand asset failed: {asset_url}"
                assert len(r_asset.content) > 500

    asyncio.run(_run())


def test_production_dataset_verified_counts_and_plantnet_expansion() -> None:
    """Verify real on-disk KalanchAI dataset preserves 169 baseline + Pl@ntNet expansion with zero duplication."""
    from app.kalanchoe_ui.server import _compute_live_dataset_summary
    from src.kalanchoe_ai.mapping import KalanchoeMapping
    from src.kalanchoe_ai.plantnet import build_sorted_flower_pool

    # 1. Verify per-image license validation & observation deduplication unit logic
    mock_species = {
        "images": {
            "flower": [
                {"id": "a1", "o": "https://example.org/a1.jpg", "author": "Alice", "license": "cc-by-sa", "observationId": "obs1", "plus": {"count": 5}},
                {"id": "a2", "o": "https://example.org/a2.jpg", "author": "Alice", "license": "cc-by-sa", "observationId": "obs1", "plus": {"count": 4}},
                {"id": "b1", "o": "https://example.org/b1.jpg", "author": "Bob", "license": "cc-by", "observationId": "obs2", "plus": {"count": 3}},
                {"id": "c1", "o": "https://example.org/c1.jpg", "author": "Carol", "license": "cc-by-nc", "observationId": "obs3", "plus": {"count": 8}},
                {"id": "d1", "o": "https://example.org/d1.jpg", "author": "Dan", "license": "cc-by-nc-sa", "observationId": "obs4", "plus": {"count": 2}},
            ]
        }
    }
    permitted, restricted, lic_counts = build_sorted_flower_pool(mock_species)
    assert len(permitted) == 2  # obs1 deduplicated to 1 + obs2
    assert len(restricted) == 2  # cc-by-nc and cc-by-nc-sa excluded from ML training pool
    assert lic_counts["cc-by-nc"] == 1

    ds_dir = ROOT / "data" / "kalanchoe" / "dataset"
    aug_dir = ROOT / "data" / "kalanchoe" / "augmented"
    if not ds_dir.exists() or not (aug_dir / "train").exists():
        return

    mapping = KalanchoeMapping.load(ROOT / "configs" / "kalanchoe_mapping.json")
    summary = _compute_live_dataset_summary(ds_dir, mapping, aug_root=aug_dir)
    assert summary["baseline_reference"] == {"original_images": 169, "total_images_with_augmentation": 515}
    assert summary["baseline_original_images"] == 169
    assert summary["plantnet_imported_images"] >= 6400
    assert summary["gbif_imported_images"] >= 3
    assert summary["user_submitted_images"] >= 170
    assert (
        summary["original_images"]
        == summary["baseline_original_images"]
        + summary["plantnet_imported_images"]
        + summary["gbif_imported_images"]
        + summary["user_submitted_images"]
    )
    assert summary["original_images"] + summary["augmented_images"] == summary["total_images_with_augmentation"]
    assert summary["duplicates_excluded"] == 0
    assert summary["pending_review_count"] == 0
    assert summary["rejected_count"] > 0
    # Verify all 5 core flower color classes exceed 2,000 valid samples (especially orange & red)
    for core_cls in ("white", "pink_magenta", "yellow", "orange", "red"):
        assert summary["total_by_class"][core_cls] >= 2000, f"{core_cls} below 2000: {summary['total_by_class']}"
    assert summary["total_by_class"]["red"] >= 2050


def test_bilingual_i18n_completeness_and_parity() -> None:
    """Verify 100% key parity between pt-BR & en-US dictionaries and all HTML/JS i18n keys."""
    import re

    static_dir = ROOT / "app" / "kalanchoe_ui" / "static"
    pt_src = (static_dir / "i18n" / "pt-BR.js").read_text(encoding="utf-8")
    en_src = (static_dir / "i18n" / "en-US.js").read_text(encoding="utf-8")
    engine_src = (static_dir / "i18n" / "i18n.js").read_text(encoding="utf-8")
    html_src = (static_dir / "index.html").read_text(encoding="utf-8")
    js_src = (static_dir / "app.js").read_text(encoding="utf-8")

    # 1. Required default language, persistence, and exact button labels
    assert 'DEFAULT_LANG = "pt-BR"' in engine_src
    assert "localStorage" in engine_src
    assert "🇧🇷 Português" in pt_src
    assert "🇺🇸 English" in en_src
    assert 'id="btnLangSwitch"' in html_src

    # 2. Extract section.key pairs from both dictionaries
    def _extract_keys(source: str) -> set[str]:
        keys: set[str] = set()
        current_section: str | None = None
        for line in source.splitlines():
            sec_m = re.match(r"^\s{2}([a-zA-Z0-9_]+):\s*\{\s*$", line)
            if sec_m:
                current_section = sec_m.group(1)
                continue
            if re.match(r"^\s{2}\},?\s*$", line):
                current_section = None
                continue
            if current_section:
                key_m = re.match(r"^\s{4}([a-zA-Z0-9_]+):", line)
                if key_m:
                    keys.add(f"{current_section}.{key_m.group(1)}")
        return keys

    pt_keys = _extract_keys(pt_src)
    en_keys = _extract_keys(en_src)
    assert len(pt_keys) >= 180, f"Unexpectedly few i18n keys: {len(pt_keys)}"
    assert pt_keys == en_keys, (
        f"i18n key mismatch! Only in pt-BR: {sorted(pt_keys - en_keys)} | "
        f"Only in en-US: {sorted(en_keys - pt_keys)}"
    )

    # 3. Verify every data-i18n* attribute in index.html exists in both dictionaries
    html_refs = set(re.findall(r'data-i18n(?:-[a-z]+)?="([a-zA-Z0-9_]+\.[a-zA-Z0-9_]+)"', html_src))
    assert len(html_refs) >= 80
    missing_html = sorted(html_refs - pt_keys)
    assert not missing_html, f"Missing HTML i18n keys: {missing_html}"

    # 4. Verify every static t("section.key") reference in app.js exists in both dictionaries
    js_refs = set(re.findall(r'\bt\(\s*"([a-zA-Z0-9_]+\.[a-zA-Z0-9_]+)"', js_src))
    js_refs |= set(re.findall(r'"((?:optical|history)\.[a-zA-Z0-9_]+)"', js_src))
    missing_js = sorted(js_refs - pt_keys)
    assert not missing_js, f"Missing JS i18n keys: {missing_js}"


def test_optical_calibration_system_and_honest_rejection(tmp_path: Path) -> None:
    """Validate camera intrinsics, neutral card WB, 6-patch chart, illumination flat-field, and honest rejections."""
    # Starts strictly uncalibrated
    p0 = load_calibration_profile(tmp_path, "cam_test")
    assert p0["overall_status"] == "uncalibrated"

    # 1. Neutral card WB calibration succeeds on warm neutral card, rejects saturated colored object
    warm_card = Image.fromarray(np.full((240, 320, 3), [220, 198, 172], dtype=np.uint8), mode="RGB")
    p_wb = calibrate_white_balance_neutral_card(warm_card, tmp_path, camera_id="cam_test")
    assert p_wb["white_balance_color"]["calibrated"] is True
    assert p_wb["white_balance_color"]["validation"]["after_delta_ab"] < 2.0

    colored_obj = Image.fromarray(np.full((240, 320, 3), [230, 30, 120], dtype=np.uint8), mode="RGB")
    p_bad_wb = calibrate_white_balance_neutral_card(colored_obj, tmp_path, camera_id="cam_bad")
    assert p_bad_wb["white_balance_color"]["calibrated"] is False
    assert p_bad_wb["overall_status"] == "uncalibrated"

    # 2. 6-patch color reference chart reduces CIELAB error
    chart = np.zeros((200, 600, 3), dtype=np.float32)
    ref = np.array(
        [[0.92, 0.92, 0.92], [0.48, 0.48, 0.48], [0.75, 0.20, 0.22], [0.90, 0.78, 0.18], [0.24, 0.58, 0.28], [0.18, 0.34, 0.68]],
        dtype=np.float32,
    )
    for idx in range(6):
        chart[:, idx * 100 : (idx + 1) * 100, :] = np.clip(ref[idx] * np.array([0.92, 0.98, 1.08]), 0.0, 1.0)
    p_ch = calibrate_color_chart(Image.fromarray((chart * 255).astype(np.uint8), mode="RGB"), tmp_path, camera_id="cam_chart")
    assert p_ch["white_balance_color"]["calibrated"] is True
    assert p_ch["white_balance_color"]["validation"]["after_delta_ab"] < p_ch["white_balance_color"]["validation"]["before_delta_ab"]

    # 3. Illumination uniformity calibration improves gradient lighting
    yy, xx = np.mgrid[0:240, 0:320].astype(np.float32)
    grad = 0.35 + 0.45 * (1.0 - xx / 320.0)
    grad_img = Image.fromarray(np.clip(np.stack([grad, grad, grad], axis=-1) * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    p_ill = calibrate_illumination_profile(grad_img, tmp_path, camera_id="cam_test")
    assert p_ill["illumination"]["calibrated"] is True
    assert p_ill["illumination"]["validation"]["after_uniformity"] > p_ill["illumination"]["validation"]["before_uniformity"]
    assert p_ill["overall_status"] == "calibrated"

    # 4. Checkerboard intrinsic calibration validates real checkerboard & rejects floral scene
    board = (((yy // 32) + (xx // 32)) % 2 == 0).astype(np.float32) * 230.0 + 15.0
    cb_img = Image.fromarray(np.stack([board, board, board], axis=-1).astype(np.uint8), mode="RGB")
    p_cb = calibrate_camera_intrinsics(cb_img, tmp_path, camera_id="cam_test")
    assert p_cb["camera_intrinsics"]["calibrated"] is True
    assert p_cb["camera_intrinsics"]["validation"]["corners_found"] >= 12

    floral = _make_floral_scene((220, 40, 40), size=(320, 240), seed=99)
    p_non_cb = calibrate_camera_intrinsics(floral, tmp_path, camera_id="cam_non_cb")
    assert p_non_cb["camera_intrinsics"]["calibrated"] is False

    # 5. History persisted & reset works cleanly
    hist = load_calibration_history(tmp_path)
    assert len(hist) >= 4
    p_rst = reset_calibration_profile(tmp_path, camera_id="cam_test")
    assert p_rst["overall_status"] == "uncalibrated"


def test_gbif_red_license_taxonomy_and_petal_classification() -> None:
    """Validate GBIF per-image license audit, accepted-name purity, and red petal sub-bucketing."""
    from kalanchoe_ai.gbif import (
        classify_gbif_red_petal_candidate,
        is_accepted_kalanchoe_blossfeldiana,
        normalize_gbif_license,
    )

    # 1. Strict accepted scientific name check
    assert is_accepted_kalanchoe_blossfeldiana("Kalanchoe blossfeldiana Poelln.") is True
    assert is_accepted_kalanchoe_blossfeldiana("Kalanchoe globulifera var. coccinea H.Perrier") is False
    assert is_accepted_kalanchoe_blossfeldiana("Kalanchoe coccinea (H.Perrier) Boiteau") is False
    assert is_accepted_kalanchoe_blossfeldiana("Kalanchoe daigremontiana") is False

    # 2. Individual per-image license normalization (strict commercial-safe default)
    assert normalize_gbif_license("http://creativecommons.org/licenses/by/4.0/")["status"] == "permitted"
    assert normalize_gbif_license("http://creativecommons.org/publicdomain/zero/1.0/")["status"] == "permitted"
    assert normalize_gbif_license("http://creativecommons.org/licenses/by-sa/4.0/")["status"] == "permitted"
    nc = normalize_gbif_license("http://creativecommons.org/licenses/by-nc/4.0/", allow_non_commercial=False)
    assert nc["status"] == "pending_license"
    assert nc["commercial_use_allowed"] is False
    assert normalize_gbif_license("http://creativecommons.org/licenses/by-nc/4.0/", allow_non_commercial=True)["status"] == "permitted"
    assert normalize_gbif_license("Usage Conditions Apply")["status"] == "pending_license"
    assert normalize_gbif_license("Copyright by the creator. See details.")["status"] == "restricted_copyright"
    assert normalize_gbif_license("", "")["status"] == "pending_license"

    # 3. Petal-only red vs dark-red vs crimson vs red-orange vs non-red classification
    f_red, _ = classify_gbif_red_petal_candidate(
        petal_stats={"petal_lab_l": 48.0, "petal_lab_a": 46.0, "petal_lab_b": 28.0, "petal_hue_ab_deg": 31.3, "petal_hsv_h_deg": 5.0, "petal_hsv_s": 0.72, "petal_hsv_v": 0.80, "red_pixel_fraction": 0.92},
        cnn_probs={"red": 0.96, "orange": 0.05, "pink_magenta": 0.02, "yellow": 0.01, "white": 0.01},
        detector_main_color="red",
        detector_color_shares={"red": 1.0},
        avg_verifier_prob=0.96,
    )
    assert f_red == "red_flowers"

    f_dark, _ = classify_gbif_red_petal_candidate(
        petal_stats={"petal_lab_l": 33.5, "petal_lab_a": 35.0, "petal_lab_b": 18.0, "petal_hue_ab_deg": 27.2, "petal_hsv_h_deg": 3.5, "petal_hsv_s": 0.68, "petal_hsv_v": 0.48, "red_pixel_fraction": 0.75},
        cnn_probs={"red": 0.82, "orange": 0.04, "pink_magenta": 0.08, "yellow": 0.01, "white": 0.01},
        detector_main_color="red",
        detector_color_shares={"red": 1.0},
        avg_verifier_prob=0.94,
    )
    assert f_dark == "dark_red_flowers"

    f_crim, _ = classify_gbif_red_petal_candidate(
        petal_stats={"petal_lab_l": 42.0, "petal_lab_a": 48.0, "petal_lab_b": 6.0, "petal_hue_ab_deg": 7.1, "petal_hsv_h_deg": 354.0, "petal_hsv_s": 0.75, "petal_hsv_v": 0.68, "red_pixel_fraction": 0.86},
        cnn_probs={"red": 0.88, "orange": 0.02, "pink_magenta": 0.14, "yellow": 0.01, "white": 0.01},
        detector_main_color="red",
        detector_color_shares={"red": 1.0},
        avg_verifier_prob=0.95,
    )
    assert f_crim == "crimson_flowers"

    f_ro, _ = classify_gbif_red_petal_candidate(
        petal_stats={"petal_lab_l": 53.0, "petal_lab_a": 42.0, "petal_lab_b": 44.0, "petal_hue_ab_deg": 46.3, "petal_hsv_h_deg": 18.5, "petal_hsv_s": 0.78, "petal_hsv_v": 0.88, "red_pixel_fraction": 0.55},
        cnn_probs={"red": 0.72, "orange": 0.52, "pink_magenta": 0.02, "yellow": 0.03, "white": 0.01},
        detector_main_color="red",
        detector_color_shares={"red": 0.65, "orange": 0.35},
        avg_verifier_prob=0.93,
    )
    assert f_ro == "red_orange_pending"

    f_ora, _ = classify_gbif_red_petal_candidate(
        petal_stats={"petal_lab_l": 58.0, "petal_lab_a": 39.0, "petal_lab_b": 52.0, "petal_hue_ab_deg": 53.1, "petal_hsv_h_deg": 23.0, "petal_hsv_s": 0.83, "petal_hsv_v": 0.90, "red_pixel_fraction": 0.20},
        cnn_probs={"red": 0.07, "orange": 0.99, "pink_magenta": 0.01, "yellow": 0.05, "white": 0.01},
        detector_main_color="orange",
        detector_color_shares={"orange": 1.0},
        avg_verifier_prob=0.98,
    )
    assert f_ora == "rejected"

    f_pnk, _ = classify_gbif_red_petal_candidate(
        petal_stats={"petal_lab_l": 46.0, "petal_lab_a": 41.0, "petal_lab_b": 14.0, "petal_hue_ab_deg": 18.8, "petal_hsv_h_deg": 352.0, "petal_hsv_s": 0.70, "petal_hsv_v": 0.64, "red_pixel_fraction": 0.40},
        cnn_probs={"red": 0.33, "orange": 0.02, "pink_magenta": 0.68, "yellow": 0.01, "white": 0.02},
        detector_main_color="pink_magenta",
        detector_color_shares={"pink_magenta": 1.0},
        avg_verifier_prob=0.92,
    )
    assert f_pnk == "rejected"
