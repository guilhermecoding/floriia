"""Prepare official KalanchAI web branding assets directly from the supplied official reference images.

Preserves exact proportions, geometry, petal colors, circular arcs, corner brackets,
and wordmark lettering without redrawing or distorting either mark.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

WORDMARK_SRC = Path(
    r"C:\Users\Daniel Vito\.gemini\antigravity\brain\d1a4fa2d-677b-4246-9fac-20415acf899f\.user_uploaded\media_1796863910170_a5d22336.jpg"
)
SYMBOL_SRC = Path(
    r"C:\Users\Daniel Vito\.gemini\antigravity\brain\d1a4fa2d-677b-4246-9fac-20415acf899f\.user_uploaded\media_1796863923053_a6ab6bb3.jpg"
)
OUT_DIR = Path(
    r"C:\Users\Daniel Vito\.gemini\antigravity\scratch\gepit-bean-disease-ai\app\kalanchoe_ui\static\assets"
)


def _crop_to_content(rgba: Image.Image, pad: int = 8) -> Image.Image:
    arr = np.asarray(rgba)
    alpha = arr[:, :, 3]
    ys, xs = np.nonzero(alpha > 12)
    if len(xs) == 0:
        return rgba
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(rgba.width, int(xs.max()) + 1 + pad)
    y1 = min(rgba.height, int(ys.max()) + 1 + pad)
    return rgba.crop((x0, y0, x1, y1))


def build_wordmarks() -> None:
    im = Image.open(WORDMARK_SRC).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)

    # Anti-aliased matting against pure white paper background (#FFFFFF)
    # Distance from white gives clean alpha; pure paper pixels (>=248) become fully transparent.
    min_c = arr.min(axis=2)
    dist_from_white = 255.0 - min_c
    alpha = np.clip((dist_from_white - 10.0) / 110.0, 0.0, 1.0)
    # Sharpen interior ink pixels to full opacity while preserving smooth anti-aliased edges
    alpha = np.where(min_c < 200.0, np.clip((255.0 - min_c) / 55.0, 0.0, 1.0), alpha)

    # Un-premultiply foreground color from white background to eliminate any white fringe
    safe_a = np.maximum(alpha, 1e-3)[:, :, None]
    fg_light = np.clip((arr - 255.0 * (1.0 - alpha[:, :, None])) / safe_a, 0.0, 255.0)
    fg_light = np.where(alpha[:, :, None] < 0.02, 0.0, fg_light)

    light_rgba = np.dstack([fg_light, alpha * 255.0]).astype(np.uint8)
    light_im = _crop_to_content(Image.fromarray(light_rgba, mode="RGBA"), pad=6)
    light_im.save(OUT_DIR / "kalanchai-wordmark-light.png", format="PNG", optimize=True)

    # Dark-mode variant: preserve exact pixel geometry and vibrant bright-green "AI"
    # while lifting ONLY dark botanical green "Kalanch" pixels to crisp mint-white (#E8F5EE)
    fg_dark = fg_light.copy()
    r, g, b = fg_light[:, :, 0], fg_light[:, :, 1], fg_light[:, :, 2]
    # Bright green "AI" has high G (> 130) & moderate R (> 45); dark green "Kalanch" has G <= 125
    is_dark_green_ink = (alpha > 0.05) & (g <= 130.0)
    is_bright_green_ink = (alpha > 0.05) & (g > 130.0)

    fg_dark[is_dark_green_ink] = np.array([232.0, 245.0, 238.0], dtype=np.float32)
    # Slightly brighten the green "AI" for crisp contrast on dark graphite backgrounds
    fg_dark[is_bright_green_ink] = np.clip(fg_light[is_bright_green_ink] * np.array([1.05, 1.12, 1.05]), 0.0, 255.0)

    dark_rgba = np.dstack([fg_dark, alpha * 255.0]).astype(np.uint8)
    dark_im = _crop_to_content(Image.fromarray(dark_rgba, mode="RGBA"), pad=6)
    dark_im.save(OUT_DIR / "kalanchai-wordmark-dark.png", format="PNG", optimize=True)
    print(f"Saved wordmarks: light={light_im.size}, dark={dark_im.size}")


def build_symbols() -> None:
    im = Image.open(SYMBOL_SRC).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    h, w = arr.shape[:2]

    # Locate the exact bounding box of the non-white symbol (brackets, arcs, and all 5 petals)
    # Paper background is near-pure white (min_c >= 250, max-min <= 5); warm-white top petal is slightly warmer (#F5EFE9)
    dist_paper = np.linalg.norm(arr - 255.0, axis=2)
    content = dist_paper > 7.5
    ys, xs = np.nonzero(content)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    # Keep strict 1:1 square aspect ratio centered on the symbol (NEVER stretch!)
    side = max(x1 - x0 + 1, y1 - y0 + 1)
    pad = int(round(side * 0.08))
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    half = side / 2.0 + pad
    sq_box = (
        max(0, int(round(cx - half))),
        max(0, int(round(cy - half))),
        min(w, int(round(cx + half))),
        min(h, int(round(cy + half))),
    )
    sq_rgb = im.crop(sq_box).resize((512, 512), Image.Resampling.LANCZOS)

    # 1. Official rounded-tile icon badge (white surface preserves the warm-white top petal with 100% fidelity in BOTH light & dark themes!)
    badge = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    mask = Image.new("L", (512, 512), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle([0, 0, 511, 511], radius=108, fill=255)
    badge.paste(sq_rgb.convert("RGBA"), (0, 0), mask)
    badge.save(OUT_DIR / "kalanchai-symbol-badge.png", format="PNG", optimize=True)

    # 2. Transparent-outer symbol PNG (flood-filled strictly from the outer border so the warm-white top petal stays opaque!)
    s_arr = np.asarray(sq_rgb, dtype=np.float32)
    # Outer white paper mask: very close to pure white (R,G,B >= 249)
    paper_like = (s_arr[:, :, 0] >= 249) & (s_arr[:, :, 1] >= 249) & (s_arr[:, :, 2] >= 249)
    labeled, _ = ndimage.label(paper_like)
    border_labels = set(np.unique(labeled[0, :])) | set(np.unique(labeled[-1, :])) | set(np.unique(labeled[:, 0])) | set(np.unique(labeled[:, -1]))
    border_labels.discard(0)
    outer_bg = np.isin(labeled, list(border_labels))
    # Smooth 1px edge feathering on the outer paper boundary only
    alpha = np.where(outer_bg, 0.0, 255.0).astype(np.float32)
    alpha = ndimage.gaussian_filter(alpha, sigma=0.6)
    alpha = np.where(outer_bg, np.minimum(alpha, 90.0), np.maximum(alpha, 240.0))
    sym_rgba = np.dstack([s_arr, np.clip(alpha, 0, 255)]).astype(np.uint8)
    Image.fromarray(sym_rgba, mode="RGBA").save(OUT_DIR / "kalanchai-symbol.png", format="PNG", optimize=True)

    # 3. Crisp Favicons (PNG + multi-size ICO)
    fav64 = badge.resize((64, 64), Image.Resampling.LANCZOS)
    fav64.save(OUT_DIR / "favicon.png", format="PNG", optimize=True)
    badge.save(OUT_DIR / "favicon.ico", format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64)])
    print("Saved official symbols & favicons in", OUT_DIR)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_wordmarks()
    build_symbols()


if __name__ == "__main__":
    main()
