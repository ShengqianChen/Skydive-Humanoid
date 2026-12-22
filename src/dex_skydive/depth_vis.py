"""Pixel-aligned metric Z-depth visualization (Turbo colormap + cm colorbar) and 16-bit PNG encoding.

Shared by BOTH MuJoCo (8765) and NVIDIA Isaac Lab RTX (8766) onboard RGB-D cameras
(ego head camera + left wrist camera + right wrist camera).
"""
from __future__ import annotations

import io
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@lru_cache(maxsize=1)
def _turbo_lut_inv() -> np.ndarray:
    """256x3 uint8 inverted Turbo colormap LUT (0=Near/Warm Red-Orange -> 255=Far/Deep Blue)."""
    # Google Anton Mikhailov Turbo polynomial (near=1.0 warm red/orange, far=0.0 deep blue)
    x = np.linspace(1.0, 0.0, 256, dtype=np.float64)
    r = np.clip(0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943)))), 0.0, 1.0)
    g = np.clip(0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604)))), 0.0, 1.0)
    b = np.clip(0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973)))), 0.0, 1.0)
    return np.round(np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


@lru_cache(maxsize=4)
def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def colorize_depth_m(
    depth_m: np.ndarray,
    near_m: float,
    far_m: float,
    draw_legend: bool = True,
) -> np.ndarray:
    """Convert metric Z-depth (H, W) in meters to a pixel-aligned RGB uint8 image with cm legend.

    Uses a FIXED physical range [near_m, far_m] (never auto-rescaled per frame!) so color
    corresponds consistently to absolute distance across frames.
    """
    d = np.asarray(depth_m, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    h, w = d.shape
    valid = np.isfinite(d) & (d > 1e-4) & (d < far_m * 4.0)

    span = max(float(far_m - near_m), 1e-4)
    norm = np.clip((np.where(valid, d, float(near_m)) - float(near_m)) / span, 0.0, 1.0)
    idx = np.round(norm * 255.0).astype(np.uint8)

    lut = _turbo_lut_inv()
    rgb = lut[idx]
    rgb[~valid] = (18, 22, 30)

    if not draw_legend or w < 160 or h < 120:
        return rgb

    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)

    bar_w = max(84, min(150, int(w * 0.28)))
    bar_h = max(8, min(12, int(h * 0.025)))
    pad = max(6, int(w * 0.015))
    font_sz = max(10, min(14, int(h * 0.032)))
    font = _load_font(font_sz)

    near_txt = f"{int(round(near_m * 100))}cm"
    far_txt = f"{int(round(far_m * 100))}cm"
    # Center-pixel depth readout for quick visual distance sanity check
    center_d = float(d[h // 2, w // 2])
    center_txt = f"C:{center_d * 100:.1f}cm" if (np.isfinite(center_d) and 0.005 < center_d < 9.9) else "C:--"

    box_w = bar_w + 16
    box_h = bar_h + font_sz + 16
    x0 = w - box_w - pad
    y0 = h - box_h - pad
    draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=5, fill=(13, 17, 23))

    # Paint exact matching gradient strip inside legend box
    bx0, by0 = x0 + 8, y0 + 6
    grad_idx = np.linspace(0, 255, bar_w).astype(np.uint8)
    grad_strip = np.broadcast_to(lut[grad_idx][None, :, :], (bar_h, bar_w, 3)).copy()
    img.paste(Image.fromarray(grad_strip), (bx0, by0))
    draw.rectangle([bx0, by0, bx0 + bar_w - 1, by0 + bar_h - 1], outline=(85, 96, 112))

    ty = by0 + bar_h + 3
    draw.text((bx0, ty), near_txt, fill=(255, 190, 140), font=font)
    far_bb = draw.textbbox((0, 0), far_txt, font=font)
    far_w = far_bb[2] - far_bb[0]
    draw.text((bx0 + bar_w - far_w, ty), far_txt, fill=(140, 195, 255), font=font)

    # Subtle center crosshair + small bottom-left center-distance pill
    cx, cy = w // 2, h // 2
    arm = max(4, min(7, int(min(w, h) * 0.015)))
    draw.line([(cx - arm, cy), (cx + arm, cy)], fill=(255, 255, 255), width=1)
    draw.line([(cx, cy - arm), (cx, cy + arm)], fill=(255, 255, 255), width=1)

    cbb = draw.textbbox((0, 0), center_txt, font=font)
    cw, ch = cbb[2] - cbb[0], cbb[3] - cbb[1]
    draw.rounded_rectangle([pad, h - ch - pad - 8, pad + cw + 12, h - pad], radius=4, fill=(13, 17, 23))
    draw.text((pad + 6, h - ch - pad - 5), center_txt, fill=(235, 244, 255), font=font)

    return np.asarray(img)


def encode_depth_png16(depth_m: np.ndarray) -> bytes:
    """Encode metric Z-depth (meters) as lossless 16-bit PNG in integer millimeters (0 = invalid)."""
    d = np.asarray(depth_m, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    valid = np.isfinite(d) & (d > 0.0)
    mm = np.zeros(d.shape, dtype=np.uint16)
    mm[valid] = np.clip(np.round(d[valid] * 1000.0), 1, 65535).astype(np.uint16)
    buf = io.BytesIO()
    Image.fromarray(mm).save(buf, format="PNG")
    return buf.getvalue()


@lru_cache(maxsize=4)
def _load_cjk_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for p in (
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/PingFang.ttc",
    ):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def compose_rgbd_sheet(
    rgb_imgs: dict[str, Image.Image],
    depth_imgs: dict[str, Image.Image],
    active_side: str = "right",
    quality: int = 82,
) -> bytes:
    """Compose a synchronized 3x2 onboard RGB-D sheet (Left col = RGB, Right col = Aligned Depth)."""
    sample = rgb_imgs["ego"]
    w, h = sample.size
    gap = 4
    canvas = Image.new("RGB", (w * 2 + gap, h * 3 + gap * 2), (14, 18, 24))
    draw = ImageDraw.Draw(canvas)
    font = _load_cjk_font(16 if w >= 520 else 12)
    pad_h = 28 if w >= 520 else 22

    from .robot import DEPTH_RANGE_M

    def _rng(k: str) -> str:
        lo, hi = DEPTH_RANGE_M[k]
        return f"{int(round(lo * 100))}–{int(round(hi * 100))}cm"

    rows = [
        ("ego", 0, "1 · Ego 头部第一人称 RGB (W前 S后 A左 D右)", f"1 · Ego 匹配深度 Depth ({_rng('ego')})", None),
        ("left_wrist", h + gap, "2 · 左腕下掌心 L-Wrist RGB", f"2 · 左腕下深度 Depth ({_rng('left_wrist')})", "left"),
        ("right_wrist", (h + gap) * 2, "3 · 右腕下掌心 R-Wrist RGB", f"3 · 右腕下深度 Depth ({_rng('right_wrist')})", "right"),
    ]
    for key, oy, lbl_rgb, lbl_dep, side_tag in rows:
        is_both = side_tag is not None and active_side == "both"
        is_active = side_tag is not None and (is_both or side_tag == active_side)
        if is_both:
            lbl_rgb += " ★双臂协同"
            lbl_dep += " ★"
        elif is_active:
            lbl_rgb += " ★当前操控"
            lbl_dep += " ★"
        canvas.paste(rgb_imgs[key], (0, oy))
        canvas.paste(depth_imgs[key], (w + gap, oy))

        for ox, label in ((0, lbl_rgb), (w + gap, lbl_dep)):
            bbox = draw.textbbox((0, 0), label, font=font)
            tw = bbox[2] - bbox[0]
            draw.rectangle([ox + 8, oy + 8, ox + 8 + tw + 18, oy + 8 + pad_h], fill=(13, 17, 23))
            draw.text((ox + 17, oy + 12), label, fill=(242, 248, 255), font=font)

        if is_active:
            if is_both:
                col = (56, 211, 159)
            else:
                col = (242, 204, 96) if side_tag == "left" else (88, 166, 255)
            draw.rectangle([1, oy + 1, w - 2, oy + h - 2], outline=col, width=3)
            draw.rectangle([w + gap + 1, oy + 1, w * 2 + gap - 2, oy + h - 2], outline=col, width=3)

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def encode_rgb_jpeg(rgb: np.ndarray | Image.Image, quality: int = 84) -> bytes:
    """Encode an RGB array or PIL Image to compact JPEG bytes on demand."""
    img = rgb if isinstance(rgb, Image.Image) else Image.fromarray(rgb)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()
