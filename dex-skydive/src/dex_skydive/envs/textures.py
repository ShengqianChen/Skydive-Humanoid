"""Procedural high-resolution realistic textures for the MuJoCo laboratory workbench."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TEXTURE_DIR = PROJECT_ROOT / ".assets" / "textures"


def _ensure_wood_table(path: Path) -> None:
    """Warm natural light-oak laboratory tabletop texture (1024x1024)."""
    if path.is_file():
        return
    rng = np.random.default_rng(42)
    h, w = 1024, 1024
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]

    # Wood grain fibers along X with subtle organic waviness
    wave = np.sin(y * 95.0 + 1.8 * np.sin(x * 8.0 + y * 14.0))
    fine = np.sin(y * 360.0 + 0.7 * np.sin(x * 16.0))
    plank = ((np.floor(y * 8.0) % 2) * 0.04)
    noise = rng.normal(0.0, 0.015, (h, w))

    grain = 0.55 + 0.12 * wave + 0.05 * fine + plank + noise
    grain = np.clip(grain, 0.25, 0.92)

    # Warm oak palette
    r = np.clip(grain * 212 + 24, 0, 255).astype(np.uint8)
    g = np.clip(grain * 182 + 18, 0, 255).astype(np.uint8)
    b = np.clip(grain * 142 + 12, 0, 255).astype(np.uint8)

    img = Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")
    draw = ImageDraw.Draw(img)
    # Subtle plank seams
    for k in range(1, 8):
        py = int(k * h / 8)
        draw.line([(0, py), (w, py)], fill=(125, 104, 78), width=2)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.4))
    img.save(path)


def _ensure_esd_mat(path: Path) -> None:
    """Realistic dark slate-gray laboratory ESD cutting/assembly mat with crisp 2cm/5cm markings."""
    if path.is_file():
        return
    rng = np.random.default_rng(7)
    h, w = 1024, 1024
    base = np.zeros((h, w, 3), dtype=np.float32)
    # Matte charcoal-teal ESD rubber mat
    base[:, :, 0] = 48.0
    base[:, :, 1] = 56.0
    base[:, :, 2] = 64.0
    # Micro rubber speckle grain
    grain = rng.normal(0.0, 2.8, (h, w, 1))
    arr = np.clip(base + grain, 28, 90).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Fine 32px sub-grid and major 128px grid (realistic engineering mat style)
    margin = 28
    for i in range(margin, w - margin + 1, 32):
        major = ((i - margin) % 128 == 0)
        col = (94, 108, 120) if major else (64, 74, 84)
        width = 2 if major else 1
        draw.line([(i, margin), (i, h - margin)], fill=col, width=width)
    for j in range(margin, h - margin + 1, 32):
        major = ((j - margin) % 128 == 0)
        col = (94, 108, 120) if major else (64, 74, 84)
        width = 2 if major else 1
        draw.line([(margin, j), (w - margin, j)], fill=col, width=width)

    # Outer double frame border
    draw.rectangle([margin, margin, w - margin, h - margin], outline=(118, 134, 148), width=3)
    draw.rectangle([margin - 8, margin - 8, w - margin + 8, h - margin + 8], outline=(76, 88, 98), width=1)

    img.save(path)


def _ensure_target_coaster(path: Path) -> None:
    """Machined precision target pad with clean green ring & subtle crosshair."""
    if path.is_file():
        return
    size = 512
    img = Image.new("RGB", (size, size), (42, 48, 56))
    draw = ImageDraw.Draw(img)
    cx = cy = size // 2

    # Outer anodized green precision ring
    draw.ellipse([14, 14, size - 14, size - 14], fill=(34, 82, 56), outline=(56, 198, 112), width=14)
    # Inner dark rubber landing pad
    draw.ellipse([54, 54, size - 54, size - 54], fill=(36, 46, 42), outline=(48, 148, 88), width=4)
    # Inner bullseye & subtle crosshair
    draw.ellipse([160, 160, size - 160, size - 160], outline=(62, 170, 104), width=3)
    draw.line([(cx - 110, cy), (cx + 110, cy)], fill=(62, 170, 104), width=3)
    draw.line([(cx, cy - 110), (cx, cy + 110)], fill=(62, 170, 104), width=3)
    draw.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=(74, 214, 128))
    img.save(path)


def _ensure_knurled_metal(path: Path) -> None:
    """Brushed titanium / finely knurled industrial steel texture for bolts."""
    if path.is_file():
        return
    rng = np.random.default_rng(19)
    h, w = 256, 256
    y, x = np.mgrid[0:h, 0:w]
    # Fine diamond knurl + horizontal lathe grooves
    knurl = np.sin((x + y) * 0.55) * np.sin((x - y) * 0.55)
    lathe = np.sin(y * 1.4)
    noise = rng.normal(0, 6, (h, w))
    val = np.clip(118 + 20 * knurl + 8 * lathe + noise, 65, 190).astype(np.uint8)
    rgb = np.stack([
        np.clip(val * 0.96, 0, 255).astype(np.uint8),
        np.clip(val * 1.00, 0, 255).astype(np.uint8),
        np.clip(val * 1.06, 0, 255).astype(np.uint8),
    ], axis=-1)
    Image.fromarray(rgb, mode="RGB").save(path)


def _ensure_cube_wood_block(path: Path) -> None:
    """High-contrast matte anodized orange industrial manipulation block with recessed border."""
    if path.is_file():
        return
    rng = np.random.default_rng(99)
    size = 256
    base = np.zeros((size, size, 3), dtype=np.float32)
    base[:, :, 0] = 224.0
    base[:, :, 1] = 98.0
    base[:, :, 2] = 36.0
    speckle = rng.normal(0.0, 4.5, (size, size, 1))
    arr = np.clip(base + speckle, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    # Machined chamfer frame & subtle alignment mark
    draw.rectangle([10, 10, size - 10, size - 10], outline=(168, 66, 20), width=6)
    draw.rectangle([28, 28, size - 28, size - 28], outline=(245, 148, 92), width=2)
    cx = cy = size // 2
    draw.ellipse([cx - 18, cy - 18, cx + 18, cy + 18], outline=(255, 226, 204), width=3)
    img.save(path)


def _ensure_wall_texture(path: Path) -> None:
    """Clean neutral architectural lab wall plaster texture."""
    if path.is_file():
        return
    rng = np.random.default_rng(101)
    h, w = 512, 512
    base = np.full((h, w, 3), [214, 218, 224], dtype=np.float32)
    # Subtle vertical wall panels
    grad = np.linspace(-10, 10, h)[:, None, None]
    noise = rng.normal(0.0, 2.5, (h, w, 1))
    arr = np.clip(base + grad + noise, 180, 238).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    for x in (128, 256, 384):
        draw.line([(x, 0), (x, h)], fill=(192, 198, 206), width=2)
    img.save(path)


def ensure_scene_textures() -> dict[str, Path]:
    """Generate and cache all procedural scene textures."""
    TEXTURE_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "wood_table": TEXTURE_DIR / "wood_table.png",
        "esd_mat": TEXTURE_DIR / "esd_mat.png",
        "target_coaster": TEXTURE_DIR / "target_coaster.png",
        "knurled_metal": TEXTURE_DIR / "knurled_metal.png",
        "cube_block": TEXTURE_DIR / "cube_block.png",
        "lab_wall": TEXTURE_DIR / "lab_wall.png",
    }
    _ensure_wood_table(paths["wood_table"])
    _ensure_esd_mat(paths["esd_mat"])
    _ensure_target_coaster(paths["target_coaster"])
    _ensure_knurled_metal(paths["knurled_metal"])
    _ensure_cube_wood_block(paths["cube_block"])
    _ensure_wall_texture(paths["lab_wall"])
    return paths
