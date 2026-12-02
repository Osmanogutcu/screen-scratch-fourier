"""PWA uygulama ikonlarini (192x192 ve 512x512) saf NumPy + Pillow ile uretir."""
from pathlib import Path
import numpy as np
from PIL import Image

from src import npimg

OUT_DIR = Path(__file__).resolve().parent.parent / "app" / "static" / "icons"


def make_icon(size: int) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :] = (15, 23, 42)  # koyu lacivert zemin

    # Piksel izgarasi
    step = max(8, size // 12)
    img[::step, :] = (30, 41, 59)
    img[:, ::step] = (30, 41, 59)

    # Kirmizi egri cizik
    t = np.linspace(0.0, 1.0, 120)
    p0 = np.array([size * 0.18, size * 0.78])
    p1 = np.array([size * 0.35, size * 0.25])
    p2 = np.array([size * 0.65, size * 0.68])
    p3 = np.array([size * 0.84, size * 0.20])
    pts = ((1 - t)[:, None] ** 3) * p0 + 3 * ((1 - t)[:, None] ** 2) * t[:, None] * p1 + \
          3 * (1 - t)[:, None] * (t[:, None] ** 2) * p2 + (t[:, None] ** 3) * p3

    mask = np.zeros((size, size), dtype=np.uint8)
    thick = max(4, size // 28)
    for i in range(len(pts) - 1):
        npimg.draw_line(mask, pts[i], pts[i + 1], 255, thickness=thick, antialias=False)

    # Parlama halkasi + kirmizi cizik
    glow = npimg.gaussian_blur(mask.astype(np.float64), max(2.0, size / 48.0))
    glow = np.clip(glow / (glow.max() + 1e-8), 0, 1)
    img[:, :, 0] = np.clip(img[:, :, 0] + glow * 220, 0, 255).astype(np.uint8)
    img[:, :, 1] = np.clip(img[:, :, 1] + glow * 40, 0, 255).astype(np.uint8)
    img[:, :, 2] = np.clip(img[:, :, 2] + glow * 40, 0, 255).astype(np.uint8)
    img[mask > 0] = (248, 113, 113)
    return img


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for sz in (192, 512):
        Image.fromarray(make_icon(sz)).save(OUT_DIR / f"icon-{sz}.png")
    print(f"Ikonlar olusturuldu: {OUT_DIR}")


if __name__ == "__main__":
    main()
