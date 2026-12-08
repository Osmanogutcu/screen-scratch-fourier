"""Giris sayfasi canli vitrin (Before/After) gorsellerini uretir."""
from pathlib import Path
from PIL import Image

from src.synthetic import generate_screen_sample
from src.pipeline import PRESETS, run_pipeline
from src.visualize import error_overlay

OUT_DIR = Path(__file__).resolve().parent.parent / "app" / "static" / "showcase"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_img, gt_mask, _ = generate_screen_sample(seed=42, grid_angle=0.0)
    out = run_pipeline(raw_img, PRESETS["hybrid"])
    overlay = error_overlay(out["gray"], out["mask"], gt_mask)
    Image.fromarray(raw_img).convert("RGB").save(OUT_DIR / "before.jpg", quality=88)
    Image.fromarray(overlay).save(OUT_DIR / "after.jpg", quality=90)
    print(f"Vitrin gorselleri olusturuldu: {OUT_DIR}")


if __name__ == "__main__":
    main()
