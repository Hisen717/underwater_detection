"""
Generate L1 (mild) and L2 (severe) underwater turbidity test sets.
Simulates: Gaussian silt noise + brightness attenuation
Run: python generate_noise_data.py
"""
import cv2
import numpy as np
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).parent

ORIGINAL_TEST_IMG_DIR   = ROOT / "dataset" / "test" / "images"
ORIGINAL_TEST_LABEL_DIR = ROOT / "dataset" / "test" / "labels"

OUTPUT = {
    "level1": {
        "images": ROOT / "dataset" / "test_noise_l1" / "images",
        "labels": ROOT / "dataset" / "test_noise_l1" / "labels",
        "brightness": 0.70,
        "noise_std":  15,
    },
    "level2": {
        "images": ROOT / "dataset" / "test_noise_l2" / "images",
        "labels": ROOT / "dataset" / "test_noise_l2" / "labels",
        "brightness": 0.40,
        "noise_std":  35,
    },
}

np.random.seed(42)   # reproducible

def add_underwater_noise(image, brightness, noise_std):
    img = image.copy().astype(np.float32)
    img = img * brightness
    noise = np.random.normal(0, noise_std, img.shape)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return img

def main():
    imgs = sorted(
        p for p in ORIGINAL_TEST_IMG_DIR.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    print(f"Found {len(imgs)} test images in {ORIGINAL_TEST_IMG_DIR}")

    for level, cfg in OUTPUT.items():
        cfg["images"].mkdir(parents=True, exist_ok=True)

        # Copy labels (unchanged – same bounding boxes)
        if not cfg["labels"].exists():
            shutil.copytree(ORIGINAL_TEST_LABEL_DIR, cfg["labels"])
            print(f"  Copied labels → {cfg['labels']}")

        print(f"Generating {level} (brightness={cfg['brightness']}, noise_std={cfg['noise_std']})…")
        ok = 0
        for img_path in imgs:
            # Use fromfile/imdecode to handle Unicode (Chinese) paths on Windows
            buf = np.fromfile(str(img_path), dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is None:
                continue
            noisy = add_underwater_noise(img, cfg["brightness"], cfg["noise_std"])
            out_path = cfg["images"] / img_path.name
            ext = img_path.suffix.lower()
            _, enc = cv2.imencode(ext, noisy)
            enc.tofile(str(out_path))
            ok += 1

        print(f"  ✓ {ok} images saved → {cfg['images']}\n")

    print("Done. Created:")
    for level, cfg in OUTPUT.items():
        print(f"  {level}: {cfg['images']}")

if __name__ == "__main__":
    main()
