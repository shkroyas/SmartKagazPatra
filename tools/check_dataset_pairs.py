#!/usr/bin/env python3
"""
Quick checker for dataset pairing: reports missing images/annotations per split.
"""
from pathlib import Path
from typing import List

SUFFIXES = [".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG", ".BMP"]


def basenames_in_images(dir_path: Path) -> List[str]:
    names = []
    for suf in SUFFIXES:
        for p in dir_path.glob(f"*{suf}"):
            names.append(p.stem)
    return names


def run(root: Path = Path("dataset")):
    if not root.exists():
        print(f"Root not found: {root}")
        return 1

    for split in ["train", "val", "test"]:
        img_dir = root / split / "Images"
        ann_dir = root / split / "Annotations"

        img_basenames = set(basenames_in_images(img_dir)) if img_dir.exists() else set()
        ann_basenames = set(p.stem for p in ann_dir.glob("*.txt")) if ann_dir.exists() else set()

        print("\n===", split.upper(), "===")
        print(f"Images: {len(img_basenames)} | Annotations: {len(ann_basenames)}")

        missing_imgs = ann_basenames - img_basenames
        missing_anns = img_basenames - ann_basenames

        print(f"Missing images for {len(missing_imgs)} annotations")
        if missing_imgs:
            print("  e.g.:", ", ".join(sorted(list(missing_imgs))[:10]))

        print(f"Missing annotations for {len(missing_anns)} images")
        if missing_anns:
            print("  e.g.:", ", ".join(sorted(list(missing_anns))[:10]))

    return 0


if __name__ == "__main__":
    raise SystemExit(run())
