import argparse
import random
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def collect_images(source, class_name):
    results = []
    for p in Path(source).rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and p.parent.name.upper() == class_name:
            results.append(p)
    return results

def split(items, train_ratio=0.70, val_ratio=0.15):
    n = len(items)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return items[:n_train], items[n_train:n_train+n_val], items[n_train+n_val:]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/raw")
    ap.add_argument("--output", default="data/processed")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    source, output = Path(args.source), Path(args.output)

    if output.exists():
        shutil.rmtree(output)

    for cls in ["NORMAL", "PNEUMONIA"]:
        items = collect_images(source, cls)
        if not items:
            raise FileNotFoundError(
                f"No {cls} images found. Put the dataset under {source} with "
                f"class folders named NORMAL and PNEUMONIA."
            )
        random.shuffle(items)
        tr, va, te = split(items)

        for split_name, split_items in [("train", tr), ("val", va), ("test", te)]:
            target = output / split_name / cls
            target.mkdir(parents=True, exist_ok=True)
            for i, src in enumerate(split_items):
                # Unique filename prevents collisions between original folders.
                dst = target / f"{i:07d}_{src.name}"
                shutil.copy2(src, dst)

        print(f"{cls}: total={len(items)}, train={len(tr)}, val={len(va)}, test={len(te)}")

if __name__ == "__main__":
    main()
