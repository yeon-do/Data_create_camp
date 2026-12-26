"""Count images and valid survey labels by gender and style.

File names follow {W|T}_{image id}_{era}_{style}_{gender}.jpg, and label files add _{survey id}.json.
"""

from collections import Counter
from pathlib import Path

import pandas as pd

from config import IMAGE_DIRS, LABEL_DIRS


def parse_name(path):
    """Return (gender, style) from an image or label file name."""
    parts = Path(path).stem.split("_")
    return parts[4], parts[3]


def image_key(path):
    """Return {W|T}_{image id}, the shortest part of a file name that identifies an image."""
    return "_".join(Path(path).stem.split("_")[:2])


def find_valid_labels(label_dir, image_dir):
    """Keep only labels whose image exists.

    The number alone is not enough: W_00001 and T_00001 can be different images.
    """
    image_keys = {image_key(p) for p in Path(image_dir).glob("*.jpg")}
    return sorted(p for p in Path(label_dir).glob("*.json") if image_key(p) in image_keys)


def count_by_style(paths):
    counts = Counter(parse_name(p) for p in paths)
    rows = [(gender, style, n) for (gender, style), n in counts.items()]
    table = pd.DataFrame(rows, columns=["gender", "style", "count"])
    return table.sort_values(["gender", "count"], ascending=[False, False], ignore_index=True)


def main():
    for split in ("train", "val"):
        images = list(IMAGE_DIRS[split].glob("*.jpg"))
        labels = find_valid_labels(LABEL_DIRS[split], IMAGE_DIRS[split])
        print(f"\n[{split}] {len(images)} images\n{count_by_style(images).to_string()}")
        print(f"\n[{split}] {len(labels)} valid labels\n{count_by_style(labels).to_string()}")


if __name__ == "__main__":
    main()
