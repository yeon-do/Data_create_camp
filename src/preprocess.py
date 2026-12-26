"""Prepare images: remove the background (U2-Net), crop the person (Mask R-CNN), then resize and pad."""

from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm

from config import CUTOUT_DIRS, IMAGE_DIRS, IMAGE_SIZE, PROCESSED_DIRS
from data_stats import parse_name

BACKGROUND = (0, 0, 0)
MIN_SCORE = 0.5


def remove_backgrounds(source_dir, output_dir):
    """Save each person on a transparent background in a {gender}_{style} class folder."""
    from rembg import new_session, remove

    session = new_session("u2net_human_seg")
    for path in tqdm(sorted(Path(source_dir).glob("*.jpg")), desc="Removing backgrounds"):
        gender, style = parse_name(path)
        class_dir = Path(output_dir) / f"{gender}_{style}"
        class_dir.mkdir(parents=True, exist_ok=True)
        remove(Image.open(path), session=session).save(class_dir / f"{path.stem}.png")


def flatten(image):
    """Replace transparency with the background color."""
    if image.mode != "RGBA":
        return image.convert("RGB")
    canvas = Image.new("RGB", image.size, BACKGROUND)
    canvas.paste(image, mask=image.getchannel("A"))
    return canvas


def resize_with_padding(image, size=IMAGE_SIZE):
    """Shrink the image to fit a square and fill the rest, without changing its proportions."""
    image = image.copy()
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    left, top = (size - image.width) // 2, (size - image.height) // 2
    border = (left, top, size - image.width - left, size - image.height - top)
    return ImageOps.expand(image, border, fill=BACKGROUND)


def largest_box(prediction):
    """Return the largest confident detection as (x1, y1, x2, y2), or None."""
    boxes = prediction["boxes"][prediction["scores"] > MIN_SCORE]
    if len(boxes) == 0:
        return None
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return tuple(int(v) for v in boxes[areas.argmax()])


def crop_people(source_dir, output_dir):
    """Center the person in a square image. File names are kept so duplicates can be found later."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT).to(device).eval()

    for path in tqdm(sorted(Path(source_dir).rglob("*.png")), desc="Cropping people"):
        image = flatten(Image.open(path))
        with torch.no_grad():
            box = largest_box(detector([to_tensor(image).to(device)])[0])
        if box is not None:
            image = image.crop(box)

        output_path = Path(output_dir) / path.parent.name / path.name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        resize_with_padding(image).save(output_path)


def main():
    for split in ("train", "val"):
        remove_backgrounds(IMAGE_DIRS[split], CUTOUT_DIRS[split])
        crop_people(CUTOUT_DIRS[split], PROCESSED_DIRS[split])


if __name__ == "__main__":
    main()
