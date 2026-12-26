"""Paths and settings shared by every step."""

import os
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "outputs"))

# Raw data from AI Hub (not included in this repository)
IMAGE_DIRS = {"train": DATA_DIR / "training_image", "val": DATA_DIR / "validation_image"}
LABEL_DIRS = {"train": DATA_DIR / "training_label", "val": DATA_DIR / "validation_label"}

# Files created by the pipeline
CUTOUT_DIRS = {"train": OUTPUT_DIR / "cutout_train", "val": OUTPUT_DIR / "cutout_val"}
PROCESSED_DIRS = {"train": OUTPUT_DIR / "processed_train", "val": OUTPUT_DIR / "processed_val"}
MODEL_PATH = OUTPUT_DIR / "best_acc_model.pth"
TRAINING_LOG_PATH = OUTPUT_DIR / "training_log.csv"
CLASS_ACCURACY_PATH = OUTPUT_DIR / "class_accuracy.csv"
RESPONSES_PATH = OUTPUT_DIR / "survey_responses.csv"
SIMILARITY_PATH = OUTPUT_DIR / "image_similarity.pkl"

IMAGE_SIZE = 224
NUM_CLASSES = 31  # 23 women's styles + 8 men's styles
NORM_MEAN = [0.1039, 0.0925, 0.0904]
NORM_STD = [0.2123, 0.1912, 0.1869]

# Survey answer Q5: does the respondent like the style in the image?
DISLIKE, LIKE = 1, 2


@dataclass(frozen=True)
class Preset:
    """Settings that changed between the two competition rounds."""

    optimizer: str
    batch_size: int
    top_like: int  # most similar liked images to average
    top_dislike: int  # most similar disliked images to average
    like_threshold: float
    dislike_threshold: float


PRESETS = {
    "preliminary": Preset("adamw", 64, 4, 3, 0.541, 0.59),
    "final": Preset("sgd", 32, 3, 3, 0.635, 0.64),
}
