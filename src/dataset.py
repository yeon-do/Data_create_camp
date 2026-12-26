"""Datasets, augmentation, and data loaders for the style classifier."""

from pathlib import Path

from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision import datasets
from torchvision import transforms as T

from config import IMAGE_SIZE, NORM_MEAN, NORM_STD, PROCESSED_DIRS


def make_transform(*augmentations):
    resize = T.Resize((IMAGE_SIZE, IMAGE_SIZE))
    return T.Compose([resize, *augmentations, T.ToTensor(), T.Normalize(NORM_MEAN, NORM_STD)])


BASE_TRANSFORM = make_transform()

# The training set is the original images plus one copy per augmentation (5x)
AUGMENTATIONS = [
    make_transform(
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.5, saturation=0.5),
        T.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
        T.RandomAffine(degrees=0, translate=(0.3, 0.1)),
        T.RandomPerspective(distortion_scale=0.2, p=0.5),
        T.GaussianBlur(kernel_size=5, sigma=(1.0, 2.0)),
    ),
    make_transform(
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.3, saturation=0.3),
        T.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
    ),
    make_transform(
        T.ColorJitter(brightness=0.4, saturation=0.4),
        T.RandomAffine(degrees=0, translate=(0.3, 0.1)),
        T.RandomPerspective(distortion_scale=0.2, p=0.5),
    ),
    make_transform(
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, saturation=0.2),
        T.RandomAffine(degrees=0, translate=(0.1, 0.05)),
    ),
]


def without_train_duplicates(val_dataset, train_dir):
    """Drop validation images that are also in the training set."""
    train_names = {p.name for p in Path(train_dir).rglob("*.png")}
    keep = [i for i, (path, _) in enumerate(val_dataset.samples) if Path(path).name not in train_names]
    return Subset(val_dataset, keep)


def make_loaders(batch_size, num_workers=2):
    """Return loaders for training, validation, and validation without duplicates."""
    train_dir, val_dir = PROCESSED_DIRS["train"], PROCESSED_DIRS["val"]
    train = ConcatDataset([datasets.ImageFolder(train_dir, t) for t in [BASE_TRANSFORM, *AUGMENTATIONS]])
    val = datasets.ImageFolder(val_dir, BASE_TRANSFORM)
    val_unique = without_train_duplicates(val, train_dir)

    def loader(dataset, shuffle=False):
        return DataLoader(dataset, batch_size, shuffle=shuffle, num_workers=num_workers)

    return loader(train, shuffle=True), loader(val), loader(val_unique)
