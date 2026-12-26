"""Compare images by the cosine similarity of their ResNet-18 features."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics.pairwise import cosine_similarity
from torch.utils.data import ConcatDataset, DataLoader
from torchvision import datasets
from tqdm import tqdm

from config import MODEL_PATH, PROCESSED_DIRS, SIMILARITY_PATH
from dataset import BASE_TRANSFORM, without_train_duplicates
from model import build_classifier, build_feature_extractor


def extract_features(model, dataset, device):
    features = []
    with torch.no_grad():
        for images, _ in tqdm(DataLoader(dataset, batch_size=64), desc="Extracting features"):
            features.append(model(images.to(device)).cpu().numpy())
    return np.concatenate(features)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_classifier()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    extractor = build_feature_extractor(model).to(device).eval()

    train = datasets.ImageFolder(PROCESSED_DIRS["train"], BASE_TRANSFORM)
    val = datasets.ImageFolder(PROCESSED_DIRS["val"], BASE_TRANSFORM)
    val_unique = without_train_duplicates(val, PROCESSED_DIRS["train"])
    paths = [path for path, _ in train.samples] + [val.samples[i][0] for i in val_unique.indices]
    names = [Path(path).stem for path in paths]

    features = extract_features(extractor, ConcatDataset([train, val_unique]), device)
    similarity = pd.DataFrame(cosine_similarity(features), index=names, columns=names)
    similarity.to_pickle(SIMILARITY_PATH)
    print("Similarity matrix:", similarity.shape)


if __name__ == "__main__":
    main()
