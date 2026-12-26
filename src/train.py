"""Train the style classifier. Saves the log of every epoch and the accuracy of every style."""

import argparse

import pandas as pd
import torch
from torch.optim import SGD, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from config import CLASS_ACCURACY_PATH, MODEL_PATH, PRESETS, TRAINING_LOG_PATH
from dataset import make_loaders
from model import FocalLoss, build_classifier

WARMUP_EPOCHS = 10  # keep the learning rate fixed at first


def build_optimizer(name, model):
    if name == "adamw":
        return AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    return SGD(model.parameters(), lr=1e-3, momentum=0.9, weight_decay=1e-4)


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Run one pass, training when an optimizer is given. Return (loss, accuracy)."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(labels)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += len(labels)

    return total_loss / total, correct / total


def class_accuracy(model, loader, classes, device):
    """Return the accuracy of each style."""
    model.eval()
    rows = []
    with torch.no_grad():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(1).cpu()
            rows += zip(labels.tolist(), (predictions == labels).tolist(), strict=True)
    results = pd.DataFrame(rows, columns=["label", "accuracy"])
    results["style"] = [classes[label] for label in results["label"]]
    return results.groupby("style")["accuracy"].mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="final")
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preset = PRESETS[args.preset]
    train_loader, val_loader, val_unique_loader = make_loaders(preset.batch_size)
    model = build_classifier().to(device)
    criterion = FocalLoss()
    optimizer = build_optimizer(preset.optimizer, model)
    scheduler = ReduceLROnPlateau(optimizer, factor=0.5, patience=2, cooldown=3, min_lr=1e-6)

    best_accuracy = -1.0
    log = []
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        train_loss, train_accuracy = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_accuracy = run_epoch(model, val_loader, criterion, device)
        print(
            f"Epoch {epoch + 1}: train loss {train_loss:.4f}, acc {train_accuracy:.4f} | "
            f"val loss {val_loss:.4f}, acc {val_accuracy:.4f}"
        )
        if epoch >= WARMUP_EPOCHS:
            scheduler.step(val_loss)
        log.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )
        pd.DataFrame(log).to_csv(TRAINING_LOG_PATH, index=False)
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(model.state_dict(), MODEL_PATH)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    _, accuracy = run_epoch(model, val_loader, criterion, device)
    print(f"Accuracy on all validation images: {accuracy:.4f}")
    class_accuracy(model, val_loader, val_loader.dataset.classes, device).to_csv(CLASS_ACCURACY_PATH)
    if len(val_unique_loader.dataset):
        _, accuracy = run_epoch(model, val_unique_loader, criterion, device)
        print(f"Accuracy without images shared with training: {accuracy:.4f}")


if __name__ == "__main__":
    main()
