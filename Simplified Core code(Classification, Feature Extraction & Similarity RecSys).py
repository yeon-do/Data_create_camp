import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import shutil
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset, ConcatDataset
from tqdm import tqdm
from torch.optim.lr_scheduler import ReduceLROnPlateau

# --- Dataset Normalization and Initial Setup ---

# Initial transform to resize and convert to tensor for mean/std calculation
initial_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Load datasets for normalization calculation
train_dataset_raw = datasets.ImageFolder(root=train_dir, transform=initial_transform)
val_dataset_raw = datasets.ImageFolder(root=val_dir, transform=initial_transform)
concat_dataset = ConcatDataset([train_dataset_raw, val_dataset_raw])

# DataLoader for statistics calculation
batch_size_stats = 32
concat_loader = DataLoader(concat_dataset, batch_size=batch_size_stats, shuffle=True, num_workers=4)

def calculate_mean_std(loader):
    """Calculates the mean and standard deviation of the dataset for normalization."""
    mean = torch.zeros(3)
    std = torch.zeros(3)
    total_images_count = 0

    for images, _ in tqdm(loader, desc="Calculating mean and std"):
        batch_samples = images.size(0)
        # Reshape: [batch_size, channels, height * width]
        images = images.view(batch_samples, images.size(1), -1)
        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)
        total_images_count += batch_samples

    mean /= total_images_count
    std /= total_images_count
    return mean, std

print("Calculating dataset statistics...")
mean, std = calculate_mean_std(concat_loader)
print(f"Mean: {mean}\nStandard Deviation: {std}")

# --- Data Augmentation and Final Loaders ---

# Standard normalization values (replace with calculated values if needed)
norm_params = {'mean': [0.1039, 0.0925, 0.0904], 'std': [0.2123, 0.1912, 0.1869]}

# Base transformation for validation and testing
base_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(**norm_params)
])

# Multiple augmentation strategies for training robustness
augment_strategies = [
    # Strategy 0: Heavy augmentation (Color, Perspective, Blur)
    transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(saturation=0.5, brightness=0.5),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomAffine(degrees=0, translate=(0.3, 0.1)),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
        transforms.GaussianBlur(kernel_size=5, sigma=(1.0, 2.0)),
        transforms.ToTensor(),
        transforms.Normalize(**norm_params)
    ]),
    # Strategy 1: Moderate augmentation (Flip, Color, Crop)
    transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(saturation=0.3, brightness=0.3),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(**norm_params)
    ]),
    # Strategy 2: Geometric focus (Affine, Perspective)
    transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ColorJitter(saturation=0.4, brightness=0.4),
        transforms.RandomAffine(degrees=0, translate=(0.3, 0.1)),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(**norm_params)
    ]),
    # Strategy 3: Light augmentation (Small shifts)
    transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, saturation=0.2),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.05)),
        transforms.ToTensor(),
        transforms.Normalize(**norm_params)
    ])
]

# Identify unique files in training set to avoid leakage
train_files = {f for root, _, files in os.walk(train_dir) for f in files if f.endswith('.png')}

# Create multi-augmented training dataset
train_datasets = [datasets.ImageFolder(root=train_dir, transform=base_transform)]
train_datasets += [datasets.ImageFolder(root=train_dir, transform=s) for s in augment_strategies]
train_dataset = ConcatDataset(train_datasets)

# Validation set filtering: Remove images already present in training files
val_dataset = datasets.ImageFolder(root=val_dir, transform=base_transform)
val_indices = [idx for idx, (path, _) in enumerate(val_dataset.samples) 
               if os.path.basename(path) not in train_files]
val_dataset_filtered = Subset(val_dataset, val_indices)

# Final DataLoaders
batch_size = 64
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
val_filtered_loader = DataLoader(val_dataset_filtered, batch_size=batch_size, shuffle=False, num_workers=4)

# --- Model, Loss, and Optimizer Definition ---

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize ResNet-18 for 31 output classes
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 31)
model = model.to(device)

class FocalLoss(nn.Module):
    """Focal Loss to mitigate class imbalance issues."""
    def __init__(self, alpha=0.8, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.ce_loss = nn.CrossEntropyLoss(reduction='none')

    def forward(self, inputs, targets):
        ce = self.ce_loss(inputs, targets)
        pt = torch.exp(-ce)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce
        return focal_loss.mean() if self.reduction == 'mean' else focal_loss.sum()

criterion = FocalLoss()
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, min_lr=1e-6)

# --- Training and Evaluation Functions ---

def save_checkpoint(state, filename="/content/drive/MyDrive/PDY/checkpoint_focal.pth"):
    torch.save(state, filename)

def load_checkpoint(filename="/content/drive/MyDrive/PDY/checkpoint_focal.pth"):
    checkpoint = torch.load(filename)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    return checkpoint['epoch'], checkpoint['best_loss'], checkpoint['best_accuracy']

def train_and_validate(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs, start_epoch=0, best_acc=0.0, best_loss=10.0):
    for epoch in range(start_epoch, num_epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0
        
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, pred = outputs.max(1)
            total += labels.size(0)
            correct += pred.eq(labels).sum().item()

        avg_train_loss = total_loss / len(train_loader)
        train_acc = correct / total
        
        # Validation Phase
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, pred = outputs.max(1)
                val_total += labels.size(0)
                val_correct += pred.eq(labels).sum().item()
        
        avg_val_loss = val_loss / len(val_loader)
        val_acc = val_correct / val_total
        
        print(f"Epoch {epoch+1}: Train Loss {avg_train_loss:.4f}, Acc {train_acc:.4f} | Val Loss {avg_val_loss:.4f}, Acc {val_acc:.4f}")
        
        if epoch >= 10:
            scheduler.step(avg_val_loss)

        # Save model based on best performance
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'best_acc_model.pth')
            print(f"--> New Best Accuracy: {best_acc:.4f}")

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), 'best_loss_model.pth')
            save_checkpoint({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_accuracy': best_acc,
                'best_loss': best_loss
            })

# --- Evaluation with Misclassification Analysis ---

def evaluate_model(model, loader, criterion, class_labels, dataset):
    """Evaluates model and tracks misclassified samples per class."""
    model.eval()
    total_loss, correct, total = 0, 0, 0
    num_classes = len(class_labels)
    
    class_correct = [0] * num_classes
    class_total = [0] * num_classes
    misclassified = {i: [] for i in range(num_classes)}
    
    orig_ds = dataset.dataset if isinstance(dataset, Subset) else dataset

    with torch.no_grad():
        for i, (images, labels) in enumerate(tqdm(loader, desc="Evaluating")):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            for j in range(len(labels)):
                lbl, prd = labels[j].item(), predicted[j].item()
                img_path = orig_ds.samples[i * loader.batch_size + j][0]
                misclassified[lbl].append((img_path, prd))
                
                if lbl == prd:
                    class_correct[lbl] += 1
                class_total[lbl] += 1

    print(f"Overall Accuracy: {correct/total:.4f}")
    return total_loss / len(loader), correct/total, misclassified


#====================================================================================#
# Similarity Analysis & Preference Prediction Pipeline
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset, ConcatDataset
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.mixture import GaussianMixture

# --- Data Loading with Path Preservation ---

# Normalization parameters (using previously calculated mean/std)
norm_params = {'mean': [0.1039, 0.0925, 0.0904], 'std': [0.2123, 0.1912, 0.1869]}
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(**norm_params)
])

# Custom dataset class to return image, label, and its file path
class ImageFolderWithPaths(datasets.ImageFolder):
    def __getitem__(self, index):
        img, label = super().__getitem__(index)
        path = self.imgs[index][0]
        return img, label, os.path.basename(path)

# Initialize training and validation sets
train_dataset = ImageFolderWithPaths(root=train_dir, transform=transform)
val_dataset = ImageFolderWithPaths(root=val_dir, transform=transform)

# Gather all filenames in training set to filter validation set (avoid duplicates)
train_files = {f for root, _, files in os.walk(train_dir) for f in files if f.endswith('.png')}
val_indices = [idx for idx, (path, _) in enumerate(val_dataset.samples) 
               if os.path.basename(path) not in train_files]

val_dataset_filtered = Subset(val_dataset, val_indices)
total_dataset = ConcatDataset([train_dataset, val_dataset_filtered])
total_loader = DataLoader(total_dataset, batch_size=64, shuffle=False)

# --- Feature Extraction using Pre-trained Backbone ---

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the best accuracy model and strip the final classification layers
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 31)
model.load_state_dict(torch.load('/content/drive/MyDrive/mission_data/best_acc_model.pth'))

# Truncate model to retrieve feature vectors (removing avgpool and fc)
feature_extractor = nn.Sequential(*list(model.children())[:-2], nn.Flatten()).to(device)
feature_extractor.eval()

def extract_features(model, dataloader):
    """Extracts features, labels, and file paths from the dataset."""
    features, labels, paths = [], [], []
    with torch.no_grad():
        for images, label, path in tqdm(dataloader, desc="Extracting Features"):
            images = images.to(device)
            output = model(images)
            features.append(output.cpu())
            labels.append(label)
            paths.extend(path)
    
    return torch.cat(features, dim=0).numpy(), torch.cat(labels, dim=0).numpy(), paths

# Extract features and compute Cosine Similarity matrix
f_vectors, f_labels, f_paths = extract_features(feature_extractor, total_loader)
paths_clean = [p.replace('.png', '') for p in f_paths]
cosine_sim_df = pd.DataFrame(cosine_similarity(f_vectors), index=paths_clean, columns=paths_clean)

# --- Similarity Threshold Optimization (GMM) ---

def visualize_similarity_thresholds(merged_df, cosine_sim_df):
    """Determines optimal similarity thresholds using Gaussian Mixture Model."""
    points = []
    for _, user_data in merged_df.iterrows():
        rid = user_data['respondent_id']
        pref = user_data['prefer_train'].split(', ') if pd.notna(user_data.get('prefer_train')) else []
        non_pref = user_data['non_prefer_train'].split(', ') if pd.notna(user_data.get('non_prefer_train')) else []

        for img in pref + non_pref:
            # Calculate top-N similarities against user's known preference groups
            pos_sim = sorted([cosine_sim_df.loc[img, target] for target in pref 
                             if target in cosine_sim_df.index and img in cosine_sim_df.columns], reverse=True)[:4]
            neg_sim = sorted([cosine_sim_df.loc[img, target] for target in non_pref 
                             if target in cosine_sim_df.index and img in cosine_sim_df.columns], reverse=True)[:3]

            p_mean = sum(pos_sim) / len(pos_sim) if pos_sim else 0
            n_mean = sum(neg_sim) / len(neg_sim) if neg_sim else 0
            color = 'red' if img in pref else 'blue'
            points.append((p_mean, n_mean, rid, color))

    points_df = pd.DataFrame(points, columns=['pos_mean', 'neg_mean', 'rid', 'color'])
    
    # Fit GMM to find latent distribution centroids
    gmm = GaussianMixture(n_components=2, random_state=42).fit(points_df[['pos_mean', 'neg_mean']])
    centroids = gmm.means_
    
    # Plotting results
    plt.figure(figsize=(10, 8))
    plt.scatter(points_df['pos_mean'], points_df['neg_mean'], c=points_df['color'], alpha=0.5)
    plt.scatter(centroids[:, 0], centroids[:, 1], color='green', marker='X', s=200, label='GMM Centroids')
    
    p_thresh, n_thresh = centroids[:, 0].mean(), centroids[:, 1].mean()
    plt.axvline(p_thresh, color='r', linestyle='--', label=f'Pos Threshold ({p_thresh:.3f})')
    plt.axhline(n_thresh, color='b', linestyle='--', label=f'Neg Threshold ({n_thresh:.3f})')
    plt.title('Similarity Clustering for Threshold Determination')
    plt.show()
    
    return p_thresh, n_thresh

# Determine thresholds (Example values assigned based on GMM output)
pos_threshold, neg_threshold = 0.541, 0.590

# --- Preference Prediction on Validation Set ---

predicted_results = {}

for _, user_data in merged_df.iterrows():
    rid = user_data['respondent_id']
    pref_tr = user_data['prefer_train'].split(', ') if pd.notna(user_data.get('prefer_train')) else []
    non_pref_tr = user_data['non_prefer_train'].split(', ') if pd.notna(user_data.get('non_prefer_train')) else []
    
    # Images to predict
    val_targets = (user_data['prefer_val'].split(', ') if pd.notna(user_data.get('prefer_val')) else []) + \
                  (user_data['non_prefer_val'].split(', ') if pd.notna(user_data.get('non_prefer_val')) else [])

    for img in val_targets:
        source = "prefer" if img in (user_data['prefer_val'] or "") else "non_prefer"
        
        # Calculate similarity scores against training anchors
        p_sims = sorted([cosine_sim_df.loc[img, t] for t in pref_tr if t in cosine_sim_df.index], reverse=True)[:4]
        n_sims = sorted([cosine_sim_df.loc[img, t] for t in non_pref_tr if t in cosine_sim_df.index], reverse=True)[:3]
        
        p_m = sum(p_sims) / len(p_sims) if p_sims else 0
        n_m = sum(n_sims) / len(n_sims) if n_sims else 0

        # Heuristic-based classification using optimized thresholds
        if p_m >= pos_threshold and n_m < neg_threshold:
            pred = "prefer"
        elif n_m >= neg_threshold and p_m < pos_threshold:
            pred = "non_prefer"
        else:
            # Fallback to relative similarity
            pred = "prefer" if p_m > n_m else "non_prefer"

        predicted_results[(rid, img)] = {'pred_label': pred, 'source': source, 'scores': (p_m, n_m)}

# --- Accuracy Metric Calculation ---

results_df = pd.DataFrame.from_dict(predicted_results, orient='index')
results_df['is_correct'] = results_df['pred_label'] == results_df['source']

accuracy = results_df['is_correct'].mean()
print(f"Total Predictions: {len(results_df)}")
print(f"Overall Accuracy: {accuracy:.2%}")
print(f"Preference Misses: {((~results_df['is_correct']) & (results_df['source'] == 'prefer')).sum()}")