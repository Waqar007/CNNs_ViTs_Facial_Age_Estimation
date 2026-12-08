# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from torchvision import transforms, models
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import mean_absolute_error
from PIL import Image
import os
import re
import time
import numpy as np
import pandas as pd
from torch.amp import autocast

# Set random seed (matching training)
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# Load UTKFace data
def load_data(data_dir):
    images, ages, filenames = [], [], []
    files = os.listdir(data_dir)
    print(f"Found {len(files)} files in {data_dir}")
    for filename in sorted(files):
        if filename.endswith((".jpg", ".png")):  # UTKFace typically uses .jpg, but including .png
            img_path = os.path.join(data_dir, filename)
            age_str = re.search(r'^(\d+)_', filename)
            if age_str:
                age = int(age_str.group(1))
                if 0 <= age <= 116:
                    images.append(img_path)
                    ages.append(age)
                    filenames.append(filename)
                else:
                    print(f"Age {age} out of UTKFace range (0-116) in {filename}")
            else:
                print(f"Filename {filename} does not match pattern.")
    print(f"Loaded {len(images)} images and {len(ages)} ages")
    return images, ages, filenames

# Dataset class (matches training)
class UTKFaceDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        img_path = self.dataframe.iloc[idx, 0]
        image = Image.open(img_path).convert('RGB')
        age = self.dataframe.iloc[idx, 1]
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(age, dtype=torch.float32), img_path

# BaselineEfficientNetB0AgeModel (modified to use EfficientNetB0)
class BaselineEfficientNetB0AgeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.efficientnet = models.efficientnet_b0(weights=None)
        weights_path = ""  # Put the correct path here
        if os.path.exists(weights_path):
            state_dict = torch.load(weights_path)
            self.efficientnet.load_state_dict(state_dict)
        else:
            raise FileNotFoundError(f"EfficientNet-B0 weights not found at {weights_path}. Please ensure the file exists.")
        self.efficientnet.classifier[1] = nn.Linear(self.efficientnet.classifier[1].in_features, 1)  # Single output for age

    def forward(self, x):
        age_pred = self.efficientnet(x)
        return age_pred

# Define paths (adjusted to match training, updated checkpoint directory for B0)
test_data_dir = ""  # Put the correct path here
checkpoint_dir = ""  # Put the correct path here

# Image transformations (same as val_transform in training, suitable for EfficientNetB0)
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load test data
print(f"Checking test path: {test_data_dir}")
print(f"Path exists: {os.path.exists(test_data_dir)}")
test_image_paths, test_ages, test_filenames = load_data(test_data_dir)
test_data = {'image_path': test_image_paths, 'age': test_ages}
test_df = pd.DataFrame(test_data)
print(f"Test DataFrame shape: {test_df.shape}")
if test_df.empty:
    raise ValueError("No test data loaded. Check test dataset path and file format.")

# Create test dataset and dataloader
test_dataset = UTKFaceDataset(test_df, transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)

# Device setup (matches training)
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
device_type = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# Record start time
total_start_time = time.time()

# Lists to store predictions and metrics
mae_scores = []
mae_scores_minors = []
mae_scores_adults = []
cs_scores = []  # Added for Cumulative Score (overall)
cs_scores_minors = []  # Added for Cumulative Score (minors)
cs_scores_adults = []  # Added for Cumulative Score (adults)
y_true_ages = []
image_paths_all = []
cs_threshold = 5  # CS threshold: |predicted - actual| <= 5 years

# Evaluate each checkpoint
for fold in range(5):
    checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_fold_{fold+1}.pth')
    if os.path.exists(checkpoint_path):
        model = BaselineEfficientNetB0AgeModel().to(device)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint: {checkpoint_path}, Epoch: {checkpoint['epoch'] + 1}, "
              f"Best MAE: {checkpoint['best_mae_fold']:.4f}")

        model.eval()
        y_pred_ages = []
        collect_true = not y_true_ages  # Collect true ages and paths once, from the first checkpoint found
        with torch.no_grad():
            for images, ages, img_paths in test_loader:
                images = images.to(device)
                ages = ages.to(device).float().unsqueeze(1)
                with autocast(device_type=device_type, dtype=torch.float16):
                    predicted_age = model(images)
                    pred_age = torch.clamp(predicted_age, 0, 116)  # Clamp to UTKFace range

                y_pred_ages.extend(pred_age.cpu().numpy().flatten())
                if collect_true:
                    y_true_ages.extend(ages.cpu().numpy().flatten())
                    image_paths_all.extend(img_paths)

        # Convert to numpy arrays for age group filtering
        y_true_ages_np = np.array(y_true_ages)
        y_pred_ages_np = np.array(y_pred_ages)

        # Overall MAE
        individual_mae = mean_absolute_error(y_true_ages_np, y_pred_ages_np)
        mae_scores.append(individual_mae)

        # Overall CS
        errors = np.abs(y_true_ages_np - y_pred_ages_np)
        individual_cs = (np.sum(errors <= cs_threshold) / len(y_true_ages_np)) * 100
        cs_scores.append(individual_cs)

        # MAE and CS for minors (0-17)
        minors_mask = y_true_ages_np <= 17
        y_true_minors = y_true_ages_np[minors_mask]
        y_pred_minors = y_pred_ages_np[minors_mask]
        individual_mae_minors = mean_absolute_error(y_true_minors, y_pred_minors) if len(y_true_minors) > 0 else float('inf')
        individual_cs_minors = (np.sum(np.abs(y_true_minors - y_pred_minors) <= cs_threshold) / len(y_true_minors)) * 100 if len(y_true_minors) > 0 else float('inf')
        mae_scores_minors.append(individual_mae_minors)
        cs_scores_minors.append(individual_cs_minors)

        # MAE and CS for adults (18+)
        adults_mask = y_true_ages_np >= 18
        y_true_adults = y_true_ages_np[adults_mask]
        y_pred_adults = y_pred_ages_np[adults_mask]
        individual_mae_adults = mean_absolute_error(y_true_adults, y_pred_adults) if len(y_true_adults) > 0 else float('inf')
        individual_cs_adults = (np.sum(np.abs(y_true_adults - y_pred_adults) <= cs_threshold) / len(y_true_adults)) * 100 if len(y_true_adults) > 0 else float('inf')
        mae_scores_adults.append(individual_mae_adults)
        cs_scores_adults.append(individual_cs_adults)

        print(f"Checkpoint: {os.path.basename(checkpoint_path)} | "
              f"Overall MAE: {individual_mae:.4f} | Overall CS (<={cs_threshold} years): {individual_cs:.2f}% | "
              f"Minors (0-17) MAE: {individual_mae_minors:.4f} | Minors CS (<={cs_threshold} years): {individual_cs_minors:.2f}% | "
              f"Adults (18+) MAE: {individual_mae_adults:.4f} | Adults CS (<={cs_threshold} years): {individual_cs_adults:.2f}%")
    else:
        print(f"Checkpoint not found: {checkpoint_path}")

# Final results
total_time = time.time() - total_start_time
avg_mae = np.mean(mae_scores) if mae_scores else float('inf')
avg_mae_minors = np.mean([mae for mae in mae_scores_minors if mae != float('inf')]) if any(mae != float('inf') for mae in mae_scores_minors) else float('inf')
avg_mae_adults = np.mean([mae for mae in mae_scores_adults if mae != float('inf')]) if any(mae != float('inf') for mae in mae_scores_adults) else float('inf')
avg_cs = np.mean([cs for cs in cs_scores if cs != float('inf')]) if any(cs != float('inf') for cs in cs_scores) else float('inf')
avg_cs_minors = np.mean([cs for cs in cs_scores_minors if cs != float('inf')]) if any(cs != float('inf') for cs in cs_scores_minors) else float('inf')
avg_cs_adults = np.mean([cs for cs in cs_scores_adults if cs != float('inf')]) if any(cs != float('inf') for cs in cs_scores_adults) else float('inf')

print("\nFinal Results for EfficientNetB0 on UTKFace:")
print("Overall Performance:")
print(f"MAE Scores per Checkpoint: {[f'{mae:.4f}' for mae in mae_scores]}")
print(f"Average MAE: {avg_mae:.4f}")
print(f"CS Scores per Checkpoint (<={cs_threshold} years): {[f'{cs:.2f}%' for cs in cs_scores]}")
print(f"Average CS (<={cs_threshold} years): {avg_cs:.2f}%" if avg_cs != float('inf') else f"Average CS (<={cs_threshold} years): N/A")
print("\nPerformance for Minors (Ages 0-17):")
print(f"MAE Scores per Checkpoint: {[f'{mae:.4f}' if mae != float('inf') else 'N/A' for mae in mae_scores_minors]}")
print(f"Average MAE (Minors): {avg_mae_minors:.4f}" if avg_mae_minors != float('inf') else "Average MAE (Minors): N/A")
print(f"CS Scores per Checkpoint (<={cs_threshold} years): {[f'{cs:.2f}%' if cs != float('inf') else 'N/A' for cs in cs_scores_minors]}")
print(f"Average CS (Minors, <={cs_threshold} years): {avg_cs_minors:.2f}%" if avg_cs_minors != float('inf') else f"Average CS (Minors, <={cs_threshold} years): N/A")
print("\nPerformance for Adults (Ages 18+):")
print(f"MAE Scores per Checkpoint: {[f'{mae:.4f}' if mae != float('inf') else 'N/A' for mae in mae_scores_adults]}")
print(f"Average MAE (Adults): {avg_mae_adults:.4f}" if avg_mae_adults != float('inf') else "Average MAE (Adults): N/A")
print(f"CS Scores per Checkpoint (<={cs_threshold} years): {[f'{cs:.2f}%' if cs != float('inf') else 'N/A' for cs in cs_scores_adults]}")
print(f"Average CS (Adults, <={cs_threshold} years): {avg_cs_adults:.2f}%" if avg_cs_adults != float('inf') else f"Average CS (Adults, <={cs_threshold} years): N/A")
print(f"Total time taken: {total_time:.2f} seconds")

if not mae_scores:
    print("No predictions available due to missing or failed checkpoints.")
else:
    # Sample predictions
    print("\nSample Predictions vs True Ages (First 5):")
    for i in range(min(5, len(y_true_ages))):
        print(f"Image: {os.path.basename(image_paths_all[i])}, Predicted: {y_pred_ages[i]:.2f}, True: {y_true_ages[i]:.2f}")