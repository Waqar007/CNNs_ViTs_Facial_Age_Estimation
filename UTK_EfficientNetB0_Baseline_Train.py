import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
from PIL import Image
import os
import re
import time
import numpy as np
import pandas as pd
import random
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR
import warmup_scheduler

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

def load_data(data_dir):
    images, ages, filenames = [], [], []
    files = os.listdir(data_dir)
    print(f"Found {len(files)} files in {data_dir}")
    for filename in sorted(files):
        if filename.endswith((".jpg", ".png")):  # UTKFace typically uses .jpg, but including .png for flexibility
            img_path = os.path.join(data_dir, filename)
            images.append(img_path)
            age_str = re.search(r'^(\d+)_', filename)  # UTKFace pattern: e.g., 26_0_1_20170117170716257.jpg
            if age_str:
                age = int(age_str.group(1))
                if 0 <= age <= 116:  # UTKFace age range
                    ages.append(age)
                    filenames.append(filename)
                else:
                    print(f"Age {age} out of UTKFace range (0-116) in {filename}")
            else:
                print(f"Filename {filename} does not match the expected pattern.")
    print(f"Loaded {len(images)} images and {len(ages)} ages")
    return images, ages, filenames

dataset_path = ""  # Put the correct path here
print(f"Checking path: {dataset_path}")
print(f"Path exists: {os.path.exists(dataset_path)}")
image_paths, ages, filenames = load_data(dataset_path)
data = {'image_path': image_paths, 'age': ages}
df = pd.DataFrame(data)
print(f"DataFrame shape: {df.shape}")
if df.empty:
    raise ValueError("No data loaded. Check dataset_path.")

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
        return image, torch.tensor(age, dtype=torch.float32)

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class BaselineEfficientNetB0AgeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.efficientnet = models.efficientnet_b0(weights=None)  # Initialize without downloading weights
        weights_path = ""  # Put the correct path here
        if os.path.exists(weights_path):
            state_dict = torch.load(weights_path)
            self.efficientnet.load_state_dict(state_dict)
        else:
            raise FileNotFoundError(f"EfficientNet-B0 weights not found at {weights_path}. Please ensure the file exists.")
        self.efficientnet.classifier[1] = nn.Linear(self.efficientnet.classifier[1].in_features, 1)

    def forward(self, x):
        age_pred = self.efficientnet(x)
        return age_pred

kf = KFold(n_splits=5, shuffle=True, random_state=42)
mae_scores = [None] * 5
best_mae_per_fold = [None] * 5
best_epoch_per_fold = [None] * 5
checkpoint_dir = ""  # Put the correct path here
os.makedirs(checkpoint_dir, exist_ok=True)
num_epochs = 500
early_stopping_patience = 10
total_start_time = time.time()

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
for fold, (train_index, val_index) in enumerate(kf.split(df)):
    train_df = df.iloc[train_index]
    val_df = df.iloc[val_index]
    train_dataset = UTKFaceDataset(train_df, transform=train_transform)
    val_dataset = UTKFaceDataset(val_df, transform=val_transform)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)

    model = BaselineEfficientNetB0AgeModel().to(device)
    criterion = nn.HuberLoss()
    optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=5e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=50, eta_min=5e-6)
    warmup_scheduler_obj = warmup_scheduler.GradualWarmupScheduler(optimizer, multiplier=1, total_epoch=5, after_scheduler=scheduler)
    scaler = GradScaler()

    checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_fold_{fold+1}.pth')
    start_epoch = 0
    best_mae_fold = float('inf')
    no_improvement_count = 0
    if os.path.exists(checkpoint_path):
        try:
            checkpoint = torch.load(checkpoint_path)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_mae_fold = checkpoint['best_mae_fold']
            print(f"Resuming training from epoch {start_epoch} for fold {fold + 1} with best MAE {best_mae_fold:.4f}")
        except Exception as e:
            print(f"Error loading checkpoint for fold {fold+1}: {e}. Starting from scratch.")

    for epoch in range(start_epoch, num_epochs):
        start_time = time.time()
        model.train()
        epoch_loss = 0
        for images, ages in train_loader:
            images, ages = images.to(device), ages.to(device).float().unsqueeze(1)
            optimizer.zero_grad()
            with autocast(device_type='cuda', dtype=torch.float16):
                predicted_age = model(images)
                loss = criterion(predicted_age, ages)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item()

        train_loss = epoch_loss / len(train_loader)

        model.eval()
        val_loss, y_true_ages, y_pred_ages = 0, [], []
        with torch.inference_mode():
            for images, ages in val_loader:
                images, ages = images.to(device), ages.to(device).float().unsqueeze(1)
                with autocast(device_type='cuda', dtype=torch.float16):
                    predicted_age = model(images)
                    loss = criterion(predicted_age, ages)
                    val_loss += loss.item()
                y_true_ages.extend(ages.cpu().numpy())
                y_pred_ages.extend(predicted_age.cpu().numpy())

        val_loss /= len(val_loader)
        mae = mean_absolute_error(y_true_ages, y_pred_ages)
        epoch_time = time.time() - start_time

        if epoch < 5:
            warmup_scheduler_obj.step()
        else:
            scheduler.step()

        print(f"Fold [{fold+1}/5], Epoch [{epoch+1}/{num_epochs}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"MAE: {mae:.4f} | Time: {epoch_time:.2f} seconds")
        print(f"Current LR: {[group['lr'] for group in optimizer.param_groups]}")

        if mae < best_mae_fold:
            best_mae_fold = mae
            best_epoch_fold = epoch + 1
            no_improvement_count = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_mae_fold': best_mae_fold
            }, checkpoint_path)
            print(f"Checkpoint saved with improved MAE: {mae:.4f}")
        else:
            no_improvement_count += 1

        if no_improvement_count >= early_stopping_patience:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break

    mae_scores[fold] = best_mae_fold
    best_mae_per_fold[fold] = best_mae_fold
    best_epoch_per_fold[fold] = best_epoch_fold

total_time = time.time() - total_start_time
print("MAE Scores:", mae_scores)
print("Best MAE per fold:", best_mae_per_fold)
print("Best epoch per fold:", best_epoch_per_fold)
print(f"Total time taken: {total_time:.2f} seconds")