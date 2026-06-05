import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch.utils.data import TensorDataset,DataLoader
import cv2
import os

similar_faces_src = pd.read_csv(os.path.join(os.getcwd(),'Data','matchpairsDevTrain.csv'))
diff_faces_src = pd.read_csv(os.path.join(os.getcwd(),'Data','mismatchpairsDevTrain.csv'))

similar_faces = []
diff_faces = []


import os
import cv2
import numpy as np

# --- Reusable Image Transformation Pipeline ---
def load_and_transform_face(file_path, target_size=(180, 180)):
    """Loads a face image, converts BGR->RGB, resizes, normalizes, and shifts to CHW format."""
    img = cv2.imread(file_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image at: {file_path}")
    
    # 1. Fix color space order while still in (H, W, C)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 2. Resize spatial grid 
    img = cv2.resize(img, target_size, interpolation=cv2.INTER_LINEAR)
    
    # 3. Normalize intensity values [0, 255] -> [0.0, 1.0]
    img = img.astype(np.float32) / 255.0
    
    # 4. Final dimension permutation: (H, W, C) -> (C, H, W)
    img_chw = np.transpose(img, (2, 0, 1))
    
    return img_chw

# --- Main Data Processing Pipeline ---
base_dir = os.path.join(os.getcwd(), 'Data', 'lfw-deepfunneled', 'lfw-deepfunneled')

# Container lists for paired samples
similar_faces = []
diff_faces = []

# 1. Processing Match Pairs (Genuine Pairs)
print("Processing similar face pairs...")
for _, entry in similar_faces_src.iterrows():
    name = entry['name']
    person_dir = os.path.join(base_dir, name)
    
    # f"{num:04d}" automatically changes 7 -> '0007' and 115 -> '0115'
    file1_path = os.path.join(person_dir, f"{name}_{entry['imagenum1']:04d}.jpg")
    file2_path = os.path.join(person_dir, f"{name}_{entry['imagenum2']:04d}.jpg")
    
    try:
        img1 = load_and_transform_face(file1_path)
        img2 = load_and_transform_face(file2_path)
        similar_faces.append([img1, img2])
    except FileNotFoundError as e:
        print(f"Skipping pair due to missing file: {e}")

# 2. Processing Mismatch Pairs (Imposter Pairs)
print("Processing different face pairs...")
for _, entry in diff_faces_src.iterrows():
    # Mismatch dataframes usually have separate names for individual 1 and individual 2
    # Adjust dictionary keys if your dataframe column names differ (e.g., 'name1', 'name2')
    name1 = entry.get('name1', entry['name'])
    name2 = entry.get('name2', entry['name']) 
    
    file1_path = os.path.join(base_dir, name1, f"{name1}_{entry['imagenum1']:04d}.jpg")
    file2_path = os.path.join(base_dir, name2, f"{name2}_{entry['imagenum2']:04d}.jpg")
    
    try:
        img1 = load_and_transform_face(file1_path)
        img2 = load_and_transform_face(file2_path)
        diff_faces.append([img1, img2])  # Fixed destination list target
    except FileNotFoundError as e:
        print(f"Skipping pair due to missing file: {e}")

print(f"\nSuccessfully compiled {len(similar_faces)} similar pairs and {len(diff_faces)} different pairs.")

# Convert your processed lists into arrays. 
# Shape will be: (Num_Pairs, 2, Channels, Height, Width)
X_sim = np.array(similar_faces, dtype=np.float32)
X_diff = np.array(diff_faces, dtype=np.float32)

# Create ground truth labels: 1.0 for same identity, 0.0 for different identity
y_sim = np.ones(len(X_sim), dtype=np.float32)
y_diff = np.zeros(len(X_diff), dtype=np.float32)

# Combine positive and negative samples together
X_combined = np.concatenate((X_sim, X_diff), axis=0)
y_combined = np.concatenate((y_sim, y_diff), axis=0)

print(f"Combined Images Shape: {X_combined.shape} -> (Total_Pairs, Images_Per_Pair, C, H, W)")
print(f"Combined Labels Shape: {y_combined.shape}")


X_tensor = torch.from_numpy(X_combined)
y_tensor = torch.from_numpy(y_combined)


paired_dataset = TensorDataset(X_tensor, y_tensor)


BATCH_SIZE = 32

paired_loader = DataLoader(
    paired_dataset, 
    batch_size=BATCH_SIZE, 
    shuffle=True,       # Automatically randomizes index order at the start of every epoch
    drop_last=True      # Drops an incomplete trailing batch to prevent uneven gradient sizes
)


class FaceEncoder(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),  nn.BatchNorm2d(32),  nn.ReLU(), nn.MaxPool2d(2),  # 180 -> 90
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2),  # 90 -> 45
            nn.Conv2d(64, 128, 3, padding=1),nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),  # 45 -> 22
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 22 * 22, 512),  # FIXED: Updated math from 20*20 to 22*22
            nn.ReLU(), 
            nn.Dropout(0.3),
            nn.Linear(512, embedding_dim)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return F.normalize(x, p=2, dim=1)  # Maps output points onto unit hypersphere
    
class SiameseNet(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
        self.encoder = FaceEncoder(embedding_dim)  # Single weight-shared branch

    def forward(self, img_a, img_b):
        emb_a = self.encoder(img_a)
        emb_b = self.encoder(img_b)
        return emb_a, emb_b
    
class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, emb_a, emb_b, label):
        dist = F.pairwise_distance(emb_a, emb_b)
        # label = 1.0 (similar) -> minimizes distance
        # label = 0.0 (different) -> pushes distance past the set margin threshold
        loss = label * dist**2 + (1 - label) * F.relu(self.margin - dist)**2
        return loss.mean()

# --- Execution Setup ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = SiameseNet(embedding_dim=128).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
loss_fn = ContrastiveLoss()
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

# --- Optimized Training Loop ---
model.train()
for epoch in range(50):
    running_loss = 0.0
    
    # FIXED: Correct unpacking from the data loader stream
    for batch_idx, (batch_pairs, batch_labels) in enumerate(paired_loader):
        
        # FIXED: Slice your pairs and immediately send them to your processing device
        img_a = batch_pairs[:, 0, :, :, :].to(device)
        img_b = batch_pairs[:, 1, :, :, :].to(device)
        labels = batch_labels.to(device)
        
        # 1. Forward Pass using clean interface wrapper
        emb_a, emb_b = model(img_a, img_b)
        
        # 2. Compute Loss (FIXED: Passed the labels explicitly)
        loss = loss_fn(emb_a, emb_b, labels)
        
        # 3. Backward Pass and Weight Updates
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
    scheduler.step()
    
    # Log progress per epoch
    epoch_loss = running_loss / len(paired_loader)
    print(f"Epoch [{epoch+1:02d}/50] | Average Loss: {epoch_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")

torch.save(model.state_dict(),'weights.pth')