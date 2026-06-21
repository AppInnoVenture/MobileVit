import torch
from torch.utils.data import DataLoader
import torch.nn as nn
from dataset import CraterDataset
from model import MobileViTSeg

# Dataset
dataset = CraterDataset("dataset/images", "dataset/masks")
loader = DataLoader(dataset, batch_size=4, shuffle=True)

# Model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = MobileViTSeg().to(device)

# Loss
criterion = nn.BCEWithLogitsLoss()

# Optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

best_loss = 1e10   # Track best model

def dice_loss(pred, target):
    pred = torch.sigmoid(pred)
    smooth = 1.
    intersection = (pred * target).sum()
    return 1 - ((2 * intersection + smooth) /
               (pred.sum() + target.sum() + smooth))


for epoch in range(100):
    total_loss = 0
    model.train()

    for imgs, masks in loader:
        imgs = imgs.to(device)
        masks = masks.to(device)

        preds = model(imgs)

        loss = criterion(preds, masks) + dice_loss(preds, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    print(f"Epoch {epoch+1}  Loss: {avg_loss}")

    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), "model.pth")
        print("Model saved.")
