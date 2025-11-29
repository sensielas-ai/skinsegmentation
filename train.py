import torch
from torch.utils.data import DataLoader, random_split
from dataset_loader import ISICDataset
from model_unetpp import build_unetpp
import segmentation_models_pytorch as smp
import os

IMG_DIR = r"G:\My Drive\ISIC2018\ISIC2018_Task1-2_Training_Input"
MASK_DIR = r"G:\My Drive\ISIC2018\ISIC2018_Task1_Training_GroundTruth"
BATCH_SIZE = 4
EPOCHS = 30
LR = 1e-4

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

dataset = ISICDataset(IMG_DIR, MASK_DIR)

# 🔥 Use only first 100 images for fast testing
dataset.images = dataset.images[:2500]
print(f"Training with {len(dataset.images)} images")

# Dataset Split (70% Train / 30% Validation)
train_size = int(0.7 * len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

model = build_unetpp().to(device)
loss_fn = smp.losses.DiceLoss(mode="binary")
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

os.makedirs("./outputs", exist_ok=True)

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0

    for imgs, masks in train_loader:
        imgs, masks = imgs.to(device), masks.to(device)

        optimizer.zero_grad()
        preds = model(imgs)
        loss = loss_fn(preds, masks)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS}, Train Loss: {train_loss/len(train_loader):.4f}")

torch.save(model.state_dict(), "./outputs/unetpp_isic.pth")
print("\n Training complete! Model saved → outputs/unetpp_isic.pth")


