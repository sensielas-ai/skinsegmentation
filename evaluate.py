import torch
from torch.utils.data import DataLoader, random_split
from dataset_loader import ISICDataset
from model_unetpp import build_unetpp
import os

IMG_DIR = r"G:\My Drive\ISIC2018\ISIC2018_Task1-2_Training_Input"
MASK_DIR = r"G:\My Drive\ISIC2018\ISIC2018_Task1_Training_GroundTruth"
MODEL_PATH = "./outputs/unetpp_isic.pth"

device = "cuda" if torch.cuda.is_available() else "cpu"

dataset = ISICDataset(IMG_DIR, MASK_DIR)
dataset.images = dataset.images[:100]  # Only first 100 samples
_, val_ds = random_split(dataset, [70, 30])
val_loader = DataLoader(val_ds, batch_size=4)

model = build_unetpp().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

def dice_score(pred, target, eps=1e-7):
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum()
    return (2. * intersection + eps) / (pred.sum() + target.sum() + eps)

def iou_score(pred, target, eps=1e-7):
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum()
    union = (pred + target).clamp(0, 1).sum()
    return (intersection + eps) / (union + eps)

total_dice, total_iou = 0, 0

with torch.no_grad():
    for imgs, masks in val_loader:
        imgs, masks = imgs.to(device), masks.to(device)
        preds = torch.sigmoid(model(imgs))

        total_dice += dice_score(preds, masks).item()
        total_iou += iou_score(preds, masks).item()

avg_dice = total_dice / len(val_loader)
avg_iou = total_iou / len(val_loader)

print("\n📊 Evaluation Results:")
print(f"Dice Score: {avg_dice:.4f}")
print(f"IoU Score : {avg_iou:.4f}")
print(f"Estimated Accuracy : {avg_dice * 100:.2f}%")

