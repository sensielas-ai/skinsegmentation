import torch
import cv2
import numpy as np
import os
from model_unetpp import build_unetpp

IMG_DIR = r"G:\My Drive\ISIC2018\ISIC2018_Task1-2_Training_Input"
SAVE_MASK_DIR = "./pred_masks"
MODEL_PATH = "./outputs/unetpp_isic.pth"

# Create save folder if not exists
os.makedirs(SAVE_MASK_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

model = build_unetpp().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

def predict_and_save(img_path, save_path):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (256, 256))

    tensor_img = torch.tensor(img_resized).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0

    with torch.no_grad():
        pred = torch.sigmoid(model(tensor_img)).cpu().numpy()[0, 0]
    pred_mask = (pred > 0.5).astype("uint8") * 255

    cv2.imwrite(save_path, pred_mask)  # Save mask to folder


# Loop over all images in directory
images_list = [f for f in os.listdir(IMG_DIR) if f.endswith(".jpg")]

print(f"Processing {len(images_list)} images...")

for img_name in images_list:
    img_path = os.path.join(IMG_DIR, img_name)
    save_path = os.path.join(SAVE_MASK_DIR, img_name.replace(".jpg", "_mask.png"))

    predict_and_save(img_path, save_path)
    print(f"Saved mask: {save_path}")

print("\n✓ Done! All predicted masks saved in:", SAVE_MASK_DIR)
import torch
import cv2
import numpy as np
import os
from model_unetpp import build_unetpp

IMG_DIR = r"G:\My Drive\ISIC2018\ISIC2018_Task1-2_Training_Input"
SAVE_MASK_DIR = "./pred_masks"
MODEL_PATH = "./outputs/unetpp_isic.pth"

# Create save folder if not exists
os.makedirs(SAVE_MASK_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

model = build_unetpp().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

def predict_and_save(img_path, save_path):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (256, 256))

    tensor_img = torch.tensor(img_resized).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0

    with torch.no_grad():
        pred = torch.sigmoid(model(tensor_img)).cpu().numpy()[0, 0]
    pred_mask = (pred > 0.5).astype("uint8") * 255

    cv2.imwrite(save_path, pred_mask)  # Save mask to folder


# Loop over all images in directory
images_list = [f for f in os.listdir(IMG_DIR) if f.endswith(".jpg")]

print(f"Processing {len(images_list)} images...")

for img_name in images_list:
    img_path = os.path.join(IMG_DIR, img_name)
    save_path = os.path.join(SAVE_MASK_DIR, img_name.replace(".jpg", "_mask.png"))

    predict_and_save(img_path, save_path)
    print(f"Saved mask: {save_path}")

print("\n✓ Done! All predicted masks saved in:", SAVE_MASK_DIR)
